"""Validate native Gemma 4 Unified generation and profile the formal backend."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from PIL import Image

from onevision_protocol import MODEL, REVISION, atomic, base_config, digest, indexed, load_path, results


def prepare_prompts():
    from adapter import NativeAdapter, load_processor
    from model_gemma4_12b import render_options
    import model_gemma4_12b

    cfg = base_config()
    data = indexed(cfg["requests"])
    ids = sorted((q for q, row in data.items() if row["split"] == "train"),
                 key=lambda q: sha256(q.encode()).hexdigest())[:64]
    processor = load_processor(MODEL)
    if render_options() != {"enable_thinking": False}:
        raise ValueError("Expected short generation with thinking disabled")
    prompts = {mode: NativeAdapter.render(processor, data[ids[0]]["question"], cfg["prompts"]["M"],
                                          mode, model_gemma4_12b) for mode in ("image", "text")}
    return cfg, data, ids, processor, prompts


def vllm_check(cfg, data, ids, prompts):
    import vllm
    from vllm import LLM, SamplingParams

    with Image.open(data[ids[0]]["paths"]["T"]) as source:
        image = source.convert("RGB")
    llm = LLM(model=str(load_path()), dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=.37, enforce_eager=True, max_num_seqs=8,
              limit_mm_per_prompt={"image": 1, "audio": 0, "video": 0},
              attention_backend="TRITON_ATTN", disable_log_stats=True)
    native = llm.generate([{"prompt": prompts["text"]},
                           {"prompt": prompts["image"], "multi_modal_data": {"image": image}}],
                          SamplingParams(temperature=0, max_tokens=16), use_tqdm=False)
    report = {v: {"text": r.outputs[0].text, "tokens": list(r.outputs[0].token_ids)}
              for v, r in zip(("X", "T"), native, strict=True)}
    if any(not r["tokens"] for r in report.values()):
        raise ValueError("vLLM did not produce a token for both modalities")
    atomic(results("Adapter") / "VLLM_SMOKE.json", {"complete": True, "model": cfg["model"],
           "revision": REVISION, "version": vllm.__version__, "qid": ids[0], "responses": report})


def run_profile(cfg, data, ids, processor):
    import torch
    from adapter import InterventionSpec, NativeAdapter
    from onevision_protocol import geometry
    from rank4 import projected_generate
    import model_gemma4_12b

    out = results("Adapter")
    mode_rows = {
        "image": [{"question": data[q]["question"], "image_path": data[q]["paths"]["T"]} for q in ids],
        "text": [{"question": data[q]["question"], "image_path": None} for q in ids],
    }
    model = NativeAdapter.from_pretrained(MODEL, attention_backend=cfg["decoder"]["attention_backend"])
    roster = [0, 5 * model.heads_per_layer]
    checks = {}
    for mode, rows in mode_rows.items():
        m = model.encode(rows[:2], cfg["prompts"]["M"], mode)
        r = model.encode(rows[:2], cfg["prompts"]["R"], mode)
        native, heads, _, _ = model.generate(m, capture=True, cap=16)
        same, _, _, norm = model.generate(m, donor=heads, indices=roster, cap=16)
        donor, _ = model.collect_wo(r)
        _, _, _, moved = model.generate(m, donor=donor, indices=roster, cap=16)
        if native != same or norm != [0., 0.] or not all(z > 0 for z in moved):
            raise ValueError(f"Identity or cross-state patch failed for local/full attention in {mode}")
        if bool(heads[:, 0, :, geo_width(model, 0):].any()):
            raise ValueError("Padded coordinates are nonzero")
        g0, _, _, n0 = projected_generate(model, m, donor, roster, 16, smoke_rank=4, gain=[0., 0.])
        g1, _, _, n1 = projected_generate(model, m, donor, roster, 16,
                                          smoke_rank=model.head_dim, gain=[1., 1.])
        full, _, _, nf = model.generate(m, donor=donor, indices=roster, cap=16)
        if [r["output_token_ids"] for r in g0] != [r["output_token_ids"] for r in native] or n0 != [0., 0.]:
            raise ValueError(f"Zero gain failed to preserve behavior in {mode}")
        if [r["output_token_ids"] for r in g1] != [r["output_token_ids"] for r in full] or any(
            abs(a - b) > 1e-5 for a, b in zip(n1, nf, strict=True)
        ):
            raise ValueError(f"Full-rank gain-one projection failed to reproduce head patching in {mode}")
        first = native[0]["output_token_ids"][0]
        target = [first] if first in model.eos else [first, model.eos_token_ids[0]]
        train = {**rows[0], "group_id": ids[0], "prompt": cfg["prompts"]["M"], "modality": mode,
                 "input_ids": native[0]["input_ids"], "target_ids": target}
        gates = torch.full((model.n_heads,), .5, device=model.device, requires_grad=True)
        spec = InterventionSpec("soft_interchange", gates, donor[:1].clone(), [ids[0]])
        loss = model.teacher_forced_loss([train], spec)["loss"]
        gradient, = torch.autograd.grad(loss, gates)
        if not torch.isfinite(gradient).all() or not gradient.norm() > 0:
            raise ValueError(f"MAttr gradient is invalid in {mode}")
        checks[mode] = {"self_patch_exact": True, "zero_gain_exact": True, "full_rank_gain_one_exact": True,
                        "short_answer_token_nll": float(loss.detach()), "gradient_norm": float(gradient.norm())}
    lengths = {}
    for mode in mode_rows:
        lengths[mode] = dict.fromkeys(data, 0)
        for role in ("M", "R"):
            rendered = [model.render(processor, row["question"], cfg["prompts"][role], mode, model_gemma4_12b)
                        for row in data.values()]
            token_ids = processor.tokenizer(rendered, add_special_tokens=False)["input_ids"]
            for q, tokens in zip(data, token_ids, strict=True):
                # The prompt has one placeholder before processor expansion.
                bound = len(tokens) + (processor.image_seq_length if mode == "image" else 0)
                lengths[mode][q] = max(lengths[mode][q], bound)
    length_path = out / "TOKEN_LENGTHS.json"
    atomic(length_path, lengths)
    metrics, selected = {}, {}
    for mode, rows in mode_rows.items():
        candidates = []
        for batch in ((4, 8, 16, 24, 32) if mode == "image" else (8, 16, 32, 48, 64)):
            torch.cuda.reset_peak_memory_stats()
            completed = 0
            start = time.monotonic()
            try:
                for role in ("M", "R"):
                    encoded = model.encode(rows[:batch], cfg["prompts"][role], mode)
                    decoded = model.generate(encoded, cap=cfg["decoder"]["max_new_tokens"])[0]
                    completed += len(decoded)
                    del encoded
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break
            candidates.append({"batch_size": batch, "samples_per_second": completed/(time.monotonic()-start),
                               "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
            print(mode, candidates[-1], flush=True)
        metrics[mode] = candidates
        winner = max(candidates, key=lambda row: row["samples_per_second"])
        selected[mode] = [{"max_input_tokens": max(lengths[mode].values()), "batch_size": winner["batch_size"]}]
    print("Selected batch sizes", selected, flush=True)
    atomic(out / "BATCH_PROFILE.json", {"complete": True, "revision": REVISION,
           "selected": selected, "metrics": metrics, "input_length_upper_bounds_sha256": digest(length_path),
           "geometry": geometry(), "adapter_sha256": digest(Path(__file__).with_name("adapter.py")),
           "checks": checks})


def geo_width(model, layer):
    return model.identity["layer_head_dims"][layer]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("vllm", "profile"))
    args = parser.parse_args()
    cfg, data, ids, processor, prompts = prepare_prompts()
    if args.phase == "vllm":
        vllm_check(cfg, data, ids, prompts)
    else:
        run_profile(cfg, data, ids, processor)


if __name__ == "__main__":
    main()
