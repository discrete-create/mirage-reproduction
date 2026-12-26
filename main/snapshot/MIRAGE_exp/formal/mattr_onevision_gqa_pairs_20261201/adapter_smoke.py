"""Check the OneVision runtime and protocol entry points on fixed GQA rows."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time

from safetensors.torch import save_file
import torch
import transformers
from transformers import AutoConfig, AutoModelForImageTextToText, GenerationConfig

from adapter import DEFAULT_MODEL, GEOMETRY, DonorStore, InterventionSpec, OneVisionAdapter, load_processor
from onevision_protocol import CONFIG, LIMIT, MODEL_REVISION, atomic, complete, digest, indexed, read, results


def tiny_adapter(path):
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    assert cfg.text_config.model_type == "qwen3" and cfg.model_type == "llava_onevision2"
    language = cfg.text_config
    language.hidden_size = 32
    language.intermediate_size = 64
    language.num_hidden_layers = 2
    language.num_attention_heads = 4
    language.num_key_value_heads = 2
    language.head_dim = 8
    language.layer_types = ["full_attention"] * 2
    vision = cfg.vision_config
    vision.hidden_size = 128
    vision.intermediate_size = 256
    vision.out_hidden_size = 32
    vision.num_hidden_layers = 1
    vision.num_attention_heads = 4
    native = AutoModelForImageTextToText.from_config(
        cfg, trust_remote_code=True, attn_implementation="sdpa", dtype=torch.bfloat16
    ).eval().requires_grad_(False)
    native.generation_config = GenerationConfig.from_pretrained(path, local_files_only=True)
    return OneVisionAdapter(load_processor(path), native, "cpu")


def batch(config):
    requests = indexed(config["requests"])
    first = requests[config["fit_qids"][0]]
    second = next(requests[q] for q in config["fit_qids"][1:] if
                  len(requests[q]["question"]) > len(first["question"]) + 15
                  and requests[q]["source_image_id"] != first["source_image_id"])
    rows = [{**row, "image_path": row["paths"]["T"]} for row in (first, second)]
    return rows, {key: config["prompts"][key] for key in ("M", "R")}


def training_check(adapter, rows, prompts, mode):
    encoded = adapter.encode(rows[:1], prompts["M"], mode)
    reference = adapter.encode(rows[:1], prompts["R"], mode)
    receiver, *_ = adapter.generate(encoded, cap=12)
    if receiver[0]["finish_reason"] == "eos":
        targets = receiver[0]["output_token_ids"]
        target_source = "native_complete_response"
    else:
        # A fixed, valid supervised target also exercises the EOS loss path
        # when a small random fixture has no native stop within the pilot cap.
        targets = adapter.tokenizer.encode(" brown", add_special_tokens=False) + [min(adapter.eos)]
        target_source = "fixed_smoke_target"
    _, donor, _, _ = adapter.generate(reference, cap=1, capture=True)
    row = {**rows[0], "modality": mode, "group_id": rows[0]["question_id"],
           "input_ids": receiver[0]["input_ids"], "target_ids": targets, "prompt": prompts["M"]}
    compiled = adapter.training_inputs(row, teacher_forcing=True)
    assert compiled["input_ids"].tolist() == [row["input_ids"] + targets[:-1]]
    with torch.no_grad():
        logits = adapter.model(**compiled, use_cache=False, return_dict=True,
                               logits_to_keep=len(targets)).logits[0].float()
        target_tensor = torch.as_tensor(targets, device=adapter.device)
        expected = torch.nn.functional.cross_entropy(logits, target_tensor, reduction="none")
        exact = adapter.teacher_forced_loss([row])
        torch.testing.assert_close(exact["token_nll"][0], expected, atol=0, rtol=0)

    with TemporaryDirectory(prefix="onevision-smoke-") as scratch:
        shard = Path(scratch) / "donor.safetensors"
        save_file({"heads": donor.cpu().clone()}, shard,
                  metadata={"question_ids": json.dumps([row["group_id"]])})
        row["donor_cache"] = {"file": str(shard), "tensor_key": "heads", "row": 0,
                              "shape": list(donor.shape[1:])}
        cached = DonorStore().get(row)
        assert torch.equal(donor.cpu(), cached)
        def l_with_gates(gates):
            spec = InterventionSpec("soft_interchange", gates, cached, [row["group_id"]])
            return adapter.teacher_forced_loss([row], spec)

        with torch.no_grad():
            retained = l_with_gates(torch.ones(adapter.n_heads, device=adapter.device))
            torch.testing.assert_close(retained["token_nll"][0], expected, atol=0, rtol=0)
        gates = torch.nn.Parameter(torch.full((adapter.n_heads,), 0.25, device=adapter.device))
        mixed = l_with_gates(gates)
        mixed["loss"].backward()
        assert mixed["audit"]["head_hook_calls"] == [1] * adapter.n_layers
        assert mixed["audit"]["hooks_removed"]
        assert torch.isfinite(gates.grad).all() and gates.grad.abs().max() > 0
        assert all(p.grad is None and not p.requires_grad for p in adapter.model.parameters())
    return {"target_source": target_source, "target_tokens_including_eos": len(targets),
            "token_nll_exact": True, "ones_preserve_native_nll": True,
            "nonzero_finite_gate_gradient": True}


def native_check(adapter, rows, prompts, mode):
    encoded = {key: adapter.encode(rows, prompt, mode) for key, prompt in prompts.items()}
    m, r = encoded.values()
    positions = adapter.positions(m)
    assert positions["last"].tolist() == [m["input_ids"].shape[1] - 1] * len(rows)
    assert positions["position_ids"][:, -1].tolist() == [n - 1 for n in positions["valid"].sum(1).tolist()]
    assert len(set(positions["valid"].sum(-1).tolist())) > 1, positions["valid"].shape
    if mode == "image":
        assert all(len(p) for p in positions["image"])
        assert torch.equal(m["patch_positions"], r["patch_positions"])
        assert torch.equal(m["pixel_values"], r["pixel_values"])
    else:
        assert not any(len(p) for p in positions["image"])
    baseline, _, _, _ = adapter.generate(m, cap=4)
    selected = (0, adapter.heads_per_layer - 1, adapter.n_heads - 1)
    with adapter.image_cache() as vision:
        captured, heads, first, _ = adapter.generate(m, cap=4, capture=True, audit=True)
        _, donor, _, _ = adapter.generate(r, cap=4, capture=True, audit=True)
        copied, _, self_logits, zero = adapter.generate(m, donor=heads, indices=selected, cap=4, audit=True)
        _, _, _, swap = adapter.generate(m, donor=donor, indices=selected, cap=4, audit=True)
        additive, _, additive_logits, additive_zero = adapter.generate(
            m, delta=torch.zeros_like(heads[0]), indices=selected, cap=4, audit=True
        )
    assert baseline == captured == copied == additive
    assert torch.equal(first, self_logits) and torch.equal(first, additive_logits)
    assert zero == additive_zero == [0.0] * len(rows) and sum(swap) > 0.0
    assert vision == ({"calls": 1, "hits": 4} if mode == "image" else {"calls": 0, "hits": 0}), vision
    with torch.inference_mode():
        prefill = adapter.prefill_logits(m)
        assert prefill.argmax(-1).tolist() == [row["first_token_id"] for row in baseline]
        all_logits = adapter.forward_prefill(m, full_sequence=True)
        torch.testing.assert_close(all_logits[:, -1].float(), prefill.float(), rtol=5e-3, atol=.05)
        none_token = adapter.tokenizer.encode("None", add_special_tokens=False)
        assert len(none_token) == 1
        mass = adapter.first_token_probability(prefill, none_token)
        torch.testing.assert_close(mass, prefill.float().softmax(-1)[:, none_token[0]])
    return {"batch_rows": len(rows), "nonpadding_input_lengths": positions["valid"].sum(1).tolist(),
            "image_source_counts": [len(p) for p in positions["image"]], "native_first_token_exact": True,
            "hard_self_patch_and_zero_write_exact": True, "scoped_vision_cache": vision,
            "training": training_check(adapter, rows, prompts, mode)}


def run_smoke(args):
    torch.set_num_threads(1)
    torch.manual_seed(20261201)
    if args.device == "cpu":
        adapter = tiny_adapter(args.model)
    else:
        adapter = OneVisionAdapter.from_pretrained(args.model, args.device)
        assert adapter.geometry == GEOMETRY
    cfg = read(CONFIG)
    rows, prompts = batch(cfg)
    assert adapter.eos_token_ids == (151645,) and adapter.pad == 151643
    check = {mode: native_check(adapter, rows, prompts, mode) for mode in ("image", "text")}
    memory = {}
    if adapter.device.type == "cuda":
        memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(adapter.device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(adapter.device)}
        assert memory["peak_allocated_bytes"] <= memory["peak_reserved_bytes"] <= LIMIT
    record = {
        "complete": True, "model_revision": MODEL_REVISION, "model": str(args.model),
        "full_checkpoint_weights": adapter.device.type == "cuda", "geometry": adapter.geometry,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "config_sha256": digest(CONFIG), "adapter_sha256": digest(Path(__file__).with_name("adapter.py")),
        "smoke_sha256": digest(__file__), "inputs": [row["question_id"] for row in rows],
        "identity": adapter.identity, "checks": check, **memory,
    }
    if args.output:
        atomic(args.output, record)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    adapter.close()


def queue_stage(gpus):
    from e_jobs import source_tools

    cards = gpus.split(",")
    if not cards or not all(card.isdigit() for card in cards) or len(cards) != len(set(cards)):
        raise ValueError("--gpus expects distinct comma-separated physical GPU indices")
    gpu = cards[0]
    output = results("Adapter")
    check = output / "GPU_PREFLIGHT.json"
    check.unlink(missing_ok=True)
    supervisor, _, _, _ = source_tools()
    supervisor.HERE = output
    config = read(CONFIG)
    telemetry = supervisor.supervise(
        "adapter", [gpu], str(time.time_ns()),
        {gpu: [str(Path(__file__).resolve()), "--device", "cuda:0", "--model", config["model"],
               "--output", str(check)]}, lambda: {"proof_written": check.is_file()}, model_path=config["model"]
    )
    monitor = read(telemetry)
    proof = read(check)
    assert monitor["error"] is None and monitor["codes"] == {gpu: 0}
    assert monitor["peak_device_bytes"][gpu] <= LIMIT
    assert proof["complete"] and proof["full_checkpoint_weights"]
    assert proof["config_sha256"] == digest(CONFIG)
    complete("Adapter", model_revision=MODEL_REVISION, physical_gpu=int(gpu),
             whole_card_peak_bytes=monitor["peak_device_bytes"][gpu],
             artifacts_sha256={str(p): digest(p) for p in (check, telemetry)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["Adapter"], nargs="?")
    parser.add_argument("--gpus")
    parser.add_argument("--device", default="cpu", help="cpu for a tiny native fixture or cuda:0 for checkpoint weights")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage == "Adapter":
        if args.gpus is None:
            parser.error("The queue stage requires --gpus.")
        queue_stage(args.gpus)
    else:
        run_smoke(args)


if __name__ == "__main__":
    main()
