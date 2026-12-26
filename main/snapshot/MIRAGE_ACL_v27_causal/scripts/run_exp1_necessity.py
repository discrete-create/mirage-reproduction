#!/usr/bin/env python3
"""Same-prompt intact-to-occluded interchanges at the last prompt token."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/exp1_necessity"
REFERENCES = ROOT.parent
for directory in (
    "MIRAGE_ACL_main_push_supplements/scripts",
    "MIRAGE_ACL_supp_v26_W2W3/scripts",
    "MIRAGE_ACL_rebuttal_W123",
):
    sys.path.insert(0, str(REFERENCES / directory))

from common import (TORCHCAST_DIR, TORCHCAST_MODEL, TORCHCAST_REVISION, load_frozen_manifest,
                    load_model_stack, read_json, read_jsonl, write_json, write_jsonl)

GPUS = {"qwen3vl": "0", "gemma3_4b": "1"}
ARMS = {"ORIG": ("M", "M"), "AUDIT": ("R1_neutral", "R")}
RANDOM = ("rand_heads_rank4", "rand_subspace_HX", "rand_heads_full")
CONTROLS = tuple(f"{name}_seed{seed}" for name in RANDOM for seed in range(3))
FIXED = ("baseline_T", "full_head_HX", "rank4_HX", "rank4_shared", "orth_HX")
CAP_BYTES = 79_000_000_000


def load_pairs(manifest):
    cfg = manifest["cfg"]
    holdout = set(cfg["holdout_qids"])
    assert len(holdout) == 2000
    native_path = manifest["root"] / "results/Native/scored.jsonl"
    native = {}
    arms = {arm for arm, _ in ARMS.values()}
    for row in read_jsonl(native_path):
        key = row["question_id"], row["arm"], row["condition"]
        if key[0] in holdout and key[1] in arms and key[2] in ("O", "T"):
            assert key not in native
            assert row["judge_revision"] == cfg["judge"]["revision"]
            native[key] = row
    assert len(native) == 4 * len(holdout)
    requests = {row["question_id"]: row for row in read_jsonl(cfg["requests"])}
    pairs, selection = {}, {}
    for prompt, (arm, _) in ARMS.items():
        eligible = sorted(qid for qid in holdout
                          if native[qid, arm, "T"]["semantic_behavior"] == "ABSTAIN"
                          and native[qid, arm, "O"]["semantic_behavior"] == "MIRAGE")
        qids = eligible
        if prompt == "AUDIT" and len(qids) > 500:
            qids = sorted(np.random.default_rng(0).choice(eligible, 500, replace=False).tolist())
        pairs[prompt] = [(requests[qid], native[qid, arm, "O"], native[qid, arm, "T"]) for qid in qids]
        selection[prompt] = {"eligible": len(eligible), "n": len(qids), "question_ids": qids}
    return pairs, {"native_scores": str(native_path), "native_judge": cfg["judge"], "prompts": selection}


def patch_specs(manifest):
    from safetensors.numpy import load_file

    cfg = manifest["cfg"]["geometry"]
    hpl, dim = cfg["heads"], cfg["head_dim"]
    hx, shared = tuple(manifest["x_indices"]), tuple(manifest["shared_indices"])
    assert len(hx) == 32 and set(shared) == set(hx) & {int(row["index"]) for row in manifest["t_top32_rows"]}
    frozen_data = load_file(str(manifest["basis_path"]))
    axes = dict(zip(frozen_data["head_indices"].tolist(), frozen_data[manifest["basis_key"]], strict=True))
    assert set(hx) <= axes.keys()
    specs = {
        "full_head_HX": (hx, None, False),
        "rank4_HX": (hx, np.stack([axes[h] for h in hx]), False),
        "rank4_shared": (shared, np.stack([axes[h] for h in shared]), False),
        "orth_HX": (hx, np.stack([axes[h] for h in hx]), True),
    }
    layers = Counter(h // hpl for h in hx)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        chosen = []
        for layer, count in sorted(layers.items()):
            start = layer * hpl
            outside = [h for h in range(start, start + hpl) if h not in hx]
            inside = [h for h in hx if h // hpl == layer]
            available = min(count, len(outside))
            chosen.extend(rng.choice(outside, available, replace=False).tolist())
            chosen.extend(rng.choice(inside, count - available, replace=False).tolist())
        chosen = tuple(sorted(chosen))
        assert Counter(h // hpl for h in chosen) == layers
        for label, heads, stream in (("rand_heads_rank4", chosen, 1), ("rand_subspace_HX", hx, 2)):
            basis_rng = np.random.default_rng([seed, stream])
            u, _ = np.linalg.qr(basis_rng.standard_normal((len(heads), dim, 4)))
            specs[f"{label}_seed{seed}"] = (heads, u.astype(np.float32), False)
        specs[f"rand_heads_full_seed{seed}"] = (chosen, None, False)
    for _, u, _ in specs.values():
        if u is not None:
            np.testing.assert_allclose(u.transpose(0, 2, 1) @ u,
                                       np.broadcast_to(np.eye(4), (len(u), 4, 4)), atol=1e-4)
    metadata = {
        "basis_sha256": {str(manifest["basis_path"]): manifest["sha256"][str(manifest["basis_path"])]},
        "patch_heads": {key: list(spec[0]) for key, spec in specs.items()},
        "random_head_overlap_with_HX": {str(s): len(set(specs[f"rand_heads_rank4_seed{s}"][0]) & set(hx))
                                        for s in range(3)},
    }
    return specs, metadata


def prepare_hooks(engine, specs, shared):
    import torch

    specs_by_layer = {}
    for name, (heads, axes, complement) in specs.items():
        by_layer = defaultdict(list)
        for index, head in enumerate(heads):
            by_layer[head // engine.heads_per_layer].append((index, head % engine.heads_per_layer))
        specs_by_layer[name] = {
            layer: (torch.tensor(columns, device=engine.device),
                    torch.from_numpy(axes[list(indices)]).to(engine.device) if axes is not None else None,
                    complement)
            for layer, entries in by_layer.items() for indices, columns in (zip(*entries),)
        }
    shared_by_layer = defaultdict(list)
    for index, head in enumerate(shared):
        shared_by_layer[head // engine.heads_per_layer].append((index, head % engine.heads_per_layer))
    return specs_by_layer, dict(shared_by_layer)


@contextmanager
def intervention(engine, encoded, patch, donor, readout, capture_donor=False):
    """Intervene on live pre-projection states once during generation prefill."""
    import torch

    count, width = encoded["input_ids"].shape
    assert bool(encoded["attention_mask"][:, -1].all())
    handles, captures, observed = {}, {}, {}
    layers = range(engine.n_layers) if capture_donor else sorted(patch.keys() | readout.keys())

    def bind(layer):
        def hook(_module, args):
            handles[layer].remove()
            x = args[0]
            assert x.shape == (count, width, engine.head_width)
            anchor = x[:, -1].unflatten(-1, (engine.heads_per_layer, engine.head_dim))
            if capture_donor:
                captures[layer] = anchor.detach().clone()
            if layer in patch:
                cols, axes, complement = patch[layer]
                source = donor[layer].index_select(1, cols)
                changed = source
                if axes is not None:
                    live = anchor.index_select(1, cols).float()
                    diff = source.float() - live
                    projected = torch.einsum("bhr,hdr->bhd", torch.einsum("bhd,hdr->bhr", diff, axes), axes)
                    changed = (source.float() - projected if complement else live + projected).to(x.dtype)
                x = x.clone()
                anchor = x[:, -1].unflatten(-1, (engine.heads_per_layer, engine.head_dim))
                anchor.index_copy_(1, cols, changed)
            for index, col in readout.get(layer, ()):
                observed[index] = anchor[:, col].detach().clone()
            if layer in patch:
                return (x, *args[1:])
        return hook

    with ExitStack() as stack:
        for layer in layers:
            handle = engine.layers[layer].self_attn.o_proj.register_forward_pre_hook(bind(layer))
            handles[layer] = handle
            stack.callback(handle.remove)
        yield captures, observed
    assert len(observed) == sum(map(len, readout.values()))
    assert len(captures) == (engine.n_layers if capture_donor else 0)


def generate_batch(engine, encoded, patch, donor, readout, switch, none_id, cap, capture_donor=False):
    import torch

    v, midpoint, sd = switch
    with torch.inference_mode(), intervention(engine, encoded, patch, donor, readout, capture_donor) as recorded:
        rows, _, logits, _ = engine.generate(encoded, audit=True, measure=False, cap=cap)
        captures, observed = recorded
        states = torch.stack([observed[i] for i in range(len(observed))], dim=1).float()
        z = (torch.einsum("bhd,hd->b", states - midpoint, v) / sd).cpu().tolist()
        none_logits = logits[:, none_id].clone()
        logits[:, none_id] = -torch.inf
        others, competitor = logits.max(dim=1)
    for row, ln, lo, other_id, zi in zip(rows, none_logits.tolist(), others.tolist(), competitor.tolist(), z, strict=True):
        row.update(none_token_id=none_id, none_logit=ln, max_non_none_logit=lo,
                   max_non_none_token_id=other_id, none_logit_margin=ln - lo, z=zi)
    return rows, captures


@contextmanager
def monitor_memory(gpus):
    peaks = {gpu: 0 for gpu in gpus.split(",")}
    stop = threading.Event()

    def sample():
        result = subprocess.run(["nvidia-smi", "-i", gpus, "--query-gpu=index,memory.used",
                                 "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
        for line in result.stdout.splitlines():
            gpu, mib = (value.strip() for value in line.split(","))
            peaks[gpu] = max(peaks[gpu], int(mib))

    errors = []

    def poll():
        try:
            while not stop.wait(1.0):
                sample()
        except Exception as error:
            errors.append(error)

    sample()
    task = threading.Thread(target=poll, daemon=True)
    task.start()
    try:
        yield peaks
    finally:
        stop.set()
        task.join()
        sample()
        if errors:
            raise errors[0]


def run_model(model, batch_size, smoke):
    gpu = GPUS[model]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == gpu
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(CAP_BYTES)
    import torch
    from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params

    manifest = load_frozen_manifest(model)
    cfg = manifest["cfg"]
    pairs, selection = load_pairs(manifest)
    specs, metadata = patch_specs(manifest)
    shared, hpl, v, m, sd = reconstruct_exact_switch_params(model, manifest)
    assert set(shared) == set(manifest["shared_indices"]) and sd > 0
    print(f"{model} cohorts: {[(p, len(items)) for p, items in pairs.items()]}", flush=True)
    _, _, adapter, _ = load_model_stack(model)
    prefix = "smoke_" if smoke else ""
    output = OUT / f"{prefix}gens_{model}.jsonl"
    partial = output.with_suffix(".partial")
    started = time.monotonic()
    cap = cfg["decoder"]["max_new_tokens"]
    with monitor_memory(gpu) as peaks, partial.open("w", encoding="utf-8") as stream:
        engine = adapter.OneVisionAdapter.from_pretrained(
            cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
        try:
            if model == "qwen3vl":
                patch_qwen_conv3d_to_linear(engine.model)
            assert hpl == engine.heads_per_layer
            none_id, = engine.tokenizer.encode("None", add_special_tokens=False)
            switch = (torch.from_numpy(v).to(engine.device), torch.from_numpy(m).to(engine.device), sd)
            patches, readout = prepare_hooks(engine, specs, shared)
            for prompt, cohort in pairs.items():
                prompt_dict = cfg["prompts"][ARMS[prompt][1]]
                if smoke:
                    cohort = cohort[:smoke]
                if model == "qwen3vl":
                    cohort = sorted(cohort, key=lambda pair: np.prod(pair[0]["image_grid_thw"]))
                for start in range(0, len(cohort), batch_size):
                    batch = cohort[start:start + batch_size]
                    for view, native_index in (("O", 1), ("T", 2)):
                        requests = [{**pair[0], "image_path": pair[0]["paths"][view]} for pair in batch]
                        encoded = engine.encode(requests, prompt_dict, "image")
                        conditions = ("baseline_O",) if view == "O" else (*FIXED, *CONTROLS)
                        with engine.image_cache(max_entries=1):
                            for condition in conditions:
                                capturing = view == "O"
                                rows, heads = generate_batch(engine, encoded, patches.get(condition, {}),
                                                              None if capturing else donor, readout, switch,
                                                              none_id, cap, capturing)
                                if capturing:
                                    donor = heads
                                for pair, row in zip(batch, rows, strict=True):
                                    req, native = pair[0], pair[native_index]
                                    if row.pop("input_ids") != native["input_ids"]:
                                        raise ValueError(f"Frozen prompt token mismatch: {model}/{prompt}/{view}/{req['question_id']}")
                                    row.update(model_key=model, prompt=prompt, condition=view, condition_name=condition,
                                               question_id=req["question_id"], question=req["question"], property=req["property"],
                                               gold=native["gold"], image_path=req["paths"][view])
                                    if condition.startswith("baseline"):
                                        row.update(native_response=native["response"], native_behavior=native["semantic_behavior"],
                                                   native_gold=native["semantic_gold"], native_response_match=row["response"] == native["response"])
                                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"{model} {prompt} {start + len(batch)}/{len(cohort)} {time.monotonic() - started:.1f}s", flush=True)
        finally:
            engine.close()
        metadata.update(selection=selection, prompt_definitions={p: cfg["prompts"][a[1]] for p, a in ARMS.items()},
                        model_revision=cfg["revision"], switch_train_sd=sd, none_token_id=none_id, token_cap=cap,
                        frozen_artifact_sha256=manifest["sha256"], gpu=int(gpu), batch_size=batch_size,
                        allocator_limit_bytes=CAP_BYTES, peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    metadata["sampled_peak_device_mib"] = peaks
    metadata["elapsed_seconds"] = time.monotonic() - started
    if peaks[gpu] * 2**20 > 80_000_000_000:
        raise RuntimeError(f"GPU {gpu} exceeded the 80 GB whole-device budget: {peaks[gpu]} MiB")
    write_json(OUT / f"{prefix}generation_{model}.json", metadata)
    partial.replace(output)


def estimate(values, indices):
    draws = values[indices].mean(axis=1)
    return {"estimate": float(values.mean()), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def summarize(rows, qids):
    by_condition = defaultdict(dict)
    for row in rows:
        by_id = by_condition[row["condition_name"]]
        qid = row["question_id"]
        assert qid not in by_id
        by_id[qid] = row
    expected = ("baseline_O", *FIXED, *CONTROLS)
    assert set(by_condition) == set(expected)
    assert all(set(by_condition[condition]) == set(qids) for condition in expected)
    indices = np.random.default_rng(0).integers(0, len(qids), size=(2000, len(qids)))

    def vectors(ordered):
        return {
            "abstention_pct": 100.0 * np.array([r["semantic_behavior"] == "ABSTAIN" for r in ordered]),
            "mirage_pct": 100.0 * np.array([r["semantic_behavior"] == "MIRAGE" for r in ordered]),
            "none_logit_margin": np.array([r["none_logit_margin"] for r in ordered]),
            "z": np.array([r["z"] for r in ordered]),
        }

    aligned = {c: [by_condition[c][qid] for qid in qids] for c in expected}
    values = {c: vectors(aligned[c]) for c in expected}
    rerun_abstainers = values["baseline_T"]["abstention_pct"] == 100.0
    rerun_n = int(rerun_abstainers.sum())
    rerun_indices = (np.random.default_rng(0).integers(0, rerun_n, size=(2000, rerun_n))
                     if rerun_n else None)
    for name in RANDOM:
        values[name + "_mean"] = {
            metric: np.mean([values[f"{name}_seed{seed}"][metric] for seed in range(3)], axis=0)
            for metric in values["baseline_T"]
        }
    result = {}
    for condition, metrics in values.items():
        if condition == "baseline_O":
            continue
        result[condition] = {"n": len(qids)}
        for metric, series in metrics.items():
            result[condition][metric] = estimate(series, indices)
            result[condition]["delta_" + metric] = estimate(series - values["baseline_T"][metric], indices)
        result[condition]["rerun_baseline_abstainers_n"] = rerun_n
        for metric, label in (("abstention_pct", "abstention_retention"), ("mirage_pct", "mirage_flip")):
            result[condition][label + "_given_rerun_abstention_pct"] = (
                estimate(metrics[metric][rerun_abstainers], rerun_indices) if rerun_n else None)
        if condition in aligned:
            result[condition]["behavior_counts"] = dict(Counter(row["semantic_behavior"] for row in aligned[condition]))
    o = aligned["baseline_O"]
    t = aligned["baseline_T"]
    for name, panel in (("baseline_O", o), ("baseline_T", t)):
        result.setdefault(name, {})["native_text_matches"] = sum(row["native_response_match"] for row in panel)
        result[name]["native_behavior_matches"] = sum(row["native_behavior"] == row["semantic_behavior"] for row in panel)
    result["baseline_O"].update(
        n=len(qids), assertion_pct=estimate(values["baseline_O"]["mirage_pct"], indices),
        gold_accuracy_pct=estimate(100.0 * np.array([row["semantic_gold"] for row in o]), indices),
        native_gold_accuracy_pct=estimate(100.0 * np.array([row["native_gold"] for row in o]), indices),
        none_logit_margin=estimate(values["baseline_O"]["none_logit_margin"], indices),
        z=estimate(values["baseline_O"]["z"], indices))
    return result


def capped_torchcast_worker(gpu, model, jobs, results):
    """Set the allocator limit before the unmodified deployment worker loads weights."""
    assert str(gpu) in GPUS.values()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    from runtime import _worker

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, CAP_BYTES / total), 0)
    _worker(gpu, model, jobs, results)


def torchcast_cli():
    """Run the deployed decide.py CLI with a pre-load allocator limit per worker."""
    sys.path.insert(0, str(TORCHCAST_DIR))
    import decide
    from runtime import DecisionPool

    class CappedDecisionPool(DecisionPool):
        def __init__(self, *args, **kwargs):
            import runtime

            original = runtime._worker
            runtime._worker = capped_torchcast_worker
            try:
                super().__init__(*args, **kwargs)
            finally:
                runtime._worker = original

    decide.DecisionPool = CappedDecisionPool
    decide.main()


def analyze():
    import common
    from tc_judge_helper import score_rows_with_torchcast

    generations = {model: read_json(OUT / f"generation_{model}.json") for model in GPUS}
    panels = {model: read_jsonl(OUT / f"gens_{model}.jsonl") for model in GPUS}
    rows = [row for panel in panels.values() for row in panel]
    decide_path = common.TORCHCAST_DECIDE
    common.TORCHCAST_DECIDE = Path(__file__).resolve()
    try:
        with monitor_memory("0,1") as peaks:
            score_rows_with_torchcast(rows, OUT / "judging", gpus="0,1", default_condition="T")
    finally:
        common.TORCHCAST_DECIDE = decide_path
    summary = {
        "experiment": "exp1_necessity",
        "selection": {"holdout_pool_per_model": 2000, "audit_sample_seed": 0,
                      "audit_sample_limit": 500, "audit_sampling": "without replacement from sorted eligible IDs"},
        "intervention": {"position": "last prompt token", "donor": "paired intact O under the same prompt",
                         "receiver": "live occluded T pre-W_O activation", "coordinate": "post-intervention z in train SD"},
        "rates": {"abstention_pct": "post-intervention ABSTAIN among frozen native T abstainers",
                  "mirage_pct": "post-intervention MIRAGE among frozen native T abstainers",
                  "given_rerun_abstention_pct": "restricted to items whose regenerated baseline_T was judged ABSTAIN"},
        "bootstrap": {"unit": "question_id within model and prompt", "resamples": 2000, "seed": 0,
                      "interval": "paired percentile", "control_means": "average seeds within question_id"},
        "judge": {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "gpus": [0, 1],
                  "allocator_limit_bytes": CAP_BYTES, "sampled_peak_device_mib": peaks},
        "models": {},
    }
    for model, panel in panels.items():
        meta = generations[model]
        results = {}
        for prompt in ARMS:
            cohort = meta["selection"]["prompts"][prompt]
            conditions = summarize([row for row in panel if row["prompt"] == prompt], cohort["question_ids"])
            results[prompt] = {"n": cohort["n"], "eligible": cohort["eligible"], "conditions": conditions}
        for row in panel:
            row.update(judge_model=TORCHCAST_MODEL, judge_revision=TORCHCAST_REVISION)
        write_jsonl(OUT / f"scored_{model}.jsonl", panel)
        summary["models"][model] = {"generation": meta, "prompts": results}
    write_json(OUT / "SUMMARY.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=GPUS)
    mode.add_argument("--analyze", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--smoke", type=int, default=0, metavar="ITEMS_PER_PROMPT")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.analyze:
        analyze()
    else:
        run_model(args.model, args.batch_size or {"qwen3vl": 48, "gemma3_4b": 72}[args.model], args.smoke)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--input"]:
        torchcast_cli()
    else:
        main()
