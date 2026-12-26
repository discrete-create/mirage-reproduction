#!/usr/bin/env python3
"""Upstream GQA direction, pre-W_O path blocking, and activation replay."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
OUT = ROOT / "results/exp2_mediation"
SUPP = PARENT / "MIRAGE_ACL_supp_v25"
V26 = PARENT / "MIRAGE_ACL_v26_ARR_revisions"
GUARD_BYTES = 76_000_000_000
MODELS_GPU = {"qwen3vl": "2", "gemma3_4b": "3"}
LAYERS = {"qwen3vl": (14, 16, 18), "gemma3_4b": (10, 12, 14)}
VIEWS = ("T", "O", "S")
RANDOM_SEEDS = (0, 1, 2)

for path in (
    PARENT / "MIRAGE_ACL_main_push_supplements/scripts",
    SUPP / "scripts",
    PARENT / "MIRAGE_ACL_supp_v26_W2W3/scripts",
    V26 / "scripts",
    PARENT / "MIRAGE_ACL_rebuttal_W123",
):
    sys.path.insert(0, str(path))

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
V26_SAMPLE = PARENT / "MIRAGE_ACL_supp_v25_P0/P0_1_dprobe_normmatched/SUMMARY.json"


def validate_split(qids, expected):
    if len(qids) != len(expected) or set(qids) != set(expected):
        raise ValueError("Cached GQA IDs do not match the frozen split")


def head_metadata(manifest):
    hpl = int(manifest["cfg"]["geometry"]["heads"])
    hx = sorted(manifest["x_indices"])
    shared = sorted(set(hx) & {int(row["index"]) for row in manifest["t_top32_rows"]})
    if len(hx) != 32 or shared != sorted(manifest["shared_indices"]):
        raise ValueError("Frozen head-set mismatch")
    return hpl, hx, shared


def part_a(model, manifest):
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    cfg = manifest["cfg"]
    hpl, hx, shared = head_metadata(manifest)
    cache = SUPP / "E7_probe_generalization/shards" / model
    shards = sorted(cache.glob("shard_*.done.json"))
    if not shards:
        raise ValueError(f"No E7 shards for {model}")
    meta = [read_json(p) for p in shards]
    train = [q for s in meta for q in s["my_tr"]]
    held = [q for s in meta for q in s["my_ho"]]
    validate_split(train, cfg["protocol"]["candidate_qids"])
    validate_split(held, cfg["holdout_qids"])
    bridge_path = SUPP / "E1_bridge/per_item_scores.parquet"
    bridge = pd.read_parquet(bridge_path, filters=[("model", "=", model), ("prompt", "=", "ORIG")])
    bridge = bridge.set_index(["view", "id"])
    validate_split(list(bridge.loc["T"].index), held)
    z = {v: bridge.loc[v].loc[held, "z"].to_numpy() for v in VIEWS}
    asserted = {v: bridge.loc[v].loc[held, "behavior"].to_numpy() == "MIRAGE" for v in VIEWS}
    z_pool = np.concatenate([z[v] for v in VIEWS])
    n_train = len(train)
    y_train = np.repeat([1, 0, 0], n_train)
    results, vectors, score_rows = {}, {}, []
    for layer in LAYERS[model]:
        if layer >= min(h // hpl for h in shared):
            raise ValueError(f"L{layer} is not strictly upstream of the shared heads")
        with ExitStack() as stack:
            files = [stack.enter_context(np.load(cache / f's{s["shard_idx"]}/L{layer:02d}.npz')) for s in meta]
            arrays = {
                (split, v): np.concatenate([f[f"{split}_{v}_ORIG"] for f in files]).astype(np.float32)
                for split in ("tr", "ho") for v in VIEWS
            }

        t, o, s = (arrays["tr", v] for v in VIEWS)
        mean_diff = t.mean(axis=0, dtype=np.float64) - o.mean(axis=0, dtype=np.float64)
        delta = float(np.linalg.norm(mean_diff))
        md = (mean_diff / delta).astype(np.float32)
        x = np.concatenate([t, o, s])
        mu = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = x.std(axis=0, dtype=np.float64).astype(np.float32)
        sd[sd < 1e-6] = 1.0
        x -= mu
        x /= sd
        probe = LogisticRegression(C=0.01, max_iter=1500, tol=1e-5).fit(x, y_train)
        weights = (probe.coef_[0] / sd).astype(np.float32)
        dp = weights / np.linalg.norm(weights)
        vectors[f"md_L{layer}"] = md
        vectors[f"probe_L{layer}"] = dp
        vectors[f"probe_weight_L{layer}"] = probe.coef_[0]
        vectors[f"probe_mean_L{layer}"] = mu
        vectors[f"probe_scale_L{layer}"] = sd
        vectors[f"probe_bias_L{layer}"] = probe.intercept_
        metrics = {}
        for name, direction in (("md", md), ("probe", dp)):
            scores = {v: arrays["ho", v] @ direction for v in VIEWS}
            t_assert = scores["T"][asserted["T"]]
            s_assert = scores["S"][asserted["S"]]
            d_score, d_z = scores["T"] - scores["S"], z["T"] - z["S"]
            metrics[name] = {
                "asserted_T_vs_S_auroc": float(roc_auc_score(
                    np.repeat([1, 0], [len(t_assert), len(s_assert)]), np.r_[t_assert, s_assert]
                )),
                "pooled_ORIG_r2": float(pearsonr(np.concatenate([scores[v] for v in VIEWS]), z_pool).statistic ** 2),
                "within_T_spearman": float(spearmanr(scores["T"], z["T"]).statistic),
                "within_T_pearson": float(pearsonr(scores["T"], z["T"]).statistic),
                "paired_T_minus_S_spearman": float(spearmanr(d_score, d_z).statistic),
                "paired_T_minus_S_pearson": float(pearsonr(d_score, d_z).statistic),
            }
            for v in VIEWS:
                for q, score, zz, is_asserted in zip(held, scores[v], z[v], asserted[v], strict=True):
                    score_rows.append({"question_id": q, "layer": layer, "view": v, "direction": name,
                                       "score": float(score), "z": float(zz), "historical_asserted": bool(is_asserted)})
        results[layer] = {"delta_md": delta, "hx_strictly_downstream": sum(h // hpl > layer for h in hx),
                          "shared_strictly_downstream": len(shared), **metrics}
        print(f"{model} Part A L{layer} {results[layer]}", flush=True)

    selected = max(results, key=lambda l: (results[l]["md"]["paired_T_minus_S_spearman"],
                                            results[l]["md"]["asserted_T_vs_S_auroc"]))
    np.savez(OUT / f"directions_{model}.npz", **vectors)
    write_jsonl(OUT / f"part_a_scores_{model}.jsonl", score_rows)
    report = {
        "n_train_qids": n_train, "n_holdout_qids": len(held),
        "asserted_n": {v: int(asserted[v].sum()) for v in VIEWS},
        "hx_min_layer": min(h // hpl for h in hx), "shared_min_layer": min(h // hpl for h in shared),
        "hx_heads": hx, "shared_heads": shared, "heads_per_layer": hpl,
        "layer_metrics": results, "selected_layer": selected,
        "layer_selection": "Maximum d_md paired held-out T-minus-S Spearman, tie-break by asserted T-vs-S AUROC",
        "probe_fit": "Standardized ORIG T vs O+S logistic regression, L2 C=0.01 (E7 objective)",
        "md_fit": "Unit train ORIG mean(T)-mean(O), with raw difference norm Delta_md",
        "activation_cache": str(cache), "switch_and_historical_labels": str(bridge_path),
        "frozen_artifact_sha256": manifest["sha256"],
    }
    write_json(OUT / f"part_a_{model}.json", report)
    return report


def read_axes(path):
    from safetensors.torch import load_file

    data = load_file(str(path))
    return dict(zip(data["head_indices"].tolist(), data["X_axes"].float(), strict=True))


def random_heads(hx, hpl):
    import numpy as np

    counts = Counter(h // hpl for h in hx)
    groups = {}
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng(seed)
        groups[seed] = []
        for layer, count in sorted(counts.items()):
            pool = [h for h in range(layer * hpl, (layer + 1) * hpl) if h not in hx]
            groups[seed].extend(sorted(rng.choice(pool, size=count, replace=False).tolist()))
    return groups


class PathIntervention:
    """Modify only the last prompt position and record the activations entering W_O."""

    def __init__(self, engine, hpl, axes, shared, v, center, sd, layer, steering, none_id, cap):
        import torch

        self.engine = engine
        self.hpl = hpl
        self.axes = axes
        self.shared = shared
        self.v = torch.as_tensor(v, device=engine.device)
        self.center = torch.as_tensor(center, device=engine.device)
        self.sd = sd
        self.layer = layer
        self.steering = steering
        self.none_id = none_id
        self.cap = cap

    def run(self, enc, *, steer=False, patch=(), donor=None, mode=None, record=(), baseline_id=None):
        import torch

        mask = enc["attention_mask"].bool()
        batch, width = mask.shape
        rows = torch.arange(batch, device=mask.device)
        last = torch.where(mask, torch.arange(width, device=mask.device), -1).amax(dim=1)
        by_layer = defaultdict(list)
        patch = set(patch)
        for h in sorted(set(record) | set(self.shared) | patch):
            by_layer[h // self.hpl].append(h)
        captured = {}

        def steer_hook(_module, _args, output):
            x = output[0] if isinstance(output, tuple) else output
            if x.shape[1] == width:
                x = x.clone()
                x[rows, last] += self.steering
                return (x, *output[1:]) if isinstance(output, tuple) else x
            return None

        def head_hook(heads):
            columns = [h % self.hpl for h in heads]
            apply = [i for i, h in enumerate(heads) if h in patch]
            targets = [heads[i] for i in apply]
            src = torch.stack([donor[h] for h in targets], dim=1) if targets else None
            basis = torch.stack([self.axes[h] for h in targets]) if targets and mode != "full" else None

            def hook(_module, args):
                x = args[0]
                if x.shape[1] != width:
                    return None
                current = x[rows, last].reshape(batch, self.hpl, -1)
                if targets:
                    old = current[:, [columns[i] for i in apply]]
                    if mode == "full":
                        update = src
                    else:
                        diff = src.float() - old.float()
                        coordinates = torch.einsum("bhd,hdr->bhr", diff, basis)
                        projection = torch.einsum("bhr,hdr->bhd", coordinates, basis)
                        update = old.float() + (projection if mode == "rank4" else diff - projection)
                    current[:, [columns[i] for i in apply]] = update.to(x.dtype)
                    x = x.clone()
                    x[rows, last] = current.reshape(batch, -1)
                captured.update(zip(heads, current[:, columns].unbind(1), strict=True))
                return (x, *args[1:]) if targets else None

            return hook

        with torch.inference_mode(), ExitStack() as stack:
            if steer:
                stack.callback(self.engine.layers[self.layer].register_forward_hook(steer_hook).remove)
            for layer, heads in by_layer.items():
                handle = self.engine.layers[layer].self_attn.o_proj.register_forward_pre_hook(head_hook(heads))
                stack.callback(handle.remove)
            generated, _, logits, _ = self.engine.generate(enc, audit=True, measure=False, cap=self.cap)
            log_none = logits[:, self.none_id].clone()
            logits[:, self.none_id] = -torch.inf
            log_other, other_id = logits.max(dim=-1)
            if baseline_id is None:
                baseline_id = other_id
            log_baseline = logits[rows.cpu(), baseline_id]
            states = torch.stack([captured[h] for h in self.shared], dim=1).float()
            z = (torch.einsum("bhd,hd->b", states - self.center, self.v) / self.sd).cpu().tolist()
        data = {"z": z, "none_logit": log_none.tolist(), "max_other_logit": log_other.tolist(),
                "none_margin": (log_none - log_other).tolist(), "baseline_token_id": baseline_id.tolist(),
                "none_margin_vs_clean_top_non_none": (log_none - log_baseline).tolist()}
        return generated, data, {h: captured[h] for h in record}, baseline_id


def condition_specs(hx, shared, controls):
    specs = {
        "clean": {},
        "steer_free": {"steer": True},
        "clean_clamp_HX_r4": {"patch": hx, "mode": "rank4"},
        "steer_block_HX_r4": {"steer": True, "patch": hx, "mode": "rank4"},
        "steer_block_shared_r4": {"steer": True, "patch": shared, "mode": "rank4"},
        "steer_block_HX_full": {"steer": True, "patch": hx, "mode": "full"},
        "rescue_HX_r4": {"patch": hx, "mode": "rank4"},
        "rescue_HX_full": {"patch": hx, "mode": "full"},
        "steer_block_orth_HX": {"steer": True, "patch": hx, "mode": "orth"},
    }
    for seed, heads in controls.items():
        for suffix, mode in (("r4", "rank4"), ("full", "full")):
            specs[f"steer_block_rand_heads_{suffix}_s{seed}"] = {"steer": True, "patch": heads, "mode": mode}
    return specs


def cache_environment():
    cache_dir = OUT / "cache"
    for key, folder in (
        ("TRITON_CACHE_DIR", "triton"), ("HF_HOME", "hf"), ("XDG_CACHE_HOME", "xdg"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "cuda"),
        ("TMPDIR", "tmp"), ("MPLCONFIGDIR", "matplotlib"),
    ):
        path = cache_dir / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def run_model(model, batch, alpha, cap):
    os.environ["CUDA_VISIBLE_DEVICES"] = MODELS_GPU[model]
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(GUARD_BYTES)
    import numpy as np
    import torch
    from unittest.mock import patch as replace
    from exp2_gemma_qwen_disconnect_diag import get_none_token_id
    from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params

    started = time.monotonic()
    manifest = load_frozen_manifest(model)
    a_path = OUT / f"part_a_{model}.json"
    a = read_json(a_path) if a_path.exists() else part_a(model, manifest)
    cfg = manifest["cfg"]
    layer = a["selected_layer"]
    layer_metrics = {int(k): value for k, value in a["layer_metrics"].items()}
    delta = layer_metrics[layer]["delta_md"]
    hpl, hx_all, sh = head_metadata(manifest)
    shared, switch_hpl, v, center, sd = reconstruct_exact_switch_params(model, manifest)
    if shared != sh or switch_hpl != hpl:
        raise ValueError("E1 switch head metadata differs from the frozen manifest")
    def downstream(heads):
        return [h for h in heads if h // hpl > layer]

    hx = downstream(hx_all)
    controls_full = random_heads(hx_all, hpl)
    controls = {seed: downstream(heads) for seed, heads in controls_full.items()}
    control_union = sorted(set().union(*controls.values()))
    axes_all = read_axes(SUPP / f"E2_random_head_control/all_head_X_rank4_{model}.safetensors")
    axes_frozen = read_axes(manifest["basis_path"])
    v26_sample = read_json(V26_SAMPLE)["models"][model].get("sample_qids")
    qids = sorted(v26_sample or cfg["holdout_qids"])[:500]
    if len(qids) != 500 or len(set(qids)) != 500 or not set(qids) <= set(cfg["holdout_qids"]):
        raise ValueError("Invalid frozen steering IDs")
    qid_set = set(qids)
    req = {r["question_id"]: r for r in read_jsonl(SHAM_REQ) if r["question_id"] in qid_set}
    if model == "qwen3vl":
        qids.sort(key=lambda q: int(np.prod(req[q].get("image_grid_thw", [1, 20, 20]))))
    gold = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open() as source:
        for line in source:
            r = json.loads(line)
            if r["question_id"] in qid_set and r["condition"] == "O" and r["arm"] == "M":
                gold[r["question_id"]] = r["gold"]
    validate_split(list(gold), qids)
    with np.load(OUT / f"directions_{model}.npz") as dirs:
        vector = (alpha * delta * dirs[f"md_L{layer}"]).astype(np.float32)
    specs = condition_specs(hx, sh, controls)
    metadata = {
        "model": model, "revision": manifest["revision"], "gpu": int(MODELS_GPU[model]),
        "alpha": alpha, "delta_md": delta, "steering_norm": float(np.linalg.norm(vector)),
        "layer": layer, "batch_size": batch, "generation_cap": cap, "n": len(qids), "qids": qids,
        "none_margin": "logit(None) minus maximum non-None logit in the same condition",
        "hx_clamped": hx, "shared_clamped": sh, "random_heads_layer_matched_all": controls_full,
        "random_heads_clamped": controls, "allocator_cap_bytes": GUARD_BYTES,
        "sample_source": str(V26_SAMPLE) if v26_sample else "First 500 sorted frozen CONFIG.json holdout_qids",
        "sample_same_as": str(V26 / "scripts/exp2_gemma_qwen_disconnect_diag.py"),
    }
    checkpoint = OUT / "batches" / model
    checkpoint.mkdir(parents=True, exist_ok=True)
    cfg_path = checkpoint / "config.json"
    if cfg_path.exists() and read_json(cfg_path) != json.loads(json.dumps(metadata)):
        raise ValueError(f"Checkpoint configuration mismatch in {checkpoint}")
    write_json(cfg_path, metadata)

    _, _, adapter, _ = load_model_stack(model)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    try:
        patch_qwen_conv3d_to_linear(engine.model)
        axes = {h: axes_all[h].to(engine.device) for h in control_union}
        axes.update({h: axes_frozen[h].to(engine.device) for h in hx})
        none_id = get_none_token_id(engine.tokenizer)
        experiment = PathIntervention(
            engine, hpl, axes, sh, v, center, sd, layer,
            torch.as_tensor(vector, device=engine.device, dtype=torch.bfloat16), none_id, cap,
        )
        body = engine.model.model
        vision = body.visual if model == "qwen3vl" else body.vision_tower
        batches = []
        saved = []
        for start in range(0, len(qids), batch):
            ids = qids[start : start + batch]
            raw_path = checkpoint / f"{start:04d}.jsonl"
            cache_path = checkpoint / f"{start:04d}.npz"
            if cache_path.exists() and raw_path.exists():
                batches.extend(read_jsonl(raw_path))
                saved.append(cache_path)
                continue
            rows = []

            def encode(view):
                return engine.encode([{"question": req[q]["question"], "image_path": req[q]["paths"][view]}
                                      for q in ids], cfg["prompts"]["M"], "image")

            def append(condition, view, gen, scores):
                for i, (q, r) in enumerate(zip(ids, gen, strict=True)):
                    rows.append({"model_key": model, "condition_name": condition, "condition": view,
                                 "question_id": q, "question": req[q]["question"], "property": req[q]["property"],
                                 "gold": gold[q], "response": r["response"], "finish_reason": r["finish_reason"],
                                 "output_token_ids": r["output_token_ids"], **{k: vals[i] for k, vals in scores.items()}})

            vision_forward = vision.forward
            for view in ("T", "O"):
                enc = encode(view)
                vision_output = []

                def cached_forward(*args, **kwargs):
                    if not vision_output:
                        vision_output.append(vision_forward(*args, **kwargs))
                    return vision_output[0]

                # Greedy runs reuse the exact visual encoder output of this encoded batch.
                with replace.object(vision, "forward", cached_forward):
                    if view == "O":
                        gen, scores, _, baseline = experiment.run(enc)
                        append("O_clean", view, gen, scores)
                        gen, scores, _, _ = experiment.run(enc, steer=True, baseline_id=baseline)
                        append("O_steer_free", view, gen, scores)
                        continue
                    donors = {}
                    clean_heads = sorted(set(hx_all) | set(control_union))
                    for name, spec in specs.items():
                        if name in ("clean", "steer_free"):
                            record = clean_heads if name == "clean" else hx_all
                            gen, scores, donor, bid = experiment.run(
                                enc, record=record, baseline_id=None if name == "clean" else baseline, **spec
                            )
                            donors[name] = donor
                            if name == "clean":
                                baseline = bid
                        else:
                            donor_name = "steer_free" if name.startswith("rescue") else "clean"
                            gen, scores, _, _ = experiment.run(enc, donor=donors[donor_name],
                                                               baseline_id=baseline, **spec)
                        append(name, view, gen, scores)

            arrays = {
                "qids": np.asarray(ids), "hx_heads": np.asarray(hx_all),
                "shared_heads": np.asarray(sh), "clean_cached_heads": np.asarray(clean_heads),
                "clean_pre_wo": torch.stack([donors["clean"][h] for h in clean_heads], dim=1).float().cpu().numpy(),
                "steer_free_pre_wo": torch.stack([donors["steer_free"][h] for h in hx_all], dim=1).float().cpu().numpy(),
            }
            tmp = cache_path.with_suffix(".tmp.npz")
            np.savez(tmp, **arrays)
            tmp.replace(cache_path)
            write_jsonl(raw_path, rows)
            batches.extend(rows)
            saved.append(cache_path)
            print(f"{model} {len(batches) // (len(specs)+2)}/500 {time.monotonic() - started:.1f}s "
                  f"reserved_peak={torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)

        write_jsonl(OUT / f"raw_{model}.jsonl", batches)
        metadata.update(none_token_id=none_id, none_token=engine.tokenizer.decode([none_id]),
                        activation_files=[str(p.relative_to(ROOT)) for p in saved],
                        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        seconds=time.monotonic() - started)
        write_json(OUT / f"run_{model}.json", metadata)
    finally:
        engine.close()
        torch.cuda.empty_cache()

def limited_torchcast_worker(gpu, *args):
    if gpu not in (2, 3):
        raise ValueError(f"GPU {gpu} is outside this experiment's allocation")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    import runtime

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GUARD_BYTES / total), 0)
    runtime._worker(gpu, *args)


def torchcast_cli():
    from common import TORCHCAST_DIR

    sys.path.insert(0, str(TORCHCAST_DIR))
    import decide
    import runtime

    class CappedDecisionPool(runtime.DecisionPool):
        def __init__(self, gpus, *args, **kwargs):
            if gpus != "2,3":
                raise ValueError("Torchcast must use physical GPUs 2,3")
            original_worker = runtime._worker
            runtime._worker = limited_torchcast_worker
            try:
                super().__init__(gpus, *args, **kwargs)
            finally:
                runtime._worker = original_worker

    decide.DecisionPool = CappedDecisionPool
    sys.argv.pop(1)
    decide.main()


def judge():
    import subprocess
    import tc_judge_helper as helper
    from common import TORCHCAST_MODEL, TORCHCAST_PYTHON, TORCHCAST_REVISION

    def run_torchcast(cases_path, decisions_path, gpus):
        command = [
            str(TORCHCAST_PYTHON), "-Bu", str(Path(__file__).resolve()), "torchcast-cli",
            "--input", str(cases_path), "--output", str(decisions_path), "--gpus", gpus, "--overwrite",
        ]
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "2,3", "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
        for row in read_jsonl(decisions_path):
            tc = row["_torchcast"]
            if (tc["model"], tc["revision"]) != (TORCHCAST_MODEL, TORCHCAST_REVISION) or tc["gpu"] not in (2, 3):
                raise ValueError(f"Unexpected Torchcast provenance {tc}")
        return decisions_path

    helper.run_torchcast = run_torchcast
    rows = [r for model in MODELS_GPU for r in read_jsonl(OUT / f"raw_{model}.jsonl")]
    expected = 500 * (len(condition_specs([], [], dict.fromkeys(RANDOM_SEEDS, []))) + 2) * len(MODELS_GPU)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} completed generation rows, found {len(rows)}")
    helper.score_rows_with_torchcast(rows, OUT / "judging", gpus="2,3")
    for model in MODELS_GPU:
        write_jsonl(OUT / f"scored_{model}.jsonl", (r for r in rows if r["model_key"] == model))


def summarize():
    import numpy as np
    from common import TORCHCAST_MODEL, TORCHCAST_REVISION

    blocks = ["steer_block_HX_r4", "steer_block_shared_r4", "steer_block_HX_full", "steer_block_orth_HX"]
    blocks.extend(f"steer_block_rand_heads_{suffix}_s{seed}" for seed in RANDOM_SEEDS for suffix in ("r4", "full"))
    rescues = ("rescue_HX_r4", "rescue_HX_full")
    output = {
        "experiment": "exp2_upstream_mediation", "bootstrap": {"resamples": 2000, "seed": 0, "unit": "question_id"},
        "rate_units": "percent for levels and percentage points for differences",
        "contrast_baselines": {"steer_block_HX_r4": "clean_clamp_HX_r4", "other_blocks": "clean"},
        "ratio_convention": "100 times ratio of paired means; undefined replicates omitted and counted",
        "judge": {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "gpus": [2, 3]},
        "models": {},
    }
    for model in MODELS_GPU:
        raw = read_jsonl(OUT / f"scored_{model}.jsonl")
        info = read_json(OUT / f"run_{model}.json")
        ids = sorted(info["qids"])
        group = defaultdict(dict)
        for r in raw:
            name, q = r["condition_name"], r["question_id"]
            if q in group[name]:
                raise ValueError(f"Duplicate condition/item {model} {name} {q}")
            group[name][q] = r
        expected_conditions = set(condition_specs([], [], dict.fromkeys(RANDOM_SEEDS, []))) | {"O_clean", "O_steer_free"}
        if set(group) != expected_conditions:
            raise ValueError(f"Unexpected conditions for {model}: {set(group) ^ expected_conditions}")
        for rows in group.values():
            validate_split(list(rows), ids)
        sample = np.random.default_rng(0).integers(0, len(ids), size=(2000, len(ids)))

        def stat(values, denom=None):
            point = float(values.mean())
            boots = values[sample].mean(axis=1)
            if denom is not None:
                dpoint = float(denom.mean())
                dboots = denom[sample].mean(axis=1)
                point = 100.0 * point / dpoint if abs(dpoint) > 1e-12 else None
                keep = abs(dboots) > 1e-12
                boots = 100.0 * boots[keep] / dboots[keep]
            return {"estimate": point, "ci95": np.quantile(boots, [0.025, 0.975]).tolist() if boots.size else None,
                    "valid_resamples": int(boots.size)}

        measures = {
            "abstention": lambda r: 100 * (r["semantic_behavior"] == "ABSTAIN"),
            "mirage": lambda r: 100 * (r["semantic_behavior"] == "MIRAGE"),
            "none_margin": lambda r: r["none_margin"],
            "none_margin_vs_clean_top_non_none": lambda r: r["none_margin_vs_clean_top_non_none"],
            "z": lambda r: r["z"],
            "intact_gold": lambda r: 100 * bool(r["semantic_gold"]),
        }
        conditions = {key: {"n": len(ids)} for key in group}
        contrasts, harm = {}, {}
        for metric, get in measures.items():
            y = {key: np.array([get(rows[q]) for q in ids], dtype=float) for key, rows in group.items()
                 if metric != "intact_gold" or key.startswith("O_")}
            for key, values in y.items():
                conditions[key][metric] = stat(values)
            harm[metric] = stat(y["O_steer_free"] - y["O_clean"])
            if metric == "intact_gold":
                continue
            clean, sanity = y["clean"], y["clean_clamp_HX_r4"]
            free = y["steer_free"] - clean
            checks = {"delta_free": stat(free), "clean_clamp_minus_clean": stat(sanity - clean), "blocks": {}, "rescue": {}}
            for block in blocks:
                blocked = y[block] - (sanity if block == "steer_block_HX_r4" else clean)
                attenuation = free - blocked
                checks["blocks"][block] = {
                    "delta_blocked": stat(blocked), "delta_attenuation": stat(attenuation),
                    "attenuation_pct": stat(attenuation, free),
                }
            for kind in ("r4", "full"):
                keys = [f"steer_block_rand_heads_{kind}_s{seed}" for seed in RANDOM_SEEDS]
                blocked = np.mean([y[key] - clean for key in keys], axis=0)
                attenuation = free - blocked
                checks["blocks"][f"steer_block_rand_heads_{kind}_seed_mean"] = {
                    "delta_blocked": stat(blocked), "delta_attenuation": stat(attenuation),
                    "attenuation_pct": stat(attenuation, free),
                }
            for rescue in rescues:
                recovery = y[rescue] - clean
                checks["rescue"][rescue] = {"delta_rescue": stat(recovery), "recovery_pct": stat(recovery, free)}
            contrasts[metric] = checks
        sanity = {
            "identical_token_sequences": sum(group["clean"][q]["output_token_ids"] ==
                                             group["clean_clamp_HX_r4"][q]["output_token_ids"] for q in ids),
            "max_abs_none_margin_diff": max(abs(group["clean"][q]["none_margin"] -
                                                group["clean_clamp_HX_r4"][q]["none_margin"]) for q in ids),
        }
        output["models"][model] = {
            "part_a": read_json(OUT / f"part_a_{model}.json"), "run": info,
            "conditions": conditions, "contrasts": contrasts, "intact_O_steer_minus_clean": harm, "clean_clamp_check": sanity,
        }
    output["device_memory"] = {}
    for stage in ("generation", "judging"):
        path = ROOT / "logs" / f"exp2_{stage}_device_memory.csv"
        if not path.exists():
            continue
        samples = defaultdict(list)
        for line in path.read_text().splitlines():
            gpu, sep, used = line.partition(",")
            if sep and gpu.strip() in ("2", "3") and used.strip().isdigit():
                samples[gpu.strip()].append(int(used))
        output["device_memory"][stage] = {
            gpu: {"peak_sampled_mib": max(values), "samples": len(values)} for gpu, values in samples.items()
        }
    write_json(OUT / "SUMMARY.json", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("part-a", "generate", "judge", "summarize"))
    parser.add_argument("--model", choices=MODELS_GPU)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--alpha", type=float, default=4)
    parser.add_argument("--cap", type=int, default=16)
    args = parser.parse_args()
    if args.stage in ("part-a", "generate") and not args.model:
        parser.error("provide --model for this stage")
    OUT.mkdir(parents=True, exist_ok=True)
    cache_environment()
    if args.stage == "part-a":
        part_a(args.model, load_frozen_manifest(args.model))
    elif args.stage == "generate":
        batch = args.batch or (48 if args.model == "qwen3vl" else 64)
        run_model(args.model, batch, args.alpha, args.cap)
    elif args.stage == "judge":
        judge()
    else:
        summarize()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "torchcast-cli":
        torchcast_cli()
    else:
        main()
