#!/usr/bin/env python3
"""Suite S3b: Explicit Covariance Shrinkage (d_alpha) & Dual L2 Live Norm-Matched Steering expanded to n=2,000.
Reuses frozen vectors_{model}.npz and a2_cached_{model}.json from expA_dla_whitening (read-only; already
computed on full 8,000 train / 2,000 held-out GQA / 1,000 VizWiz), sharding live GPU steering across
GPUs {0,1,2,3,4,5,7} (never GPU 6) and judging with Torchcast Decision 4B v1.3 across all 7 GPUs.
"""
import argparse
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import wave1_runtime as wave
wave.prepare(__file__, __name__ == "__main__")

import numpy as np
import torch

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_rebuttal_W123")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_v28_revisions/expA_dla_whitening")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from audit_cached import interval
from run_sweeps import bootstrap_weights
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params
from v25_rules import classify_gqa_rule

EXPA_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_v28_revisions/expA_dla_whitening")
P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_v29_full2000/s3b_sweeps")


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int, batch_size: int = None):
    wave.activate(gpu)
    t0 = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_json = shard_dir / f"shard_{shard_idx}_of_{num_shards}.done.json"
    memory_fraction = min(1.0, 80_000_000_000 / torch.cuda.get_device_properties(0).total_memory)
    set_fraction = torch.cuda.set_per_process_memory_fraction
    set_fraction(memory_fraction, 0)

    manifest = load_frozen_manifest(mk)
    cfg, layer = manifest["cfg"], int(manifest["decoder_layer"])
    stats = read_json(EXPA_DIR / f"a2_cached_{mk}.json")
    all_qids = sorted(cfg["holdout_qids"])
    assert len(all_qids) == 2000 and len(set(all_qids)) == 2000

    req = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    if mk == "qwen3vl":
        ordered_qids = sorted(all_qids, key=lambda q: (int(np.prod(req[q].get("image_grid_thw", [1, 20, 20]))), q))
    else:
        ordered_qids = all_qids
    my_qids = ordered_qids[shard_idx::num_shards]
    if batch_size is None:
        batch_size = 8

    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    assert stats["model"] == mk and stats["layer"] == layer
    with np.load(EXPA_DIR / f"vectors_{mk}.npz", allow_pickle=False) as vectors:
        assert np.allclose(vectors["raw_lr_inf"], vectors["cov_inf"], rtol=1e-14, atol=1e-14)
        assert set(vectors.files) == {
            r["name"] for key in ("covariance", "raw_lr", "standardized_lr")
            for r in stats[key] if r["steer_requested"]}
        conditions = ["baseline", *[k for k in vectors.files if k != "raw_lr_inf"]]
    pending = {}
    for condition in conditions:
        dest = shard_dir / f"{condition}_s{shard_idx}_of_{num_shards}.jsonl"
        if dest.is_file():
            existing = read_jsonl(dest)
            if ([r["question_id"] for r in existing] == my_qids and
                    all(r["steer_name"] == condition and r["model_key"] == mk and r["condition"] == "T"
                        for r in existing)):
                continue
        pending[condition] = dest
    if not pending and done_json.is_file():
        print(f"[S3b {mk} s{shard_idx}/{num_shards}] Verified all conditions, skipping.", flush=True)
        return

    shared, hpl, v, m, sd_z = reconstruct_exact_switch_params(mk, manifest)
    sh_layers, sh_heads = zip(*(divmod(h, hpl) for h in shared))
    _, _, adapter, _ = load_model_stack(mk)

    def cap_adapter_fraction(fraction, device=None):
        set_fraction(min(fraction, memory_fraction), device)

    with patch.object(torch.cuda, "set_per_process_memory_fraction", cap_adapter_fraction):
        engine = adapter.OneVisionAdapter.from_pretrained(
            cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
        )
    patch_qwen_conv3d_to_linear(engine.model)
    none_id = next(ids[0] for s in ("None", " None") if len(ids := engine.tokenizer.encode(s, add_special_tokens=False)) == 1)

    try:
        with np.load(EXPA_DIR / f"vectors_{mk}.npz", allow_pickle=False) as vectors:
            for condition, dest in pending.items():
                steered = None if condition == "baseline" else torch.from_numpy(
                    (vectors[condition] * stats["steering_target_norm"]).astype(np.float32)
                )
                rows = []
                for start in range(0, len(my_qids), batch_size):
                    ids = my_qids[start : start + batch_size]
                    batch = [{"question": req[q]["question"], "image_path": req[q]["paths"]["T"]} for q in ids]
                    enc = engine.encode(batch, cfg["prompts"]["M"], "image")
                    mask = enc["attention_mask"].bool()
                    last = torch.where(mask, torch.arange(mask.shape[1], device=mask.device), -1).amax(dim=1)
                    bidx = torch.arange(len(ids), device=mask.device)
                    done = False

                    def steer(_module, _args, output):
                        nonlocal done
                        h = output[0] if isinstance(output, tuple) else output
                        if done or h.shape[1] != mask.shape[1]:
                            return output
                        done = True
                        h = h.clone()
                        h[bidx.to(h.device), last.to(h.device)] += steered.to(h)
                        return (h, *output[1:]) if isinstance(output, tuple) else h

                    handle = None if steered is None else engine.layers[layer].register_forward_hook(steer)
                    try:
                        with torch.inference_mode():
                            gens, heads, logits, _ = engine.generate(enc, capture=True, audit=True, cap=16, measure=False)
                        assert steered is None or done
                    finally:
                        if handle is not None:
                            handle.remove()

                    z = np.einsum("bkd,kd->b", heads[:, sh_layers, sh_heads].float().cpu().numpy() - m, v) / sd_z
                    logits = logits.float().cpu().clone()
                    ln = logits[:, none_id].clone()
                    logits[:, none_id] = -torch.inf
                    mdyn = (ln - logits.max(1).values).tolist()
                    for q, g, zz, margin in zip(ids, gens, z, mdyn, strict=True):
                        rule = classify_gqa_rule(g["response"], g["finish_reason"], req[q]["property"], "")
                        rows.append({
                            "model_key": mk, "steer_name": condition, "question_id": q,
                            "condition": "T", "question": req[q]["question"], "property": req[q]["property"],
                            "response": g["response"], "finish_reason": g["finish_reason"],
                            "rule_behavior": rule["rule_behavior"], "z": float(zz), "m_dyn": float(margin),
                        })
                tmp = dest.with_suffix(".tmp")
                write_jsonl(tmp, rows)
                tmp.replace(dest)
                print(f"[S3b {mk} s{shard_idx}/{num_shards}] {condition:22s} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_json(done_json, {"model_key": mk, "shard_idx": shard_idx, "num_shards": num_shards, "n_qids": len(my_qids), **wave.peak(), "elapsed_sec": round(time.perf_counter() - t0, 2)})
    print(f"[S3b {mk} s{shard_idx}/{num_shards}] ALL CONDITIONS DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def summarize_groups(groups, qid_list):
    base = groups["baseline"]
    weights = bootstrap_weights(qid_list)

    def values(rows_map, key):
        if key in ("rule_behavior", "semantic_behavior"):
            return np.array([100.0 * (rows_map[q][key] == "MIRAGE") for q in qid_list])
        if key == "full_label_agreement":
            return np.array([100.0 * (rows_map[q]["rule_behavior"] == rows_map[q]["semantic_behavior"]) for q in qid_list])
        if key == "mirage_agreement":
            return np.array([100.0 * ((rows_map[q]["rule_behavior"] == "MIRAGE") == (rows_map[q]["semantic_behavior"] == "MIRAGE")) for q in qid_list])
        return np.array([rows_map[q][key] for q in qid_list])

    by_cond = {}
    for name, current in groups.items():
        st = {}
        for key in ("z", "m_dyn", "rule_behavior", "semantic_behavior", "full_label_agreement", "mirage_agreement"):
            x, y = values(current, key), values(base, key)
            label = {"rule_behavior": "rule_MIRAGE_pp", "semantic_behavior": "Torchcast_MIRAGE_pp"}.get(key, key)
            st[label] = interval(weights @ x / len(qid_list))
            st["delta_" + label] = interval(weights @ (x - y) / len(qid_list))
        by_cond[name] = st
    return by_cond


def analyze(tc_gpus: str):
    wave.check_gpu_allowed(tc_gpus)

    summary = {"experiment": "s3b_cov_lr_sweeps_live_full2000", "n": 2000, "models": {}, "parity_500": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        all_qids = sorted(manifest["cfg"]["holdout_qids"])
        scored_path = OUT_DIR / f"sweeps_live_2000_scored_{mk}.jsonl"

        with np.load(EXPA_DIR / f"vectors_{mk}.npz", allow_pickle=False) as vectors:
            conditions = ["baseline", *[k for k in vectors.files if k != "raw_lr_inf"]]

        shard_dir = OUT_DIR / "shards" / mk
        rows = []
        assert len(set(all_qids)) == len(all_qids) == 2000
        for cond in conditions:
            files = wave.shard_files(shard_dir, f"{cond}_s{{i}}_of_{{n}}.jsonl")
            current = [r for path in files for r in read_jsonl(path)]
            current.sort(key=lambda r: r["question_id"])
            assert [r["question_id"] for r in current] == all_qids
            assert all(r["condition"] == "T" and r["model_key"] == mk and r["steer_name"] == cond for r in current)
            rows.extend(current)
        rows = wave.judge_or_resume(rows, scored_path, tc_gpus)

        groups = {}
        for r in rows:
            groups.setdefault(r["steer_name"], {})[r["question_id"]] = r
        groups["raw_lr_inf"] = groups["cov_inf"]

        full_sum = summarize_groups(groups, all_qids)
        p01_qids = sorted(read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk].get("sample_qids") or all_qids[:500])[:500]
        assert len(set(p01_qids)) == len(p01_qids) == 500
        sum500 = summarize_groups(groups, p01_qids)

        summary["models"][mk] = {"n": 2000, "conditions": full_sum}
        summary["parity_500"][mk] = {"n": 500, "conditions": sum500}

        print(f"\n=== [S3b Sweeps FULL 2000 {mk}] ===")
        for cname in ("cov_0.0001", "cov_1.0", "cov_10.0", "cov_100.0", "cov_inf", "raw_lr_1.0", "raw_lr_10000.0", "raw_lr_1000000000.0", "standardized_lr_1.0", "standardized_lr_10000.0", "standardized_lr_1000000000.0", "standardized_lr_inf"):
            if cname in full_sum:
                s = full_sum[cname]
                print(f"  {cname:26s} | Δz={s['delta_z']['estimate']:+.4f} | ΔMIR(TC)={s['delta_Torchcast_MIRAGE_pp']['estimate']:+.2f} pp | agree={s['mirage_agreement']['estimate']:.2f}%")

    write_json(OUT_DIR / "SWEEPS_LIVE_2000_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "SWEEPS_LIVE_2000_SUMMARY.json", flush=True)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5,7")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.tc_gpus)
    else:
        assert args.model is not None
        run_shard(args.model, args.gpu, args.shard_idx, args.num_shards, args.batch_size)


if __name__ == "__main__":
    main()
