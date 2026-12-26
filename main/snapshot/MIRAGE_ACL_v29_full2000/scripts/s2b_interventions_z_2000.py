#!/usr/bin/env python3
"""Suite S2b: Direct Switch Coordinate z(x) Measurement Under Interventions expanded to full n=2,000.
Matches run_why_interventions_z.py identically across all 2,000 held-out items (X/ORIG, X/AUDIT,
baseline O/T ORIG & AUDIT, and +4 norm-matched steered O/T ORIG for d_md, d_md_perp, d_probe_raw, d_probe_std),
sharded across GPUs {0,1,2,3,4,5,7} (never GPU 6).
"""
import argparse
from collections import defaultdict
import sys
import time
from pathlib import Path

import wave1_runtime as rt

if __name__ == "__main__":
    rt.prepare(__file__, True)

import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear
from run_why_interventions_z import build_norm_matched_vectors, capture_z, fit_ab_pair, reconstruct_exact_switch_params

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
E1_REF_PATH = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why/e1_orig_ref.json")
P01_SUMMARY = rt.ROOT.parent / "MIRAGE_ACL_supp_v25_P0/P0_1_dprobe_normmatched/SUMMARY.json"
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v29_full2000/s2b_interventions_z")


def parity_ids(mk, all_qids):
    # The historical runner falls back to the sorted holdout when sample_qids is absent.
    sample = read_json(P01_SUMMARY)["models"][mk].get("sample_qids")
    ids = sorted(sample or all_qids)[:500]
    assert len(set(ids)) == 500 and set(ids) <= set(all_qids)
    return ids


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    rt.activate(gpu)
    t0 = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    npz_path = shard_dir / f"shard_{shard_idx}_of_{num_shards}.npz"
    done_json = shard_dir / f"shard_{shard_idx}_of_{num_shards}.done.json"
    if npz_path.is_file() and done_json.is_file():
        print(f"[S2b IntZ {mk} s{shard_idx}/{num_shards}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    paper_l = int(manifest["decoder_layer"])
    shared, hpl, V, M, sd = reconstruct_exact_switch_params(mk, manifest)
    vecs, target_norm = build_norm_matched_vectors(mk, manifest)

    all_qids = sorted(cfg["holdout_qids"])
    assert len(all_qids) == 2000 and len(set(all_qids)) == 2000
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    if mk == "qwen3vl":
        ordered = sorted(all_qids, key=lambda q: (int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))), q))
    else:
        ordered = all_qids
    bs = 48 if mk == "qwen3vl" else 72
    historical = parity_ids(mk, all_qids)
    cohort = set(historical)
    batches = []
    for panel in (historical, [q for q in ordered if q not in cohort]):
        batches.extend(panel[i:i + bs] for i in range(0, len(panel), bs))
    my_batches = batches[shard_idx::num_shards]
    assert my_batches, "More shards than batches"
    my_qids = [q for batch in my_batches for q in batch]

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    if mk == "qwen3vl":
        patch_qwen_conv3d_to_linear(engine.model)

    p_orig = cfg["prompts"]["M"]
    p_audit = cfg["prompts"]["R"]
    rows_O = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["O"]} for q in my_qids]
    rows_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in my_qids]
    rows_X = [{"question": req_all[q]["question"]} for q in my_qids]

    def capture(rows, prompt, mode, **hooks):
        # Keep the historical last partial batch separate from the expanded cohort.
        parts = []
        offset = 0
        for batch in my_batches:
            part = rows[offset:offset + len(batch)]
            parts.append(capture_z(engine, part, prompt, mode, shared, hpl, V, M, sd, bs=bs, **hooks))
            offset += len(batch)
        return np.concatenate(parts)

    arrays = {"qids": np.asarray(my_qids)}
    try:
        arrays["X_ORIG"] = capture(rows_X, p_orig, "text")
        arrays["X_AUDIT"] = capture(rows_X, p_audit, "text")
        for view_tag, rows_view in (("O", rows_O), ("T", rows_T)):
            acc = defaultdict(list)
            offset = 0
            for bi, batch in enumerate(my_batches):
                part = rows_view[offset:offset + len(batch)]
                offset += len(batch)
                with engine.image_cache(max_entries=1):
                    acc[f"{view_tag}_ORIG"].append(capture_z(engine, part, p_orig, "image", shared, hpl, V, M, sd, bs=bs))
                    acc[f"{view_tag}_AUDIT"].append(capture_z(engine, part, p_audit, "image", shared, hpl, V, M, sd, bs=bs))
                    for vname, svec in vecs.items():
                        acc[f"{view_tag}_steer_{vname}"].append(
                            capture_z(engine, part, p_orig, "image", shared, hpl, V, M, sd, bs=bs, steer_layer=paper_l, steer_vec=svec)
                        )
                if bi == 0 or (bi + 1) % 4 == 0 or bi + 1 == len(my_batches):
                    print(f"[S2b IntZ {mk} s{shard_idx}/{num_shards}] {view_tag} batch {bi+1}/{len(my_batches)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            for k, parts in acc.items():
                arrays[k] = np.concatenate(parts)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    tmp = npz_path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(npz_path)
    write_json(done_json, {
        "model_key": mk, "paper_layer": paper_l, "target_norm": target_norm,
        "shard_idx": shard_idx, "num_shards": num_shards, "n": len(my_qids),
        "elapsed_sec": round(time.perf_counter() - t0, 2), **rt.peak(),
    })
    print(f"[S2b IntZ {mk} s{shard_idx}/{num_shards}] DONE {len(my_qids)} items in {time.perf_counter()-t0:.1f}s", flush=True)


def summarize_subset(qids, arrs, s_map, z_ref_map, idx_mask=None):
    if idx_mask is not None:
        q_sub = [q for q, keep in zip(qids, idx_mask) if keep]
        sub = {k: v[idx_mask] for k, v in arrs.items()}
    else:
        q_sub = list(qids)
        sub = arrs
    s_O_raw = np.array([s_map[f"{q}|O"] for q in q_sub], dtype=np.float64)
    s_T_raw = np.array([s_map[f"{q}|T"] for q in q_sub], dtype=np.float64)
    s_all = np.concatenate([s_O_raw, s_T_raw])
    s_mu, s_sd = float(s_all.mean()), float(s_all.std() + 1e-12)
    s_O = (s_O_raw - s_mu) / s_sd
    s_T = (s_T_raw - s_mu) / s_sd

    ref_T = np.array([z_ref_map[f"{q}|T"] for q in q_sub], dtype=np.float64)
    res = {
        "n": len(q_sub),
        "self_check_mean_abs_diff_vs_E1": float(np.mean(np.abs(sub["T_ORIG"] - ref_T))),
        "X_ORIG_E_z": float(sub["X_ORIG"].mean()),
        "X_AUDIT_E_z": float(sub["X_AUDIT"].mean()),
        "conditions": {
            "baseline_ORIG": fit_ab_pair(s_O, s_T, sub["O_ORIG"], sub["T_ORIG"]),
            "AUDIT": fit_ab_pair(s_O, s_T, sub["O_AUDIT"], sub["T_AUDIT"]),
        },
    }
    base = res["conditions"]["baseline_ORIG"]
    res["conditions"]["AUDIT"]["delta_a_vs_ORIG"] = float(res["conditions"]["AUDIT"]["a"] - base["a"])
    res["conditions"]["AUDIT"]["delta_b_vs_ORIG"] = float(res["conditions"]["AUDIT"]["b"] - base["b"])
    for vname in ("d_md", "d_md_perp", "d_probe_raw", "d_probe_std"):
        d = fit_ab_pair(s_O, s_T, sub[f"O_steer_{vname}"], sub[f"T_steer_{vname}"])
        d["delta_a_vs_ORIG"] = float(d["a"] - base["a"])
        d["delta_b_vs_ORIG"] = float(d["b"] - base["b"])
        d["delta_zT_vs_ORIG"] = float(d["E_z_T"] - base["E_z_T"])
        d["delta_zO_vs_ORIG"] = float(d["E_z_O"] - base["E_z_O"])
        res["conditions"][f"steer_{vname}"] = d
    return res


def analyze():
    e1_ref_all = read_json(E1_REF_PATH)
    p01 = read_json(P01_SUMMARY)["models"]
    summary = {"experiment": "s2b_interventions_z_full2000", "n": 2000, "models": {}, "parity_500": {}}

    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        all_qids = sorted(manifest["cfg"]["holdout_qids"])
        subset500 = set(parity_ids(mk, all_qids))
        required = {f"{q}|{view}" for q in all_qids for view in ("O", "T")}
        for key in ("s", "z"):
            ref = e1_ref_all[mk][key]
            assert required <= ref.keys() and all(np.isfinite(ref[k]) for k in required)
        sfiles = rt.shard_files(OUT_DIR / "shards" / mk, "shard_{i}_of_{n}.npz")
        raw_qids = []
        collected = {}
        for sf in sfiles:
            with np.load(sf, allow_pickle=False) as z:
                expected = {f"{v}_{arm}" for v in "OTX" for arm in ("ORIG", "AUDIT")}
                expected.update(f"{v}_steer_{d}" for v in "OT" for d in ("d_md", "d_md_perp", "d_probe_raw", "d_probe_std"))
                assert set(z.files) == expected | {"qids"}
                assert all(z[k].shape == z["qids"].shape and np.isfinite(z[k]).all() for k in expected)
                raw_qids.extend(z["qids"].tolist())
                for k in z.files:
                    if k != "qids":
                        collected.setdefault(k, []).append(z[k])
        assert len(raw_qids) == 2000 and set(raw_qids) == set(all_qids)
        order = np.argsort(raw_qids)
        qids = [raw_qids[i] for i in order]
        assert qids == all_qids
        arrs = {k: np.concatenate(parts)[order] for k, parts in collected.items()}
        np.savez(OUT_DIR / f"interventions_z_2000_{mk}.npz", qids=np.asarray(qids), **arrs)

        s_map = e1_ref_all[mk]["s"]
        z_ref_map = e1_ref_all[mk]["z"]
        mres = summarize_subset(qids, arrs, s_map, z_ref_map)
        mask500 = np.array([q in subset500 for q in qids], dtype=bool)
        assert int(mask500.sum()) == 500
        summary["models"][mk] = mres
        summary["parity_500"][mk] = summarize_subset(qids, arrs, s_map, z_ref_map, idx_mask=mask500)

        for result in (mres, summary["parity_500"][mk]):
            result.update(model=mk, paper_layer=int(manifest["decoder_layer"]),
                          target_norm=4.0 * float(p01[mk]["geometry"]["delta_md"]))
        summary["parity_500"][mk]["question_ids"] = sorted(subset500)
        print(f"\n=== [S2b IntZ FULL 2000 {mk}] (E1 diff={mres['self_check_mean_abs_diff_vs_E1']:.5f}) ===")
        print(f"  X/ORIG={mres['X_ORIG_E_z']:+.3f} | T/ORIG={mres['conditions']['baseline_ORIG']['E_z_T']:+.3f}")
        for cname, d in mres["conditions"].items():
            print(f"  {cname:18s} | a={d['a']:+.3f} (Δa={d.get('delta_a_vs_ORIG',0):+.3f}) | b={d['b']:+.3f} (Δb={d.get('delta_b_vs_ORIG',0):+.3f}) | E[z_T]={d['E_z_T']:+.3f}")

    write_json(OUT_DIR / "INTERVENTIONS_Z_2000_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "INTERVENTIONS_Z_2000_SUMMARY.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        analyze()
    else:
        assert args.model is not None
        run_shard(args.model, args.gpu, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
