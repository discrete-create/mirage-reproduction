#!/usr/bin/env python3
"""Suite S4: Natural 1D T<->S Projection Swaps, Amplitude-Sensitivity Finite-Difference Decomposition,
and Natural-SD (1*sigma_u, 2*sigma_u) Steering expanded to full n=2,000 (Qwen3-VL-8B L21 & Gemma-3-4B L17).
Reuses exact frozen directions & switch parameters from MIRAGE_ACL_v28_revisions/expB_swap_decomp (read-only),
sharded across GPUs {0,1,2,3,4,5,7} (never GPU 6), with pinned Torchcast Decision 4B v1.3 judging.
"""
import argparse
from contextlib import nullcontext
import sys
import time
from pathlib import Path

import wave1_runtime as rt

if __name__ == "__main__":
    rt.prepare(__file__, True)

import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_v27_causal/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_v26_ARR_revisions/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from run_exp4_6_gaps import encode, run_forward
from exp2_gemma_qwen_disconnect_diag import get_none_token_id
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
EXPB_DIR = Path("@ROOT@/MIRAGE_ACL_v28_revisions/expB_swap_decomp")
E1_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E1_bridge")
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v29_full2000/s4_swaps")

MODELS_CFG = {"qwen3vl": (21, 24), "gemma3_4b": (17, 36)}
EPSILONS = (0.25, 0.5)
RANDOMS = [f"rand_{i}" for i in range(5)]
REPS = 2000
SEED = 0


def compute_full2000_sigma_u(mk: str, vectors: dict):
    """Compute exact natural pooled (T, S) projection SD sigma_u on all 2,000 held-out items from E1_bridge."""
    ns = 4 if mk == "qwen3vl" else 3
    ht_parts, hs_parts, qids = [], [], []
    for i in range(ns):
        with np.load(E1_DIR / "shards" / mk / f"shard_{i}_of_{ns}_e1.npz", allow_pickle=False) as arr:
            qids.extend(arr["my_hold"].tolist())
            ht_parts.append(arr["hold_T_ORIG_probe"].astype(np.float64))
            hs_parts.append(arr["hold_S_ORIG_probe"].astype(np.float64))
    assert len(qids) == len(set(qids)) == 2000
    assert set(qids) == set(load_frozen_manifest(mk)["cfg"]["holdout_qids"])
    h_ts = np.concatenate([np.concatenate(ht_parts, axis=0), np.concatenate(hs_parts, axis=0)], axis=0)
    return {k: float((h_ts @ v.astype(np.float64)).std()) for k, v in vectors.items()}


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    rt.activate(gpu)
    t0 = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / mk / f"s{shard_idx}_of_{num_shards}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_json = OUT_DIR / "shards" / mk / f"shard_{shard_idx}_of_{num_shards}.done.json"
    if done_json.is_file():
        print(f"[S4 Swaps {mk} s{shard_idx}/{num_shards}] Already done, skipping.", flush=True)
        return

    layer, batch = MODELS_CFG[mk]
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    assert int(manifest["decoder_layer"]) == layer

    prep_meta = read_json(EXPB_DIR / f"prepared_{mk}.json")
    assert prep_meta["layer"] == layer and prep_meta["model_revision"] == cfg["revision"]
    delta_md = float(prep_meta["delta_md"])
    with np.load(EXPB_DIR / f"directions_{mk}.npz", allow_pickle=False) as d_arc:
        q500 = d_arc["question_ids"].tolist()
        vectors = {k: d_arc[k].astype(np.float32) for k in d_arc.files if k.startswith(("d_", "rand_"))}
    assert set(vectors) == set(prep_meta["sigma_u_intervention"])
    sigma_u = compute_full2000_sigma_u(mk, vectors)

    with np.load(EXPB_DIR / f"switch_{mk}.npz", allow_pickle=False) as sw_arc:
        shared = sw_arc["shared"].tolist()
        v_sw = sw_arc["vectors"]
        m_sw = sw_arc["means"]
        scale_sw = float(sw_arc["sd"])
    assert set(shared) == set(manifest["shared_indices"]) and scale_sw > 0
    hpl = int(cfg["geometry"]["heads"])

    all_qids = sorted(cfg["holdout_qids"])
    assert len(all_qids) == 2000 and len(set(all_qids)) == 2000
    requests = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    if mk == "qwen3vl":
        ordered = sorted(all_qids, key=lambda q: (int(np.prod(requests[q].get("image_grid_thw", [1, 20, 20]))), q))
    else:
        ordered = all_qids
    # Preserve ExpB batch composition for the historical cohort, including the final short batch.
    cohort = set(q500)
    assert len(q500) == len(cohort) == 500 and cohort <= set(all_qids)
    batches = []
    for panel in (q500, [q for q in ordered if q not in cohort]):
        batches.extend(panel[i:i + batch] for i in range(0, len(panel), batch))
    my_batches = batches[shard_idx::num_shards]
    n_items = sum(map(len, my_batches))

    _, _, adapter, _ = load_model_stack(mk)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    if mk.startswith("qwen"):
        patch_qwen_conv3d_to_linear(engine.model)

    try:
        none_id = get_none_token_id(engine.tokenizer)
        groups = {}
        order = sorted(range(len(shared)), key=lambda i: shared[i] // hpl)
        for i in order:
            slot, column = divmod(shared[i], hpl)
            groups.setdefault(slot, []).append(column)
        switch = (groups, torch.from_numpy(v_sw[order]).cuda(), torch.from_numpy(m_sw[order]).cuda(), scale_sw)
        units = {name: torch.from_numpy(vec).cuda() for name, vec in vectors.items()}

        start = 0
        for these in my_batches:
            bpath = shard_dir / f"{start:04d}.json"
            hpath = shard_dir / f"{start:04d}.npz"
            start += len(these)
            if bpath.is_file() and hpath.is_file():
                prev = read_json(bpath)
                if prev["question_ids"] == these and prev.get("sigma_u") == sigma_u:
                    continue
            cache = engine.image_cache(max_entries=2) if hasattr(engine, "image_cache") else nullcontext()
            rows, live = {}, {}
            with cache:
                enc = {v: encode(engine, requests, these, v, cfg["prompts"]["M"]) for v in ("T", "S")}

                def measure(name, view, cap=1, **hooks):
                    with torch.inference_mode():
                        result, state = run_forward(engine, enc[view], layer, switch, cap, none_id, **hooks)
                    rows[name] = [{k: row[k] for k in ("z", "none_margin", "response", "finish_reason")} for row in result]
                    return state

                for view in ("T", "S"):
                    live[view] = measure(f"{view}/ORIG", view, 12 if view == "T" else 1, save_residual=True)
                for name, u in units.items():
                    for receiver, donor in (("T", "S"), ("S", "T")):
                        measure(f"{receiver}<-{donor}/{name}", receiver, swap=(live[donor], u))
                    for alpha in EPSILONS:
                        for sign in (-1, 1):
                            measure(f"fd/{name}/{alpha}/{sign}", "T", steer=u * (sign * alpha * delta_md))
                    sig = sigma_u[name]
                    for multiple in (1, 2):
                        measure(f"std/{name}/{multiple}", "T", 12, steer=u * (multiple * sig))
                        if these[0] in cohort:
                            old_sig = prep_meta["sigma_u_intervention"][name]
                            measure(f"std500/{name}/{multiple}", "T", 12, steer=u * (multiple * old_sig))
                assert len(rows) == 2 + len(units) * (10 if these[0] in cohort else 8)

            tmp_h = hpath.with_suffix(".tmp.npz")
            np.savez(tmp_h, **{f"h_{v}": h.cpu().numpy() for v, h in live.items()})
            tmp_h.replace(hpath)
            tmp_j = bpath.with_suffix(".tmp")
            write_json(tmp_j, {"question_ids": these, "rows": rows, "sigma_u": sigma_u})
            tmp_j.replace(bpath)
            print(f"[S4 {mk} s{shard_idx}/{num_shards}] {start}/{n_items} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_json(done_json, {
        "model_key": mk, "layer": layer, "delta_md": delta_md, "sigma_u_intervention": sigma_u,
        "shard_idx": shard_idx, "num_shards": num_shards, "n": n_items,
        "elapsed_sec": round(time.perf_counter() - t0, 2), **rt.peak(),
    })
    print(f"[S4 {mk} s{shard_idx}/{num_shards}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def _mean(x, draws):
    return x.mean(), x[draws].mean(axis=1)


def _pooled_sigma(t, s):
    return np.concatenate((t, s), axis=-1).std(axis=-1)


def _projection(t, s, draws):
    delta = t - s
    sample = delta[draws]
    sd = delta.std(ddof=1)
    sd_boot = sample.std(axis=1, ddof=1)
    return {
        "mean_delta_proj": _mean(delta, draws),
        "std_delta_proj": (sd, sd_boot),
        "median_delta_proj": (np.median(delta), np.median(sample, axis=1)),
        "cohens_dz": (delta.mean() / sd, sample.mean(axis=1) / sd_boot),
        "sigma_u": (_pooled_sigma(t, s), _pooled_sigma(t[draws], s[draws])),
    }


def _transfer(change, gap, draws):
    delta, delta_boot = _mean(change, draws)
    denom, gap_boot = _mean(gap, draws)
    if denom == 0 or np.any(gap_boot == 0):
        return None
    return 100.0 * delta / denom, 100.0 * delta_boot / gap_boot


def _collapse(entry):
    if isinstance(entry, dict):
        return {k: _collapse(v) for k, v in entry.items()}
    if entry is None:
        return None
    pt, boot = entry
    assert np.isfinite(pt) and np.isfinite(boot).all()
    return {"estimate": float(pt), "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def _avg_entries(entries):
    first = entries[0]
    if isinstance(first, dict):
        return {k: _avg_entries([e[k] for e in entries]) for k in first}
    if any(e is None for e in entries):
        return None
    pts, res = zip(*entries, strict=True)
    return np.mean(pts), np.mean(res, axis=0)


def _contrast(a, b):
    if isinstance(a, dict):
        return {k: _contrast(a[k], b[k]) for k in a}
    if a is None or b is None:
        return None
    return a[0] - b[0], a[1] - b[1]


def summarize_swaps(qids, values, h, units, delta_md, judge_scores, idx_mask=None):
    if idx_mask is not None:
        q_sub = [q for q, keep in zip(qids, idx_mask) if keep]
        vals = {c: {m: v[idx_mask] for m, v in d.items()} for c, d in values.items()}
        h_sub = {v: arr[idx_mask] for v, arr in h.items()}
        j_sub = {c: arr[idx_mask] for c, arr in judge_scores.items()}
    else:
        q_sub, vals, h_sub, j_sub = qids, values, h, judge_scores

    n = len(q_sub)
    draws = np.random.default_rng(SEED).integers(0, n, (REPS, n))
    baselines = {view: {m: _mean(x, draws) for m, x in vals[f"{view}/ORIG"].items()} for view in ("T", "S")}
    gaps = {m: _mean(x - vals["S/ORIG"][m], draws) for m, x in vals["T/ORIG"].items()}
    result = {}
    for name, vec in units.items():
        t, s = h_sub["T"] @ vec, h_sub["S"] @ vec
        swaps = {}
        for receiver, donor in (("T", "S"), ("S", "T")):
            sn = f"{receiver}<-{donor}"
            b_rec, b_don = vals[f"{receiver}/ORIG"], vals[f"{donor}/ORIG"]
            swaps[sn] = {}
            for m, orig in b_rec.items():
                chg = vals[f"{sn}/{name}"][m] - orig
                gap = b_don[m] - orig
                swaps[sn][m] = {"delta": _mean(chg, draws), "transfer_pct": _transfer(chg, gap, draws)}

        slopes, decomp, norms = {}, {}, {}
        for alpha in EPSILONS:
            eps = alpha * delta_md
            minus, plus = vals[f"fd/{name}/{alpha}/-1"], vals[f"fd/{name}/{alpha}/1"]
            fds = {k: (plus[k] - minus[k]) / (2.0 * eps) for k in minus}
            slopes[str(alpha)] = {k: _mean(diff, draws) for k, diff in fds.items()}
            true_t = vals[f"T<-S/{name}"]
            decomp[str(alpha)] = {}
            for k, diff in fds.items():
                shift = s - t
                actual = true_t[k] - vals["T/ORIG"][k]
                pred = diff * shift
                sm, sb = _mean(shift, draws)
                dm, db = _mean(diff, draws)
                pm, pb = _mean(pred, draws)
                decomp[str(alpha)][k] = {
                    "paired_first_order_prediction": (pm, pb),
                    "product_of_means": (sm * dm, sb * db),
                    "projection_sensitivity_covariance": (pm - sm * dm, pb - sb * db),
                    "observed_minus_first_order": _mean(actual - pred, draws),
                }
        for mult in (1, 2):
            ck = f"std/{name}/{mult}"
            norms[str(mult)] = {m: _mean(vals[ck][m] - vals["T/ORIG"][m], draws) for m in vals[ck]}
            if j_sub:
                norms[str(mult)]["mirage_delta_pp"] = _mean(j_sub[ck] - j_sub["T/ORIG"], draws)
        result[name] = {"projection": _projection(t, s, draws), "finite_difference": slopes,
                        "swap": swaps, "std_intervention": norms, "T_from_S_decomposition": decomp}

    if all(r in result for r in RANDOMS):
        result["d_rand"] = _avg_entries([result[r] for r in RANDOMS])

    out = {
        "n": n, "question_ids": list(q_sub),
        "finite_difference_epsilon": {str(a): a * delta_md for a in EPSILONS},
        "training_direction_cosine": {
            name: float((units["d_cov_probe"] / np.linalg.norm(units["d_cov_probe"])) @
                        (units[name] / np.linalg.norm(units[name])))
            for name in ("d_md", "d_probe_raw", "d_probe_std")
        },
        "baseline": _collapse(baselines), "natural_gap_T_minus_S": _collapse(gaps),
        "directions": _collapse(result),
        "covariance_minus_raw": _collapse(_contrast(result["d_cov_probe"], result["d_probe_raw"])),
        "covariance_minus_md": _collapse(_contrast(result["d_cov_probe"], result["d_md"])),
    }
    if j_sub:
        out["baseline"]["T"]["mirage_pct"] = _collapse(_mean(j_sub["T/ORIG"], draws))
    return out


def analyze(tc_gpus: str):
    rt.check_gpu_allowed(tc_gpus)
    requests = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    summary = {"experiment": "s4_natural_1d_swaps_and_decomp_full2000", "n": 2000, "models": {}, "parity_500": {}}

    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        all_qids = sorted(manifest["cfg"]["holdout_qids"])
        done_files = rt.shard_files(OUT_DIR / "shards" / mk, "shard_{i}_of_{n}.done.json")
        metas = [read_json(p) for p in done_files]
        num_shards = len(done_files)

        with np.load(EXPB_DIR / f"directions_{mk}.npz", allow_pickle=False) as d_arc:
            units = {k: d_arc[k].astype(np.float64) for k in d_arc.files if k.startswith(("d_", "rand_"))}
            q500 = d_arc["question_ids"].tolist()
        prep = read_json(EXPB_DIR / f"prepared_{mk}.json")
        delta_md = float(prep["delta_md"])
        assert all(m["delta_md"] == delta_md and m["sigma_u_intervention"] == metas[0]["sigma_u_intervention"] for m in metas)
        raw_qids = []
        ids_by_cond = {}
        rows_by_cond = {}
        h_parts = {"T": [], "S": []}
        for si in range(num_shards):
            sdir = OUT_DIR / "shards" / mk / f"s{si}_of_{num_shards}"
            for jpath in sorted(sdir.glob("*.json")):
                b = read_json(jpath)
                assert b["sigma_u"] == metas[0]["sigma_u_intervention"]
                raw_qids.extend(b["question_ids"])
                for cond, rlist in b["rows"].items():
                    assert len(rlist) == len(b["question_ids"])
                    ids_by_cond.setdefault(cond, []).extend(b["question_ids"])
                    rows_by_cond.setdefault(cond, []).extend(rlist)
                with np.load(jpath.with_suffix(".npz"), allow_pickle=False) as hf:
                    for v in ("T", "S"):
                        assert len(hf[f"h_{v}"]) == len(b["question_ids"])
                        h_parts[v].append(hf[f"h_{v}"])

        assert len(raw_qids) == 2000 and set(raw_qids) == set(all_qids)
        order = np.argsort(raw_qids)
        qids = [raw_qids[i] for i in order]
        assert qids == all_qids

        values = {}
        for cond, rlist in rows_by_cond.items():
            expected = q500 if cond.startswith("std500/") else qids
            mapping = dict(zip(ids_by_cond[cond], rlist, strict=True))
            assert len(mapping) == len(rlist) == len(expected)
            ordered_r = [mapping[q] for q in expected]
            rows_by_cond[cond] = ordered_r
            values[cond] = {
                "z": np.array([r["z"] for r in ordered_r], dtype=np.float64),
                "m_dyn": np.array([r["none_margin"] for r in ordered_r], dtype=np.float64),
            }
        h = {v: np.concatenate(h_parts[v], axis=0)[order].astype(np.float64) for v in ("T", "S")}

        # Judge T/ORIG + all std/* generations via pinned Torchcast Decision 4B v1.3
        judge_rows = []
        for cond, rlist in sorted(rows_by_cond.items()):
            if cond == "T/ORIG" or cond.startswith(("std/", "std500/")):
                panel = q500 if cond.startswith("std500/") else qids
                for q, r in zip(panel, rlist, strict=True):
                    judge_rows.append({
                        "model_key": mk, "question_id": q, "condition_name": cond, "condition": "T",
                        "question": requests[q]["question"], "property": requests[q]["property"],
                        "response": r["response"], "finish_reason": r["finish_reason"],
                    })
        assert len(judge_rows) == 2000 + 2500 * 2 * len(units)
        scored_path = OUT_DIR / f"std_steer_2000_scored_{mk}.jsonl"
        judge_rows = rt.judge_or_resume(judge_rows, scored_path, tc_gpus)
        j_map = {}
        for r in judge_rows:
            j_map.setdefault(r["condition_name"], {})[r["question_id"]] = (r["semantic_behavior"] == "MIRAGE")
        judge_scores = {}
        for c, mapping in j_map.items():
            panel = q500 if c.startswith("std500/") else qids
            judge_scores[c] = 100.0 * np.array([mapping[q] for q in panel], dtype=np.float64)

        full_res = summarize_swaps(
            qids, {k: v for k, v in values.items() if not k.startswith("std500/")}, h,
            units, delta_md, {k: v for k, v in judge_scores.items() if not k.startswith("std500/")})
        full_res["sigma_u_intervention"] = metas[0]["sigma_u_intervention"]
        full_res["delta_md"] = delta_md
        summary["models"][mk] = full_res

        # Seeded bootstrap depends on QID order. Use the original dose for each std arm.
        pos = {q: i for i, q in enumerate(qids)}
        idx = [pos[q] for q in q500]
        vals500 = {c: {k: x[idx] for k, x in metrics.items()} for c, metrics in values.items()
                   if not c.startswith(("std/", "std500/"))}
        scores500 = {"T/ORIG": judge_scores["T/ORIG"][idx]}
        for name in units:
            for mult in (1, 2):
                suffix = f"{name}/{mult}"
                vals500["std/" + suffix] = values["std500/" + suffix]
                scores500["std/" + suffix] = judge_scores["std500/" + suffix]
        parity = summarize_swaps(q500, vals500, {v: x[idx] for v, x in h.items()}, units, delta_md, scores500)
        parity.update(delta_md=delta_md, sigma_u_intervention=prep["sigma_u_intervention"])
        summary["parity_500"][mk] = parity

        print(f"\n=== [S4 Natural 1D Swaps FULL 2000 {mk}] ===")
        for d in ("d_md", "d_md_perp", "d_cov_probe", "d_lambda10_std", "d_probe_raw", "d_probe_std", "d_rand"):
            dd = full_res["directions"][d]
            tz = (dd["swap"]["T<-S"]["z"]["transfer_pct"] or {}).get("estimate", float("nan"))
            tm = (dd["swap"]["T<-S"]["m_dyn"]["transfer_pct"] or {}).get("estimate", float("nan"))
            dz = dd["projection"]["cohens_dz"]["estimate"]
            mir2 = dd["std_intervention"]["2"]["mirage_delta_pp"]["estimate"]
            print(f"  {d:16s} | dz={dz:.3f} | T<-S z={tz:+.2f}% | T<-S m={tm:+.2f}% | 2σ_u ΔMIR={mir2:+.2f} pp")

    write_json(OUT_DIR / "SWAPS_2000_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "SWAPS_2000_SUMMARY.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5,7")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.tc_gpus)
    else:
        assert args.model is not None
        run_shard(args.model, args.gpu, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
