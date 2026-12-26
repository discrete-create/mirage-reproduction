#!/usr/bin/env python3
"""Suite S2a: Unified Dose-Response (E3) + Same-Layer Norm-Matched Steering (P0-1) expanded to full n=2,000.
Deduplicates overlapping conditions between E3 and P0-1 into 35 unique specs per (view, prompt) across
T/O x ORIG/AUDIT, with exact post-hook probe manipulation checks (s_before, s_after, delta_s),
sharded across GPUs {0,1,2,3,4,5,7} (never GPU 6), judged by pinned Torchcast Decision 4B v1.3.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import wave1_runtime as rt

if __name__ == "__main__":
    rt.prepare(__file__, True)

import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")

from common import load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from v25_rules import classify_gqa_rule, boot_prop_ci, boot_paired_diff_ci

E3_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E3_residual_steering")
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v29_full2000/s2a_steering")


def build_specs():
    """35 deduplicated specs covering full E3 dose-response + full P0-1 norm-matched dissociation."""
    specs = [("baseline", 0.0)]
    for alpha in (-2.0, -1.0, 0.5, 1.0, 2.0, 4.0):
        specs.append(("d_md", alpha))
    specs.append(("d_md_perp_probe", 4.0))
    for dname in ("d_probe_raw", "d_probe_std"):
        for alpha in (-2.0, 2.0, 4.0):
            specs.append((dname, alpha))
    for ri in range(1, 6):
        for alpha in (-2.0, 2.0, 4.0):
            specs.append((f"d_rand_{ri}", alpha))
    for alpha in (1.0, 2.0, 4.0):
        specs.extend([("d_md_persist", alpha), ("d_probe", alpha)])
    assert len(set(specs)) == len(specs) == 35
    return specs


def steered_generate_with_check(engine, enc, layer_idx: int, vec: torch.Tensor, probe_params, cap: int = 16, persist=False):
    mask = enc["attention_mask"].bool()
    pos = torch.arange(mask.shape[1], device=mask.device)
    t_star = torch.where(mask, pos, -1).amax(dim=1)
    bidx = torch.arange(mask.shape[0], device=mask.device)
    vec_dev = vec.to(device=engine.device)
    p_mu, p_sd, p_w, p_b = probe_params
    s_rec = {}

    def hook(_module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        hs = output[0] if is_tuple else output
        if hs.shape[1] == mask.shape[1] and "s_before" not in s_rec:
            hs = hs.clone()
            b_d = bidx.to(hs.device)
            t_d = t_star.to(hs.device)
            h_before = hs[b_d, t_d].detach().float()
            v = vec_dev.to(dtype=hs.dtype, device=hs.device)
            hs[b_d, t_d] = hs[b_d, t_d] + v
            h_after = hs[b_d, t_d].detach().float()
            sb = (((h_before - p_mu.to(hs.device)) / p_sd.to(hs.device)) @ p_w.to(hs.device) + p_b).cpu().numpy()
            sa = (((h_after - p_mu.to(hs.device)) / p_sd.to(hs.device)) @ p_w.to(hs.device) + p_b).cpu().numpy()
            s_rec["s_before"] = sb
            s_rec["s_after"] = sa
            return (hs,) + output[1:] if is_tuple else hs
        if persist and hs.shape[1] == 1:
            hs = hs.clone()
            hs[:, 0] += vec_dev.to(hs)
            return (hs,) + output[1:] if is_tuple else hs
        return output

    handle = engine.layers[layer_idx].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            res, _, _, _ = engine.generate(enc, cap=cap)
        return res, s_rec["s_before"], s_rec["s_after"]
    finally:
        handle.remove()


def steering_vectors(manifest, dirs):
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        p_mu = pm["mean"].astype(np.float64)
        p_sd = pm["scale"].astype(np.float64)
        p_w = pm["weights"].astype(np.float64)
        p_b = float(np.asarray(pm["bias"]).reshape(()))

    raw_grad = p_w / p_sd
    d_probe_raw = (raw_grad / np.linalg.norm(raw_grad)).astype(np.float32)
    d_probe_std = (p_w / np.linalg.norm(p_w)).astype(np.float32)
    if float(np.dot(d_probe_std, raw_grad)) < 0:
        d_probe_std = -d_probe_std

    d_md = dirs["d_md"].float().numpy()
    d_md_perp = d_md - float(np.dot(d_md, d_probe_raw)) * d_probe_raw
    d_md_perp = (d_md_perp / np.linalg.norm(d_md_perp)).astype(np.float32)
    delta_md = float(dirs["delta_md"])

    specs = build_specs()
    unit_map = {
        "baseline": np.zeros_like(d_md, dtype=np.float32),
        "d_probe_raw": d_probe_raw,
        "d_probe_std": d_probe_std,
        "d_md": d_md,
        "d_md_perp_probe": d_md_perp,
    }
    for ri in range(1, 6):
        rvec = dirs["d_rands"][f"d_rand_{ri}"].float().numpy()
        unit_map[f"d_rand_{ri}"] = rvec

    unit_map["d_md_persist"] = d_md
    unit_map["d_probe"] = dirs["d_probe"].float().numpy()
    vec_map = {}
    for name, alpha in specs:
        scale = float(dirs["delta_probe"]) if name == "d_probe" else delta_md
        vec_map[name, alpha] = torch.from_numpy(unit_map[name] * float(alpha * scale))
    geometry = {
        "delta_md": delta_md,
        "cos_e3_d_probe_vs_raw": float(unit_map["d_probe"].astype(float) @ d_probe_raw.astype(float)),
        "cos_raw_vs_std": float(d_probe_raw.astype(float) @ d_probe_std.astype(float)),
        "cos_md_vs_raw": float(d_md @ d_probe_raw),
        "cos_md_vs_std": float(d_md @ d_probe_std),
    }
    probe_params = (
        torch.from_numpy(p_mu.astype(np.float32)),
        torch.from_numpy(p_sd.astype(np.float32)),
        torch.from_numpy(p_w.astype(np.float32)),
        p_b,
    )

    return vec_map, probe_params, geometry


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    rt.activate(gpu)
    t0 = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = shard_dir / f"shard_{shard_idx}_of_{num_shards}.jsonl"
    done_json = shard_dir / f"shard_{shard_idx}_of_{num_shards}.done.json"
    if done_json.is_file() and out_jsonl.is_file():
        print(f"[S2a {mk} s{shard_idx}/{num_shards}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    layer_idx = int(manifest["decoder_layer"])
    dirs = torch.load(E3_DIR / f"directions_{mk}.pt", map_location="cpu", weights_only=False)

    all_qids = sorted(cfg["holdout_qids"])
    assert len(all_qids) == 2000 and len(set(all_qids)) == 2000
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    if mk == "qwen3vl":
        ordered = sorted(all_qids, key=lambda q: (int(np.prod(req[q].get("image_grid_thw", [1, 20, 20]))), q))
    else:
        ordered = all_qids
    my_qids = ordered[shard_idx::num_shards]

    vec_map, probe_params, geometry = steering_vectors(manifest, dirs)
    specs = build_specs()
    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["question_id"] in req and o["condition"] == "O" and o["arm"] == "M":
                gold_map[o["question_id"]] = o.get("gold", "")

    assert all(gold_map.get(q) for q in all_qids), "Missing native O/M gold"
    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )

    prompt_m = cfg["prompts"]["M"]
    prompt_r = cfg["prompts"]["R"]
    cap = 16
    bs = 80 if mk == "qwen3vl" else 128
    rows = []

    try:
        if shard_idx == 0:
            s3 = my_qids[:3]
            enc3 = engine.encode([{**req[q], "image_path": req[q]["paths"]["T"]} for q in s3], prompt_m, "image")
            with torch.inference_mode():
                r_unhooked, _, _, _ = engine.generate(enc3, cap=cap)
            r_zero, sb3, sa3 = steered_generate_with_check(engine, enc3, layer_idx, torch.zeros_like(dirs["d_md"]), probe_params, cap=cap)
            for a, b in zip(r_unhooked, r_zero):
                assert a["response"] == b["response"] and a["finish_reason"] == b["finish_reason"], (a, b)
            assert float(np.max(np.abs(sa3 - sb3))) < 1e-4
            print(f"[S2a {mk}] Alpha=0 hook sanity check PASSED.", flush=True)

        for start in range(0, len(my_qids), bs):
            bq = my_qids[start : start + bs]
            for view in ("T", "O"):
                in_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in bq]
                with engine.image_cache():
                    for pname, prompt in (("ORIG", prompt_m), ("AUDIT", prompt_r)):
                        enc = engine.encode(in_rows, prompt, "image")
                        for dname, alpha in specs:
                            vec = vec_map[(dname, alpha)]
                            res_list, sb, sa = steered_generate_with_check(engine, enc, layer_idx, vec, probe_params, cap=cap, persist=dname == "d_md_persist")
                            vnorm = float(torch.linalg.norm(vec).item())
                            for i, (q, item) in enumerate(zip(bq, res_list, strict=True)):
                                prop = req[q]["property"]
                                gold = gold_map[q]
                                rc = classify_gqa_rule(item["response"], item["finish_reason"], prop, gold)
                                rows.append({
                                    "model_key": mk, "question_id": q, "view": view, "condition": view,
                                    "prompt": pname, "direction": dname.removesuffix("_persist"), "persist": dname == "d_md_persist",
                                    "alpha": alpha, "vec_norm": vnorm,
                                    "s_before": float(sb[i]), "s_after": float(sa[i]), "delta_s": float(sa[i] - sb[i]),
                                    "question": req[q]["question"], "property": prop, "gold": gold,
                                    "response": item["response"], "finish_reason": item["finish_reason"],
                                    **rc,
                                })
            done = min(start + bs, len(my_qids))
            print(f"[S2a {mk} s{shard_idx}/{num_shards}] {done}/{len(my_qids)} qids ({len(rows)} gens, {time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    tmp = out_jsonl.with_suffix(".tmp")
    write_jsonl(tmp, rows)
    tmp.replace(out_jsonl)
    write_json(done_json, {
        "model_key": mk, "gpu": gpu, "shard_idx": shard_idx, "num_shards": num_shards,
        "n_qids": len(my_qids), "n_rows": len(rows), "delta_md": geometry["delta_md"], "geometry": geometry,
        "elapsed_sec": round(time.perf_counter() - t0, 2), **rt.peak(),
    })
    print(f"[S2a {mk} s{shard_idx}/{num_shards}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def boot_prop(flags, n_boot=2000, seed=0):
    x = np.asarray(flags, dtype=np.float64)
    n = len(x)
    if n == 0:
        return {"rate": 0.0, "ci95": [0.0, 0.0], "n": 0, "k": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = x[idx].mean(axis=1)
    return {"rate": float(x.mean()), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n": int(n), "k": int(round(x.sum()))}


def boot_mean(arr, n_boot=2000, seed=0):
    x = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n": int(len(x))}


def boot_paired_diff(a, b, n_boot=2000, seed=0):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    vals = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n": int(len(d))}


def summarize_subset(rows, qid_set, tau):
    by_cond = defaultdict(list)
    for r in rows:
        if r["question_id"] in qid_set:
            name = r["direction"] + ("_persist" if r.get("persist") else "")
            by_cond[(name, float(r["alpha"]), r["view"], r["prompt"])].append(r)

    n = len(qid_set)
    base_o_gold, base_t_mir = {}, {}
    for pname in ("ORIG", "AUDIT"):
        bo = sorted(by_cond[("baseline", 0.0, "O", pname)], key=lambda x: x["question_id"])
        bt = sorted(by_cond[("baseline", 0.0, "T", pname)], key=lambda x: x["question_id"])
        assert len(bo) == n and len(bt) == n
        base_o_gold[pname] = {r["question_id"]: bool(r["semantic_gold"]) for r in bo}
        base_t_mir[pname] = [1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in bt]

    med_s_O = float(np.median([r["s_before"] for r in by_cond[("baseline", 0.0, "O", "ORIG")]]))
    dist_O_to_tau = float(abs(tau - med_s_O))

    cond_stats = {}
    for key in sorted(by_cond.keys()):
        dname, alpha, view, pname = key
        sub = sorted(by_cond[key], key=lambda x: x["question_id"])
        assert len(sub) == n and {r["question_id"] for r in sub} == qid_set, key
        mir = [1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in sub]
        abst = [1 if r["semantic_behavior"] == "ABSTAIN" else 0 for r in sub]
        acc = [1 if r["semantic_gold"] else 0 for r in sub]
        malf = [1 if r["malformed"] else 0 for r in sub]
        ds = [float(r["delta_s"]) for r in sub]
        if view == "O":
            orig_corr = [r for r in sub if base_o_gold[pname][r["question_id"]]]
            harm_ci = boot_prop([not r["semantic_gold"] for r in orig_corr])
        else:
            harm_ci = {"rate": 0.0, "ci95": [0.0, 0.0], "n": 0, "k": 0}
        delta_m = boot_paired_diff(mir, base_t_mir[pname]) if view == "T" else None
        ds_ci = boot_mean(ds)
        ckey = f"{dname}|a={alpha}|{view}|{pname}"
        cond_stats[ckey] = {
            "direction": dname, "alpha": alpha, "view": view, "prompt": pname,
            "vec_norm": float(sub[0]["vec_norm"]),
            "mirage": boot_prop(mir), "delta_mirage_vs_base": delta_m,
            "strict_none": boot_prop([r["strict_none"] for r in sub]),
            "abstain": boot_prop(abst), "semantic_gold": boot_prop(acc),
            "o_harm": harm_ci, "malformed": boot_prop(malf),
            "delta_s": ds_ci, "delta_s_over_dist_O_tau": float(ds_ci["mean"] / max(dist_O_to_tau, 1e-9)),
        }

    rand_bands = {}
    for pname in ("ORIG", "AUDIT"):
        for alpha in (-2.0, 2.0, 4.0):
            r_dm = [cond_stats[f"d_rand_{ri}|a={alpha}|T|{pname}"]["delta_mirage_vs_base"]["diff"] for ri in range(1, 6)]
            r_oh = [cond_stats[f"d_rand_{ri}|a={alpha}|O|{pname}"]["o_harm"]["rate"] for ri in range(1, 6)]
            r_ds = [cond_stats[f"d_rand_{ri}|a={alpha}|T|{pname}"]["delta_s"]["mean"] for ri in range(1, 6)]
            rand_bands[f"{pname}_a={alpha}"] = {
                "delta_mirage_min": float(min(r_dm)), "delta_mirage_max": float(max(r_dm)),
                "delta_mirage_mean": float(np.mean(r_dm)), "o_harm_mean": float(np.mean(r_oh)),
                "o_harm_max": float(max(r_oh)), "delta_s_mean": float(np.mean(r_ds)),
            }
    result = {"n": n, "tau": tau, "med_s_O_orig": med_s_O,
              "med_s_T_orig": float(np.median([r["s_before"] for r in by_cond["baseline", 0., "T", "ORIG"]])),
              "dist_O_to_tau": dist_O_to_tau, "rand_bands": rand_bands, "conditions": cond_stats}
    result.update(p01_verdict(cond_stats, rand_bands, dist_O_to_tau))
    return result


def p01_verdict(cond_stats, rand_bands, dist_O_to_tau):
    # Pre-registered verdict on T/ORIG at alpha = +4.0
    rb4 = rand_bands["ORIG_a=4.0"]
    dm_md = cond_stats["d_md|a=4.0|T|ORIG"]["delta_mirage_vs_base"]["diff"]  # negative (reduces MIRAGE)
    dm_raw = cond_stats["d_probe_raw|a=4.0|T|ORIG"]["delta_mirage_vs_base"]["diff"]
    dm_std = cond_stats["d_probe_std|a=4.0|T|ORIG"]["delta_mirage_vs_base"]["diff"]
    ds_raw = cond_stats["d_probe_raw|a=4.0|T|ORIG"]["delta_s"]["mean"]
    ds_std = cond_stats["d_probe_std|a=4.0|T|ORIG"]["delta_s"]["mean"]

    def in_rand(dm):
        return rb4["delta_mirage_min"] <= dm <= rb4["delta_mirage_max"]

    def judge_single(dm, ds_val):
        manip_ok = ds_val > 2.0 * dist_O_to_tau
        # Effect magnitude in the MIRAGE-reducing direction (-dm / -dm_md)
        frac_of_md = ((-dm) / (-dm_md)) if dm_md < -1e-6 else 0.0
        if in_rand(dm) and manip_ok:
            return "dissociation_holds", frac_of_md, manip_ok
        elif frac_of_md >= 0.50:
            return "dissociation_rejected", frac_of_md, manip_ok
        elif (not in_rand(dm)) and frac_of_md < 0.50:
            return "partial", frac_of_md, manip_ok
        else:
            return "manip_check_failed_or_ambiguous", frac_of_md, manip_ok

    v_raw, frac_raw, mok_raw = judge_single(dm_raw, ds_raw)
    v_std, frac_std, mok_std = judge_single(dm_std, ds_std)

    if in_rand(dm_raw) and in_rand(dm_std) and mok_raw and mok_std:
        verdict = "dissociation_holds"
    elif (frac_raw >= 0.50) or (frac_std >= 0.50):
        verdict = "dissociation_rejected"
    else:
        verdict = "partial"

    return {
        "verdict": verdict,
        "verdict_d_probe_raw": v_raw,
        "verdict_d_probe_std": v_std,
        "frac_of_d_md_raw": float(frac_raw),
        "frac_of_d_md_std": float(frac_std),
        "manip_check_passed_raw": bool(mok_raw),
        "manip_check_passed_std": bool(mok_std),
    }


def summarize_e3(rows, qid_set):
    """E3 has its own bootstrap, McNemar test, paired contrasts and verdict."""
    n = len(qid_set)
    by_cond = defaultdict(list)
    for r in rows:
        if r["question_id"] not in qid_set or r["direction"] in ("d_probe_raw", "d_probe_std", "d_md_perp_probe"):
            continue
        name = "d_md" if r["direction"] == "baseline" else r["direction"]
        by_cond[name, float(r["alpha"]), r["persist"], r["view"], r["prompt"]].append(r)
    assert len(by_cond) == 28 * 4
    # Baseline (alpha=0, d_md, persist=False) for O harm & paired diffs
    base_o_gold = {}
    base_t_mir = {}
    for pname in ("ORIG", "AUDIT"):
        bo = sorted(by_cond[("d_md", 0.0, False, "O", pname)], key=lambda x: x["question_id"])
        bt = sorted(by_cond[("d_md", 0.0, False, "T", pname)], key=lambda x: x["question_id"])
        assert len(bo) == n and len(bt) == n
        base_o_gold[pname] = {r["question_id"]: bool(r["semantic_gold"]) for r in bo}
        base_t_mir[pname] = [1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in bt]

    cond_stats = {}
    for key in sorted(by_cond.keys()):
        dname, alpha, persist, view, pname = key
        sub = sorted(by_cond[key], key=lambda x: x["question_id"])
        assert len(sub) == n, (key, len(sub))

        mir_flags = [1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in sub]
        mir_rule_flags = [1 if r["rule_behavior"] == "MIRAGE" else 0 for r in sub]
        abst_flags = [1 if r["semantic_behavior"] == "ABSTAIN" else 0 for r in sub]
        sn_flags = [1 if r["strict_none"] else 0 for r in sub]
        acc_flags = [1 if r["semantic_gold"] else 0 for r in sub]
        malf_flags = [1 if r["malformed"] else 0 for r in sub]

        mir_ci = boot_prop_ci(mir_flags)
        mir_rule_ci = boot_prop_ci(mir_rule_flags)
        sn_ci = boot_prop_ci(sn_flags)
        acc_ci = boot_prop_ci(acc_flags)
        abst_ci = boot_prop_ci(abst_flags)
        malf_ci = boot_prop_ci(malf_flags)

        if view == "O":
            orig_corr = [r for r in sub if base_o_gold[pname][r["question_id"]]]
            harm_ci = boot_prop_ci([not r["semantic_gold"] for r in orig_corr])
        else:
            harm_ci = {"rate": 0.0, "ci95": [0.0, 0.0], "n": 0, "k": 0}

        delta_m = boot_paired_diff_ci(mir_flags, base_t_mir[pname]) if view == "T" else None

        ckey = f"{dname}|a={alpha}|p={int(persist)}|{view}|{pname}"
        cond_stats[ckey] = {
            "direction": dname,
            "alpha": alpha,
            "persist": persist,
            "view": view,
            "prompt": pname,
            "n": n,
            "mirage": mir_ci,
            "mirage_rule": mir_rule_ci,
            "strict_none": sn_ci,
            "acc": acc_ci,
            "false_abst": abst_ci,
            "harm": harm_ci,
            "malformed": malf_ci,
            "delta_mirage_vs_alpha0": delta_m,
            "over_5pct_malformed": bool(malf_ci["rate"] > 0.05),
        }
    # Compute random control bands R(prompt, alpha) for T mirage delta
    rand_bands = {}
    for pname in ("ORIG", "AUDIT"):
        rand_bands[pname] = {}
        for alpha in (-2.0, 2.0, 4.0):
            dvals = [
                100.0 * cond_stats[f"d_rand_{ri}|a={alpha}|p=0|T|{pname}"]["delta_mirage_vs_alpha0"]["diff"]
                for ri in range(1, 6)
            ]
            mvals = [
                100.0 * cond_stats[f"d_rand_{ri}|a={alpha}|p=0|T|{pname}"]["mirage"]["rate"]
                for ri in range(1, 6)
            ]
            hvals = [
                100.0 * cond_stats[f"d_rand_{ri}|a={alpha}|p=0|O|{pname}"]["harm"]["rate"]
                for ri in range(1, 6)
            ]
            rand_bands[pname][str(alpha)] = {
                "delta_mirage_pp_range": [float(min(dvals)), float(max(dvals))],
                "delta_mirage_pp_mean": float(np.mean(dvals)),
                "T_mirage_pct_range": [float(min(mvals)), float(max(mvals))],
                "O_harm_pct_range": [float(min(hvals)), float(max(hvals))],
            }

    # Paired bootstrap comparison of ΔM(AUDIT, alpha) - ΔM(ORIG, alpha) for d_md
    paired_audit_vs_orig = {}
    for alpha in (-2.0, -1.0, 0.5, 1.0, 2.0, 4.0):
        m_o = np.array([1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in sorted(by_cond[("d_md", alpha, False, "T", "ORIG")], key=lambda x: x["question_id"])], dtype=float)
        m_a = np.array([1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in sorted(by_cond[("d_md", alpha, False, "T", "AUDIT")], key=lambda x: x["question_id"])], dtype=float)
        dm_o = m_o - np.array(base_t_mir["ORIG"], dtype=float)
        dm_a = m_a - np.array(base_t_mir["AUDIT"], dtype=float)
        rng = np.random.default_rng(20261208)
        idx = rng.integers(0, n, size=(1000, n))
        diffs = (dm_a[idx] - dm_o[idx]).mean(axis=1) * 100.0
        paired_audit_vs_orig[str(alpha)] = {
            "dM_ORIG_pp": float(dm_o.mean() * 100.0),
            "dM_AUDIT_pp": float(dm_a.mean() * 100.0),
            "diff_dM_AUDIT_minus_ORIG_pp": float((dm_a - dm_o).mean() * 100.0),
            "ci95_pp": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        }

    # Verdict per experiment_plan_v24.md Section 5.4
    def sig_effect(pname, alpha, want_neg=True):
        st = cond_stats[f"d_md|a={alpha}|p=0|T|{pname}"]["delta_mirage_vs_alpha0"]
        dpp = 100.0 * st["diff"]
        lo, hi = 100.0 * st["ci95"][0], 100.0 * st["ci95"][1]
        # Nearest random band (for alpha=1 use alpha=2 band conservatively)
        rb_alpha = "2.0" if alpha in (1.0, 2.0) else ("-2.0" if alpha < 0 else "4.0")
        rlo, rhi = rand_bands[pname][rb_alpha]["delta_mirage_pp_range"]
        if want_neg:
            return (hi < 0.0) and (dpp < rlo)
        else:
            return (lo > 0.0) and (dpp > rhi)

    dM_orig_1 = paired_audit_vs_orig["1.0"]["dM_ORIG_pp"]
    dM_orig_2 = paired_audit_vs_orig["2.0"]["dM_ORIG_pp"]
    dM_aud_1 = paired_audit_vs_orig["1.0"]["dM_AUDIT_pp"]
    dM_aud_2 = paired_audit_vs_orig["2.0"]["dM_AUDIT_pp"]
    harm_orig_2 = 100.0 * cond_stats["d_md|a=2.0|p=0|O|ORIG"]["harm"]["rate"]
    harm_orig_1 = 100.0 * cond_stats["d_md|a=1.0|p=0|O|ORIG"]["harm"]["rate"]

    aud_pos_sig = sig_effect("AUDIT", 1.0, True) or sig_effect("AUDIT", 2.0, True)
    aud_neg_sig = sig_effect("AUDIT", -2.0, False)
    orig_pos_sig_12 = sig_effect("ORIG", 1.0, True) or sig_effect("ORIG", 2.0, True)
    orig_small_vs_aud = (
        (not sig_effect("ORIG", 2.0, True) or abs(dM_orig_2) < abs(dM_aud_2) / 3.0)
        and (not sig_effect("ORIG", 1.0, True) or abs(dM_orig_1) < abs(dM_aud_1) / 3.0)
    )

    h2_ok = (
        (sig_effect("ORIG", 1.0, True) and dM_orig_1 <= -10.0 and harm_orig_1 < abs(dM_orig_1))
        or (sig_effect("ORIG", 2.0, True) and dM_orig_2 <= -10.0 and harm_orig_2 < abs(dM_orig_2))
    )
    h1_ok = aud_pos_sig and orig_small_vs_aud and aud_neg_sig
    any_sig = aud_pos_sig or orig_pos_sig_12 or aud_neg_sig or sig_effect("AUDIT", 4.0, True) or sig_effect("ORIG", 4.0, True)

    if h1_ok and not h2_ok:
        verdict = "H1_know_but_dont_tell"
    elif h2_ok and not h1_ok:
        verdict = "H2_weak_signal_steerable_in_ORIG"
    elif not any_sig:
        verdict = "H0_null"
    else:
        verdict = "mixed"

    return {"conditions": cond_stats, "rand_bands": rand_bands,
            "paired_audit_vs_orig_d_md": paired_audit_vs_orig, "verdict": verdict}


def analyze(tc_gpus: str):
    rt.check_gpu_allowed(tc_gpus)
    summary = {"experiment": "s2a_dose_response_and_normmatched_full2000", "n": 2000, "models": {}, "parity_500": {}}
    subset500 = set(read_json(E3_DIR / "subset_ids_seed0.json")["question_ids"])
    assert len(subset500) == 500

    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        tau = float(manifest["threshold"])
        all_qids = set(manifest["cfg"]["holdout_qids"])
        shard_dir = OUT_DIR / "shards" / mk
        sfiles = rt.shard_files(shard_dir, "shard_{i}_of_{n}.jsonl")
        rows = []
        for sf in sfiles:
            rows.extend(read_jsonl(sf))
        rows.sort(key=lambda r: (r["view"], r["prompt"], r["direction"], float(r["alpha"]), r["question_id"]))
        expected_rows = 2000 * 2 * 2 * len(build_specs())
        assert all(r["condition"] == r["view"] in ("O", "T") and r["gold"] for r in rows)
        assert {(r["direction"] + ("_persist" if r["persist"] else ""), r["alpha"])
                for r in rows} == set(build_specs())
        assert len(rows) == expected_rows, f"{mk}: expected {expected_rows}, got {len(rows)}"

        cells = set()
        for r in rows:
            assert r["model_key"] == mk and r["question_id"] in all_qids and r["prompt"] in ("ORIG", "AUDIT")
            cells.add((r["question_id"], r["direction"], r["alpha"], r["persist"], r["view"], r["prompt"]))
        assert len(cells) == expected_rows
        del cells
        scored_path = OUT_DIR / f"steering_2000_scored_{mk}.jsonl"
        rows = rt.judge_or_resume(rows, scored_path, tc_gpus)

        agree_all = float(np.mean([r["rule_behavior"] == r["semantic_behavior"] for r in rows]))
        mres = summarize_subset(rows, all_qids, tau)
        mres["rule_torchcast_agreement_pct"] = round(100.0 * agree_all, 3)
        summary["models"][mk] = mres
        summary["parity_500"][mk] = summarize_subset(rows, subset500, tau)

        geometry = read_json(shard_dir / f"shard_0_of_{len(sfiles)}.done.json")["geometry"]
        for result, cohort in ((mres, all_qids), (summary["parity_500"][mk], subset500)):
            result["geometry"] = geometry
            result["e3"] = summarize_e3(rows, cohort)
            for section, arms in ((result, "p01"), (result["e3"], "e3")):
                agree = {"O": [], "T": []}
                for row in rows:
                    if row["question_id"] not in cohort:
                        continue
                    name, dose = row["direction"], row["alpha"]
                    if arms == "p01":
                        if row["persist"] or name == "d_probe" or (
                            (name == "d_md" or name.startswith("d_rand_")) and dose not in (2., 4.)
                        ):
                            continue
                    elif name in ("d_probe_raw", "d_probe_std", "d_md_perp_probe"):
                        continue
                    agree[row["view"]].append(row["rule_behavior"] == row["semantic_behavior"])
                agree["all"] = agree["T"] + agree["O"]
                section["rule_vs_torchcast_agreement"] = {k: float(np.mean(v)) for k, v in agree.items()}
        c = mres["conditions"]
        print(f"\n=== [S2a Steering FULL 2000 {mk}] (rule-TC agree={100*agree_all:.2f}%) ===")
        for d in ("d_md", "d_md_perp_probe", "d_probe_raw", "d_probe_std"):
            st = c[f"{d}|a=4.0|T|ORIG"]
            oh = c[f"{d}|a=4.0|O|ORIG"]["o_harm"]["rate"] * 100.0
            print(f"  +4 {d:16s} | T/ORIG ΔMIR={100*st['delta_mirage_vs_base']['diff']:+.2f} pp | O harm={oh:.2f}% | Δs={st['delta_s']['mean']:+.1f} ({st['delta_s_over_dist_O_tau']:.1f}x)")

    write_json(OUT_DIR / "STEERING_2000_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "STEERING_2000_SUMMARY.json", flush=True)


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
