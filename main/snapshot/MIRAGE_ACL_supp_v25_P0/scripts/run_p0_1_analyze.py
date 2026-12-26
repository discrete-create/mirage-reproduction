#!/usr/bin/env python3
"""P0-1 analysis: merge norm-matched steering shards, Torchcast score, 2000-rep bootstrap CIs, manipulation check Δs, verdict, and fig_p01_normmatched.pdf."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    load_frozen_manifest,
    read_json,
    read_jsonl,
    setup_matplotlib,
    write_csv,
    write_json,
    write_jsonl,
)
from tc_judge_helper import score_rows_with_torchcast

P0_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0/P0_1_dprobe_normmatched")
E3_SUM_PATH = Path("@ROOT@/MIRAGE_ACL_supp_v25/E3_residual_steering/SUMMARY.json")
N_BOOT = 2000
BOOT_SEED = 0


def boot_prop(flags, n_boot=N_BOOT, seed=BOOT_SEED):
    x = np.asarray(flags, dtype=np.float64)
    n = len(x)
    obs = float(x.mean()) if n > 0 else 0.0
    if n == 0:
        return {"rate": 0.0, "ci95": [0.0, 0.0], "n": 0, "k": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = x[idx].mean(axis=1)
    return {"rate": obs, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n": int(n), "k": int(round(x.sum()))}


def boot_mean(arr, n_boot=N_BOOT, seed=BOOT_SEED):
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    obs = float(x.mean()) if n > 0 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = x[idx].mean(axis=1)
    return {"mean": obs, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n": int(n)}


def boot_paired_diff(a, b, n_boot=N_BOOT, seed=BOOT_SEED):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = d[idx].mean(axis=1)
    return {"diff": obs, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n": int(n)}


def analyze_model(mk: str, tc_gpus: str):
    manifest = load_frozen_manifest(mk)
    tau = float(manifest["threshold"])
    shard_files = sorted((P0_DIR / "shards" / mk).glob("shard_*_of_*.jsonl"))
    assert shard_files, f"No P0-1 shards for {mk}"
    rows = []
    for sf in shard_files:
        rows.extend(read_jsonl(sf))
    print(f"[P0-1 {mk}] Loaded {len(rows)} rows across {len(shard_files)} shards", flush=True)

    raw_dir = P0_DIR / "raw_generations"
    raw_dir.mkdir(parents=True, exist_ok=True)
    scored_path = raw_dir / f"{mk}.jsonl"
    if scored_path.is_file():
        print(f"[P0-1 {mk}] Reusing cached Torchcast-scored {scored_path}", flush=True)
        rows = read_jsonl(scored_path)
    else:
        print(f"[P0-1 {mk}] Running deduplicated Torchcast scoring on GPUs {tc_gpus}...", flush=True)
        score_rows_with_torchcast(rows, P0_DIR / "judging" / mk, gpus=tc_gpus, default_condition="T")
        write_jsonl(scored_path, rows)

    agree_t = [r["rule_behavior"] == r["semantic_behavior"] for r in rows if r["view"] == "T"]
    agree_o = [r["rule_behavior"] == r["semantic_behavior"] for r in rows if r["view"] == "O"]
    agree_all = agree_t + agree_o
    print(f"[P0-1 {mk}] Rule vs Torchcast agreement: T={100*np.mean(agree_t):.2f}%, O={100*np.mean(agree_o):.2f}%, All={100*np.mean(agree_all):.2f}%", flush=True)

    by_cond = defaultdict(list)
    for r in rows:
        by_cond[(r["direction"], float(r["alpha"]), r["view"], r["prompt"])].append(r)

    base_o_gold = {}
    base_t_mir = {}
    for pname in ("ORIG", "AUDIT"):
        bo = sorted(by_cond[("baseline", 0.0, "O", pname)], key=lambda x: x["question_id"])
        bt = sorted(by_cond[("baseline", 0.0, "T", pname)], key=lambda x: x["question_id"])
        assert len(bo) == 500 and len(bt) == 500
        base_o_gold[pname] = {r["question_id"]: bool(r["semantic_gold"]) for r in bo}
        base_t_mir[pname] = [1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in bt]

    # Reference distance from tau to O/ORIG median s_before (for manipulation check!)
    bo_orig = by_cond[("baseline", 0.0, "O", "ORIG")]
    bt_orig = by_cond[("baseline", 0.0, "T", "ORIG")]
    med_s_O_orig = float(np.median([r["s_before"] for r in bo_orig]))
    med_s_T_orig = float(np.median([r["s_before"] for r in bt_orig]))
    dist_O_to_tau = float(abs(tau - med_s_O_orig))

    csv_rows = []
    cond_stats = {}
    for key in sorted(by_cond.keys()):
        dname, alpha, view, pname = key
        sub = sorted(by_cond[key], key=lambda x: x["question_id"])
        assert len(sub) == 500, (key, len(sub))
        mir = [1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in sub]
        abst = [1 if r["semantic_behavior"] == "ABSTAIN" else 0 for r in sub]
        sn = [1 if r["strict_none"] else 0 for r in sub]
        acc = [1 if r["semantic_gold"] else 0 for r in sub]
        malf = [1 if r["malformed"] else 0 for r in sub]
        ds = [float(r["delta_s"]) for r in sub]

        mir_ci = boot_prop(mir)
        abst_ci = boot_prop(abst)
        sn_ci = boot_prop(sn)
        acc_ci = boot_prop(acc)
        malf_ci = boot_prop(malf)
        ds_ci = boot_mean(ds)

        if view == "O":
            orig_corr = [r for r in sub if base_o_gold[pname][r["question_id"]]]
            harm_ci = boot_prop([not r["semantic_gold"] for r in orig_corr])
        else:
            harm_ci = {"rate": 0.0, "ci95": [0.0, 0.0], "n": 0, "k": 0}
        delta_m = boot_paired_diff(mir, base_t_mir[pname]) if view == "T" else None

        ckey = f"{dname}|a={alpha}|{view}|{pname}"
        cond_stats[ckey] = {
            "direction": dname,
            "alpha": alpha,
            "view": view,
            "prompt": pname,
            "vec_norm": float(sub[0]["vec_norm"]),
            "mirage": mir_ci,
            "delta_mirage_vs_base": delta_m,
            "abstain": abst_ci,
            "strict_none": sn_ci,
            "semantic_gold": acc_ci,
            "o_harm": harm_ci,
            "malformed": malf_ci,
            "delta_s": ds_ci,
            "delta_s_over_dist_O_tau": float(ds_ci["mean"] / max(dist_O_to_tau, 1e-9)),
        }
        csv_rows.append({
            "model": mk, "direction": dname, "alpha": alpha, "view": view, "prompt": pname,
            "vec_norm": round(float(sub[0]["vec_norm"]), 3),
            "mirage": round(mir_ci["rate"], 4),
            "mirage_ci_lo": round(mir_ci["ci95"][0], 4),
            "mirage_ci_hi": round(mir_ci["ci95"][1], 4),
            "delta_mirage": round(delta_m["diff"], 4) if delta_m else None,
            "delta_mirage_ci_lo": round(delta_m["ci95"][0], 4) if delta_m else None,
            "delta_mirage_ci_hi": round(delta_m["ci95"][1], 4) if delta_m else None,
            "o_harm": round(harm_ci["rate"], 4) if view == "O" else None,
            "o_harm_ci_lo": round(harm_ci["ci95"][0], 4) if view == "O" else None,
            "o_harm_ci_hi": round(harm_ci["ci95"][1], 4) if view == "O" else None,
            "malformed": round(malf_ci["rate"], 4),
            "mean_delta_s": round(ds_ci["mean"], 4),
            "delta_s_ratio_dist_O_tau": round(ds_ci["mean"] / max(dist_O_to_tau, 1e-9), 3),
        })

    # Random bands at alpha=+2 and alpha=+4 on T/ORIG and T/AUDIT
    rand_bands = {}
    for pname in ("ORIG", "AUDIT"):
        for alpha in (2.0, 4.0):
            r_dm = [cond_stats[f"d_rand_{ri}|a={alpha}|T|{pname}"]["delta_mirage_vs_base"]["diff"] for ri in range(1, 6)]
            r_oh = [cond_stats[f"d_rand_{ri}|a={alpha}|O|{pname}"]["o_harm"]["rate"] for ri in range(1, 6)]
            r_ds = [cond_stats[f"d_rand_{ri}|a={alpha}|T|{pname}"]["delta_s"]["mean"] for ri in range(1, 6)]
            rand_bands[f"{pname}_a={alpha}"] = {
                "delta_mirage_min": float(min(r_dm)),
                "delta_mirage_max": float(max(r_dm)),
                "delta_mirage_mean": float(np.mean(r_dm)),
                "o_harm_mean": float(np.mean(r_oh)),
                "o_harm_max": float(max(r_oh)),
                "delta_s_mean": float(np.mean(r_ds)),
            }

    # Pre-registered verdict on T/ORIG at alpha = +4.0
    rb4 = rand_bands["ORIG_a=4.0"]
    dm_md = cond_stats["d_md|a=4.0|T|ORIG"]["delta_mirage_vs_base"]["diff"]  # negative (reduces MIRAGE)
    dm_raw = cond_stats["d_probe_raw|a=4.0|T|ORIG"]["delta_mirage_vs_base"]["diff"]
    dm_std = cond_stats["d_probe_std|a=4.0|T|ORIG"]["delta_mirage_vs_base"]["diff"]
    dm_perp = cond_stats["d_md_perp_probe|a=4.0|T|ORIG"]["delta_mirage_vs_base"]["diff"]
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

    # Cross-check d_md against E3 SUMMARY.json
    e3_sum = read_json(E3_SUM_PATH)["models"][mk]["conditions"]
    e3_check = {}
    for alpha in (2.0, 4.0):
        for pname in ("ORIG", "AUDIT"):
            p0_v = cond_stats[f"d_md|a={alpha}|T|{pname}"]["mirage"]["rate"]
            e3_v = e3_sum[f"d_md|a={alpha}|p=0|T|{pname}"]["mirage"]["rate"]
            e3_check[f"d_md_a={alpha}_{pname}"] = {"p0_1": p0_v, "e3": e3_v, "abs_diff": abs(p0_v - e3_v)}

    # Load shard 0 geometry metadata
    s0_meta = read_json(P0_DIR / "shards" / mk / f"shard_0_of_{len(shard_files)}.done.json")

    print(
        f"\n=== P0-1 {mk} VERDICT: {verdict} (raw={v_raw} [{100*frac_raw:.1f}% of d_md], std={v_std} [{100*frac_std:.1f}% of d_md]) ===\n"
        f"  tau={tau:.4f}, med(s_O_ORIG)={med_s_O_orig:.4f}, dist_O_to_tau={dist_O_to_tau:.4f} (2x={2*dist_O_to_tau:.4f})\n"
        f"  T/ORIG @ a=+4.0: base={100*cond_stats['baseline|a=0.0|T|ORIG']['mirage']['rate']:.2f}% | "
        f"d_md={100*dm_md:+.2f} pp (Δs={cond_stats['d_md|a=4.0|T|ORIG']['delta_s']['mean']:+.2f}) | "
        f"d_md_perp={100*dm_perp:+.2f} pp (Δs={cond_stats['d_md_perp_probe|a=4.0|T|ORIG']['delta_s']['mean']:+.2f})\n"
        f"  d_probe_raw={100*dm_raw:+.2f} pp (Δs={ds_raw:+.2f}, {ds_raw/dist_O_to_tau:.1f}x dist) | "
        f"d_probe_std={100*dm_std:+.2f} pp (Δs={ds_std:+.2f}, {ds_std/dist_O_to_tau:.1f}x dist) | "
        f"rand_band=[{100*rb4['delta_mirage_min']:+.2f}, {100*rb4['delta_mirage_max']:+.2f}] pp",
        flush=True,
    )

    return {
        "model_key": mk,
        "display": manifest["display"],
        "decoder_layer": int(manifest["decoder_layer"]),
        "tau": tau,
        "med_s_O_orig": med_s_O_orig,
        "med_s_T_orig": med_s_T_orig,
        "dist_O_to_tau": dist_O_to_tau,
        "geometry": {
            "delta_md": s0_meta["delta_md"],
            "cos_e3_d_probe_vs_raw": s0_meta["cos_e3_raw"],
            "cos_raw_vs_std": s0_meta["cos_raw_std"],
            "cos_md_vs_raw": s0_meta["cos_md_raw"],
            "cos_md_vs_std": s0_meta["cos_md_std"],
        },
        "rule_vs_torchcast_agreement": {
            "T": float(np.mean(agree_t)),
            "O": float(np.mean(agree_o)),
            "all": float(np.mean(agree_all)),
        },
        "verdict": verdict,
        "verdict_d_probe_raw": v_raw,
        "verdict_d_probe_std": v_std,
        "frac_of_d_md_raw": float(frac_raw),
        "frac_of_d_md_std": float(frac_std),
        "manip_check_passed_raw": bool(mok_raw),
        "manip_check_passed_std": bool(mok_std),
        "e3_repro_check": e3_check,
        "rand_bands": rand_bands,
        "conditions": cond_stats,
    }, csv_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5")
    args = ap.parse_args()

    summaries = {}
    all_csv = []
    for mk in ("qwen3vl", "gemma3_4b"):
        res, crows = analyze_model(mk, args.tc_gpus)
        summaries[mk] = res
        all_csv.extend(crows)

    write_csv(P0_DIR / "results_normmatched.csv", all_csv)
    write_json(P0_DIR / "SUMMARY.json", {"experiment": "P0_1_dprobe_normmatched", "models": summaries})

    # Plot fig_p01_normmatched.pdf
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    for r_i, mk in enumerate(("qwen3vl", "gemma3_4b")):
        md = summaries[mk]
        cs = md["conditions"]
        for c_i, pname in enumerate(("ORIG", "AUDIT")):
            ax = axes[r_i, c_i]
            rb4 = md["rand_bands"][f"{pname}_a=4.0"]
            items = [
                ("d_md\n(+2)", cs[f"d_md|a=2.0|T|{pname}"], "#1f77b4"),
                ("d_md\n(+4)", cs[f"d_md|a=4.0|T|{pname}"], "#1f77b4"),
                ("d_md⊥probe\n(+4)", cs[f"d_md_perp_probe|a=4.0|T|{pname}"], "#17becf"),
                ("probe_raw\n(-2)", cs[f"d_probe_raw|a=-2.0|T|{pname}"], "#ff7f0e"),
                ("probe_raw\n(+2)", cs[f"d_probe_raw|a=2.0|T|{pname}"], "#d62728"),
                ("probe_raw\n(+4)", cs[f"d_probe_raw|a=4.0|T|{pname}"], "#d62728"),
                ("probe_std\n(-2)", cs[f"d_probe_std|a=-2.0|T|{pname}"], "#c5b0d5"),
                ("probe_std\n(+2)", cs[f"d_probe_std|a=2.0|T|{pname}"], "#9467bd"),
                ("probe_std\n(+4)", cs[f"d_probe_std|a=4.0|T|{pname}"], "#9467bd"),
            ]
            xs = np.arange(len(items))
            ys = [100 * it[1]["delta_mirage_vs_base"]["diff"] for it in items]
            yerr = [
                [100 * (it[1]["delta_mirage_vs_base"]["diff"] - it[1]["delta_mirage_vs_base"]["ci95"][0]) for it in items],
                [100 * (it[1]["delta_mirage_vs_base"]["ci95"][1] - it[1]["delta_mirage_vs_base"]["diff"]) for it in items],
            ]
            ax.axhspan(100 * rb4["delta_mirage_min"], 100 * rb4["delta_mirage_max"], color="#cccccc", alpha=0.5, label="5x d_rand (+4) band")
            ax.axhline(0.0, color="black", lw=0.8)
            ax.bar(xs, ys, yerr=yerr, capsize=2.5, color=[it[2] for it in items], edgecolor="black", linewidth=0.5)
            ax.set_xticks(xs); ax.set_xticklabels([it[0] for it in items], fontsize=7.5)
            ax.set_ylabel("Δ T MIRAGE vs Baseline (pp)")
            ax.set_title(f"{md['display']} — T/{pname} ({md['verdict']})", fontsize=9.5)
            ax.grid(axis="y", alpha=0.25)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("P0-1: Norm-Matched Residual Steering (||vec|| = |α|·Δ_md) — ΔMIRAGE vs Random Band", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(P0_DIR / "fig_p01_normmatched.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\n[P0-1 ANALYZE] Saved SUMMARY.json, results_normmatched.csv, fig_p01_normmatched.pdf to {P0_DIR}", flush=True)


if __name__ == "__main__":
    main()
