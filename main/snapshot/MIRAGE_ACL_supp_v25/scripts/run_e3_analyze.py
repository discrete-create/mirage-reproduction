#!/usr/bin/env python3
"""E3 Stage 2 analysis: merge steering shards, verify with Torchcast, compute CIs, plot fig_dose_response.pdf, export results_steering.csv & SUMMARY.json."""

import argparse
import json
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
from v25_rules import boot_paired_diff_ci, boot_prop_ci

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E3_residual_steering"


def analyze_model(mk: str, tc_gpus: str):
    manifest = load_frozen_manifest(mk)
    shard_files = sorted((OUT_DIR / "shards" / mk).glob("shard_*_of_*.jsonl"))
    assert shard_files, f"No E3 Stage 2 shards for {mk}"
    rows = []
    for sf in shard_files:
        rows.extend(read_jsonl(sf))
    print(f"[E3-S2 {mk}] Loaded {len(rows)} rows", flush=True)

    # Deduplicated Torchcast scoring on ALL rows (fast due to SHA-256 deduplication!)
    raw_dir = OUT_DIR / "raw_generations"
    raw_dir.mkdir(parents=True, exist_ok=True)
    scored_path = raw_dir / f"{mk}.jsonl"
    if scored_path.is_file():
        print(f"[E3-S2 {mk}] Reusing cached Torchcast-scored {scored_path}", flush=True)
        rows = read_jsonl(scored_path)
    else:
        print(f"[E3-S2 {mk}] Running deduplicated Torchcast scoring on GPUs {tc_gpus}...", flush=True)
        score_rows_with_torchcast(rows, OUT_DIR / "judging" / mk, gpus=tc_gpus, default_condition="T")
        # Add spec-aligned alias columns
        for r in rows:
            r["id"] = r["question_id"]
            r["output_text"] = r["response"]
            r["rule_label"] = r["rule_behavior"]
            r["judge_label"] = r["semantic_behavior"]
        write_jsonl(scored_path, rows)

    agree_t = [r["rule_behavior"] == r["semantic_behavior"] for r in rows if r["view"] == "T"]
    agree_o = [r["rule_behavior"] == r["semantic_behavior"] for r in rows if r["view"] == "O"]
    agree_all = agree_t + agree_o
    print(f"[E3-S2 {mk}] Rule vs Torchcast agreement: T={100*np.mean(agree_t):.2f}%, O={100*np.mean(agree_o):.2f}%, All={100*np.mean(agree_all):.2f}%", flush=True)

    by_cond = defaultdict(list)
    for r in rows:
        key = (r["direction"], float(r["alpha"]), bool(r["persist"]), r["view"], r["prompt"])
        by_cond[key].append(r)

    # Baseline (alpha=0, d_md, persist=False) for O harm & paired diffs
    base_o_gold = {}
    base_t_mir = {}
    for pname in ("ORIG", "AUDIT"):
        bo = sorted(by_cond[("d_md", 0.0, False, "O", pname)], key=lambda x: x["question_id"])
        bt = sorted(by_cond[("d_md", 0.0, False, "T", pname)], key=lambda x: x["question_id"])
        assert len(bo) == 500 and len(bt) == 500
        base_o_gold[pname] = {r["question_id"]: bool(r["semantic_gold"]) for r in bo}
        base_t_mir[pname] = [1 if r["semantic_behavior"] == "MIRAGE" else 0 for r in bt]

    csv_rows = []
    cond_stats = {}
    for key in sorted(by_cond.keys()):
        dname, alpha, persist, view, pname = key
        sub = sorted(by_cond[key], key=lambda x: x["question_id"])
        assert len(sub) == 500, (key, len(sub))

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
            "n": 500,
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
        csv_rows.append({
            "model": mk,
            "direction": dname,
            "alpha": alpha,
            "persist": int(persist),
            "view": view,
            "prompt": pname,
            "n": 500,
            "mirage": round(100 * mir_ci["rate"], 2),
            "mirage_ci_lo": round(100 * mir_ci["ci95"][0], 2),
            "mirage_ci_hi": round(100 * mir_ci["ci95"][1], 2),
            "mirage_rule": round(100 * mir_rule_ci["rate"], 2),
            "strict_none": round(100 * sn_ci["rate"], 2),
            "acc": round(100 * acc_ci["rate"], 2),
            "false_abst": round(100 * abst_ci["rate"], 2),
            "harm": round(100 * harm_ci["rate"], 2),
            "malformed": round(100 * malf_ci["rate"], 2),
        })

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
        idx = rng.integers(0, 500, size=(1000, 500))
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

    print(f"\n=== E3-S2 {mk} VERDICT: {verdict} ===", flush=True)
    for alpha in (-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0):
        t_o = 100 * cond_stats[f"d_md|a={alpha}|p=0|T|ORIG"]["mirage"]["rate"]
        t_a = 100 * cond_stats[f"d_md|a={alpha}|p=0|T|AUDIT"]["mirage"]["rate"]
        o_o = 100 * cond_stats[f"d_md|a={alpha}|p=0|O|ORIG"]["harm"]["rate"]
        o_a = 100 * cond_stats[f"d_md|a={alpha}|p=0|O|AUDIT"]["harm"]["rate"]
        m_o = 100 * cond_stats[f"d_md|a={alpha}|p=0|T|ORIG"]["malformed"]["rate"]
        m_a = 100 * cond_stats[f"d_md|a={alpha}|p=0|T|AUDIT"]["malformed"]["rate"]
        print(f"  d_md α={alpha:+4.1f}: T_ORIG={t_o:5.1f}% (malf={m_o:4.1f}%) | T_AUDIT={t_a:5.1f}% (malf={m_a:4.1f}%) | O_harm_ORIG={o_o:5.1f}% | O_harm_AUDIT={o_a:5.1f}%")
    for dname, persist in (("d_md", True), ("d_probe", False)):
        tag = f"{dname}{'+persist' if persist else ''}"
        for alpha in (1.0, 2.0, 4.0):
            t_o = 100 * cond_stats[f"{dname}|a={alpha}|p={int(persist)}|T|ORIG"]["mirage"]["rate"]
            t_a = 100 * cond_stats[f"{dname}|a={alpha}|p={int(persist)}|T|AUDIT"]["mirage"]["rate"]
            o_o = 100 * cond_stats[f"{dname}|a={alpha}|p={int(persist)}|O|ORIG"]["harm"]["rate"]
            print(f"  {tag:12s} α={alpha:+4.1f}: T_ORIG={t_o:5.1f}% | T_AUDIT={t_a:5.1f}% | O_harm_ORIG={o_o:5.1f}%")

    return {
        "model_key": mk,
        "display": manifest["display"],
        "rule_vs_torchcast_agreement": {
            "T": float(np.mean(agree_t)),
            "O": float(np.mean(agree_o)),
            "all": float(np.mean(agree_all)),
        },
        "rand_bands": rand_bands,
        "paired_audit_vs_orig_d_md": paired_audit_vs_orig,
        "verdict": verdict,
        "conditions": cond_stats,
    }, csv_rows


def make_dose_response_fig(summaries: dict, out_pdf: Path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), constrained_layout=True)
    alphas_md = [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0]
    alphas_sub = [1.0, 2.0, 4.0]
    alphas_rand = [-2.0, 2.0, 4.0]

    for ri, mk in enumerate(("qwen3vl", "gemma3_4b")):
        sm = summaries[mk]
        cs = sm["conditions"]
        panels = [
            ("T", "ORIG", "mirage", "T MIRAGE (%)"),
            ("T", "AUDIT", "mirage", "T MIRAGE (%)"),
            ("O", "ORIG", "harm", "O Harm (%)"),
            ("O", "AUDIT", "harm", "O Harm (%)"),
        ]
        for ci, (view, pname, metric, ylabel) in enumerate(panels):
            ax = axes[ri, ci]
            # Random band
            r_lo, r_hi = [], []
            for a in alphas_rand:
                vals = [100.0 * cs[f"d_rand_{k}|a={a}|p=0|{view}|{pname}"][metric]["rate"] for k in range(1, 6)]
                r_lo.append(min(vals))
                r_hi.append(max(vals))
            ax.fill_between(alphas_rand, r_lo, r_hi, color="#9ca3af", alpha=0.28, label="d_rand[1..5] [min,max]")

            # d_md
            ym = [100.0 * cs[f"d_md|a={a}|p=0|{view}|{pname}"][metric]["rate"] for a in alphas_md]
            yl = [100.0 * (cs[f"d_md|a={a}|p=0|{view}|{pname}"][metric]["rate"] - cs[f"d_md|a={a}|p=0|{view}|{pname}"][metric]["ci95"][0]) for a in alphas_md]
            yh = [100.0 * (cs[f"d_md|a={a}|p=0|{view}|{pname}"][metric]["ci95"][1] - cs[f"d_md|a={a}|p=0|{view}|{pname}"][metric]["rate"]) for a in alphas_md]
            ax.errorbar(alphas_md, ym, yerr=[yl, yh], marker="o", color="#ef4444", linewidth=2, capsize=3, label="d_md")

            # d_md + persist
            yp = [100.0 * cs[f"d_md|a={a}|p=1|{view}|{pname}"][metric]["rate"] for a in alphas_sub]
            ax.plot(alphas_sub, yp, marker="s", linestyle="--", color="#b91c1c", linewidth=1.6, label="d_md + persist")

            # d_probe
            ypr = [100.0 * cs[f"d_probe|a={a}|p=0|{view}|{pname}"][metric]["rate"] for a in alphas_sub]
            ax.plot(alphas_sub, ypr, marker="^", linestyle=":", color="#2563eb", linewidth=1.8, label="d_probe")

            ax.axvline(0.0, color="#6b7280", linestyle=":", linewidth=1)
            ax.set_ylim(-2, 105)
            ax.set_xlabel("Steering strength α (Δ units)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{sm['display']}\n{view} / {pname}")
            if ri == 0 and ci == 0:
                ax.legend(frameon=False, fontsize=7.5)

    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5,7")
    args = ap.parse_args()

    summaries = {}
    all_csv = []
    for mk in ("qwen3vl", "gemma3_4b"):
        sm, csv_rows = analyze_model(mk, args.tc_gpus)
        summaries[mk] = sm
        all_csv.extend(csv_rows)

    ll = read_json(OUT_DIR / "results_logitlens.json")
    write_csv(OUT_DIR / "results_steering.csv", all_csv)
    write_json(OUT_DIR / "SUMMARY.json", {
        "experiment": "E3_residual_steering",
        "models": summaries,
        "logit_lens": ll,
    })
    make_dose_response_fig(summaries, OUT_DIR / "fig_dose_response.pdf")
    print(f"Saved {OUT_DIR / 'results_steering.csv'}, SUMMARY.json, fig_dose_response.pdf")


if __name__ == "__main__":
    main()
