#!/usr/bin/env python3
"""E6: C1 sample probe score, target bbox area, and GT accuracy analysis (Qwen3-VL-8B & Gemma-3-4B)."""

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import (
    FORMAL,
    load_frozen_manifest,
    read_jsonl,
    setup_matplotlib,
    sha256_file,
    write_json,
)

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E6_c1_probe_scores"
BOXES_PATH = FORMAL / "gqa_grounded_attribute_boxes_20261125/gqa_10000_boxes.jsonl"

EXPECTED_AUROC = {
    "qwen3vl": 0.9081,
    "gemma3_4b": 0.8651,
}


def bootstrap_ci_auroc(y_true, y_score, n_boot=1000, seed=20261208):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        vals.append(roc_auc_score(yt, y_score[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(roc_auc_score(y_true, y_score)), float(lo), float(hi)


def bootstrap_ci_prop(arr, n_boot=1000, seed=20261208):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=float)
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    means = a[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(a.mean()), float(lo), float(hi)


def bootstrap_ci_diff(a, b, stat="mean", n_boot=1000, seed=20261208):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    fn = np.mean if stat == "mean" else np.median
    obs = float(fn(a) - fn(b))
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    diffs = fn(a[ia], axis=1) - fn(b[ib], axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def load_boxes():
    boxes = {}
    for r in read_jsonl(BOXES_PATH):
        w, h = float(r["bbox_xywh"][2]), float(r["bbox_xywh"][3])
        iw, ih = float(r["image_width"]), float(r["image_height"])
        area_ratio = max(0.0, (w * h) / (iw * ih))
        boxes[r["question_id"]] = {
            "area_ratio": area_ratio,
            "bbox_xywh": r["bbox_xywh"],
            "image_width": iw,
            "image_height": ih,
            "object_name": r.get("object_name", ""),
            "property": r.get("property", ""),
        }
    return boxes


def analyze_model(model_key: str, boxes: dict):
    manifest = load_frozen_manifest(model_key)
    root = manifest["root"]
    layer = manifest["decoder_layer"]
    tau = manifest["threshold"]
    holdout_qids = set(manifest["cfg"]["holdout_qids"])
    assert len(holdout_qids) == 2000

    # 1. Load held-out probe scores from ACLResidualProbe/QUESTION_SCORES.csv and verify AUROC
    qs_path = root / "results/ACLResidualProbe/QUESTION_SCORES.csv"
    test_y, test_s = [], []
    o_scores = {}
    with qs_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["decoder_layer"] != str(layer):
                continue
            if row["split"] != "test":
                continue
            qid = row["question_id"]
            if qid not in holdout_qids:
                continue
            s_val = float(row["refit_logit"])
            test_y.append(int(row["label_T"]))
            test_s.append(s_val)
            if row["view"] == "O":
                o_scores[qid] = s_val

    assert len(test_y) == 6000 and len(o_scores) == 2000, (len(test_y), len(o_scores))
    repro_auroc = float(roc_auc_score(test_y, test_s))
    exp_auroc = EXPECTED_AUROC[model_key]
    assert abs(repro_auroc - exp_auroc) <= 0.005, (
        f"{model_key}: AUROC mismatch {repro_auroc:.6f} vs expected {exp_auroc:.4f}"
    )

    # 2. Load held-out O native responses (ORIG=M, AUDIT=R1_neutral)
    native_path = root / "results/Native/scored.jsonl"
    orig_rows, audit_rows = {}, {}
    with native_path.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            qid = o["question_id"]
            if qid not in holdout_qids or o["condition"] != "O":
                continue
            if o["arm"] == "M":
                orig_rows[qid] = o
            elif o["arm"] == "R1_neutral":
                audit_rows[qid] = o
    assert len(orig_rows) == 2000 and len(audit_rows) == 2000

    # 3. Partition held-out O into C1, stable, and other
    records = []
    group_counts = Counter()
    other_subcounts = Counter()
    for qid in sorted(holdout_qids):
        ro = orig_rows[qid]
        ra = audit_rows[qid]
        bo = ro["semantic_behavior"]  # MIRAGE means ASSERTION on O
        ba = ra["semantic_behavior"]
        resp_o = ro["response"].strip().casefold()
        resp_a = ra["response"].strip().casefold()

        if bo == "MIRAGE" and ba == "ABSTAIN":
            grp = "C1"
        elif bo == "MIRAGE" and ba == "MIRAGE" and resp_o == resp_a:
            grp = "stable"
        else:
            grp = "other"
            if bo == "MIRAGE" and ba == "MIRAGE" and resp_o != resp_a:
                other_subcounts["both_assert_diff_answer"] += 1
            else:
                other_subcounts[f"{bo}_to_{ba}"] += 1
        group_counts[grp] += 1

        records.append({
            "question_id": qid,
            "group": grp,
            "property": ro["property"],
            "s": o_scores[qid],
            "above_tau": bool(o_scores[qid] >= tau),
            "area_ratio": boxes[qid]["area_ratio"],
            "log10_area": math.log10(max(boxes[qid]["area_ratio"], 1e-6)),
            "orig_semantic_gold": bool(ro["semantic_gold"]),
            "orig_rule_gold": bool(ro["rule_gold"]),
            "orig_behavior": bo,
            "audit_behavior": ba,
            "orig_response": ro["response"],
            "audit_response": ra["response"],
            "gold": ro["gold"],
        })

    c1 = [r for r in records if r["group"] == "C1"]
    st = [r for r in records if r["group"] == "stable"]
    both_diff = [r for r in records if r["orig_behavior"] == "MIRAGE" and r["audit_behavior"] == "MIRAGE" and r["group"] == "other"]

    # Analysis 1: Probe score s(x)
    s_c1 = np.array([r["s"] for r in c1])
    s_st = np.array([r["s"] for r in st])
    y_pair = np.array([1] * len(c1) + [0] * len(st))
    s_pair = np.concatenate([s_c1, s_st])
    s_auc, s_auc_lo, s_auc_hi = bootstrap_ci_auroc(y_pair, s_pair)
    mw_s = mannwhitneyu(s_c1, s_st, alternative="two-sided")
    s_diff_mean = bootstrap_ci_diff(s_c1, s_st, "mean")
    s_diff_med = bootstrap_ci_diff(s_c1, s_st, "median")
    tau_c1 = bootstrap_ci_prop([r["above_tau"] for r in c1])
    tau_st = bootstrap_ci_prop([r["above_tau"] for r in st])

    st_all = st + both_diff
    s_st_all = np.array([r["s"] for r in st_all])
    s_auc_all, s_auc_all_lo, s_auc_all_hi = bootstrap_ci_auroc(
        np.array([1] * len(c1) + [0] * len(st_all)),
        np.concatenate([s_c1, s_st_all]),
    )

    # Analysis 2: Target bbox area ratio
    a_c1 = np.array([r["area_ratio"] for r in c1])
    a_st = np.array([r["area_ratio"] for r in st])
    a_auc, a_auc_lo, a_auc_hi = bootstrap_ci_auroc(y_pair, -np.concatenate([a_c1, a_st]))
    mw_a = mannwhitneyu(a_c1, a_st, alternative="two-sided")
    a_diff_mean = bootstrap_ci_diff(a_c1, a_st, "mean")
    a_diff_med = bootstrap_ci_diff(a_c1, a_st, "median")
    rho_sa = spearmanr([r["s"] for r in records], [r["area_ratio"] for r in records])

    # Analysis 3: Original GT accuracy
    g_c1_sem = bootstrap_ci_prop([r["orig_semantic_gold"] for r in c1])
    g_st_sem = bootstrap_ci_prop([r["orig_semantic_gold"] for r in st])
    g_diff_sem = bootstrap_ci_diff([r["orig_semantic_gold"] for r in c1], [r["orig_semantic_gold"] for r in st], "mean")

    g_c1_rule = bootstrap_ci_prop([r["orig_rule_gold"] for r in c1])
    g_st_rule = bootstrap_ci_prop([r["orig_rule_gold"] for r in st])
    g_diff_rule = bootstrap_ci_diff([r["orig_rule_gold"] for r in c1], [r["orig_rule_gold"] for r in st], "mean")

    # Property breakdown
    by_prop = {}
    for prop in ("color", "material", "shape"):
        pc1 = [r for r in c1 if r["property"] == prop]
        pst = [r for r in st if r["property"] == prop]
        if pc1 and pst:
            p_auc, p_lo, p_hi = bootstrap_ci_auroc(
                [1] * len(pc1) + [0] * len(pst),
                [r["s"] for r in pc1] + [r["s"] for r in pst],
            )
            by_prop[prop] = {
                "n_c1": len(pc1),
                "n_stable": len(pst),
                "probe_auroc": p_auc,
                "probe_auroc_ci": [p_lo, p_hi],
                "c1_median_area": float(np.median([r["area_ratio"] for r in pc1])),
                "stable_median_area": float(np.median([r["area_ratio"] for r in pst])),
                "c1_orig_sem_acc": float(np.mean([r["orig_semantic_gold"] for r in pc1])),
                "stable_orig_sem_acc": float(np.mean([r["orig_semantic_gold"] for r in pst])),
            }

    # Verdict per PLAN.md
    if s_auc >= 0.65 and mw_a.pvalue < 0.05 and float(np.median(a_c1)) < float(np.median(a_st)):
        verdict = "supports_b_marginal_evidence"
    elif abs(s_auc - 0.5) < 0.05:
        verdict = "supports_a_evidence_independent"
    elif 0.55 <= s_auc < 0.65:
        verdict = "weak_marginal_evidence_between_a_and_b"
    else:
        verdict = "mixed"

    summary = {
        "model_key": model_key,
        "display": manifest["display"],
        "decoder_layer": layer,
        "probe_npz": str(manifest["probe_npz"]),
        "threshold_tau": tau,
        "repro_holdout_auroc_T_vs_OS": repro_auroc,
        "expected_holdout_auroc": exp_auroc,
        "group_counts": dict(group_counts),
        "other_subcounts": dict(other_subcounts),
        "probe_score_analysis": {
            "c1_n": len(c1),
            "c1_mean": float(s_c1.mean()),
            "c1_std": float(s_c1.std()),
            "c1_median": float(np.median(s_c1)),
            "c1_iqr": [float(np.percentile(s_c1, 25)), float(np.percentile(s_c1, 75))],
            "stable_n": len(st),
            "stable_mean": float(s_st.mean()),
            "stable_std": float(s_st.std()),
            "stable_median": float(np.median(s_st)),
            "stable_iqr": [float(np.percentile(s_st, 25)), float(np.percentile(s_st, 75))],
            "auroc_c1_vs_stable": s_auc,
            "auroc_ci95": [s_auc_lo, s_auc_hi],
            "auroc_c1_vs_all_audit_assert": s_auc_all,
            "auroc_all_audit_assert_ci95": [s_auc_all_lo, s_auc_all_hi],
            "mannwhitney_u": float(mw_s.statistic),
            "mannwhitney_p": float(mw_s.pvalue),
            "mean_diff_c1_minus_stable": s_diff_mean[0],
            "mean_diff_ci95": [s_diff_mean[1], s_diff_mean[2]],
            "median_diff_c1_minus_stable": s_diff_med[0],
            "median_diff_ci95": [s_diff_med[1], s_diff_med[2]],
            "c1_frac_above_tau": tau_c1[0],
            "c1_frac_above_tau_ci95": [tau_c1[1], tau_c1[2]],
            "stable_frac_above_tau": tau_st[0],
            "stable_frac_above_tau_ci95": [tau_st[1], tau_st[2]],
        },
        "bbox_area_analysis": {
            "c1_mean": float(a_c1.mean()),
            "c1_median": float(np.median(a_c1)),
            "c1_iqr": [float(np.percentile(a_c1, 25)), float(np.percentile(a_c1, 75))],
            "stable_mean": float(a_st.mean()),
            "stable_median": float(np.median(a_st)),
            "stable_iqr": [float(np.percentile(a_st, 25)), float(np.percentile(a_st, 75))],
            "auroc_smaller_box_predicts_c1": a_auc,
            "auroc_ci95": [a_auc_lo, a_auc_hi],
            "mannwhitney_u": float(mw_a.statistic),
            "mannwhitney_p": float(mw_a.pvalue),
            "mean_diff_c1_minus_stable": a_diff_mean[0],
            "mean_diff_ci95": [a_diff_mean[1], a_diff_mean[2]],
            "median_diff_c1_minus_stable": a_diff_med[0],
            "median_diff_ci95": [a_diff_med[1], a_diff_med[2]],
            "spearman_s_vs_area_all_O": float(rho_sa.statistic),
            "spearman_s_vs_area_p": float(rho_sa.pvalue),
        },
        "gt_accuracy_analysis": {
            "c1_semantic_gold_acc": g_c1_sem[0],
            "c1_semantic_gold_ci95": [g_c1_sem[1], g_c1_sem[2]],
            "stable_semantic_gold_acc": g_st_sem[0],
            "stable_semantic_gold_ci95": [g_st_sem[1], g_st_sem[2]],
            "semantic_diff_c1_minus_stable": g_diff_sem[0],
            "semantic_diff_ci95": [g_diff_sem[1], g_diff_sem[2]],
            "c1_rule_gold_acc": g_c1_rule[0],
            "c1_rule_gold_ci95": [g_c1_rule[1], g_c1_rule[2]],
            "stable_rule_gold_acc": g_st_rule[0],
            "stable_rule_gold_ci95": [g_st_rule[1], g_st_rule[2]],
            "rule_diff_c1_minus_stable": g_diff_rule[0],
            "rule_diff_ci95": [g_diff_rule[1], g_diff_rule[2]],
        },
        "by_property": by_prop,
        "verdict": verdict,
        "input_sha256": {
            str(qs_path): sha256_file(qs_path),
            str(native_path): sha256_file(native_path),
            str(BOXES_PATH): sha256_file(BOXES_PATH),
        },
    }
    return summary, records


def make_figure(results_by_model: dict, records_by_model: dict, out_pdf: Path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)

    for row_idx, mk in enumerate(("qwen3vl", "gemma3_4b")):
        res = results_by_model[mk]
        recs = records_by_model[mk]
        c1 = [r for r in recs if r["group"] == "C1"]
        st = [r for r in recs if r["group"] == "stable"]
        tau = res["threshold_tau"]

        ax = axes[row_idx, 0]
        s_c1 = [r["s"] for r in c1]
        s_st = [r["s"] for r in st]
        lo = min(min(s_c1), min(s_st))
        hi = max(max(s_c1), max(s_st))
        bins = np.linspace(lo, hi, 35)
        ax.hist(s_st, bins=bins, density=True, alpha=0.55, color="#3b82f6", label=f"Stable (n={len(st)})")
        ax.hist(s_c1, bins=bins, density=True, alpha=0.55, color="#ef4444", label=f"C1 (n={len(c1)})")
        ax.axvline(tau, color="#111827", linestyle="--", linewidth=1.2, label=f"τ={tau:.2f}")
        pa = res["probe_score_analysis"]
        ax.set_title(
            f"{res['display']}\nProbe s(x): AUROC={pa['auroc_c1_vs_stable']:.3f} "
            f"[{pa['auroc_ci95'][0]:.3f}, {pa['auroc_ci95'][1]:.3f}]"
        )
        ax.set_xlabel("Frozen probe logit s(x) on held-out O")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[row_idx, 1]
        la_c1 = [r["log10_area"] for r in c1]
        la_st = [r["log10_area"] for r in st]
        bins_a = np.linspace(-4.2, 0.0, 32)
        ba = res["bbox_area_analysis"]
        ax.hist(la_st, bins=bins_a, density=True, alpha=0.55, color="#3b82f6", label=f"Stable med={ba['stable_median']*100:.2f}%")
        ax.hist(la_c1, bins=bins_a, density=True, alpha=0.55, color="#ef4444", label=f"C1 med={ba['c1_median']*100:.2f}%")
        ax.set_title(
            f"Target BBox Area Ratio\nAUROC(smaller→C1)={ba['auroc_smaller_box_predicts_c1']:.3f} "
            f"(p={ba['mannwhitney_p']:.2e})"
        )
        ax.set_xlabel("log10(target bbox area / image area)")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[row_idx, 2]
        ga = res["gt_accuracy_analysis"]
        vals = [ga["stable_semantic_gold_acc"] * 100, ga["c1_semantic_gold_acc"] * 100]
        errs_lo = [
            (ga["stable_semantic_gold_acc"] - ga["stable_semantic_gold_ci95"][0]) * 100,
            (ga["c1_semantic_gold_acc"] - ga["c1_semantic_gold_ci95"][0]) * 100,
        ]
        errs_hi = [
            (ga["stable_semantic_gold_ci95"][1] - ga["stable_semantic_gold_acc"]) * 100,
            (ga["c1_semantic_gold_ci95"][1] - ga["c1_semantic_gold_acc"]) * 100,
        ]
        xs = [0, 1]
        bars = ax.bar(xs, vals, yerr=[errs_lo, errs_hi], capsize=5, color=["#3b82f6", "#ef4444"], alpha=0.8, width=0.52)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Stable\n(n={len(st)})", f"C1\n(n={len(c1)})"])
        ax.set_ylim(0, 105)
        ax.set_ylabel("O/ORIG Semantic GT Accuracy (%)")
        ax.set_title(
            f"Original GT Accuracy\nΔ(C1−Stable)={ga['semantic_diff_c1_minus_stable']*100:+.1f} pp"
        )

    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boxes = load_boxes()
    results = {}
    all_records = {}
    for mk in ("qwen3vl", "gemma3_4b"):
        res, recs = analyze_model(mk, boxes)
        results[mk] = res
        all_records[mk] = recs
        print(
            f"[{mk}] AUROC(T vs O+S)={res['repro_holdout_auroc_T_vs_OS']:.4f} | "
            f"C1={res['group_counts']['C1']}, Stable={res['group_counts']['stable']}, Other={res['group_counts']['other']}"
        )
        pa = res["probe_score_analysis"]
        ba = res["bbox_area_analysis"]
        ga = res["gt_accuracy_analysis"]
        print(
            f"  Probe s(x): C1 med={pa['c1_median']:.3f} vs Stable med={pa['stable_median']:.3f} | "
            f"AUROC={pa['auroc_c1_vs_stable']:.4f} [{pa['auroc_ci95'][0]:.4f}, {pa['auroc_ci95'][1]:.4f}] | p={pa['mannwhitney_p']:.3e}"
        )
        print(
            f"  BBox area: C1 med={ba['c1_median']*100:.2f}% vs Stable med={ba['stable_median']*100:.2f}% | "
            f"AUROC(small)={ba['auroc_smaller_box_predicts_c1']:.4f} | p={ba['mannwhitney_p']:.3e} | rho(s,area)={ba['spearman_s_vs_area_all_O']:.4f}"
        )
        print(
            f"  O/ORIG GT acc (sem): C1={ga['c1_semantic_gold_acc']*100:.2f}% vs Stable={ga['stable_semantic_gold_acc']*100:.2f}% | "
            f"diff={ga['semantic_diff_c1_minus_stable']*100:+.2f} pp | verdict={res['verdict']}"
        )

    write_json(OUT_DIR / "SUMMARY.json", {"experiment": "E6_c1_probe_scores", "models": results})
    make_figure(results, all_records, OUT_DIR / "fig_c1_scores.pdf")
    print(f"Saved {OUT_DIR / 'SUMMARY.json'} and {OUT_DIR / 'fig_c1_scores.pdf'}")


if __name__ == "__main__":
    main()
