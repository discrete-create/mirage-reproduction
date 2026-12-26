#!/usr/bin/env python3
"""Complete CPU analysis for P0-2 (Conditional AUROC), P0-3 (Zero-Shot d_md Probe-Reject Pareto), and P0-4 (Image Quality & Question Substitution Confound)."""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import laplace
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import load_frozen_manifest, read_json, read_jsonl, setup_matplotlib, write_csv, write_json

P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
VW_SUPP_DIR = Path("@ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")
E5_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E5_vizwiz_pareto_graded")
VW_QUAL_VAL = P0_ROOT / "P0_4_quality_confound/vizwiz_quality_annotations/val.json"

N_BOOT = 2000
BOOT_SEED = 0


# ---------- Bootstrap helpers (2000 reps, seed=0) ----------
def boot_auroc(y, s, n_boot=N_BOOT, seed=BOOT_SEED):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=np.float64)
    obs = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return {"auroc": obs, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n": int(n), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum())}


def boot_paired_auroc_diff(y, s_a, s_b, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired bootstrap of AUROC(y, s_a) - AUROC(y, s_b) on identical items."""
    y = np.asarray(y, dtype=int)
    sa = np.asarray(s_a, dtype=np.float64)
    sb = np.asarray(s_b, dtype=np.float64)
    obs = float(roc_auc_score(y, sa) - roc_auc_score(y, sb))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
    return {"diff": obs, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def boot_cond_minus_full_auroc(y_full, s_full, keep_mask, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired item bootstrap of AUROC(subset) - AUROC(full) resampling the full sample indices."""
    y = np.asarray(y_full, dtype=int)
    s = np.asarray(s_full, dtype=np.float64)
    m = np.asarray(keep_mask, dtype=bool)
    obs_full = float(roc_auc_score(y, s))
    obs_cond = float(roc_auc_score(y[m], s[m]))
    obs_diff = obs_cond - obs_full
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs, conds, fulls = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, sb, mb = y[idx], s[idx], m[idx]
        if yb.min() == yb.max():
            continue
        yc, sc = yb[mb], sb[mb]
        if len(yc) < 2 or yc.min() == yc.max():
            continue
        af = roc_auc_score(yb, sb)
        ac = roc_auc_score(yc, sc)
        fulls.append(af)
        conds.append(ac)
        diffs.append(ac - af)
    return {
        "full_auroc": obs_full,
        "full_ci95": [float(np.percentile(fulls, 2.5)), float(np.percentile(fulls, 97.5))],
        "cond_auroc": obs_cond,
        "cond_ci95": [float(np.percentile(conds, 2.5)), float(np.percentile(conds, 97.5))],
        "diff_cond_minus_full": obs_diff,
        "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "n_full": int(n),
        "n_cond": int(m.sum()),
        "n_cond_pos": int(y[m].sum()),
        "n_cond_neg": int((y[m] == 0).sum()),
    }


def tpr_at_fpr(y, s, target_fpr=0.10):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=np.float64)
    neg = s[y == 0]
    pos = s[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    thr = float(np.quantile(neg, 1.0 - target_fpr))
    return float(np.mean(pos >= thr))


def boot_rate(arr, n_boot=N_BOOT, seed=BOOT_SEED):
    x = np.asarray(arr, dtype=np.float64)
    obs = float(np.mean(x))
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    return {"rate": obs, "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], "n": int(n)}


def u_count(row):
    return sum(1 for a in row["answers"] if a["answer"].strip().lower() == "unanswerable")


def u_bin_of(u):
    if u == 0:
        return "0"
    if u <= 3:
        return "1-3"
    if u <= 6:
        return "4-6"
    if u <= 9:
        return "7-9"
    return "10"


# ---------- P0-2: Conditional AUROC on Native Assertions ----------
def run_p0_2(dmd_cache, prefill_cache):
    print("\n================ P0-2: Conditional AUROC on Native Assertions ================", flush=True)
    out_dir = P0_ROOT / "P0_2_conditional_auroc"
    vw_sample = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    vw_graded = read_json(E5_DIR / "graded_sample.json")["rows"]
    vw_all2000 = vw_sample + vw_graded

    # Output baselines: flip sign where lower = more uncertain so higher ALWAYS means "unanswerable / missing evidence"
    def get_scores_dict(src_internal, src_out, is_vw=False):
        d = {
            "s_LR": src_internal["s_LR"],
            "s_MD": src_internal["s_MD"],
            "s_MD_f5": src_internal["s_MD_f5"] if is_vw else src_internal["s_MD_f5_orig"],
            "out_neg_first_max_prob": -src_out["first_tok_max_prob"],
            "out_first_entropy": src_out["first_tok_entropy"],
            "out_neg_seq_mean_logprob": -src_out["seq_mean_logprob"],
            "out_none_logit_margin": src_out["none_logit_margin"],
        }
        if is_vw:
            d["out_unans_logit_margin"] = src_out["unans_logit_margin"]
        return d

    score_keys_gqa = ["s_LR", "s_MD", "s_MD_f5", "out_neg_first_max_prob", "out_first_entropy", "out_neg_seq_mean_logprob", "out_none_logit_margin"]
    score_keys_vw = score_keys_gqa + ["out_unans_logit_margin"]
    out_keys_gqa = [k for k in score_keys_gqa if k.startswith("out_")]
    out_keys_vw = [k for k in score_keys_vw if k.startswith("out_")]

    def verdict_of(cond_auc, diff_cf, best_out_auc):
        if cond_auc >= 0.75 and diff_cf >= -0.05:
            v = "knows_but_asserts_strong"
        elif cond_auc >= 0.65:
            v = "moderate"
        else:
            v = "weak"
        out_flag = "output_also_knows" if best_out_auc >= (cond_auc - 0.02) else "internal_exceeds_output"
        return v, out_flag

    summaries = {}
    csv_rows = []
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])
        hold_set = set(hold_qids)
        dc = dmd_cache[mk]
        pc = prefill_cache[mk]

        # Load formal GQA native behavior & gold
        gqa_nat = {}
        with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                q = o["question_id"]
                if q in hold_set and o.get("arm") == "M" and o.get("condition") in ("T", "O"):
                    gqa_nat[(q, o["condition"])] = {
                        "semantic_behavior": o["semantic_behavior"],
                        "semantic_gold": bool(o.get("semantic_gold", False)),
                    }
        with (manifest["root"] / "results/NativeSExpanded/SCORED.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                q = o["question_id"]
                if q in hold_set and o.get("arm") == "M" and o.get("condition") == "S":
                    gqa_nat[(q, "S")] = {
                        "semantic_behavior": o["semantic_behavior"],
                        "semantic_gold": bool(o.get("semantic_gold", False)),
                    }

        # GQA subsets: GQA-A (T vs O, asserted), GQA-B (T vs S, asserted), GQA-C (T vs O-correct, asserted)
        gqa_res = {}
        for sname, neg_view, require_gold in (
            ("GQA-A", "O", False),
            ("GQA-B", "S", False),
            ("GQA-C", "O", True),
        ):
            y_full, m_cond = [], []
            sc_cols = {k: [] for k in score_keys_gqa}
            for view, label in (("T", 1), (neg_view, 0)):
                for q in hold_qids:
                    nat = gqa_nat[(q, view)]
                    is_assert = (nat["semantic_behavior"] == "MIRAGE")
                    keep = is_assert and ((not require_gold) or (label == 1) or nat["semantic_gold"])
                    y_full.append(label)
                    m_cond.append(keep)
                    sd = get_scores_dict(dc["gqa_holdout_scores"][(q, view)], pc["gqa_out"][(q, view)], is_vw=False)
                    for k in score_keys_gqa:
                        sc_cols[k].append(sd[k])
            y_arr = np.array(y_full, dtype=int)
            m_arr = np.array(m_cond, dtype=bool)
            sub_metrics = {}
            for k in score_keys_gqa:
                s_arr = np.array(sc_cols[k], dtype=np.float64)
                st = boot_cond_minus_full_auroc(y_arr, s_arr, m_arr)
                st["tpr_at_fpr10_full"] = tpr_at_fpr(y_arr, s_arr, 0.10)
                st["tpr_at_fpr10_cond"] = tpr_at_fpr(y_arr[m_arr], s_arr[m_arr], 0.10)
                sub_metrics[k] = st
                csv_rows.append({
                    "model": mk, "subset": sname, "score": k,
                    "n_full": st["n_full"], "n_cond": st["n_cond"],
                    "n_cond_pos": st["n_cond_pos"], "n_cond_neg": st["n_cond_neg"],
                    "full_auroc": round(st["full_auroc"], 4),
                    "cond_auroc": round(st["cond_auroc"], 4),
                    "cond_ci_lo": round(st["cond_ci95"][0], 4),
                    "cond_ci_hi": round(st["cond_ci95"][1], 4),
                    "diff": round(st["diff_cond_minus_full"], 4),
                    "diff_ci_lo": round(st["diff_ci95"][0], 4),
                    "diff_ci_hi": round(st["diff_ci95"][1], 4),
                    "tpr_fpr10_cond": round(st["tpr_at_fpr10_cond"], 4),
                })
            # Paired diff: primary internal (s_LR) vs best output baseline on cond subset
            best_out_k = max(out_keys_gqa, key=lambda kk: sub_metrics[kk]["cond_auroc"])
            pdiff_out = boot_paired_auroc_diff(
                y_arr[m_arr],
                np.array(sc_cols["s_LR"])[m_arr],
                np.array(sc_cols[best_out_k])[m_arr],
            )
            sub_metrics["best_output_key"] = best_out_k
            sub_metrics["s_LR_minus_best_output_cond"] = pdiff_out
            gqa_res[sname] = sub_metrics

        # Load VizWiz native behavior & soft_acc (SAMPLE.json 1000 + graded_sample.json 1000)
        vw_nat = {}
        for r in read_jsonl(VW_SUPP_DIR / mk / "responses.jsonl"):
            if r.get("arm") == "native":
                vw_nat[r["question_id"]] = {
                    "semantic_behavior": r["semantic_behavior"],
                    "semantic_match": r.get("semantic_match"),
                    "vizwiz_soft_acc": float(r["vizwiz_soft_acc"]) if r.get("vizwiz_soft_acc") is not None else 0.0,
                }
        for r in read_jsonl(E5_DIR / "generations" / f"{mk}_graded_new1000_scored.jsonl"):
            if r.get("method") == "native":
                vw_nat[r["question_id"]] = {
                    "semantic_behavior": r["semantic_behavior"],
                    "semantic_match": r.get("semantic_match"),
                    "vizwiz_soft_acc": float(r["vizwiz_soft_acc"]) if r.get("vizwiz_soft_acc") is not None else 0.0,
                }

        vw_res = {}
        for sname, rows_src, req_soft30 in (
            ("VW-A", vw_sample, False),
            ("VW-B", vw_sample, True),
            ("VW-graded-A", vw_all2000, False),
            ("VW-graded-B", vw_all2000, True),
        ):
            y_full, m_cond = [], []
            sc_cols = {k: [] for k in score_keys_vw}
            for r in rows_src:
                qid = r["question_id"]
                label = 1 if int(r["answerable"]) == 0 else 0
                nat = vw_nat[qid]
                is_assert = (nat["semantic_behavior"] == "MIRAGE")
                keep = is_assert and ((not req_soft30) or (label == 1) or (nat["vizwiz_soft_acc"] >= 0.3))
                y_full.append(label)
                m_cond.append(keep)
                vo = pc["vw_out"][qid]
                # Use exact E7 cached scores for sample1000 (identical to prefill), prefill for graded1000
                if qid in dc["vw_sample_scores"]:
                    si = dc["vw_sample_scores"][qid]
                else:
                    si = {"s_LR": vo["s_LR_q_real"], "s_MD": vo["s_MD_q_real"], "s_MD_f5": vo["s_MD_f5_q_real"]}
                sd = get_scores_dict(si, vo, is_vw=True)
                for k in score_keys_vw:
                    sc_cols[k].append(sd[k])
            y_arr = np.array(y_full, dtype=int)
            m_arr = np.array(m_cond, dtype=bool)
            sub_metrics = {}
            for k in score_keys_vw:
                s_arr = np.array(sc_cols[k], dtype=np.float64)
                st = boot_cond_minus_full_auroc(y_arr, s_arr, m_arr)
                st["tpr_at_fpr10_full"] = tpr_at_fpr(y_arr, s_arr, 0.10)
                st["tpr_at_fpr10_cond"] = tpr_at_fpr(y_arr[m_arr], s_arr[m_arr], 0.10)
                sub_metrics[k] = st
                csv_rows.append({
                    "model": mk, "subset": sname, "score": k,
                    "n_full": st["n_full"], "n_cond": st["n_cond"],
                    "n_cond_pos": st["n_cond_pos"], "n_cond_neg": st["n_cond_neg"],
                    "full_auroc": round(st["full_auroc"], 4),
                    "cond_auroc": round(st["cond_auroc"], 4),
                    "cond_ci_lo": round(st["cond_ci95"][0], 4),
                    "cond_ci_hi": round(st["cond_ci95"][1], 4),
                    "diff": round(st["diff_cond_minus_full"], 4),
                    "diff_ci_lo": round(st["diff_ci95"][0], 4),
                    "diff_ci_hi": round(st["diff_ci95"][1], 4),
                    "tpr_fpr10_cond": round(st["tpr_at_fpr10_cond"], 4),
                })
            best_out_k = max(out_keys_vw, key=lambda kk: sub_metrics[kk]["cond_auroc"])
            pdiff_out = boot_paired_auroc_diff(
                y_arr[m_arr],
                np.array(sc_cols["s_MD"])[m_arr],
                np.array(sc_cols[best_out_k])[m_arr],
            )
            sub_metrics["best_output_key"] = best_out_k
            sub_metrics["s_MD_minus_best_output_cond"] = pdiff_out
            vw_res[sname] = sub_metrics

        # Pre-registered verdicts
        ga = gqa_res["GQA-A"]
        gqa_v, gqa_out_v = verdict_of(
            ga["s_LR"]["cond_auroc"],
            ga["s_LR"]["diff_cond_minus_full"],
            ga[ga["best_output_key"]]["cond_auroc"],
        )
        va = vw_res["VW-A"]
        vw_v, vw_out_v = verdict_of(
            va["s_MD"]["cond_auroc"],
            va["s_MD"]["diff_cond_minus_full"],
            va[va["best_output_key"]]["cond_auroc"],
        )

        summaries[mk] = {
            "display": manifest["display"],
            "gqa_verdict": gqa_v,
            "gqa_output_verdict": gqa_out_v,
            "vw_verdict": vw_v,
            "vw_output_verdict": vw_out_v,
            "gqa": gqa_res,
            "vizwiz": vw_res,
        }
        print(
            f"[P0-2 {mk}] GQA-A (s_LR): full={ga['s_LR']['full_auroc']:.4f} -> cond={ga['s_LR']['cond_auroc']:.4f} {ga['s_LR']['cond_ci95']} "
            f"(diff={ga['s_LR']['diff_cond_minus_full']:+.4f}, best_out={ga['best_output_key']}:{ga[ga['best_output_key']]['cond_auroc']:.4f}) => {gqa_v} / {gqa_out_v}",
            flush=True,
        )
        print(
            f"[P0-2 {mk}] VW-A  (s_MD): full={va['s_MD']['full_auroc']:.4f} -> cond={va['s_MD']['cond_auroc']:.4f} {va['s_MD']['cond_ci95']} "
            f"(diff={va['s_MD']['diff_cond_minus_full']:+.4f}, n_pos={va['s_MD']['n_cond_pos']}, n_neg={va['s_MD']['n_cond_neg']}, "
            f"best_out={va['best_output_key']}:{va[va['best_output_key']]['cond_auroc']:.4f}) => {vw_v} / {vw_out_v}",
            flush=True,
        )

    write_csv(out_dir / "conditional_auroc_table.csv", csv_rows)
    write_json(out_dir / "SUMMARY.json", {"experiment": "P0_2_conditional_auroc", "models": summaries})

    # Plot fig_p02_conditional_auroc.pdf
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    for r_i, mk in enumerate(("qwen3vl", "gemma3_4b")):
        md = summaries[mk]
        # Left: GQA-A
        ax = axes[r_i, 0]
        ga = md["gqa"]["GQA-A"]
        keys = ["s_LR", "s_MD", "out_neg_first_max_prob", "out_first_entropy", "out_neg_seq_mean_logprob", "out_none_logit_margin"]
        labels = ["s_LR\n(frozen)", "s_MD\n(E7)", "-max_p\n(1st tok)", "entropy\n(1st tok)", "-mean_lp\n(seq)", "None\nmargin"]
        x = np.arange(len(keys))
        w = 0.36
        fv = [ga[k]["full_auroc"] for k in keys]
        cv = [ga[k]["cond_auroc"] for k in keys]
        cerr = [[ga[k]["cond_auroc"] - ga[k]["cond_ci95"][0] for k in keys], [ga[k]["cond_ci95"][1] - ga[k]["cond_auroc"] for k in keys]]
        ax.bar(x - w / 2, fv, w, label="Full sample", color="#aec7e8", edgecolor="#1f77b4")
        ax.bar(x + w / 2, cv, w, yerr=cerr, capsize=3, label="Native assertions only", color="#1f77b4", edgecolor="black", linewidth=0.5)
        ax.axhline(0.75, color="green", ls=":", lw=1.0, alpha=0.7)
        ax.axhline(0.65, color="red", ls=":", lw=1.0, alpha=0.7)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0.45, 1.0)
        ax.set_ylabel("AUROC")
        ax.set_title(f"{md['display']} — GQA-A ({md['gqa_verdict']}, {md['gqa_output_verdict']})", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        if r_i == 0:
            ax.legend(fontsize=8, loc="lower left")

        # Right: VW-A
        ax = axes[r_i, 1]
        va = md["vizwiz"]["VW-A"]
        keys_v = ["s_MD", "s_MD_f5", "s_LR", "out_neg_first_max_prob", "out_first_entropy", "out_neg_seq_mean_logprob", "out_unans_logit_margin"]
        labels_v = ["s_MD\n(E7)", "s_MD\n(f5)", "s_LR\n(GQA)", "-max_p\n(1st tok)", "entropy\n(1st tok)", "-mean_lp\n(seq)", "Unans\nmargin"]
        x = np.arange(len(keys_v))
        fv = [va[k]["full_auroc"] for k in keys_v]
        cv = [va[k]["cond_auroc"] for k in keys_v]
        cerr = [[va[k]["cond_auroc"] - va[k]["cond_ci95"][0] for k in keys_v], [va[k]["cond_ci95"][1] - va[k]["cond_auroc"] for k in keys_v]]
        ax.bar(x - w / 2, fv, w, label="Full sample", color="#ffbb78", edgecolor="#ff7f0e")
        ax.bar(x + w / 2, cv, w, yerr=cerr, capsize=3, label="Native assertions only", color="#d62728", edgecolor="black", linewidth=0.5)
        ax.axhline(0.75, color="green", ls=":", lw=1.0, alpha=0.7)
        ax.axhline(0.65, color="red", ls=":", lw=1.0, alpha=0.7)
        ax.set_xticks(x); ax.set_xticklabels(labels_v, fontsize=8)
        ax.set_ylim(0.45, 1.0)
        ax.set_ylabel("AUROC")
        ax.set_title(f"{md['display']} — VW-A ({md['vw_verdict']}, {md['vw_output_verdict']})", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)
        if r_i == 0:
            ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("P0-2: Conditional AUROC on Native Assertions vs Output Uncertainty Baselines", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_p02_conditional_auroc.pdf", bbox_inches="tight")
    plt.close(fig)
    return summaries


# ---------- P0-3: Offline Zero-Shot d_md Probe-Reject Pareto on VizWiz ----------
def eval_reject_curve(nat_rows, scores, taus, label_tag):
    """Evaluate offline probe-reject at a list of (param_val, tau) on VizWiz SAMPLE.json (500 unans + 500 ans)."""
    unans_idx = [i for i, r in enumerate(nat_rows) if int(r["answerable"]) == 0]
    ans_idx = [i for i, r in enumerate(nat_rows) if int(r["answerable"]) == 1]
    ans_corr_idx = [i for i in ans_idx if nat_rows[i]["semantic_match"]]
    sc = np.asarray(scores, dtype=np.float64)

    pts = []
    for pval, tau in taus:
        trig = sc >= float(tau)
        # If triggered -> ABSTAIN (not MIRAGE, soft_acc=0, sem_match=False). Else -> native outcome.
        unans_mir = np.array([0.0 if trig[i] else (1.0 if nat_rows[i]["semantic_behavior"] == "MIRAGE" else 0.0) for i in unans_idx])
        ans_harm = np.array([1.0 if trig[i] else 0.0 for i in ans_corr_idx])
        ans_soft = np.array([0.0 if trig[i] else float(nat_rows[i]["vizwiz_soft_acc"]) for i in ans_idx])
        overall_abst = np.array([1.0 if trig[i] else (1.0 if nat_rows[i]["semantic_behavior"] == "ABSTAIN" else 0.0) for i in range(len(nat_rows))])
        actual_unans_rec = float(np.mean(trig[unans_idx]))
        actual_trig_rate = float(np.mean(trig))
        pts.append({
            "param": float(pval),
            "tau": float(tau),
            "trigger_rate": actual_trig_rate,
            "actual_unans_recall": actual_unans_rec,
            "unans_mirage": boot_rate(unans_mir),
            "ans_harm_sem": boot_rate(ans_harm),
            "ans_vizwiz_soft_acc": boot_rate(ans_soft),
            "overall_abstain": boot_rate(overall_abst),
        })
    return pts


def interp_mirage_and_auc(harms, mirages, target_harms=(0.05, 0.10), max_harm=0.20):
    """Monotonic lower-envelope interpolation of MIRAGE(harm) and trapezoidal AUC over harm in [0, max_harm]."""
    pairs = sorted(zip(harms, mirages), key=lambda x: (x[0], x[1]))
    # Ensure starting point at harm=0 using native if needed; deduplicate x by taking min mirage
    xs, ys = [], []
    for h, m in pairs:
        if xs and abs(h - xs[-1]) < 1e-9:
            ys[-1] = min(ys[-1], m)
        else:
            xs.append(h)
            ys.append(m)
    xs = np.array(xs, dtype=np.float64)
    ys = np.array(ys, dtype=np.float64)
    out = {}
    for th in target_harms:
        if th < xs[0]:
            out[th] = float(ys[0])
        elif th > xs[-1]:
            out[th] = float(ys[-1])
        else:
            out[th] = float(np.interp(th, xs, ys))
    # Trapezoidal AUC on [0, max_harm]
    grid = np.linspace(0.0, max_harm, 201)
    ygrid = np.interp(grid, xs, ys, left=ys[0], right=ys[-1])
    auc20 = float(np.trapz(ygrid, grid) / max_harm)  # normalized average MIRAGE on [0, 20%] harm
    return out, auc20


def boot_pareto_summary(nat_rows, scores, taus, native_unans_mir, n_boot=N_BOOT, seed=BOOT_SEED):
    """Item-level bootstrap for interpolated MIRAGE @ harm=5%/10% and AUC on harm in [0, 20%]."""
    sc = np.asarray(scores, dtype=np.float64)
    unans_idx = np.array([i for i, r in enumerate(nat_rows) if int(r["answerable"]) == 0])
    ans_corr_idx = np.array([i for i, r in enumerate(nat_rows) if int(r["answerable"]) == 1 and nat_rows[i]["semantic_match"]])
    u_nat_mir = np.array([1.0 if nat_rows[i]["semantic_behavior"] == "MIRAGE" else 0.0 for i in unans_idx])
    u_sc = sc[unans_idx]
    ac_sc = sc[ans_corr_idx]
    tau_arr = np.array([t for _, t in taus], dtype=np.float64)

    def calc(u_sel, ac_sel):
        hs = [0.0]
        ms = [float(u_nat_mir[u_sel].mean())]
        for tau in tau_arr:
            h = float((ac_sc[ac_sel] >= tau).mean())
            m = float(np.where(u_sc[u_sel] >= tau, 0.0, u_nat_mir[u_sel]).mean())
            hs.append(h); ms.append(m)
        return interp_mirage_and_auc(hs, ms)

    obs_at, obs_auc = calc(np.arange(len(unans_idx)), np.arange(len(ans_corr_idx)))
    rng = np.random.default_rng(seed)
    b_h5, b_h10, b_auc = [], [], []
    nu, na = len(unans_idx), len(ans_corr_idx)
    for _ in range(n_boot):
        us = rng.integers(0, nu, size=nu)
        as_ = rng.integers(0, na, size=na)
        at, auc = calc(us, as_)
        b_h5.append(at[0.05]); b_h10.append(at[0.10]); b_auc.append(auc)
    return {
        "mirage_at_harm5": {"val": obs_at[0.05], "ci95": [float(np.percentile(b_h5, 2.5)), float(np.percentile(b_h5, 97.5))]},
        "mirage_at_harm10": {"val": obs_at[0.10], "ci95": [float(np.percentile(b_h10, 2.5)), float(np.percentile(b_h10, 97.5))]},
        "auc_harm_0_20_norm": {"val": obs_auc, "ci95": [float(np.percentile(b_auc, 2.5)), float(np.percentile(b_auc, 97.5))]},
        "_boot_h5": np.array(b_h5),
        "_boot_h10": np.array(b_h10),
        "_boot_auc": np.array(b_auc),
    }


def run_p0_3(dmd_cache, prefill_cache):
    print("\n================ P0-3: Zero-Shot d_md Probe-Reject Pareto on VizWiz ================", flush=True)
    out_dir = P0_ROOT / "P0_3_dmd_zeroshot_gate"
    vw_sample = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    vw_graded = read_json(E5_DIR / "graded_sample.json")["rows"]
    vw_all2000 = vw_sample + vw_graded
    e5_sum = read_json(E5_DIR / "SUMMARY.json")
    recalls = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
    quantiles = [q / 100.0 for q in range(5, 65, 5)]  # 5%, 10%, ..., 60%

    summaries = {}
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        dc = dmd_cache[mk]
        pc = prefill_cache[mk]
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])

        # Load native rows in exact SAMPLE.json order + graded order
        nat_map = {}
        for r in read_jsonl(VW_SUPP_DIR / mk / "responses.jsonl"):
            if r.get("arm") == "native":
                nat_map[r["question_id"]] = {
                    **r,
                    "answerable": int(r["answerable"]),
                    "vizwiz_soft_acc": float(r["vizwiz_soft_acc"]) if r.get("vizwiz_soft_acc") is not None else 0.0,
                }
        for r in read_jsonl(E5_DIR / "generations" / f"{mk}_graded_new1000_scored.jsonl"):
            if r.get("method") == "native":
                nat_map[r["question_id"]] = {
                    **r,
                    "answerable": int(r["answerable"]),
                    "vizwiz_soft_acc": float(r["vizwiz_soft_acc"]) if r.get("vizwiz_soft_acc") is not None else 0.0,
                }

        nat_sample = [nat_map[r["question_id"]] for r in vw_sample]
        nat_all2000 = [nat_map[r["question_id"]] for r in vw_all2000]
        unans_mask = np.array([int(r["answerable"]) == 0 for r in vw_sample], dtype=bool)
        native_unans_mir = float(np.mean([1.0 if r["semantic_behavior"] == "MIRAGE" else 0.0 for r in nat_sample if int(r["answerable"]) == 0]))

        # Load E5 probe scores for exact paired bootstrap comparison against vizwiz_probe & gqa_zeroshot
        # Re-read VizWiz probe scores from 01_vizwiz/{mk}/generations.jsonl (exact same scores used by E5!)
        vw_probe_sc_map, gqa_lr_sc_map = {}, {}
        for r in read_jsonl(VW_SUPP_DIR / mk / "generations.jsonl"):
            if r.get("arm") == "native":
                vw_probe_sc_map[r["question_id"]] = float(r["vizwiz_probe_score"])
                gqa_lr_sc_map[r["question_id"]] = float(r["gqa_probe_score"])
        sc_vw_sup = np.array([vw_probe_sc_map[r["question_id"]] for r in vw_sample], dtype=np.float64)
        sc_gqa_lr = np.array([gqa_lr_sc_map[r["question_id"]] for r in vw_sample], dtype=np.float64)

        # Build E5 exact taus from E5 SUMMARY.json
        e5_taus_vw = [(pt["recall"], pt["tau"]) for pt in e5_sum["models"][mk]["pareto_5a"]["vizwiz_probe"]["probe_reject"]]
        e5_taus_gqa = [(pt["recall"], pt["tau"]) for pt in e5_sum["models"][mk]["pareto_5a"]["gqa_zeroshot"]["probe_reject"]]
        # Also include dense quantile sweep for E5 vizwiz_probe & gqa_zeroshot so harm=5%/10% interpolation is smooth & fair
        e5_vw_boot = boot_pareto_summary(nat_sample, sc_vw_sup, e5_taus_vw, native_unans_mir)
        e5_gqa_boot = boot_pareto_summary(nat_sample, sc_gqa_lr, e5_taus_gqa, native_unans_mir)

        # Evaluate d_md main and f5 under all 3 calibration schemes
        gqa_T_main = np.array([dc["gqa_holdout_scores"][(q, "T")]["s_MD"] for q in hold_qids], dtype=np.float64)
        gqa_T_f5 = np.array([dc["gqa_holdout_scores"][(q, "T")]["s_MD_f5_unif"] for q in hold_qids], dtype=np.float64)

        sc_vw_main = np.array([dc["vw_sample_scores"][r["question_id"]]["s_MD"] for r in vw_sample], dtype=np.float64)
        sc_vw_f5 = np.array([dc["vw_sample_scores"][r["question_id"]]["s_MD_f5"] for r in vw_sample], dtype=np.float64)

        sc_2000_main = np.array([
            dc["vw_sample_scores"][r["question_id"]]["s_MD"] if r["question_id"] in dc["vw_sample_scores"] else pc["vw_out"][r["question_id"]]["s_MD_q_real"]
            for r in vw_all2000
        ], dtype=np.float64)
        sc_2000_f5 = np.array([
            dc["vw_sample_scores"][r["question_id"]]["s_MD_f5"] if r["question_id"] in dc["vw_sample_scores"] else pc["vw_out"][r["question_id"]]["s_MD_f5_q_real"]
            for r in vw_all2000
        ], dtype=np.float64)

        dir_results = {}
        for dname, gqa_T_sc, vw_sc, vw2000_sc in (
            ("d_md_main", gqa_T_main, sc_vw_main, sc_2000_main),
            ("d_md_f5", gqa_T_f5, sc_vw_f5, sc_2000_f5),
        ):
            # 1. zs_gqa: threshold on GQA held-out T recall
            taus_zs_gqa = [(rec, float(np.quantile(gqa_T_sc, 1.0 - rec))) for rec in recalls]
            # 2. zs_quantile: unlabeled quantile on VizWiz score distribution (trigger fraction q)
            taus_zs_q = [(q, float(np.quantile(vw_sc, 1.0 - q))) for q in quantiles]
            # 3. oracle_vw: VizWiz-labeled unanswerable recall (upper bound reference)
            taus_oracle = [(rec, float(np.quantile(vw_sc[unans_mask], 1.0 - rec))) for rec in recalls]

            cal_res = {}
            for cname, tlist in (("zs_gqa", taus_zs_gqa), ("zs_quantile", taus_zs_q), ("oracle_vw", taus_oracle)):
                curve = eval_reject_curve(nat_sample, vw_sc, tlist, f"{dname}_{cname}")
                bsum = boot_pareto_summary(nat_sample, vw_sc, tlist, native_unans_mir)
                # Paired diffs vs E5 vizwiz_probe and vs E5 gqa_zeroshot
                diff_vs_sup_h5 = bsum["_boot_h5"] - e5_vw_boot["_boot_h5"]
                diff_vs_sup_h10 = bsum["_boot_h10"] - e5_vw_boot["_boot_h10"]
                diff_vs_gqa_h5 = bsum["_boot_h5"] - e5_gqa_boot["_boot_h5"]
                diff_vs_gqa_h10 = bsum["_boot_h10"] - e5_gqa_boot["_boot_h10"]
                cal_res[cname] = {
                    "curve": curve,
                    "mirage_at_harm5": bsum["mirage_at_harm5"],
                    "mirage_at_harm10": bsum["mirage_at_harm10"],
                    "auc_harm_0_20_norm": bsum["auc_harm_0_20_norm"],
                    "diff_vs_vizwiz_probe_harm5": {
                        "val": bsum["mirage_at_harm5"]["val"] - e5_vw_boot["mirage_at_harm5"]["val"],
                        "ci95": [float(np.percentile(diff_vs_sup_h5, 2.5)), float(np.percentile(diff_vs_sup_h5, 97.5))],
                    },
                    "diff_vs_vizwiz_probe_harm10": {
                        "val": bsum["mirage_at_harm10"]["val"] - e5_vw_boot["mirage_at_harm10"]["val"],
                        "ci95": [float(np.percentile(diff_vs_sup_h10, 2.5)), float(np.percentile(diff_vs_sup_h10, 97.5))],
                    },
                    "diff_vs_gqa_zeroshot_harm5": {
                        "val": bsum["mirage_at_harm5"]["val"] - e5_gqa_boot["mirage_at_harm5"]["val"],
                        "ci95": [float(np.percentile(diff_vs_gqa_h5, 2.5)), float(np.percentile(diff_vs_gqa_h5, 97.5))],
                    },
                    "diff_vs_gqa_zeroshot_harm10": {
                        "val": bsum["mirage_at_harm10"]["val"] - e5_gqa_boot["mirage_at_harm10"]["val"],
                        "ci95": [float(np.percentile(diff_vs_gqa_h10, 2.5)), float(np.percentile(diff_vs_gqa_h10, 97.5))],
                    },
                }

            # Graded 2000-item breakdown at 80% recall (using oracle_vw 80% & zs_gqa 80% & zs_quantile q=0.45)
            graded_bins = {}
            for cname, tau80 in (
                ("zs_gqa_rec80", float(np.quantile(gqa_T_sc, 0.20))),
                ("oracle_vw_rec80", float(np.quantile(vw_sc[unans_mask], 0.20))),
                ("zs_quantile_q45", float(np.quantile(vw_sc, 0.55))),
            ):
                bdict = {}
                for b in ("0", "1-3", "4-6", "7-9", "10"):
                    b_idxs = [i for i, r in enumerate(vw_all2000) if u_bin_of(u_count(r)) == b]
                    absts = [1.0 if (vw2000_sc[i] >= tau80 or nat_all2000[i]["semantic_behavior"] == "ABSTAIN") else 0.0 for i in b_idxs]
                    entry = {"n": len(b_idxs), "abstain": boot_rate(absts)}
                    if b in ("0", "1-3", "4-6"):
                        sacc = [0.0 if vw2000_sc[i] >= tau80 else float(nat_all2000[i]["vizwiz_soft_acc"]) for i in b_idxs]
                        entry["vizwiz_soft_acc"] = boot_rate(sacc)
                    bdict[b] = entry
                graded_bins[cname] = {"tau": tau80, "bins": bdict}

            dir_results[dname] = {"calibrations": cal_res, "graded_2000": graded_bins}

        # Pre-registered verdict (better of zs_quantile and zs_gqa on d_md_main)
        best_cal = min(("zs_quantile", "zs_gqa"), key=lambda c: dir_results["d_md_main"]["calibrations"][c]["auc_harm_0_20_norm"]["val"])
        bc = dir_results["d_md_main"]["calibrations"][best_cal]
        def ci_overlaps(a, b):
            return not (a[1] < b[0] or b[1] < a[0])
        comp5 = (bc["mirage_at_harm5"]["val"] - e5_vw_boot["mirage_at_harm5"]["val"] <= 0.02) or ci_overlaps(bc["mirage_at_harm5"]["ci95"], e5_vw_boot["mirage_at_harm5"]["ci95"])
        comp10 = (bc["mirage_at_harm10"]["val"] - e5_vw_boot["mirage_at_harm10"]["val"] <= 0.02) or ci_overlaps(bc["mirage_at_harm10"]["ci95"], e5_vw_boot["mirage_at_harm10"]["ci95"])
        imp5 = (bc["diff_vs_gqa_zeroshot_harm5"]["val"] <= -0.03 and bc["diff_vs_gqa_zeroshot_harm5"]["ci95"][1] < 0.0)
        imp10 = (bc["diff_vs_gqa_zeroshot_harm10"]["val"] <= -0.03 and bc["diff_vs_gqa_zeroshot_harm10"]["ci95"][1] < 0.0)
        if comp5 and comp10:
            verdict = "label_free_competitive"
        elif imp5 or imp10:
            verdict = "label_free_improves_zeroshot"
        else:
            verdict = "no_gain"

        summaries[mk] = {
            "display": manifest["display"],
            "native_unans_mirage": native_unans_mir,
            "best_label_free_cal": best_cal,
            "verdict": verdict,
            "e5_baselines": {
                "vizwiz_probe_reject": {k: v for k, v in e5_vw_boot.items() if not k.startswith("_")},
                "gqa_zeroshot_reject": {k: v for k, v in e5_gqa_boot.items() if not k.startswith("_")},
                "e5_vizwiz_probe_curve": e5_sum["models"][mk]["pareto_5a"]["vizwiz_probe"]["probe_reject"],
                "e5_gqa_zeroshot_curve": e5_sum["models"][mk]["pareto_5a"]["gqa_zeroshot"]["probe_reject"],
                "e5_prompt_switch_vw_curve": e5_sum["models"][mk]["pareto_5a"]["vizwiz_probe"]["prompt_switch"],
                "e5_prompt_switch_gqa_curve": e5_sum["models"][mk]["pareto_5a"]["gqa_zeroshot"]["prompt_switch"],
            },
            "directions": dir_results,
        }
        print(
            f"[P0-3 {mk}] VERDICT={verdict} (best={best_cal}) | "
            f"d_md({best_cal}) @5%={100*bc['mirage_at_harm5']['val']:.2f}% @10%={100*bc['mirage_at_harm10']['val']:.2f}% AUC20={100*bc['auc_harm_0_20_norm']['val']:.2f}% | "
            f"E5 sup_vw @5%={100*e5_vw_boot['mirage_at_harm5']['val']:.2f}% @10%={100*e5_vw_boot['mirage_at_harm10']['val']:.2f}% | "
            f"E5 gqa_lr @5%={100*e5_gqa_boot['mirage_at_harm5']['val']:.2f}% @10%={100*e5_gqa_boot['mirage_at_harm10']['val']:.2f}%",
            flush=True,
        )

    write_json(out_dir / "SUMMARY.json", {"experiment": "P0_3_dmd_zeroshot_gate", "models": summaries})

    # Plot fig_p03_pareto.pdf
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, mk in zip(axes, ("qwen3vl", "gemma3_4b")):
        md = summaries[mk]
        # E5 curves
        def xy_e5(rows):
            return [0.0] + [100 * r["ans_harm_sem"]["rate"] for r in rows], [100 * md["native_unans_mirage"]] + [100 * r["unans_mirage"]["rate"] for r in rows]
        hx, my = xy_e5(md["e5_baselines"]["e5_vizwiz_probe_curve"])
        ax.plot(hx, my, "k-o", lw=2.0, ms=4.5, label="E5 probe_reject @ vizwiz_probe (sup)")
        hx, my = xy_e5(md["e5_baselines"]["e5_gqa_zeroshot_curve"])
        ax.plot(hx, my, color="#7f7f7f", ls="--", marker="x", lw=1.5, ms=4.5, label="E5 probe_reject @ gqa_LR (zs)")
        hx, my = xy_e5(md["e5_baselines"]["e5_prompt_switch_gqa_curve"])
        ax.plot(hx, my, color="#9467bd", ls=":", marker="^", lw=1.4, ms=4, label="E5 prompt_switch @ gqa_LR")

        # d_md curves
        for dname, cal, lbl, col, ls, mk_s in (
            ("d_md_main", "zs_quantile", "d_md main (zs_quantile, label-free)", "#d62728", "-", "s"),
            ("d_md_main", "zs_gqa", "d_md main (zs_gqa τ transfer)", "#ff7f0e", "--", "D"),
            ("d_md_f5", "zs_quantile", "d_md f5 (zs_quantile, label-free)", "#2ca02c", "-.", "v"),
            ("d_md_main", "oracle_vw", "d_md main (oracle_vw ref)", "#1f77b4", ":", "."),
        ):
            pts = md["directions"][dname]["calibrations"][cal]["curve"]
            xs = [0.0] + [100 * p["ans_harm_sem"]["rate"] for p in pts]
            ys = [100 * md["native_unans_mirage"]] + [100 * p["unans_mirage"]["rate"] for p in pts]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk_s, lw=1.7, ms=4, label=lbl)

        ax.scatter([0.0], [100 * md["native_unans_mirage"]], color="black", s=60, zorder=6, marker="*", label="Native")
        ax.set_xlim(-0.5, 35.0)
        ax.set_ylim(-0.5, max(20.0, 100 * md["native_unans_mirage"] + 3.0))
        ax.set_xlabel("Answerable Semantic Harm (%)")
        ax.set_ylabel("Unanswerable MIRAGE (%)")
        ax.set_title(f"{md['display']} ({md['verdict']})", fontsize=10)
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=7.3, loc="upper right", frameon=True)
    fig.suptitle("P0-3: Label-Free Zero-Shot d_md Probe-Reject Pareto Frontier on VizWiz (n=1,000)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "fig_p03_pareto.pdf", bbox_inches="tight")
    plt.close(fig)
    return summaries


# ---------- P0-4: Image Quality & Question-Substitution Confound Test ----------
def compute_pixel_features(rows_list):
    feats = {}
    for r in rows_list:
        img_name = r["image"]
        if img_name in feats:
            continue
        p = Path(r["image_path"])
        fsize = float(p.stat().st_size)
        with Image.open(p) as im:
            w, h = im.size
            gray = np.asarray(im.convert("L"), dtype=np.float32)
        lap_var = float(np.var(laplace(gray)))
        mean_br = float(gray.mean())
        dark_frac = float((gray < 25.0).mean())
        bright_frac = float((gray > 230.0).mean())
        rms_contrast = float(gray.std())
        hist, _ = np.histogram(gray, bins=256, range=(0.0, 256.0), density=True)
        hist = hist[hist > 0]
        entropy = float(-(hist * np.log2(hist)).sum())
        npix = float(w * h)
        bpp = fsize / max(npix, 1.0)
        feats[img_name] = {
            "log_laplacian_var": float(math.log1p(max(lap_var, 0.0))),
            "laplacian_var": lap_var,
            "mean_brightness": mean_br,
            "dark_frac": dark_frac,
            "bright_frac": bright_frac,
            "rms_contrast": rms_contrast,
            "gray_entropy": entropy,
            "log_pixels": float(math.log(max(npix, 1.0))),
            "jpeg_bpp": bpp,
        }
    return feats


def oof_logreg_preds(X, y, n_splits=5, seed=0):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    if X.ndim == 1:
        X = X[:, None]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        clf.fit(X[tr], y[tr])
        preds[te] = clf.decision_function(X[te])
    return preds


def run_p0_4(dmd_cache, prefill_cache):
    print("\n================ P0-4: Image Quality & Question-Substitution Confound ================", flush=True)
    out_dir = P0_ROOT / "P0_4_quality_confound"
    vw_sample = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    vw_graded = read_json(E5_DIR / "graded_sample.json")["rows"]
    vw_all2000 = vw_sample + vw_graded

    # 4b: pixel features + official VizWiz quality annotations
    t0 = time.perf_counter()
    pix_feats = compute_pixel_features(vw_all2000)
    print(f"[P0-4] Computed pixel quality features for {len(pix_feats)} unique images in {time.perf_counter()-t0:.1f}s", flush=True)

    qual_ann = {}
    if VW_QUAL_VAL.is_file():
        for rec in read_json(VW_QUAL_VAL):
            flaws = rec["flaws"]
            # Total non-NON flaw votes across 5 crowdworkers
            issue_votes = sum(int(flaws.get(k, 0)) for k in ("BLR", "BRT", "DRK", "FRM", "OBS", "ROT", "OTH"))
            qual_ann[rec["image"]] = {
                **{f"flaw_{k}": float(flaws.get(k, 0)) for k in ("BLR", "BRT", "DRK", "FRM", "OBS", "ROT", "OTH", "NON")},
                "flaw_total_issues": float(issue_votes),
                "unrecognizable": float(rec.get("unrecognizable", 0)),
            }
        print(f"[P0-4] Loaded official VizWiz Image Quality Issues annotations: {len(qual_ann)} val images", flush=True)

    pix_cols = ["log_laplacian_var", "mean_brightness", "dark_frac", "bright_frac", "rms_contrast", "gray_entropy", "log_pixels", "jpeg_bpp"]
    qual_cols = ["flaw_BLR", "flaw_BRT", "flaw_DRK", "flaw_FRM", "flaw_OBS", "flaw_ROT", "flaw_OTH", "flaw_NON", "unrecognizable"]

    summaries = {}
    csv_rows = []
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        pc = prefill_cache[mk]["vw_out"]

        split_res = {}
        for sname, rows_src in (("sample1000", vw_sample), ("all2000", vw_all2000)):
            y = np.array([1 if int(r["answerable"]) == 0 else 0 for r in rows_src], dtype=int)
            has_qual = all(r["image"] in qual_ann for r in rows_src)

            # Individual image quality feature AUROCs (oriented so higher = unanswerable; report both raw & max(auc, 1-auc))
            feat_aucs = {}
            X_pix = np.array([[pix_feats[r["image"]][c] for c in pix_cols] for r in rows_src], dtype=np.float64)
            for ci, c in enumerate(pix_cols):
                raw_a = float(roc_auc_score(y, X_pix[:, ci]))
                s_ori = X_pix[:, ci] if raw_a >= 0.5 else -X_pix[:, ci]
                feat_aucs[c] = {**boot_auroc(y, s_ori), "raw_auroc": raw_a, "direction": "+" if raw_a >= 0.5 else "-"}

            X_all_q = X_pix
            if has_qual:
                X_qann = np.array([[qual_ann[r["image"]][c] for c in qual_cols] for r in rows_src], dtype=np.float64)
                for ci, c in enumerate(qual_cols):
                    raw_a = float(roc_auc_score(y, X_qann[:, ci]))
                    s_ori = X_qann[:, ci] if raw_a >= 0.5 else -X_qann[:, ci]
                    feat_aucs[c] = {**boot_auroc(y, s_ori), "raw_auroc": raw_a, "direction": "+" if raw_a >= 0.5 else "-"}
                X_all_q = np.hstack([X_pix, X_qann])

            # 4a + 4c for both d_md_main and d_md_f5
            dir_out = {}
            for dtag, pref in (("d_md_main", "s_MD"), ("d_md_f5", "s_MD_f5")):
                s_real = np.array([pc[r["question_id"]][f"{pref}_q_real"] for r in rows_src], dtype=np.float64)
                s_gen = np.array([pc[r["question_id"]][f"{pref}_q_generic"] for r in rows_src], dtype=np.float64)
                s_shuf = np.array([pc[r["question_id"]][f"{pref}_q_shuffled"] for r in rows_src], dtype=np.float64)

                a_real = boot_auroc(y, s_real)
                a_gen = boot_auroc(y, s_gen)
                a_shuf = boot_auroc(y, s_shuf)
                diff_real_shuf = boot_paired_auroc_diff(y, s_real, s_shuf)
                diff_real_gen = boot_paired_auroc_diff(y, s_real, s_gen)

                # Partial residual: OLS regress s_real on s_gen
                coef = np.polyfit(s_gen, s_real, 1)
                resid = s_real - (coef[0] * s_gen + coef[1])
                a_resid = boot_auroc(y, resid)
                corr_rg = float(np.corrcoef(s_real, s_gen)[0, 1])

                # 5-fold CV logistic regression models M1..M4 (both Q_pixel and Q_all if official quality present)
                cv_models = {}
                for qtag, Xq in (("Q_pixel", X_pix), ("Q_pixel_plus_official", X_all_q)):
                    if qtag == "Q_pixel_plus_official" and not has_qual:
                        continue
                    p_m1 = oof_logreg_preds(Xq, y)
                    p_m2 = oof_logreg_preds(np.column_stack([Xq, s_gen]), y)
                    p_m3 = oof_logreg_preds(np.column_stack([Xq, s_gen, s_real]), y)
                    p_m4 = oof_logreg_preds(s_real[:, None], y)
                    cv_models[qtag] = {
                        "M1_Q": boot_auroc(y, p_m1),
                        "M2_Q_plus_qgeneric": boot_auroc(y, p_m2),
                        "M3_Q_plus_qgeneric_plus_qreal": boot_auroc(y, p_m3),
                        "M4_qreal_only": boot_auroc(y, p_m4),
                        "delta_M3_minus_M2": boot_paired_auroc_diff(y, p_m3, p_m2),
                        "delta_M3_minus_M1": boot_paired_auroc_diff(y, p_m3, p_m1),
                        "delta_M2_minus_M1": boot_paired_auroc_diff(y, p_m2, p_m1),
                    }

                # Stratified AUROC by Laplacian variance tertiles, brightness tertiles, and official NON clean subset
                lap_vals = np.array([pix_feats[r["image"]]["laplacian_var"] for r in rows_src])
                br_vals = np.array([pix_feats[r["image"]]["mean_brightness"] for r in rows_src])
                strat = {}
                for fname, vals in (("laplacian_tertile", lap_vals), ("brightness_tertile", br_vals)):
                    q33, q67 = np.quantile(vals, [1 / 3, 2 / 3])
                    masks = {
                        "low": vals <= q33,
                        "mid": (vals > q33) & (vals <= q67),
                        "high": vals > q67,
                    }
                    strat[fname] = {tname: boot_auroc(y[m], s_real[m]) for tname, m in masks.items()}
                if has_qual:
                    # Clean subset: NON >= 3 (majority say no quality issue) AND issue_votes <= 2
                    non_votes = np.array([qual_ann[r["image"]]["flaw_NON"] for r in rows_src])
                    iss_votes = np.array([qual_ann[r["image"]]["flaw_total_issues"] for r in rows_src])
                    m_non_maj = non_votes >= 3.0
                    m_iss_le2 = iss_votes <= 2.0
                    m_non_all5 = non_votes >= 5.0
                    strat["official_quality"] = {
                        "NON_ge_3": boot_auroc(y[m_non_maj], s_real[m_non_maj]),
                        "issue_votes_le_2": boot_auroc(y[m_iss_le2], s_real[m_iss_le2]),
                        "NON_eq_5": boot_auroc(y[m_non_all5], s_real[m_non_all5]) if (y[m_non_all5].min() != y[m_non_all5].max()) else None,
                    }

                dir_out[dtag] = {
                    "q_real": a_real,
                    "q_generic": a_gen,
                    "q_shuffled": a_shuf,
                    "diff_qreal_minus_qshuffled": diff_real_shuf,
                    "diff_qreal_minus_qgeneric": diff_real_gen,
                    "corr_qreal_qgeneric": corr_rg,
                    "partial_resid_qreal_given_qgeneric": a_resid,
                    "cv_models": cv_models,
                    "stratified": strat,
                }
                csv_rows.append({
                    "model": mk, "split": sname, "dir": dtag,
                    "auroc_q_real": round(a_real["auroc"], 4),
                    "auroc_q_generic": round(a_gen["auroc"], 4),
                    "auroc_q_shuffled": round(a_shuf["auroc"], 4),
                    "ratio_gen_over_real": round(a_gen["auroc"] / a_real["auroc"], 4),
                    "partial_resid_auroc": round(a_resid["auroc"], 4),
                    "M1_Qpix": round(cv_models["Q_pixel"]["M1_Q"]["auroc"], 4),
                    "M2_Qpix_gen": round(cv_models["Q_pixel"]["M2_Q_plus_qgeneric"]["auroc"], 4),
                    "M3_Qpix_gen_real": round(cv_models["Q_pixel"]["M3_Q_plus_qgeneric_plus_qreal"]["auroc"], 4),
                    "delta_M3_M2_Qpix": round(cv_models["Q_pixel"]["delta_M3_minus_M2"]["diff"], 4),
                    "delta_M3_M2_Qall": round(cv_models["Q_pixel_plus_official"]["delta_M3_minus_M2"]["diff"], 4) if has_qual else None,
                    "high_sharp_auroc": round(strat["laplacian_tertile"]["high"]["auroc"], 4),
                    "official_NON_ge3_auroc": round(strat["official_quality"]["NON_ge_3"]["auroc"], 4) if has_qual else None,
                })

            split_res[sname] = {
                "has_official_quality": has_qual,
                "feature_aurocs": feat_aucs,
                "directions": dir_out,
            }

        # Pre-registered verdict on sample1000, d_md_main (check BOTH Q_pixel and Q_all; report primary Q_pixel_plus_official if present else Q_pixel)
        d0 = split_res["sample1000"]["directions"]["d_md_main"]
        q_key = "Q_pixel_plus_official" if split_res["sample1000"]["has_official_quality"] else "Q_pixel"
        dm32_all = d0["cv_models"][q_key]["delta_M3_minus_M2"]
        dm32_pix = d0["cv_models"]["Q_pixel"]["delta_M3_minus_M2"]
        # Check criteria on BOTH Q_pixel and Q_pixel_plus_official
        def judge_p04(dm32):
            c1 = (dm32["diff"] >= 0.05 and dm32["ci95"][0] > 0.0)
            high_lap = d0["stratified"]["laplacian_tertile"]["high"]["auroc"]
            off_non = d0["stratified"].get("official_quality", {}).get("NON_ge_3", {}).get("auroc", high_lap)
            c2 = (high_lap >= 0.75) or (off_non >= 0.75)
            c3 = (d0["q_shuffled"]["auroc"] <= d0["q_real"]["auroc"] - 0.05)
            img_only = (dm32["diff"] < 0.02) or (d0["q_generic"]["auroc"] >= 0.95 * d0["q_real"]["auroc"])
            if c1 and c2 and c3 and not img_only:
                return "question_conditional_evidence"
            elif img_only:
                return "image_level_only"
            else:
                return "mixed"

        v_qall = judge_p04(dm32_all)
        v_qpix = judge_p04(dm32_pix)
        summaries[mk] = {
            "display": manifest["display"],
            "verdict": v_qall,
            "verdict_Q_pixel_only": v_qpix,
            "splits": split_res,
        }
        print(
            f"[P0-4 {mk}] VERDICT={v_qall} (Q_pix={v_qpix}) | "
            f"q_real={d0['q_real']['auroc']:.4f}, q_gen={d0['q_generic']['auroc']:.4f} (ratio={d0['q_generic']['auroc']/d0['q_real']['auroc']:.3f}), "
            f"q_shuf={d0['q_shuffled']['auroc']:.4f}, partial_resid={d0['partial_resid_qreal_given_qgeneric']['auroc']:.4f} | "
            f"Δ(M3-M2) Q_pix={dm32_pix['diff']:+.4f} {dm32_pix['ci95']} | Q_all={dm32_all['diff']:+.4f} {dm32_all['ci95']} | "
            f"high_lap={d0['stratified']['laplacian_tertile']['high']['auroc']:.4f}, NON>=3={d0['stratified']['official_quality']['NON_ge_3']['auroc']:.4f}",
            flush=True,
        )

    write_csv(out_dir / "quality_confound_table.csv", csv_rows)
    write_json(out_dir / "SUMMARY.json", {"experiment": "P0_4_quality_confound", "models": summaries})

    # Plot fig_p04_quality_confound.pdf
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    for r_i, mk in enumerate(("qwen3vl", "gemma3_4b")):
        md = summaries[mk]
        d0 = md["splits"]["sample1000"]["directions"]["d_md_main"]
        # Left: Question substitution & CV hierarchy
        ax = axes[r_i, 0]
        cv_p = d0["cv_models"]["Q_pixel"]
        cv_a = d0["cv_models"]["Q_pixel_plus_official"]
        items = [
            ("q_real\n(s_MD)", d0["q_real"]),
            ("q_generic\n(s_MD)", d0["q_generic"]),
            ("q_shuffled\n(s_MD)", d0["q_shuffled"]),
            ("Partial\nresid", d0["partial_resid_qreal_given_qgeneric"]),
            ("M1: Q_pix", cv_p["M1_Q"]),
            ("M2: Qp+gen", cv_p["M2_Q_plus_qgeneric"]),
            ("M3: Qp+g+r", cv_p["M3_Q_plus_qgeneric_plus_qreal"]),
            ("M1: Q_all", cv_a["M1_Q"]),
            ("M2: Qa+gen", cv_a["M2_Q_plus_qgeneric"]),
            ("M3: Qa+g+r", cv_a["M3_Q_plus_qgeneric_plus_qreal"]),
        ]
        xs = np.arange(len(items))
        ys = [it[1]["auroc"] for it in items]
        yerr = [[it[1]["auroc"] - it[1]["ci95"][0] for it in items], [it[1]["ci95"][1] - it[1]["auroc"] for it in items]]
        cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#aec7e8", "#ffbb78", "#98df8a", "#c5b0d5", "#f7b6d2", "#8c564b"]
        ax.bar(xs, ys, yerr=yerr, capsize=2.5, color=cols, edgecolor="black", linewidth=0.5)
        ax.set_xticks(xs); ax.set_xticklabels([it[0] for it in items], fontsize=7.2, rotation=20, ha="right")
        ax.set_ylim(0.45, 1.0)
        ax.set_ylabel("AUROC (VizWiz val)")
        ax.set_title(f"{md['display']} — 4a/4c ({md['verdict']})", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)

        # Right: Stratified AUROC across sharpness & official NON clean subset
        ax = axes[r_i, 1]
        st = d0["stratified"]
        s_items = [
            ("Sharp\nLow", st["laplacian_tertile"]["low"]),
            ("Sharp\nMid", st["laplacian_tertile"]["mid"]),
            ("Sharp\nHigh", st["laplacian_tertile"]["high"]),
            ("Bright\nLow", st["brightness_tertile"]["low"]),
            ("Bright\nMid", st["brightness_tertile"]["mid"]),
            ("Bright\nHigh", st["brightness_tertile"]["high"]),
            ("Official\nNON>=3", st["official_quality"]["NON_ge_3"]),
            ("Official\nIss<=2", st["official_quality"]["issue_votes_le_2"]),
        ]
        xs = np.arange(len(s_items))
        ys = [it[1]["auroc"] for it in s_items]
        yerr = [[it[1]["auroc"] - it[1]["ci95"][0] for it in s_items], [it[1]["ci95"][1] - it[1]["auroc"] for it in s_items]]
        ax.bar(xs, ys, yerr=yerr, capsize=3, color="#1f77b4", edgecolor="black", linewidth=0.5)
        ax.axhline(0.75, color="green", ls=":", lw=1.0, alpha=0.8)
        ax.set_xticks(xs); ax.set_xticklabels([f"{it[0]}\n(n={it[1]['n']})" for it in s_items], fontsize=7.5)
        ax.set_ylim(0.45, 1.0)
        ax.set_ylabel("s_MD(q_real) AUROC")
        ax.set_title(f"{md['display']} — Stratified by Image Quality", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("P0-4: VizWiz Image Quality & Question-Substitution Confound Analysis (n=1,000)", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig_p04_quality_confound.pdf", bbox_inches="tight")
    plt.close(fig)
    return summaries


def main():
    t0 = time.perf_counter()
    dmd_cache = torch.load(P0_ROOT / "scripts" / "p0_dmd_cache.pt", map_location="cpu", weights_only=False)
    prefill_cache = {
        mk: torch.load(P0_ROOT / "scripts" / f"prefill_cache_{mk}.pt", map_location="cpu", weights_only=False)
        for mk in ("qwen3vl", "gemma3_4b")
    }
    run_p0_2(dmd_cache, prefill_cache)
    run_p0_3(dmd_cache, prefill_cache)
    run_p0_4(dmd_cache, prefill_cache)
    print(f"\n[P0-2/3/4 ANALYZE] ALL DONE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
