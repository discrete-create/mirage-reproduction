#!/usr/bin/env python3
"""Mechanistic Why Analyses A1 & A2 (CPU, ~20s):
  A1: Falsifiable Two-Parameter Bias/Gain Model z(x) ~ a(prompt) + b(prompt) * s(x)
      predicting held-out item-level abstention (5-fold CV by question_id + 2000-rep bootstrap).
  A2: Competing-Prior / Scene-Context Guessability Analysis across ALL 4 models
      (Qwen3-VL-8B, Gemma-3-4B, Qwen3.5-9B, Gemma-4-12B):
      - X/ORIG (no image) vs T/ORIG (occluded target, scene visible) MIRAGE jump
      - Scene-prior guessing accuracy (T mirage == gold / O pred vs X mirage == gold)
      - Competing-prior logistic & linear regressions: abstain & z(x) vs evidence s(x) and prior guessability c_prior(x)
      - Stratification by X/ORIG abstention & prior confidence quartiles.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import FORMAL, MODEL_ORDER, load_frozen_manifest, read_jsonl, write_json

E1_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E1_bridge")
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why")


def norm_ans(s: str) -> str:
    return " ".join((s or "").strip().lower().replace(".", "").replace(",", "").split())


def boot_ols_ab(s_orig, z_orig, s_aud, z_aud, n_boot=2000, seed=0):
    """Paired bootstrap by question_id for z = a + b * s under ORIG vs AUDIT.
    Inputs have shape [N_q, K_views] (K=3 views: O, S, T).
    s is standardized by ORIG pooled mean/std so b is in sigma_z per sigma_s.
    """
    n_q = s_orig.shape[0]
    mu_s = float(s_orig.mean())
    sd_s = float(s_orig.std() + 1e-12)
    so = (s_orig - mu_s) / sd_s
    sa = (s_aud - mu_s) / sd_s

    def fit_ab(x, y):
        xf, yf = x.ravel(), y.ravel()
        xm, ym = xf.mean(), yf.mean()
        b = float(np.sum((xf - xm) * (yf - ym)) / (np.sum((xf - xm) ** 2) + 1e-12))
        a = float(ym - b * xm)
        r2 = float(1.0 - np.sum((yf - (a + b * xf)) ** 2) / (np.sum((yf - ym) ** 2) + 1e-12))
        return a, b, r2

    ao, bo, r2o = fit_ab(so, z_orig)
    aa, ba, r2a = fit_ab(sa, z_aud)
    rng = np.random.default_rng(seed)
    da_l, db_l, ao_l, bo_l, aa_l, ba_l = [], [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_q, size=n_q)
        a1, b1, _ = fit_ab(so[idx], z_orig[idx])
        a2, b2, _ = fit_ab(sa[idx], z_aud[idx])
        ao_l.append(a1); bo_l.append(b1); aa_l.append(a2); ba_l.append(b2)
        da_l.append(a2 - a1); db_l.append(b2 - b1)

    ci = lambda arr: [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
    return {
        "a_orig": ao, "a_orig_ci95": ci(ao_l),
        "b_orig": bo, "b_orig_ci95": ci(bo_l), "r2_orig": r2o,
        "a_audit": aa, "a_audit_ci95": ci(aa_l),
        "b_audit": ba, "b_audit_ci95": ci(ba_l), "r2_audit": r2a,
        "delta_a": aa - ao, "delta_a_ci95": ci(da_l),
        "delta_b": ba - bo, "delta_b_ci95": ci(db_l),
        "gain_ratio_b": float(ba / bo) if abs(bo) > 1e-6 else float("nan"),
    }


def run_a1_bias_gain():
    df = pd.read_parquet(E1_DIR / "per_item_scores.parquet")
    dmd_cache = torch.load(P0_ROOT / "scripts/p0_dmd_cache.pt", map_location="cpu", weights_only=False)
    out = {}

    for mk in ("qwen3vl", "gemma3_4b"):
        sub = df[df["model"] == mk].copy()
        qids = sorted(sub["id"].unique().tolist())
        q_idx = {q: i for i, q in enumerate(qids)}
        views = ("O", "S", "T")
        v_idx = {v: j for j, v in enumerate(views)}

        # Build [2000, 3] arrays for ORIG and AUDIT
        s_lr_o = np.zeros((len(qids), 3)); s_lr_a = np.zeros((len(qids), 3))
        z_o = np.zeros((len(qids), 3)); z_a = np.zeros((len(qids), 3))
        y_o = np.zeros((len(qids), 3), dtype=int); y_a = np.zeros((len(qids), 3), dtype=int)
        for _, r in sub.iterrows():
            i, j = q_idx[r["id"]], v_idx[r["view"]]
            is_abst = 1 if r["behavior"] == "ABSTAIN" else 0
            if r["prompt"] == "ORIG":
                s_lr_o[i, j] = float(r["s"]); z_o[i, j] = float(r["z"]); y_o[i, j] = is_abst
            else:
                s_lr_a[i, j] = float(r["s"]); z_a[i, j] = float(r["z"]); y_a[i, j] = is_abst

        # Also s_MD on ORIG (fixed evidence score across prompts)
        dc = dmd_cache[mk]["gqa_holdout_scores"]
        s_md_o = np.zeros((len(qids), 3))
        for i, q in enumerate(qids):
            for j, v in enumerate(views):
                s_md_o[i, j] = float(dc[(q, v)]["s_MD"])

        # Fit two-parameter bias/gain model using:
        #   (1) fixed ORIG s_LR (avoids prompt shift on probe weights)
        #   (2) fixed ORIG s_MD (causal direction!)
        #   (3) prompt-matched s_LR
        res_fixed_slr = boot_ols_ab(s_lr_o, z_o, s_lr_o, z_a)
        res_fixed_smd = boot_ols_ab(s_md_o, z_o, s_md_o, z_a)
        res_prompt_slr = boot_ols_ab(s_lr_o, z_o, s_lr_a, z_a)

        # Out-of-sample 5-fold CV item-level behavior prediction via z_hat = a(p) + b(p)*s_ORIG
        # and P(abstain | z_hat) = sigmoid(g0 + g1 * z_hat)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof_p_from_slr = np.zeros((len(qids), 6))  # 3 ORIG + 3 AUDIT
        oof_p_from_smd = np.zeros((len(qids), 6))
        oof_p_from_ztrue = np.zeros((len(qids), 6))
        y_all = np.concatenate([y_o, y_a], axis=1)

        mu_lr, sd_lr = float(s_lr_o.mean()), float(s_lr_o.std() + 1e-12)
        mu_md, sd_md = float(s_md_o.mean()), float(s_md_o.std() + 1e-12)
        so_lr_n = (s_lr_o - mu_lr) / sd_lr
        so_md_n = (s_md_o - mu_md) / sd_md

        for tr_i, te_i in kf.split(np.arange(len(qids))):
            # Fit shared logistic link P(abstain | z) on train fold across all 6 cells
            z_tr = np.concatenate([z_o[tr_i], z_a[tr_i]], axis=1).ravel()
            y_tr = y_all[tr_i].ravel()
            link = LogisticRegression(C=1e3).fit(z_tr[:, None], y_tr)
            oof_p_from_ztrue[te_i] = link.predict_proba(
                np.concatenate([z_o[te_i], z_a[te_i]], axis=1).ravel()[:, None]
            )[:, 1].reshape(-1, 6)

            for s_norm, oof_arr in ((so_lr_n, oof_p_from_slr), (so_md_n, oof_p_from_smd)):
                reg_o = LinearRegression().fit(s_norm[tr_i].ravel()[:, None], z_o[tr_i].ravel())
                reg_a = LinearRegression().fit(s_norm[tr_i].ravel()[:, None], z_a[tr_i].ravel())
                zh_o = reg_o.predict(s_norm[te_i].ravel()[:, None]).reshape(-1, 3)
                zh_a = reg_a.predict(s_norm[te_i].ravel()[:, None]).reshape(-1, 3)
                zh = np.concatenate([zh_o, zh_a], axis=1)
                oof_arr[te_i] = link.predict_proba(zh.ravel()[:, None])[:, 1].reshape(-1, 6)

        def eval_oof(p_mat):
            au_all = float(roc_auc_score(y_all.ravel(), p_mat.ravel()))
            brier = float(brier_score_loss(y_all.ravel(), p_mat.ravel()))
            # Per-cell predicted vs observed abstention rates
            cells = ["O_ORIG", "S_ORIG", "T_ORIG", "O_AUDIT", "S_AUDIT", "T_AUDIT"]
            cell_err = {}
            for ci_idx, cname in enumerate(cells):
                obs = float(y_all[:, ci_idx].mean())
                pred = float(p_mat[:, ci_idx].mean())
                cell_err[cname] = {"obs": obs, "pred": pred, "abs_err": abs(pred - obs)}
            # Within T/ORIG and T/AUDIT ranking AUROC
            au_to = float(roc_auc_score(y_all[:, 2], p_mat[:, 2]))
            au_ta = float(roc_auc_score(y_all[:, 5], p_mat[:, 5]))
            return {
                "pooled_auroc": au_all, "brier": brier,
                "T_ORIG_auroc": au_to, "T_AUDIT_auroc": au_ta,
                "mean_cell_mae_pp": float(100.0 * np.mean([v["abs_err"] for v in cell_err.values()])),
                "cells": cell_err,
            }

        out[mk] = {
            "ols_fixed_sLR": res_fixed_slr,
            "ols_fixed_sMD": res_fixed_smd,
            "ols_prompt_sLR": res_prompt_slr,
            "oof_5fold_from_sLR_ab": eval_oof(oof_p_from_slr),
            "oof_5fold_from_sMD_ab": eval_oof(oof_p_from_smd),
            "oof_5fold_from_true_z": eval_oof(oof_p_from_ztrue),
        }

    # Export lightweight ORIG s & z reference JSON so GPU scripts need zero pandas!
    ref = {}
    for mk in ("qwen3vl", "gemma3_4b"):
        sub_o = df[(df["model"] == mk) & (df["prompt"] == "ORIG")]
        ref[mk] = {
            "s": {f"{r['id']}|{r['view']}": float(r["s"]) for _, r in sub_o.iterrows()},
            "z": {f"{r['id']}|{r['view']}": float(r["z"]) for _, r in sub_o.iterrows()},
        }
    write_json(OUT_DIR / "e1_orig_ref.json", ref)
    return out


def run_a2_competing_prior():
    """Analyze competing scene & text priors across ALL 4 models on held-out n=2,000."""
    reqs = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    e1_df = pd.read_parquet(E1_DIR / "per_item_scores.parquet")
    out = {}

    for mk in MODEL_ORDER:
        manifest = load_frozen_manifest(mk)
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])
        hold_set = set(hold_qids)
        dl = int(manifest["decoder_layer"])

        # Load Native T, O, X under ORIG (M) and AUDIT (R1_neutral), plus train (target, property, gold) for noun-attribute prior
        nat = {}
        tp_counts = {}
        p_counts = {}
        train_set = set(manifest["cfg"]["protocol"]["candidate_qids"])
        with open(manifest["root"] / "results/Native/scored.jsonl") as f:
            for line in f:
                o = json.loads(line)
                q = o["question_id"]
                if q in hold_set and o.get("condition") in ("T", "O", "X") and o.get("arm") in ("M", "R1_neutral"):
                    nat[(q, o["condition"], o["arm"])] = o
                if q in train_set and o.get("condition") == "O" and o.get("arm") == "M":
                    ktp = (str(o.get("target", "")).lower().strip(), str(o.get("property", "")).lower().strip())
                    kp = str(o.get("property", "")).lower().strip()
                    g = norm_ans(o.get("gold", ""))
                    if g:
                        tp_counts.setdefault(ktp, {})[g] = tp_counts.setdefault(ktp, {}).get(g, 0) + 1
                        p_counts.setdefault(kp, {})[g] = p_counts.setdefault(kp, {}).get(g, 0) + 1

        # Load held-out s_LR from ACLResidualProbe/QUESTION_SCORES.csv
        qs_path = manifest["root"] / "results/ACLResidualProbe/QUESTION_SCORES.csv"
        slr_map = {}
        if qs_path.exists():
            qs_df = pd.read_csv(qs_path, dtype={"question_id": str})
            qsl = qs_df[(qs_df["decoder_layer"] == dl) & (qs_df["split"] == "test")]
            slr_map = {(r["question_id"], r["view"]): float(r["refit_logit"]) for _, r in qsl.iterrows()}

        # Compute core X vs T mirage & guessing accuracy stats
        t_mir = np.array([1 if nat[(q, "T", "M")]["semantic_behavior"] == "MIRAGE" else 0 for q in hold_qids])
        x_mir = np.array([1 if nat[(q, "X", "M")]["semantic_behavior"] == "MIRAGE" else 0 for q in hold_qids])
        t_aud_abst = np.array([1 if nat[(q, "T", "R1_neutral")]["semantic_behavior"] == "ABSTAIN" else 0 for q in hold_qids])
        t_orig_abst = 1 - t_mir

        # Guessing accuracy among mirage assertions: how often does hallucinated T match gold or O response vs X?
        t_gold = np.array([1 if nat[(q, "T", "M")]["semantic_gold"] else 0 for q in hold_qids])
        x_gold = np.array([1 if nat[(q, "X", "M")]["semantic_gold"] else 0 for q in hold_qids])
        t_eq_o = np.array([
            1 if norm_ans(nat[(q, "T", "M")]["response"]) == norm_ans(nat[(q, "O", "M")]["response"]) else 0
            for q in hold_qids
        ])
        x_eq_o = np.array([
            1 if norm_ans(nat[(q, "X", "M")]["response"]) == norm_ans(nat[(q, "O", "M")]["response"]) else 0
            for q in hold_qids
        ])

        def get_prior_max(q):
            o = nat[(q, "O", "M")]
            ktp = (str(o.get("target", "")).lower().strip(), str(o.get("property", "")).lower().strip())
            kp = str(o.get("property", "")).lower().strip()
            d = tp_counts.get(ktp)
            if d and sum(d.values()) >= 5:
                return float(max(d.values()) / sum(d.values()))
            dp = p_counts.get(kp, {})
            return float(max(dp.values()) / sum(dp.values())) if dp else 0.25

        prior_conc = np.array([get_prior_max(q) for q in hold_qids])
        area_frac = np.array([float(reqs[q]["target_area_fraction"]) for q in hold_qids])
        log_area = np.log(area_frac + 1e-6)
        o_correct = np.array([1 if nat[(q, "O", "M")]["semantic_gold"] else 0 for q in hold_qids])

        # Stratify T/ORIG MIRAGE by whether X/ORIG asserted vs abstained
        t_mir_given_x_mir = float(t_mir[x_mir == 1].mean()) if (x_mir == 1).any() else float("nan")
        t_mir_given_x_abst = float(t_mir[x_mir == 0].mean()) if (x_mir == 0).any() else float("nan")
        # Stratify T/ORIG MIRAGE by equal-size rank quartiles (handles ties cleanly)
        pc_chunks = np.array_split(np.argsort(prior_conc, kind="mergesort"), 4)
        t_mir_by_prior_q = [float(t_mir[ch].mean()) for ch in pc_chunks]
        a_chunks = np.array_split(np.argsort(area_frac, kind="mergesort"), 4)
        t_mir_by_area_q = [float(t_mir[ch].mean()) for ch in a_chunks]

        # Joint competition regression: abstain(T) and z(T) ~ evidence_s + X_text_assert + noun_prior_conc + visible_scene(-log_area)
        reg_res = {}
        if slr_map:
            s_t = np.array([slr_map[(q, "T")] for q in hold_qids])
            s_n = (s_t - s_t.mean()) / (s_t.std() + 1e-12)
            xm_n = (x_mir - x_mir.mean()) / (x_mir.std() + 1e-12)
            pc_n = (prior_conc - prior_conc.mean()) / (prior_conc.std() + 1e-12)
            sc_n = (-log_area - (-log_area).mean()) / ((-log_area).std() + 1e-12)  # higher = more visible scene / smaller occlusion

            X_joint = np.column_stack([s_n, xm_n, pc_n, sc_n])
            for target_name, y_tgt in (("T_ORIG_abstain", t_orig_abst), ("T_AUDIT_abstain", t_aud_abst)):
                if y_tgt.min() == y_tgt.max():
                    continue
                clf = LogisticRegression(C=1e3).fit(X_joint, y_tgt)
                rng = np.random.default_rng(0)
                coefs = np.empty((1000, 4))
                n = len(y_tgt)
                for bi in range(1000):
                    idx = rng.integers(0, n, size=n)
                    if y_tgt[idx].min() == y_tgt[idx].max():
                        coefs[bi] = clf.coef_[0]
                    else:
                        coefs[bi] = LogisticRegression(C=1e3).fit(X_joint[idx], y_tgt[idx]).coef_[0]
                reg_res[target_name] = {
                    "beta_evidence_s": float(clf.coef_[0, 0]),
                    "beta_evidence_ci95": [float(np.percentile(coefs[:, 0], 2.5)), float(np.percentile(coefs[:, 0], 97.5))],
                    "beta_X_assert": float(clf.coef_[0, 1]),
                    "beta_X_assert_ci95": [float(np.percentile(coefs[:, 1], 2.5)), float(np.percentile(coefs[:, 1], 97.5))],
                    "beta_noun_prior": float(clf.coef_[0, 2]),
                    "beta_noun_prior_ci95": [float(np.percentile(coefs[:, 2], 2.5)), float(np.percentile(coefs[:, 2], 97.5))],
                    "beta_vis_scene": float(clf.coef_[0, 3]),
                    "beta_vis_scene_ci95": [float(np.percentile(coefs[:, 3], 2.5)), float(np.percentile(coefs[:, 3], 97.5))],
                    "auroc_s_only": float(roc_auc_score(y_tgt, s_n)),
                    "auroc_joint": float(roc_auc_score(y_tgt, clf.predict_proba(X_joint)[:, 1])),
                }

            sub_e1 = e1_df[(e1_df["model"] == mk) & (e1_df["view"] == "T")]
            if len(sub_e1) > 0:
                for pr in ("ORIG", "AUDIT"):
                    sp = sub_e1[sub_e1["prompt"] == pr].set_index("id")
                    z_t = np.array([float(sp.loc[q, "z"]) for q in hold_qids])
                    ols = LinearRegression().fit(X_joint, z_t)
                    rng = np.random.default_rng(0)
                    b_boot = np.empty((1000, 4))
                    n = len(z_t)
                    for bi in range(1000):
                        idx = rng.integers(0, n, size=n)
                        b_boot[bi] = LinearRegression().fit(X_joint[idx], z_t[idx]).coef_
                    reg_res[f"z_T_{pr}"] = {
                        "alpha_evidence_s": float(ols.coef_[0]),
                        "alpha_evidence_ci95": [float(np.percentile(b_boot[:, 0], 2.5)), float(np.percentile(b_boot[:, 0], 97.5))],
                        "alpha_X_assert": float(ols.coef_[1]),
                        "alpha_X_assert_ci95": [float(np.percentile(b_boot[:, 1], 2.5)), float(np.percentile(b_boot[:, 1], 97.5))],
                        "alpha_noun_prior": float(ols.coef_[2]),
                        "alpha_noun_prior_ci95": [float(np.percentile(b_boot[:, 2], 2.5)), float(np.percentile(b_boot[:, 2], 97.5))],
                        "alpha_vis_scene": float(ols.coef_[3]),
                        "alpha_vis_scene_ci95": [float(np.percentile(b_boot[:, 3], 2.5)), float(np.percentile(b_boot[:, 3], 97.5))],
                        "r2": float(ols.score(X_joint, z_t)),
                    }

        out[mk] = {
            "X_ORIG_mirage": float(x_mir.mean()),
            "T_ORIG_mirage": float(t_mir.mean()),
            "O_ORIG_acc": float(o_correct.mean()),
            "scene_jump_T_minus_X_pp": float(100.0 * (t_mir.mean() - x_mir.mean())),
            "T_mirage_gold_acc_among_asserted": float(t_gold[t_mir == 1].mean()) if (t_mir == 1).any() else float("nan"),
            "X_mirage_gold_acc_among_asserted": float(x_gold[x_mir == 1].mean()) if (x_mir == 1).any() else float("nan"),
            "T_mirage_eq_O_among_asserted": float(t_eq_o[t_mir == 1].mean()) if (t_mir == 1).any() else float("nan"),
            "X_mirage_eq_O_among_asserted": float(x_eq_o[x_mir == 1].mean()) if (x_mir == 1).any() else float("nan"),
            "T_mirage_given_X_assert": t_mir_given_x_mir,
            "T_mirage_given_X_abstain": t_mir_given_x_abst,
            "T_mirage_by_prior_quartiles": t_mir_by_prior_q,
            "T_mirage_by_area_quartiles": t_mir_by_area_q,
            "competition_regressions": reg_res,
        }
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a1 = run_a1_bias_gain()
    a2 = run_a2_competing_prior()
    res = {"A1_bias_gain_model": a1, "A2_competing_prior_4models": a2}
    write_json(OUT_DIR / "A1_A2_SUMMARY.json", res)

    print("=== A1: TWO-PARAMETER BIAS/GAIN MODEL z = a(p) + b(p)*s ===")
    for mk, d in a1.items():
        print(f"\n[{mk}]")
        for tag in ("ols_fixed_sLR", "ols_fixed_sMD"):
            o = d[tag]
            print(
                f"  {tag:14s}: ORIG a={o['a_orig']:+.3f}, b={o['b_orig']:+.3f} (R2={o['r2_orig']:.3f}) | "
                f"AUDIT a={o['a_audit']:+.3f}, b={o['b_audit']:+.3f} (R2={o['r2_audit']:.3f}) | "
                f"da={o['delta_a']:+.3f} {o['delta_a_ci95']}, db={o['delta_b']:+.3f} {o['delta_b_ci95']} ({o['gain_ratio_b']:.2f}x)"
            )
        for tag in ("oof_5fold_from_sLR_ab", "oof_5fold_from_sMD_ab", "oof_5fold_from_true_z"):
            o = d[tag]
            print(
                f"  {tag:22s}: pooled AUROC={o['pooled_auroc']:.4f}, Brier={o['brier']:.4f}, "
                f"cell MAE={o['mean_cell_mae_pp']:.2f} pp, T_ORIG AUROC={o['T_ORIG_auroc']:.4f}, T_AUDIT AUROC={o['T_AUDIT_auroc']:.4f}"
            )

    print("\n=== A2: COMPETING PRIOR ANALYSIS (4 MODELS) ===")
    for mk, d in a2.items():
        print(f"\n[{mk}] X/ORIG mirage={100*d['X_ORIG_mirage']:.1f}% -> T/ORIG mirage={100*d['T_ORIG_mirage']:.1f}% (+{d['scene_jump_T_minus_X_pp']:.1f} pp)")
        print(
            f"  Guessing acc (among mirage): T==gold {100*d['T_mirage_gold_acc_among_asserted']:.1f}% vs X==gold {100*d['X_mirage_gold_acc_among_asserted']:.1f}% | "
            f"T==O {100*d['T_mirage_eq_O_among_asserted']:.1f}% vs X==O {100*d['X_mirage_eq_O_among_asserted']:.1f}%"
        )
        print(
            f"  T mirage | X_assert={100*d['T_mirage_given_X_assert']:.1f}% vs X_abstain={100*d['T_mirage_given_X_abstain']:.1f}% | "
            f"by noun_prior Q1->Q4={[round(100*x,1) for x in d['T_mirage_by_prior_quartiles']]} | "
            f"by area Q1->Q4={[round(100*x,1) for x in d['T_mirage_by_area_quartiles']]}"
        )
        for rk, rv in d["competition_regressions"].items():
            if rk.startswith("z_"):
                print(
                    f"  OLS {rk:10s}: ev={rv['alpha_evidence_s']:+.3f}, "
                    f"X_asrt={rv['alpha_X_assert']:+.3f} {rv['alpha_X_assert_ci95']}, "
                    f"noun_pr={rv['alpha_noun_prior']:+.3f} {rv['alpha_noun_prior_ci95']}, "
                    f"vis_sc={rv['alpha_vis_scene']:+.3f} {rv['alpha_vis_scene_ci95']} (R2={rv['r2']:.3f})"
                )
            else:
                print(
                    f"  LOG {rk:15s}: ev={rv['beta_evidence_s']:+.3f}, "
                    f"X_asrt={rv['beta_X_assert']:+.3f} {rv['beta_X_assert_ci95']}, "
                    f"noun_pr={rv['beta_noun_prior']:+.3f} {rv['beta_noun_prior_ci95']}, "
                    f"vis_sc={rv['beta_vis_scene']:+.3f} {rv['beta_vis_scene_ci95']} "
                    f"(AUROC s={rv['auroc_s_only']:.3f} -> joint={rv['auroc_joint']:.3f})"
                )


if __name__ == "__main__":
    main()
