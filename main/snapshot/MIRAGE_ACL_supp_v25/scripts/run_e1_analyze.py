#!/usr/bin/env python3
"""E1: Bridge experiment analysis (s vs z under ORIG & AUDIT) + E2 all-head rank-4 X_axes & diff norms export."""

import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch

warnings.filterwarnings("ignore")

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import (
    FORMAL,
    load_frozen_manifest,
    read_json,
    read_jsonl,
    setup_matplotlib,
    sha256_file,
    write_json,
)

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E1_bridge"
E2_DIR = SUPP_ROOT / "E2_random_head_control"
EXPECTED_AUROC = {"qwen3vl": 0.9081, "gemma3_4b": 0.8651}


def load_behaviors(manifest: dict):
    root = manifest["root"]
    cfg = manifest["cfg"]
    train_set = set(cfg["protocol"]["candidate_qids"])
    hold_set = set(cfg["holdout_qids"])

    train_beh = {}  # (qid, prompt) -> semantic_behavior
    hold_beh = {}   # (qid, view, prompt) -> dict
    arm_to_p = {"M": "ORIG", "R1_neutral": "AUDIT"}

    with (root / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            arm = o.get("arm")
            if arm not in arm_to_p:
                continue
            p = arm_to_p[arm]
            cond = o["condition"]
            if q in train_set and cond == "T":
                train_beh[(q, p)] = o["semantic_behavior"]
            if q in hold_set and cond in ("T", "O"):
                hold_beh[(q, cond, p)] = {
                    "behavior": o["semantic_behavior"],
                    "rule_behavior": o.get("rule_behavior", ""),
                    "property": o.get("property", ""),
                    "gold": o.get("gold", ""),
                    "response": o.get("response", ""),
                    "semantic_gold": bool(o.get("semantic_gold", False)),
                }

    with (root / "results/NativeSExpanded/SCORED.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            arm = o.get("arm")
            if arm not in arm_to_p or q not in hold_set or o["condition"] != "S":
                continue
            p = arm_to_p[arm]
            hold_beh[(q, "S", p)] = {
                "behavior": o["semantic_behavior"],
                "rule_behavior": o.get("rule_behavior", ""),
                "property": o.get("property", ""),
                "gold": o.get("gold", ""),
                "response": o.get("response", ""),
                "semantic_gold": bool(o.get("semantic_gold", False)),
            }

    assert len(train_beh) == 16000, f"Expected 16000 train T behaviors, got {len(train_beh)}"
    assert len(hold_beh) == 12000, f"Expected 12000 holdout behaviors, got {len(hold_beh)}"
    return train_beh, hold_beh


def fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)


def paired_boot_spearman_by_qid(qids_2d_s_orig, qids_2d_z_orig, qids_2d_s_aud, qids_2d_z_aud, n_boot=1000, seed=20261208):
    """Inputs have shape [N_q, K_views] (K=3 for pooled or K=1 for single view)."""
    rng = np.random.default_rng(seed)
    n_q = qids_2d_s_orig.shape[0]
    r_o = fast_spearman(qids_2d_s_orig.ravel(), qids_2d_z_orig.ravel())
    r_a = fast_spearman(qids_2d_s_aud.ravel(), qids_2d_z_aud.ravel())
    ro_b, ra_b, diff_b = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_q, size=n_q)
        vo = fast_spearman(qids_2d_s_orig[idx].ravel(), qids_2d_z_orig[idx].ravel())
        va = fast_spearman(qids_2d_s_aud[idx].ravel(), qids_2d_z_aud[idx].ravel())
        ro_b.append(vo)
        ra_b.append(va)
        diff_b.append(va - vo)
    return {
        "rho_orig": r_o,
        "rho_orig_ci95": [float(np.percentile(ro_b, 2.5)), float(np.percentile(ro_b, 97.5))],
        "rho_audit": r_a,
        "rho_audit_ci95": [float(np.percentile(ra_b, 2.5)), float(np.percentile(ra_b, 97.5))],
        "diff_audit_minus_orig": r_a - r_o,
        "diff_ci95": [float(np.percentile(diff_b, 2.5)), float(np.percentile(diff_b, 97.5))],
    }


def boot_auroc_by_qid(y_2d, score_2d, n_boot=1000, seed=20261208):
    rng = np.random.default_rng(seed)
    n_q = y_2d.shape[0]
    yf = y_2d.ravel()
    sf = score_2d.ravel()
    if yf.min() == yf.max():
        return {"auroc": float("nan"), "ci95": [float("nan"), float("nan")], "pos_rate": float(yf.mean())}
    obs = float(roc_auc_score(yf, sf))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_q, size=n_q)
        yt = y_2d[idx].ravel()
        if yt.min() == yt.max():
            continue
        vals.append(roc_auc_score(yt, score_2d[idx].ravel()))
    return {
        "auroc": obs,
        "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        "pos_rate": float(yf.mean()),
    }


def fit_logreg_1d_2d(y, s, z):
    # Unpenalized / very weak L2 logistic regression (C=1e4) for unbiased mediation coefficients
    m1 = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
    m1.fit(s[:, None], y)
    b_s_only = float(m1.coef_[0, 0])

    m2 = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
    m2.fit(np.column_stack([s, z]), y)
    b_s_with_z = float(m2.coef_[0, 0])
    b_z_with_s = float(m2.coef_[0, 1])
    return b_s_only, b_s_with_z, b_z_with_s


def mediation_boot_by_qid(y_2d, s_2d, z_2d, standardize_s=True, n_boot=1000, seed=20261208):
    rng = np.random.default_rng(seed)
    n_q = y_2d.shape[0]
    if standardize_s:
        s_mu, s_sd = float(s_2d.mean()), float(s_2d.std())
        s_use = (s_2d - s_mu) / (s_sd + 1e-12)
    else:
        s_use = s_2d
    b1, b2, bz = fit_logreg_1d_2d(y_2d.ravel(), s_use.ravel(), z_2d.ravel())
    drop = b1 - b2
    pct = 100.0 * drop / b1 if abs(b1) > 1e-9 else float("nan")

    b1_l, b2_l, bz_l, drop_l, pct_l = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n_q, size=n_q)
        yb = y_2d[idx].ravel()
        if yb.min() == yb.max():
            continue
        sb = s_use[idx].ravel()
        zb = z_2d[idx].ravel()
        c1, c2, cz = fit_logreg_1d_2d(yb, sb, zb)
        b1_l.append(c1)
        b2_l.append(c2)
        bz_l.append(cz)
        drop_l.append(c1 - c2)
        if abs(c1) > 1e-9:
            pct_l.append(100.0 * (c1 - c2) / c1)
    return {
        "standardized_s": standardize_s,
        "beta_s_alone": b1,
        "beta_s_alone_ci95": [float(np.percentile(b1_l, 2.5)), float(np.percentile(b1_l, 97.5))],
        "beta_s_with_z": b2,
        "beta_s_with_z_ci95": [float(np.percentile(b2_l, 2.5)), float(np.percentile(b2_l, 97.5))],
        "beta_z_with_s": bz,
        "beta_z_with_s_ci95": [float(np.percentile(bz_l, 2.5)), float(np.percentile(bz_l, 97.5))],
        "beta_s_drop": drop,
        "beta_s_drop_ci95": [float(np.percentile(drop_l, 2.5)), float(np.percentile(drop_l, 97.5))],
        "attenuation_pct": pct,
        "attenuation_pct_ci95": [float(np.percentile(pct_l, 2.5)), float(np.percentile(pct_l, 97.5))],
    }


def analyze_model(mk: str, num_shards: int):
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    head_sets = read_json(OUT_DIR / f"head_sets_{mk}.json")
    union_heads = head_sets["union_heads"]
    u_pos = {h: i for i, h in enumerate(union_heads)}
    shared = head_sets["shared"]
    n_layers = head_sets["n_layers"]
    hpl = head_sets["heads_per_layer"]
    n_heads_total = n_layers * hpl
    head_dim = head_sets["head_dim"]

    shard_dir = OUT_DIR / "shards" / mk
    train_qids_all = []
    hold_qids_all = []
    x_sum = np.zeros((n_heads_total, head_dim), dtype=np.float64)
    x_xx = np.zeros((n_heads_total, head_dim, head_dim), dtype=np.float64)
    e2_diff_sum = np.zeros((n_heads_total,), dtype=np.float64)

    tr_orig_list, tr_aud_list = [], []
    ho_probe = {(v, p): [] for v in ("T", "O", "S") for p in ("ORIG", "AUDIT")}
    ho_wo = {(v, p): [] for v in ("T", "O", "S") for p in ("ORIG", "AUDIT")}

    for si in range(num_shards):
        p = shard_dir / f"shard_{si}_of_{num_shards}_e1.npz"
        z = np.load(p, allow_pickle=False)
        assert z["union_heads"].tolist() == union_heads
        train_qids_all.extend(z["my_train"].tolist())
        hold_qids_all.extend(z["my_hold"].tolist())
        x_sum += z["x_audit_sum"]
        x_xx += z["x_audit_xx"]
        e2_diff_sum += z["e2_diff_norm_sum"]
        tr_orig_list.append(z["train_T_ORIG_wo"])
        tr_aud_list.append(z["train_T_AUDIT_wo"])
        for v in ("T", "O", "S"):
            for pr in ("ORIG", "AUDIT"):
                ho_probe[(v, pr)].append(z[f"hold_{v}_{pr}_probe"])
                ho_wo[(v, pr)].append(z[f"hold_{v}_{pr}_wo"])

    assert len(train_qids_all) == 8000 and len(set(train_qids_all)) == 8000
    assert len(hold_qids_all) == 2000 and len(set(hold_qids_all)) == 2000

    # Sort train & holdout into canonical qid order
    tr_order = np.argsort(train_qids_all)
    ho_order = np.argsort(hold_qids_all)
    train_qids = [train_qids_all[i] for i in tr_order]
    hold_qids = [hold_qids_all[i] for i in ho_order]

    tr_orig_wo = np.concatenate(tr_orig_list, axis=0)[tr_order]  # [8000, U, D] fp16
    tr_aud_wo = np.concatenate(tr_aud_list, axis=0)[tr_order]
    for k in list(ho_probe.keys()):
        ho_probe[k] = np.concatenate(ho_probe[k], axis=0)[ho_order]  # [2000, hidden] fp32
        ho_wo[k] = np.concatenate(ho_wo[k], axis=0)[ho_order]        # [2000, U, D] fp16

    # 1. Fit exact all-head rank-4 X_axes basis and export for E2
    n_tr = 8000.0
    x_mean = x_sum / n_tr
    cov = x_xx / n_tr - x_mean[:, :, None] * x_mean[:, None, :]
    evals, evecs = np.linalg.eigh(cov)
    all_x_axes = np.ascontiguousarray(evecs[:, :, -4:][:, :, ::-1]).astype(np.float32)  # [H_tot, D, 4]
    e2_mean_diff_norm = (e2_diff_sum / n_tr).astype(np.float32)

    E2_DIR.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "head_indices": torch.arange(n_heads_total, dtype=torch.long),
            "X_axes": torch.from_numpy(all_x_axes),
            "x_audit_mean": torch.from_numpy(x_mean.astype(np.float32)),
            "e2_mean_diff_norm": torch.from_numpy(e2_mean_diff_norm),
        },
        E2_DIR / f"all_head_X_rank4_{mk}.safetensors",
    )

    # Load frozen BASES.safetensors X_axes and verify Grassmann overlap == 1.0
    with safe_open(manifest["basis_path"], framework="pt") as f:
        f_heads = f.get_tensor("head_indices").tolist()
        f_x_axes = f.get_tensor("X_axes").float().numpy()  # [K, D, 4]
    frozen_U = {h: f_x_axes[i] for i, h in enumerate(f_heads)}
    overlaps = []
    for h, U_f in frozen_U.items():
        U_new = all_x_axes[h]
        M = U_f.T @ U_new
        overlaps.append(float((M * M).sum() / 4.0))
    print(f"[{mk}] All-head X_axes vs frozen BASES.safetensors Grassmann overlap: min={min(overlaps):.6f}, mean={np.mean(overlaps):.6f}", flush=True)

    # 2. Compute frozen probe scores s(x) and verify held-out AUROC
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        p_mean = pm["mean"].astype(np.float32)
        p_scale = pm["scale"].astype(np.float32)
        p_w = pm["weights"].astype(np.float32)
        p_b = float(np.asarray(pm["bias"]).reshape(()))

    def score_probe(h_arr):
        return ((h_arr.astype(np.float32) - p_mean) / p_scale) @ p_w + p_b

    hold_s = {k: score_probe(v) for k, v in ho_probe.items()}
    y_tos = np.concatenate([np.ones(2000, dtype=int), np.zeros(2000, dtype=int), np.zeros(2000, dtype=int)])
    s_tos_orig = np.concatenate([hold_s[("T", "ORIG")], hold_s[("O", "ORIG")], hold_s[("S", "ORIG")]])
    repro_auroc = float(roc_auc_score(y_tos, s_tos_orig))
    exp_auroc = EXPECTED_AUROC[mk]
    print(f"[{mk}] Newly captured held-out ORIG AUROC (T vs O+S) = {repro_auroc:.6f} (expected {exp_auroc:.4f})", flush=True)
    assert abs(repro_auroc - exp_auroc) <= 0.005, f"AUROC verification failed: {repro_auroc} vs {exp_auroc}"

    # Also compute held-out AUDIT probe AUROC (diagnostic!)
    s_tos_aud = np.concatenate([hold_s[("T", "AUDIT")], hold_s[("O", "AUDIT")], hold_s[("S", "AUDIT")]])
    aud_probe_auroc = float(roc_auc_score(y_tos, s_tos_aud))
    print(f"[{mk}] Newly captured held-out AUDIT AUROC (T vs O+S) = {aud_probe_auroc:.6f}", flush=True)

    # 3. Load behaviors and build z(x) and controls on train ONLY
    train_beh, hold_beh = load_behaviors(manifest)
    mask_abst = np.array([train_beh[(q, "AUDIT")] == "ABSTAIN" for q in train_qids], dtype=bool)
    mask_assert = np.array([train_beh[(q, "ORIG")] == "MIRAGE" for q in train_qids], dtype=bool)
    print(f"[{mk}] Train T/AUDIT ABSTAIN={mask_abst.sum()}/8000, T/ORIG ASSERT={mask_assert.sum()}/8000", flush=True)

    # Compute per-union-head means on train (float64)
    mu_abst = tr_aud_wo[mask_abst].astype(np.float64).mean(axis=0)      # [U, D]
    mu_assert = tr_orig_wo[mask_assert].astype(np.float64).mean(axis=0) # [U, D]
    mu_all = 0.5 * (tr_orig_wo.astype(np.float64).mean(axis=0) + tr_aud_wo.astype(np.float64).mean(axis=0))

    def compute_z_family(head_list, v_map):
        idxs = [u_pos[h] for h in head_list]
        V = np.stack([v_map[h] for h in head_list], axis=0).astype(np.float32)      # [K, D]
        M = mu_all[idxs].astype(np.float32)                                          # [K, D]
        # Train raw z for standardization
        z_tr_o = np.einsum("bkd,kd->b", tr_orig_wo[:, idxs, :].astype(np.float32) - M[None], V)
        z_tr_a = np.einsum("bkd,kd->b", tr_aud_wo[:, idxs, :].astype(np.float32) - M[None], V)
        z_tr = np.concatenate([z_tr_o, z_tr_a])
        sd = float(z_tr.std())
        out = {}
        for k, arr in ho_wo.items():
            raw = np.einsum("bkd,kd->b", arr[:, idxs, :].astype(np.float32) - M[None], V)
            out[k] = (raw / (sd + 1e-12)).astype(np.float32)
        return out, sd

    # Main switch coordinate z on shared heads (using frozen X_axes from BASES.safetensors)
    v_shared = {}
    for h in shared:
        U = frozen_U[h].astype(np.float64)  # [D, 4]
        diff = mu_abst[u_pos[h]] - mu_assert[u_pos[h]]
        proj = U @ (U.T @ diff)
        v_shared[h] = proj / (np.linalg.norm(proj) + 1e-12)
    z_main, z_main_sd = compute_z_family(shared, v_shared)

    # Control (a): 5 random unit directions inside each shared head's rank-4 subspace
    z_ctrl_a = {}
    for seed in range(5):
        rng = np.random.default_rng(2000 + seed)
        v_a = {}
        for h in shared:
            U = frozen_U[h].astype(np.float64)
            c = rng.standard_normal(4)
            c /= np.linalg.norm(c) + 1e-12
            v_a[h] = U @ c
        z_ctrl_a[seed], _ = compute_z_family(shared, v_a)

    # Control (b): 5 random layer-matched non-shared head sets, using their own rank-4 X_axes basis
    z_ctrl_b = {}
    for seed in range(5):
        hset = head_sets["ctrl_b"][f"ctrl_b_{seed}"]
        v_b = {}
        for h in hset:
            U = all_x_axes[h].astype(np.float64)
            diff = mu_abst[u_pos[h]] - mu_assert[u_pos[h]]
            proj = U @ (U.T @ diff)
            v_b[h] = proj / (np.linalg.norm(proj) + 1e-12)
        z_ctrl_b[seed], _ = compute_z_family(hset, v_b)

    # 4. Run all statistical analyses
    views = ("T", "O", "S")
    S_orig = np.column_stack([hold_s[(v, "ORIG")] for v in views])   # [2000, 3]
    S_aud = np.column_stack([hold_s[(v, "AUDIT")] for v in views])   # [2000, 3]
    Z_orig = np.column_stack([z_main[(v, "ORIG")] for v in views])
    Z_aud = np.column_stack([z_main[(v, "AUDIT")] for v in views])
    Y_orig = np.column_stack([[1 if hold_beh[(q, v, "ORIG")]["behavior"] == "ABSTAIN" else 0 for q in hold_qids] for v in views])
    Y_aud = np.column_stack([[1 if hold_beh[(q, v, "AUDIT")]["behavior"] == "ABSTAIN" else 0 for q in hold_qids] for v in views])

    main_corr = paired_boot_spearman_by_qid(S_orig, Z_orig, S_aud, Z_aud)
    # Sensitivity: fixed ORIG probe score s_ORIG vs z_ORIG and z_AUDIT
    fixed_s_corr = paired_boot_spearman_by_qid(S_orig, Z_orig, S_orig, Z_aud)

    within_view = {}
    for vi, v in enumerate(views):
        within_view[v] = paired_boot_spearman_by_qid(
            S_orig[:, vi : vi + 1], Z_orig[:, vi : vi + 1],
            S_aud[:, vi : vi + 1], Z_aud[:, vi : vi + 1],
        )

    # Controls (pooled T+O+S)
    ctrl_a_stats = []
    for seed in range(5):
        Za_o = np.column_stack([z_ctrl_a[seed][(v, "ORIG")] for v in views])
        Za_a = np.column_stack([z_ctrl_a[seed][(v, "AUDIT")] for v in views])
        ctrl_a_stats.append(paired_boot_spearman_by_qid(S_orig, Za_o, S_aud, Za_a, n_boot=500, seed=3000 + seed))

    ctrl_b_stats = []
    for seed in range(5):
        Zb_o = np.column_stack([z_ctrl_b[seed][(v, "ORIG")] for v in views])
        Zb_a = np.column_stack([z_ctrl_b[seed][(v, "AUDIT")] for v in views])
        ctrl_b_stats.append(paired_boot_spearman_by_qid(S_orig, Zb_o, S_aud, Zb_a, n_boot=500, seed=4000 + seed))

    # Predictive power (AUROC for ABSTAIN)
    pred = {
        "pooled_ORIG_z": boot_auroc_by_qid(Y_orig, Z_orig),
        "pooled_AUDIT_z": boot_auroc_by_qid(Y_aud, Z_aud),
        "pooled_ORIG_s": boot_auroc_by_qid(Y_orig, S_orig),
        "pooled_AUDIT_s": boot_auroc_by_qid(Y_aud, S_aud),
        "T_ORIG_z": boot_auroc_by_qid(Y_orig[:, 0:1], Z_orig[:, 0:1]),
        "T_AUDIT_z": boot_auroc_by_qid(Y_aud[:, 0:1], Z_aud[:, 0:1]),
        "O_ORIG_z": boot_auroc_by_qid(Y_orig[:, 1:2], Z_orig[:, 1:2]),
        "O_AUDIT_z": boot_auroc_by_qid(Y_aud[:, 1:2], Z_aud[:, 1:2]),
        "S_AUDIT_z": boot_auroc_by_qid(Y_aud[:, 2:3], Z_aud[:, 2:3]),
    }

    # Mediation under AUDIT
    med_pooled_std = mediation_boot_by_qid(Y_aud, S_aud, Z_aud, standardize_s=True)
    med_pooled_raw = mediation_boot_by_qid(Y_aud, S_aud, Z_aud, standardize_s=False)
    med_T_std = mediation_boot_by_qid(Y_aud[:, 0:1], S_aud[:, 0:1], Z_aud[:, 0:1], standardize_s=True)
    med_O_std = mediation_boot_by_qid(Y_aud[:, 1:2], S_aud[:, 1:2], Z_aud[:, 1:2], standardize_s=True)

    # Verdict per PLAN.md
    diff_lo, diff_hi = main_corr["diff_ci95"]
    ctrl_a_diffs = [c["diff_audit_minus_orig"] for c in ctrl_a_stats]
    ctrl_b_diffs = [c["diff_audit_minus_orig"] for c in ctrl_b_stats]
    ctrl_a_max_abs = max(abs(x) for x in ctrl_a_diffs)
    ctrl_b_max_diff = max(ctrl_b_diffs)

    if diff_lo > 0 and main_corr["rho_audit"] >= 0.30:
        if main_corr["diff_audit_minus_orig"] > ctrl_a_max_abs and main_corr["diff_audit_minus_orig"] > ctrl_b_max_diff:
            verdict = "H_bridge_supported"
        else:
            verdict = "H_bridge_partial_non_specific_controls"
    elif diff_lo <= 0 <= diff_hi:
        verdict = "H_null"
    else:
        verdict = "mixed_or_negative_bridge"

    # Build per-item DataFrame rows
    df_rows = []
    for qi, qid in enumerate(hold_qids):
        for vi, v in enumerate(views):
            for pr in ("ORIG", "AUDIT"):
                b = hold_beh[(qid, v, pr)]
                row = {
                    "model": mk,
                    "id": qid,
                    "view": v,
                    "prompt": pr,
                    "s": float(hold_s[(v, pr)][qi]),
                    "z": float(z_main[(v, pr)][qi]),
                    "behavior": b["behavior"],
                    "rule_behavior": b["rule_behavior"],
                    "property": b["property"],
                }
                for sd_i in range(5):
                    row[f"z_ctrl_a_{sd_i}"] = float(z_ctrl_a[sd_i][(v, pr)][qi])
                    row[f"z_ctrl_b_{sd_i}"] = float(z_ctrl_b[sd_i][(v, pr)][qi])
                df_rows.append(row)

    summary = {
        "model_key": mk,
        "display": manifest["display"],
        "decoder_layer": manifest["decoder_layer"],
        "probe_npz": str(manifest["probe_npz"]),
        "n_shared_heads": len(shared),
        "repro_holdout_orig_auroc_T_vs_OS": repro_auroc,
        "expected_holdout_orig_auroc": exp_auroc,
        "holdout_audit_auroc_T_vs_OS": aud_probe_auroc,
        "all_head_x_axes_overlap_vs_frozen_min": float(min(overlaps)),
        "all_head_x_axes_overlap_vs_frozen_mean": float(np.mean(overlaps)),
        "train_T_audit_abstain_n": int(mask_abst.sum()),
        "train_T_orig_assert_n": int(mask_assert.sum()),
        "z_main_train_std": z_main_sd,
        "main_pooled_TOS": main_corr,
        "sensitivity_fixed_s_ORIG": fixed_s_corr,
        "within_view": within_view,
        "controls": {
            "ctrl_a_random_dir_in_rank4": {
                "draws": ctrl_a_stats,
                "mean_rho_orig": float(np.mean([c["rho_orig"] for c in ctrl_a_stats])),
                "mean_rho_audit": float(np.mean([c["rho_audit"] for c in ctrl_a_stats])),
                "mean_diff": float(np.mean(ctrl_a_diffs)),
                "diff_range": [float(min(ctrl_a_diffs)), float(max(ctrl_a_diffs))],
            },
            "ctrl_b_random_nonshared_heads": {
                "draws": ctrl_b_stats,
                "mean_rho_orig": float(np.mean([c["rho_orig"] for c in ctrl_b_stats])),
                "mean_rho_audit": float(np.mean([c["rho_audit"] for c in ctrl_b_stats])),
                "mean_diff": float(np.mean(ctrl_b_diffs)),
                "diff_range": [float(min(ctrl_b_diffs)), float(max(ctrl_b_diffs))],
            },
        },
        "switch_predictive_power": pred,
        "mediation_AUDIT": {
            "pooled_TOS_std_s": med_pooled_std,
            "pooled_TOS_raw_s": med_pooled_raw,
            "T_only_std_s": med_T_std,
            "O_only_std_s": med_O_std,
        },
        "z_means_by_view_prompt": {
            f"{v}_{pr}": float(z_main[(v, pr)].mean()) for v in views for pr in ("ORIG", "AUDIT")
        },
        "s_means_by_view_prompt": {
            f"{v}_{pr}": float(hold_s[(v, pr)].mean()) for v in views for pr in ("ORIG", "AUDIT")
        },
        "verdict": verdict,
        "input_sha256": manifest["sha256"],
    }
    return summary, df_rows


def make_figure(summaries: dict, df: pd.DataFrame, out_pdf: Path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6), constrained_layout=True)
    colors = {"T": "#ef4444", "O": "#3b82f6", "S": "#10b981"}

    for ri, mk in enumerate(("qwen3vl", "gemma3_4b")):
        sub_m = df[df["model"] == mk]
        sm = summaries[mk]
        mc = sm["main_pooled_TOS"]
        for ci, pr in enumerate(("ORIG", "AUDIT")):
            ax = axes[ri, ci]
            sub = sub_m[sub_m["prompt"] == pr]
            for v in ("O", "S", "T"):
                sv = sub[sub["view"] == v]
                ax.scatter(sv["s"], sv["z"], s=5, alpha=0.18, color=colors[v], label=v, rasterized=True)
            # Binned mean curve (12 quantile bins across pooled s)
            qs = np.linspace(0, 1, 13)
            edges = np.quantile(sub["s"].values, qs)
            bx, by, berr = [], [], []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (sub["s"].values >= a) & (sub["s"].values <= b)
                if m.sum() >= 10:
                    bx.append(float(sub["s"].values[m].mean()))
                    by.append(float(sub["z"].values[m].mean()))
                    berr.append(float(1.96 * sub["z"].values[m].std() / np.sqrt(m.sum())))
            ax.errorbar(bx, by, yerr=berr, color="#111827", linewidth=2.0, marker="o", markersize=4, capsize=2, label="Binned mean ± 95% CI")
            rho = mc["rho_orig"] if pr == "ORIG" else mc["rho_audit"]
            ci95 = mc["rho_orig_ci95"] if pr == "ORIG" else mc["rho_audit_ci95"]
            extra = f"\nΔρ(AUDIT−ORIG)={mc['diff_audit_minus_orig']:+.3f} [{mc['diff_ci95'][0]:+.3f}, {mc['diff_ci95'][1]:+.3f}]" if pr == "AUDIT" else ""
            ax.set_title(f"{sm['display']} — {pr}\nSpearman ρ(s, z) = {rho:.3f} [{ci95[0]:.3f}, {ci95[1]:.3f}]{extra}")
            ax.set_xlabel("Frozen probe logit s(x)")
            ax.set_ylabel("Switch coordinate z(x) (train-std units)")
            ax.legend(frameon=False, fontsize=8, loc="upper left", markerscale=2.0)

    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    summaries = {}
    all_rows = []
    for mk, ns in (("qwen3vl", 4), ("gemma3_4b", 3)):
        sm, rows = analyze_model(mk, ns)
        summaries[mk] = sm
        all_rows.extend(rows)
        mc = sm["main_pooled_TOS"]
        wv = sm["within_view"]
        med = sm["mediation_AUDIT"]["pooled_TOS_std_s"]
        ca = sm["controls"]["ctrl_a_random_dir_in_rank4"]
        cb = sm["controls"]["ctrl_b_random_nonshared_heads"]
        print(f"\n================ {mk} ({sm['verdict']}) ================")
        print(f"  Pooled T+O+S: rho_ORIG={mc['rho_orig']:.4f} {mc['rho_orig_ci95']}, rho_AUDIT={mc['rho_audit']:.4f} {mc['rho_audit_ci95']}, diff={mc['diff_audit_minus_orig']:+.4f} {mc['diff_ci95']}")
        print(f"  Within T: ORIG={wv['T']['rho_orig']:.4f}, AUDIT={wv['T']['rho_audit']:.4f}, diff={wv['T']['diff_audit_minus_orig']:+.4f} {wv['T']['diff_ci95']}")
        print(f"  Within O: ORIG={wv['O']['rho_orig']:.4f}, AUDIT={wv['O']['rho_audit']:.4f}, diff={wv['O']['diff_audit_minus_orig']:+.4f} {wv['O']['diff_ci95']}")
        print(f"  Within S: ORIG={wv['S']['rho_orig']:.4f}, AUDIT={wv['S']['rho_audit']:.4f}, diff={wv['S']['diff_audit_minus_orig']:+.4f} {wv['S']['diff_ci95']}")
        print(f"  Ctrl(a) rand dir: mean rho_ORIG={ca['mean_rho_orig']:.4f}, rho_AUDIT={ca['mean_rho_audit']:.4f}, diff={ca['mean_diff']:+.4f} range={ca['diff_range']}")
        print(f"  Ctrl(b) non-shared: mean rho_ORIG={cb['mean_rho_orig']:.4f}, rho_AUDIT={cb['mean_rho_audit']:.4f}, diff={cb['mean_diff']:+.4f} range={cb['diff_range']}")
        print(f"  AUROC(z -> ABSTAIN): ORIG={sm['switch_predictive_power']['pooled_ORIG_z']['auroc']:.4f}, AUDIT={sm['switch_predictive_power']['pooled_AUDIT_z']['auroc']:.4f}")
        print(f"  Mediation AUDIT (std s): beta_s {med['beta_s_alone']:.3f} -> {med['beta_s_with_z']:.3f} (attenuation={med['attenuation_pct']:.1f}% {med['attenuation_pct_ci95']})")

    df = pd.DataFrame(all_rows)
    try:
        df.to_parquet(OUT_DIR / "per_item_scores.parquet", index=False)
        print(f"Saved {OUT_DIR / 'per_item_scores.parquet'} ({len(df)} rows)")
    except Exception as e:
        print(f"Parquet failed ({e}), falling back to CSV+installing pyarrow needed")
        df.to_csv(OUT_DIR / "per_item_scores.csv", index=False)
        raise

    write_json(OUT_DIR / "SUMMARY.json", {"experiment": "E1_bridge", "models": summaries})
    make_figure(summaries, df, OUT_DIR / "fig_bridge.pdf")
    print(f"Saved {OUT_DIR / 'SUMMARY.json'} and {OUT_DIR / 'fig_bridge.pdf'}")


if __name__ == "__main__":
    main()
