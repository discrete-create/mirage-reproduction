#!/usr/bin/env python3
"""P0-5 Analysis: Output-layer logit-margin rejection gate vs internal probes (s_LR, s_MD, f5, combo) on GQA held-out & VizWiz."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import load_frozen_manifest, read_json, read_jsonl, setup_matplotlib, write_csv, write_json

P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_DIR = P0_ROOT / "P0_5_logit_margin_gate"
E7_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E7_probe_generalization")
E5_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E5_vizwiz_pareto_graded")
VW_SUPP_DIR = Path("@ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")

N_BOOT = 2000
BOOT_SEED = 0
GQA_REPORT_RECALLS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
GQA_DENSE_RECALLS = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]
VW_QUANTILES = [q / 100.0 for q in range(5, 65, 5)]  # 5%..60%
VW_RECALLS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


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


def boot_rate(arr, n_boot=N_BOOT, seed=BOOT_SEED):
    x = np.asarray(arr, dtype=np.float64)
    obs = float(x.mean()) if len(x) else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return {"rate": obs, "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], "n": int(len(x))}


def interp_curve_metrics(harms, mirages, secondary_y=None, targets=(0.05, 0.10), max_harm=0.20):
    """Monotonic lower-envelope interpolation of MIRAGE(harm), normalized AUC20, and optional secondary metric (e.g. S harm) at target O harms."""
    if secondary_y is None:
        pairs = sorted(zip(harms, mirages), key=lambda x: (x[0], x[1]))
        xs, ys = [], []
        for h, m in pairs:
            if xs and abs(h - xs[-1]) < 1e-9:
                ys[-1] = min(ys[-1], m)
            else:
                xs.append(h)
                ys.append(m)
        xs = np.array(xs, dtype=np.float64)
        ys = np.array(ys, dtype=np.float64)
        at_t = {th: float(np.interp(th, xs, ys, left=ys[0], right=ys[-1])) for th in targets}
        grid = np.linspace(0.0, max_harm, 201)
        ygrid = np.interp(grid, xs, ys, left=ys[0], right=ys[-1])
        auc20 = float(np.trapezoid(ygrid, grid) / max_harm)
        return at_t, auc20, None
    else:
        pairs = sorted(zip(harms, mirages, secondary_y), key=lambda x: (x[0], x[1]))
        xs, ys, zs = [], [], []
        for h, m, z in pairs:
            if xs and abs(h - xs[-1]) < 1e-9:
                if m < ys[-1]:
                    ys[-1] = m
                    zs[-1] = z
            else:
                xs.append(h)
                ys.append(m)
                zs.append(z)
        xs = np.array(xs, dtype=np.float64)
        ys = np.array(ys, dtype=np.float64)
        zs = np.array(zs, dtype=np.float64)
        at_t = {th: float(np.interp(th, xs, ys, left=ys[0], right=ys[-1])) for th in targets}
        at_z = {th: float(np.interp(th, xs, zs, left=zs[0], right=zs[-1])) for th in targets}
        grid = np.linspace(0.0, max_harm, 201)
        ygrid = np.interp(grid, xs, ys, left=ys[0], right=ys[-1])
        auc20 = float(np.trapezoid(ygrid, grid) / max_harm)
        return at_t, auc20, at_z


def load_cal_internal_scores(mk: str, cal_qids, dmd_cache_mk, manifest):
    """Compute exact s_LR, s_MD, s_MD_f5 on GQA cal_qids (1,469 items x T/O/S) from E7 train shards."""
    ns = 4 if mk == "qwen3vl" else 3
    cdir = E7_DIR / "shards" / mk
    tr_sorted = sorted(manifest["cfg"]["protocol"]["candidate_qids"])
    q_order = []
    for si in range(ns):
        q_order.extend(tr_sorted[si::ns])
    q_to_pos = {q: i for i, q in enumerate(q_order)}
    cal_idx = np.array([q_to_pos[q] for q in cal_qids], dtype=int)

    def load_l(li, keys):
        parts = [np.load(cdir / f"s{si}" / f"L{li:02d}.npz", allow_pickle=False) for si in range(ns)]
        out = {}
        for k in keys:
            arr = np.concatenate([p[k] for p in parts], axis=0)[cal_idx].astype(np.float32)
            out[k] = np.nan_to_num(arr, posinf=65504.0, neginf=-65504.0)
        for p in parts:
            p.close()
        return out

    # s_LR at paper_layer
    paper_l = int(manifest["decoder_layer"])
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        fp_mu = pm["mean"].astype(np.float32)
        fp_sd = pm["scale"].astype(np.float32)
        fp_w = pm["weights"].astype(np.float32)
        fp_b = float(np.asarray(pm["bias"]).reshape(()))
    dp = load_l(paper_l, ["tr_T_ORIG", "tr_O_ORIG", "tr_S_ORIG"])
    def lr_sc(X):
        return (((X - fp_mu) / fp_sd) @ fp_w + fp_b).astype(np.float64)

    # s_MD at main_layer
    main_l = int(dmd_cache_mk["main_layer"])
    d_md = dmd_cache_mk["d_md_main"].numpy().astype(np.float32)
    dm = load_l(main_l, ["tr_T_ORIG", "tr_O_ORIG", "tr_S_ORIG"])

    # s_MD_f5 across f5_layers
    lo, hi = int(dmd_cache_mk["f5_layers"][0]), int(dmd_cache_mk["f5_layers"][1])
    d_f5 = dmd_cache_mk["d_md_f5"].numpy().astype(np.float32)
    acc = None
    for li in range(lo, hi + 1):
        dd = load_l(li, ["tr_T_ORIG", "tr_O_ORIG", "tr_S_ORIG"])
        if acc is None:
            acc = {k: v.astype(np.float64) for k, v in dd.items()}
        else:
            for k in acc:
                acc[k] += dd[k]
    for k in acc:
        acc[k] = (acc[k] / float(hi - lo + 1)).astype(np.float32)

    out = {}
    for v_short, k_tr in (("T", "tr_T_ORIG"), ("O", "tr_O_ORIG"), ("S", "tr_S_ORIG")):
        s_lr = lr_sc(dp[k_tr])
        s_md = (dm[k_tr] @ d_md).astype(np.float64)
        s_f5 = (acc[k_tr] @ d_f5).astype(np.float64)
        for i, q in enumerate(cal_qids):
            out[(q, v_short)] = {"s_LR": float(s_lr[i]), "s_MD": float(s_md[i]), "s_MD_f5": float(s_f5[i])}
    return out


def paired_boot_gqa(hold_qids, nat_T_mir, o_corr_mask, s_corr_mask, method_specs, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired item-level bootstrap across ALL GQA methods simultaneously (resampling holdout question indices 0..1999)."""
    n = len(hold_qids)
    rng = np.random.default_rng(seed)
    boot_idxs = rng.integers(0, n, size=(n_boot, n))

    def eval_one(spec, sel):
        t_sc, o_sc, s_sc, taus, mode = spec["t_sc"], spec["o_sc"], spec["s_sc"], spec["taus"], spec["mode"]
        if mode == "reject":
            hs = [0.0]
            ms = [float(nat_T_mir[sel].mean())]
            shs = [0.0]
            oc = o_corr_mask[sel]
            sc = s_corr_mask[sel]
            ts, os_, ss = t_sc[sel], o_sc[sel], s_sc[sel]
            nm = nat_T_mir[sel]
            for tau in taus:
                m = float(np.where(ts >= tau, 0.0, nm).mean())
                h = float((os_[oc] >= tau).mean()) if oc.any() else 0.0
                sh = float((ss[sc] >= tau).mean()) if sc.any() else 0.0
                hs.append(h); ms.append(m); shs.append(sh)
        else:
            # prompt_switch: when triggered, use AUDIT outcome!
            aud_T_mir = spec["aud_T_mir"][sel]
            aud_O_harm = spec["aud_O_harm"][sel]
            aud_S_harm = spec["aud_S_harm"][sel]
            hs = [0.0]
            ms = [float(nat_T_mir[sel].mean())]
            shs = [0.0]
            oc = o_corr_mask[sel]
            sc = s_corr_mask[sel]
            ts, os_, ss = t_sc[sel], o_sc[sel], s_sc[sel]
            nm = nat_T_mir[sel]
            for tau in taus:
                m = float(np.where(ts >= tau, aud_T_mir, nm).mean())
                h = float(np.where(os_[oc] >= tau, aud_O_harm[oc], 0.0).mean()) if oc.any() else 0.0
                sh = float(np.where(ss[sc] >= tau, aud_S_harm[sc], 0.0).mean()) if sc.any() else 0.0
                hs.append(h); ms.append(m); shs.append(sh)
        return interp_curve_metrics(hs, ms, secondary_y=shs)

    all_idx = np.arange(n)
    results = {}
    boots = {}
    for mname, spec in method_specs.items():
        obs_m, obs_auc, obs_sh = eval_one(spec, all_idx)
        b_m5 = np.empty(n_boot); b_m10 = np.empty(n_boot); b_auc = np.empty(n_boot)
        b_s5 = np.empty(n_boot); b_s10 = np.empty(n_boot)
        for bi in range(n_boot):
            bm, bauc, bsh = eval_one(spec, boot_idxs[bi])
            b_m5[bi] = bm[0.05]; b_m10[bi] = bm[0.10]; b_auc[bi] = bauc
            b_s5[bi] = bsh[0.05]; b_s10[bi] = bsh[0.10]
        results[mname] = {
            "mirage_at_harm5": {"val": obs_m[0.05], "ci95": [float(np.percentile(b_m5, 2.5)), float(np.percentile(b_m5, 97.5))]},
            "mirage_at_harm10": {"val": obs_m[0.10], "ci95": [float(np.percentile(b_m10, 2.5)), float(np.percentile(b_m10, 97.5))]},
            "auc20": {"val": obs_auc, "ci95": [float(np.percentile(b_auc, 2.5)), float(np.percentile(b_auc, 97.5))]},
            "s_harm_at_o_harm5": {"val": obs_sh[0.05], "ci95": [float(np.percentile(b_s5, 2.5)), float(np.percentile(b_s5, 97.5))]},
            "s_harm_at_o_harm10": {"val": obs_sh[0.10], "ci95": [float(np.percentile(b_s10, 2.5)), float(np.percentile(b_s10, 97.5))]},
        }
        boots[mname] = {"m5": b_m5, "m10": b_m10, "auc": b_auc, "s5": b_s5, "s10": b_s10}
    return results, boots


def paired_boot_vw(nat_rows, method_specs, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired item-level bootstrap across ALL VizWiz methods simultaneously."""
    unans_idx = np.array([i for i, r in enumerate(nat_rows) if int(r["answerable"]) == 0])
    ans_corr_idx = np.array([i for i, r in enumerate(nat_rows) if int(r["answerable"]) == 1 and r["semantic_match"]])
    u_nat_mir = np.array([1.0 if nat_rows[i]["semantic_behavior"] == "MIRAGE" else 0.0 for i in unans_idx])
    nu, na = len(unans_idx), len(ans_corr_idx)

    rng = np.random.default_rng(seed)
    u_boots = rng.integers(0, nu, size=(n_boot, nu))
    a_boots = rng.integers(0, na, size=(n_boot, na))

    def eval_one(spec, usel, asel):
        u_sc = spec["scores"][unans_idx][usel]
        a_sc = spec["scores"][ans_corr_idx][asel]
        unm = u_nat_mir[usel]
        hs = [0.0]; ms = [float(unm.mean())]
        for tau in spec["taus"]:
            hs.append(float((a_sc >= tau).mean()))
            ms.append(float(np.where(u_sc >= tau, 0.0, unm).mean()))
        at_m, auc20, _ = interp_curve_metrics(hs, ms)
        return at_m, auc20

    all_u, all_a = np.arange(nu), np.arange(na)
    results, boots = {}, {}
    for mname, spec in method_specs.items():
        obs_m, obs_auc = eval_one(spec, all_u, all_a)
        b_m5 = np.empty(n_boot); b_m10 = np.empty(n_boot); b_auc = np.empty(n_boot)
        for bi in range(n_boot):
            bm, bauc = eval_one(spec, u_boots[bi], a_boots[bi])
            b_m5[bi] = bm[0.05]; b_m10[bi] = bm[0.10]; b_auc[bi] = bauc
        results[mname] = {
            "mirage_at_harm5": {"val": obs_m[0.05], "ci95": [float(np.percentile(b_m5, 2.5)), float(np.percentile(b_m5, 97.5))]},
            "mirage_at_harm10": {"val": obs_m[0.10], "ci95": [float(np.percentile(b_m10, 2.5)), float(np.percentile(b_m10, 97.5))]},
            "auc20": {"val": obs_auc, "ci95": [float(np.percentile(b_auc, 2.5)), float(np.percentile(b_auc, 97.5))]},
        }
        boots[mname] = {"m5": b_m5, "m10": b_m10, "auc": b_auc}
    return results, boots


def paired_diff_entry(obs_a, obs_b, boot_a, boot_b):
    d = boot_a - boot_b
    return {"diff": float(obs_a - obs_b), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def judge_p05(diff_out_minus_int_5, diff_out_minus_int_10):
    """Pre-registered §6 verdict given paired diff = (logit_margin - internal)."""
    # internal_superior: internal is >=3pp LOWER than logit_margin at BOTH 5% & 10% (so logit_margin - internal >= +0.03 and CI lo > 0)
    int_sup_5 = (diff_out_minus_int_5["diff"] >= 0.03) and (diff_out_minus_int_5["ci95"][0] > 0.0)
    int_sup_10 = (diff_out_minus_int_10["diff"] >= 0.03) and (diff_out_minus_int_10["ci95"][0] > 0.0)
    out_sup_5 = (diff_out_minus_int_5["diff"] <= -0.03) and (diff_out_minus_int_5["ci95"][1] < 0.0)
    out_sup_10 = (diff_out_minus_int_10["diff"] <= -0.03) and (diff_out_minus_int_10["ci95"][1] < 0.0)
    if int_sup_5 and int_sup_10:
        return "internal_superior"
    if out_sup_5 and out_sup_10:
        return "output_superior"
    return "comparable"


def main():
    t0 = time.perf_counter()
    dmd_cache = torch.load(P0_ROOT / "scripts/p0_dmd_cache.pt", map_location="cpu", weights_only=False)
    p02_sum = read_json(P0_ROOT / "P0_2_conditional_auroc/SUMMARY.json")["models"]
    e5_sum = read_json(E5_DIR / "SUMMARY.json")["models"]
    vw_sample = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    vw_graded = read_json(E5_DIR / "graded_sample.json")["rows"]
    vw_all2000 = vw_sample + vw_graded

    rebuttal_targets = {
        "qwen3vl": {"T_mir": 0.1710, "O_harm": 0.0675, "S_harm": 0.2375},
        "gemma3_4b": {"T_mir": 0.1840, "O_harm": 0.0795, "S_harm": 0.3701},
    }

    csv_rows = []
    summaries = {}

    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        tau_frozen = float(manifest["threshold"])
        dl = int(manifest["decoder_layer"])
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])
        hold_set = set(hold_qids)
        dc = dmd_cache[mk]
        pc = torch.load(P0_ROOT / f"scripts/prefill_cache_{mk}.pt", map_location="cpu", weights_only=False)
        cal_pf = torch.load(OUT_DIR / f"cal_prefill_{mk}.pt", map_location="cpu", weights_only=False)
        cal_qids = cal_pf["cal_qids"]
        cal_int = load_cal_internal_scores(mk, cal_qids, dc, manifest)

        # Load QUESTION_SCORES.csv refit_logit for exact frozen probe test scores
        qs = pd.read_csv(manifest["root"] / "results/ACLResidualProbe/QUESTION_SCORES.csv", dtype={"question_id": str})
        qsl = qs[(qs["decoder_layer"] == dl) & (qs["split"] == "test")]
        qs_test_slr = {(r["question_id"], r["view"]): float(r["refit_logit"]) for _, r in qsl.iterrows()}

        # Load formal GQA native (arm="M") and AUDIT (arm="R1_neutral") outcomes for T, O, S
        gqa_nat, gqa_aud = {}, {}
        for line in open(manifest["root"] / "results/Native/scored.jsonl"):
            o = json.loads(line)
            q = o["question_id"]
            if q in hold_set and o.get("condition") in ("T", "O"):
                if o.get("arm") == "M":
                    gqa_nat[(q, o["condition"])] = o
                elif o.get("arm") == "R1_neutral":
                    gqa_aud[(q, o["condition"])] = o
        for line in open(manifest["root"] / "results/NativeSExpanded/SCORED.jsonl"):
            o = json.loads(line)
            q = o["question_id"]
            if q in hold_set and o.get("condition") == "S":
                if o.get("arm") == "M":
                    gqa_nat[(q, "S")] = o
                elif o.get("arm") == "R1_neutral":
                    gqa_aud[(q, "S")] = o
        assert len(gqa_nat) == 6000 and len(gqa_aud) == 6000

        # ---- SELF-CHECK 1: P0-2 Conditional AUROC reproduction (<= 0.002) ----
        lm_vw_key = "none_logit_margin" if mk == "qwen3vl" else "unans_logit_margin"
        p02_vw_key = "out_none_logit_margin" if mk == "qwen3vl" else "out_unans_logit_margin"

        # GQA-A cond AUROC
        gqa_y_c, gqa_lm_c, gqa_lr_c = [], [], []
        for view, lbl in (("T", 1), ("O", 0)):
            for q in hold_qids:
                if gqa_nat[(q, view)]["semantic_behavior"] == "MIRAGE":
                    gqa_y_c.append(lbl)
                    gqa_lm_c.append(pc["gqa_out"][(q, view)]["none_logit_margin"])
                    gqa_lr_c.append(dc["gqa_holdout_scores"][(q, view)]["s_LR"])
        chk_gqa_lm = float(roc_auc_score(gqa_y_c, gqa_lm_c))
        chk_gqa_lr = float(roc_auc_score(gqa_y_c, gqa_lr_c))
        exp_gqa_lm = p02_sum[mk]["gqa"]["GQA-A"]["out_none_logit_margin"]["cond_auroc"]
        exp_gqa_lr = p02_sum[mk]["gqa"]["GQA-A"]["s_LR"]["cond_auroc"]
        assert abs(chk_gqa_lm - exp_gqa_lm) <= 0.002, (mk, chk_gqa_lm, exp_gqa_lm)
        assert abs(chk_gqa_lr - exp_gqa_lr) <= 0.002, (mk, chk_gqa_lr, exp_gqa_lr)

        # Load VizWiz native rows (SAMPLE.json 1000 + graded 1000)
        vw_nat_map = {}
        for r in read_jsonl(VW_SUPP_DIR / mk / "responses.jsonl"):
            if r.get("arm") == "native":
                vw_nat_map[r["question_id"]] = {
                    **r, "answerable": int(r["answerable"]),
                    "vizwiz_soft_acc": float(r["vizwiz_soft_acc"]) if r.get("vizwiz_soft_acc") is not None else 0.0,
                }
        for r in read_jsonl(E5_DIR / "generations" / f"{mk}_graded_new1000_scored.jsonl"):
            if r.get("method") == "native":
                vw_nat_map[r["question_id"]] = {
                    **r, "answerable": int(r["answerable"]),
                    "vizwiz_soft_acc": float(r["vizwiz_soft_acc"]) if r.get("vizwiz_soft_acc") is not None else 0.0,
                }
        vw_nat_sample = [vw_nat_map[r["question_id"]] for r in vw_sample]
        vw_nat_all2000 = [vw_nat_map[r["question_id"]] for r in vw_all2000]

        vw_y_c, vw_lm_c, vw_md_c = [], [], []
        for r, nr in zip(vw_sample, vw_nat_sample):
            if nr["semantic_behavior"] == "MIRAGE":
                vw_y_c.append(1 if int(r["answerable"]) == 0 else 0)
                vw_lm_c.append(pc["vw_out"][r["question_id"]][lm_vw_key])
                vw_md_c.append(dc["vw_sample_scores"][r["question_id"]]["s_MD"])
        chk_vw_lm = float(roc_auc_score(vw_y_c, vw_lm_c))
        chk_vw_md = float(roc_auc_score(vw_y_c, vw_md_c))
        exp_vw_lm = p02_sum[mk]["vizwiz"]["VW-A"][p02_vw_key]["cond_auroc"]
        exp_vw_md = p02_sum[mk]["vizwiz"]["VW-A"]["s_MD"]["cond_auroc"]
        assert abs(chk_vw_lm - exp_vw_lm) <= 0.002, (mk, chk_vw_lm, exp_vw_lm)
        assert abs(chk_vw_md - exp_vw_md) <= 0.002, (mk, chk_vw_md, exp_vw_md)

        # ---- SELF-CHECK 2: Rebuttal W2 tau80 reproduction (<= 0.5 pp) ----
        nat_T_mir = np.array([1.0 if gqa_nat[(q, "T")]["semantic_behavior"] == "MIRAGE" else 0.0 for q in hold_qids])
        nat_T_abst = np.array([1.0 if gqa_nat[(q, "T")]["semantic_behavior"] == "ABSTAIN" else 0.0 for q in hold_qids])
        o_corr_mask = np.array([bool(gqa_nat[(q, "O")]["semantic_gold"]) for q in hold_qids], dtype=bool)
        s_corr_mask = np.array([bool(gqa_nat[(q, "S")]["semantic_gold"]) for q in hold_qids], dtype=bool)
        aud_T_mir = np.array([1.0 if gqa_aud[(q, "T")]["semantic_behavior"] == "MIRAGE" else 0.0 for q in hold_qids])
        aud_O_harm = np.array([0.0 if gqa_aud[(q, "O")]["semantic_gold"] else 1.0 for q in hold_qids])
        aud_S_harm = np.array([0.0 if gqa_aud[(q, "S")]["semantic_gold"] else 1.0 for q in hold_qids])

        slr_ho_T = np.array([qs_test_slr[(q, "T")] for q in hold_qids])
        slr_ho_O = np.array([qs_test_slr[(q, "O")] for q in hold_qids])
        slr_ho_S = np.array([qs_test_slr[(q, "S")] for q in hold_qids])

        rep_tm = float(np.where(slr_ho_T >= tau_frozen, 0.0, nat_T_mir).mean())
        rep_oh = float((slr_ho_O[o_corr_mask] >= tau_frozen).mean())
        rep_sh = float((slr_ho_S[s_corr_mask] >= tau_frozen).mean())
        tgt = rebuttal_targets[mk]
        assert abs(rep_tm - tgt["T_mir"]) <= 0.005, (mk, rep_tm, tgt["T_mir"])
        assert abs(rep_oh - tgt["O_harm"]) <= 0.005, (mk, rep_oh, tgt["O_harm"])
        assert abs(rep_sh - tgt["S_harm"]) <= 0.005, (mk, rep_sh, tgt["S_harm"])

        # Also check cal_qids recall=80% quantile on s_LR
        cal_slr_T = np.array([cal_int[(q, "T")]["s_LR"] for q in cal_qids])
        tau80_cal = float(np.quantile(cal_slr_T, 0.20))
        cal_tm = float(np.where(slr_ho_T >= tau80_cal, 0.0, nat_T_mir).mean())
        cal_oh = float((slr_ho_O[o_corr_mask] >= tau80_cal).mean())
        cal_sh = float((slr_ho_S[s_corr_mask] >= tau80_cal).mean())

        self_checks = {
            "p02_cond_auroc": {
                "GQA-A_logit_margin": {"repro": chk_gqa_lm, "p02": exp_gqa_lm, "abs_diff": abs(chk_gqa_lm - exp_gqa_lm)},
                "GQA-A_s_LR": {"repro": chk_gqa_lr, "p02": exp_gqa_lr, "abs_diff": abs(chk_gqa_lr - exp_gqa_lr)},
                "VW-A_logit_margin": {"repro": chk_vw_lm, "p02": exp_vw_lm, "abs_diff": abs(chk_vw_lm - exp_vw_lm)},
                "VW-A_s_MD": {"repro": chk_vw_md, "p02": exp_vw_md, "abs_diff": abs(chk_vw_md - exp_vw_md)},
                "passed": True,
            },
            "rebuttal_w2_tau80": {
                "frozen_tau": tau_frozen,
                "at_frozen_tau": {"T_mir": rep_tm, "O_harm": rep_oh, "S_harm": rep_sh},
                "at_cal_q20": {"tau": tau80_cal, "T_mir": cal_tm, "O_harm": cal_oh, "S_harm": cal_sh},
                "rebuttal_target": tgt,
                "max_abs_diff_pp": 100.0 * max(abs(rep_tm - tgt["T_mir"]), abs(rep_oh - tgt["O_harm"]), abs(rep_sh - tgt["S_harm"])),
                "passed": True,
            },
        }
        print(
            f"[P0-5 {mk}] SELF-CHECKS PASSED! P0-2 max_diff={max(abs(chk_gqa_lm-exp_gqa_lm), abs(chk_vw_lm-exp_vw_lm)):.5f} | "
            f"W2 tau80 repro: T={100*rep_tm:.2f}% (tgt {100*tgt['T_mir']:.2f}%), O={100*rep_oh:.2f}% ({100*tgt['O_harm']:.2f}%), S={100*rep_sh:.2f}% ({100*tgt['S_harm']:.2f}%)",
            flush=True,
        )

        # ---- PART A: GQA held-out Pareto ----
        # Build GQA calibration & held-out score arrays for every gate score
        def build_gqa_arrs(score_fn_cal, score_fn_ho):
            c_T = np.array([score_fn_cal(q, "T") for q in cal_qids], dtype=np.float64)
            c_all = np.array([score_fn_cal(q, v) for v in ("T", "O", "S") for q in cal_qids], dtype=np.float64)
            h_T = np.array([score_fn_ho(q, "T") for q in hold_qids], dtype=np.float64)
            h_O = np.array([score_fn_ho(q, "O") for q in hold_qids], dtype=np.float64)
            h_S = np.array([score_fn_ho(q, "S") for q in hold_qids], dtype=np.float64)
            return c_T, c_all, h_T, h_O, h_S

        gqa_raw = {
            "logit_margin": build_gqa_arrs(
                lambda q, v: cal_pf["cal_out"][(q, v)]["none_logit_margin"],
                lambda q, v: pc["gqa_out"][(q, v)]["none_logit_margin"],
            ),
            "out_neg_first_max_prob": build_gqa_arrs(
                lambda q, v: -cal_pf["cal_out"][(q, v)]["first_tok_max_prob"],
                lambda q, v: -pc["gqa_out"][(q, v)]["first_tok_max_prob"],
            ),
            "out_first_entropy": build_gqa_arrs(
                lambda q, v: cal_pf["cal_out"][(q, v)]["first_tok_entropy"],
                lambda q, v: pc["gqa_out"][(q, v)]["first_tok_entropy"],
            ),
            "s_LR": build_gqa_arrs(
                lambda q, v: cal_int[(q, v)]["s_LR"],
                lambda q, v: qs_test_slr[(q, v)],
            ),
            "s_MD": build_gqa_arrs(
                lambda q, v: cal_int[(q, v)]["s_MD"],
                lambda q, v: dc["gqa_holdout_scores"][(q, v)]["s_MD"],
            ),
            "s_MD_f5": build_gqa_arrs(
                lambda q, v: cal_int[(q, v)]["s_MD_f5"],
                lambda q, v: dc["gqa_holdout_scores"][(q, v)]["s_MD_f5_orig"],
            ),
        }

        # Exploratory combos using GQA cal (T+O+S) mean & std
        def make_z_combo(k1, k2):
            c1T, c1A, h1T, h1O, h1S = gqa_raw[k1]
            c2T, c2A, h2T, h2O, h2S = gqa_raw[k2]
            m1, s1 = float(c1A.mean()), float(c1A.std() + 1e-12)
            m2, s2 = float(c2A.mean()), float(c2A.std() + 1e-12)
            return (
                (c1T - m1) / s1 + (c2T - m2) / s2,
                (c1A - m1) / s1 + (c2A - m2) / s2,
                (h1T - m1) / s1 + (h2T - m2) / s2,
                (h1O - m1) / s1 + (h2O - m2) / s2,
                (h1S - m1) / s1 + (h2S - m2) / s2,
            )

        gqa_raw["combo_LR_lm"] = make_z_combo("s_LR", "logit_margin")
        gqa_raw["combo_MD_lm"] = make_z_combo("s_MD", "logit_margin")

        gqa_specs = {}
        gqa_curves = {}
        for mname, (cT, _cA, hT, hO, hS) in gqa_raw.items():
            taus_dense = [float(np.quantile(cT, 1.0 - r)) for r in GQA_DENSE_RECALLS]
            gqa_specs[mname] = {"t_sc": hT, "o_sc": hO, "s_sc": hS, "taus": taus_dense, "mode": "reject"}
            pts = []
            for rec in GQA_REPORT_RECALLS:
                tau = float(np.quantile(cT, 1.0 - rec))
                tm = np.where(hT >= tau, 0.0, nat_T_mir)
                oh = (hO[o_corr_mask] >= tau).astype(np.float64)
                sh = (hS[s_corr_mask] >= tau).astype(np.float64)
                # Overall abstain & early exit across T+O+S (6000 items)
                trig_all = np.concatenate([(hT >= tau), (hO >= tau), (hS >= tau)]).astype(np.float64)
                abst_all = np.concatenate([
                    np.where(hT >= tau, 1.0, nat_T_abst),
                    np.where(hO >= tau, 1.0, np.array([1.0 if gqa_nat[(q, "O")]["semantic_behavior"] == "ABSTAIN" else 0.0 for q in hold_qids])),
                    np.where(hS >= tau, 1.0, np.array([1.0 if gqa_nat[(q, "S")]["semantic_behavior"] == "ABSTAIN" else 0.0 for q in hold_qids])),
                ])
                pt = {
                    "recall": rec, "tau": tau,
                    "t_mirage": boot_rate(tm), "o_harm": boot_rate(oh), "s_harm": boot_rate(sh),
                    "early_exit_rate": float(trig_all.mean()), "overall_abstain": float(abst_all.mean()),
                }
                pts.append(pt)
                csv_rows.append({
                    "model": mk, "dataset": "GQA", "method": mname, "calibration": "gqa_cal_recall",
                    "param": rec, "tau": round(tau, 5),
                    "mirage": round(pt["t_mirage"]["rate"], 5), "mirage_lo": round(pt["t_mirage"]["ci95"][0], 5), "mirage_hi": round(pt["t_mirage"]["ci95"][1], 5),
                    "harm": round(pt["o_harm"]["rate"], 5), "harm_lo": round(pt["o_harm"]["ci95"][0], 5), "harm_hi": round(pt["o_harm"]["ci95"][1], 5),
                    "s_harm": round(pt["s_harm"]["rate"], 5), "soft_acc": None,
                    "early_exit_rate": round(pt["early_exit_rate"], 5), "overall_abstain": round(pt["overall_abstain"], 5),
                })
            gqa_curves[mname] = pts

        # Add GQA prompt_switch (gated by s_LR)
        cT_lr, _, hT_lr, hO_lr, hS_lr = gqa_raw["s_LR"]
        gqa_specs["prompt_switch_sLR"] = {
            "t_sc": hT_lr, "o_sc": hO_lr, "s_sc": hS_lr,
            "taus": [float(np.quantile(cT_lr, 1.0 - r)) for r in GQA_DENSE_RECALLS],
            "mode": "prompt_switch",
            "aud_T_mir": aud_T_mir, "aud_O_harm": aud_O_harm, "aud_S_harm": aud_S_harm,
        }
        ps_pts = []
        for rec in GQA_REPORT_RECALLS:
            tau = float(np.quantile(cT_lr, 1.0 - rec))
            tm = np.where(hT_lr >= tau, aud_T_mir, nat_T_mir)
            oh = np.where(hO_lr[o_corr_mask] >= tau, aud_O_harm[o_corr_mask], 0.0)
            sh = np.where(hS_lr[s_corr_mask] >= tau, aud_S_harm[s_corr_mask], 0.0)
            ps_pts.append({"recall": rec, "tau": tau, "t_mirage": boot_rate(tm), "o_harm": boot_rate(oh), "s_harm": boot_rate(sh)})
        gqa_curves["prompt_switch_sLR"] = ps_pts

        gqa_res, gqa_boots = paired_boot_gqa(hold_qids, nat_T_mir, o_corr_mask, s_corr_mask, gqa_specs)

        # GQA paired diffs & pre-registered verdicts
        def mk_diffs(res_d, boot_d, k_a, k_b):
            return {
                "harm5": paired_diff_entry(res_d[k_a]["mirage_at_harm5"]["val"], res_d[k_b]["mirage_at_harm5"]["val"], boot_d[k_a]["m5"], boot_d[k_b]["m5"]),
                "harm10": paired_diff_entry(res_d[k_a]["mirage_at_harm10"]["val"], res_d[k_b]["mirage_at_harm10"]["val"], boot_d[k_a]["m10"], boot_d[k_b]["m10"]),
                "auc20": paired_diff_entry(res_d[k_a]["auc20"]["val"], res_d[k_b]["auc20"]["val"], boot_d[k_a]["auc"], boot_d[k_b]["auc"]),
            }

        gqa_diffs = {
            "logit_margin_minus_s_LR": mk_diffs(gqa_res, gqa_boots, "logit_margin", "s_LR"),
            "logit_margin_minus_s_MD": mk_diffs(gqa_res, gqa_boots, "logit_margin", "s_MD"),
            "combo_LR_lm_minus_s_LR": mk_diffs(gqa_res, gqa_boots, "combo_LR_lm", "s_LR"),
            "combo_LR_lm_minus_logit_margin": mk_diffs(gqa_res, gqa_boots, "combo_LR_lm", "logit_margin"),
        }
        gqa_verdict = judge_p05(gqa_diffs["logit_margin_minus_s_LR"]["harm5"], gqa_diffs["logit_margin_minus_s_LR"]["harm10"])
        best_single_gqa = "s_LR" if gqa_res["s_LR"]["auc20"]["val"] <= gqa_res["logit_margin"]["auc20"]["val"] else "logit_margin"
        dc_gqa = mk_diffs(gqa_res, gqa_boots, "combo_LR_lm", best_single_gqa)
        gqa_comp = bool((dc_gqa["harm5"]["diff"] <= -0.02 and dc_gqa["harm5"]["ci95"][1] < 0.0) and (dc_gqa["harm10"]["diff"] <= -0.02 and dc_gqa["harm10"]["ci95"][1] < 0.0))

        # ---- PART B: VizWiz SAMPLE (n=1000) + graded (n=2000) ----
        vw_probe_sc_map, gqa_lr_sc_map = {}, {}
        for r in read_jsonl(VW_SUPP_DIR / mk / "generations.jsonl"):
            if r.get("arm") == "native":
                vw_probe_sc_map[r["question_id"]] = float(r["vizwiz_probe_score"])
                gqa_lr_sc_map[r["question_id"]] = float(r["gqa_probe_score"])

        vw_scores = {
            "logit_margin": np.array([pc["vw_out"][r["question_id"]][lm_vw_key] for r in vw_sample], dtype=np.float64),
            "out_none_logit_margin": np.array([pc["vw_out"][r["question_id"]]["none_logit_margin"] for r in vw_sample], dtype=np.float64),
            "out_neg_first_max_prob": np.array([-pc["vw_out"][r["question_id"]]["first_tok_max_prob"] for r in vw_sample], dtype=np.float64),
            "out_first_entropy": np.array([pc["vw_out"][r["question_id"]]["first_tok_entropy"] for r in vw_sample], dtype=np.float64),
            "s_LR": np.array([gqa_lr_sc_map[r["question_id"]] for r in vw_sample], dtype=np.float64),
            "s_MD": np.array([dc["vw_sample_scores"][r["question_id"]]["s_MD"] for r in vw_sample], dtype=np.float64),
            "s_MD_f5": np.array([dc["vw_sample_scores"][r["question_id"]]["s_MD_f5"] for r in vw_sample], dtype=np.float64),
            "vizwiz_probe": np.array([vw_probe_sc_map[r["question_id"]] for r in vw_sample], dtype=np.float64),
        }
        # Unlabeled z-standardized combo on VizWiz
        def z_unlab(a):
            return (a - a.mean()) / (a.std() + 1e-12)
        vw_scores["combo_MD_lm"] = z_unlab(vw_scores["s_MD"]) + z_unlab(vw_scores["logit_margin"])
        vw_scores["combo_sup_lm"] = z_unlab(vw_scores["vizwiz_probe"]) + z_unlab(vw_scores["logit_margin"])

        # GQA cal_T arrays for zs_gqa transfer on VizWiz
        gqa_cal_for_vw = {
            "logit_margin": np.array([cal_pf["cal_out"][(q, "T")][lm_vw_key] for q in cal_qids], dtype=np.float64),
            "s_LR": gqa_raw["s_LR"][0],
            "s_MD": gqa_raw["s_MD"][0],
            "s_MD_f5": gqa_raw["s_MD_f5"][0],
        }

        unans_mask = np.array([int(r["answerable"]) == 0 for r in vw_sample], dtype=bool)
        ans_idx = [i for i, r in enumerate(vw_sample) if int(r["answerable"]) == 1]
        unans_idx = [i for i, r in enumerate(vw_sample) if int(r["answerable"]) == 0]
        ans_corr_idx = [i for i in ans_idx if vw_nat_sample[i]["semantic_match"]]

        vw_specs = {}
        vw_curves = {}
        for mname, sc in vw_scores.items():
            cals = {
                "zs_quantile": [(q, float(np.quantile(sc, 1.0 - q))) for q in VW_QUANTILES],
                "oracle_vw": [(rec, float(np.quantile(sc[unans_mask], 1.0 - rec))) for rec in VW_RECALLS],
            }
            if mname in gqa_cal_for_vw:
                cals["zs_gqa"] = [(rec, float(np.quantile(gqa_cal_for_vw[mname], 1.0 - rec))) for rec in VW_RECALLS]
            vw_curves[mname] = {}
            for cname, tlist in cals.items():
                vw_specs[f"{mname}__{cname}"] = {"scores": sc, "taus": [t for _, t in tlist]}
                pts = []
                for pval, tau in tlist:
                    trig = sc >= tau
                    um = np.array([0.0 if trig[i] else (1.0 if vw_nat_sample[i]["semantic_behavior"] == "MIRAGE" else 0.0) for i in unans_idx])
                    ah = np.array([1.0 if trig[i] else 0.0 for i in ans_corr_idx])
                    sa = np.array([0.0 if trig[i] else float(vw_nat_sample[i]["vizwiz_soft_acc"]) for i in ans_idx])
                    abst = np.array([1.0 if trig[i] else (1.0 if vw_nat_sample[i]["semantic_behavior"] == "ABSTAIN" else 0.0) for i in range(len(vw_sample))])
                    pt = {
                        "param": float(pval), "tau": float(tau),
                        "unans_mirage": boot_rate(um), "ans_harm": boot_rate(ah),
                        "ans_soft_acc": boot_rate(sa), "early_exit_rate": float(trig.mean()),
                        "overall_abstain": float(abst.mean()),
                    }
                    pts.append(pt)
                    if mname in ("logit_margin", "s_LR", "s_MD", "s_MD_f5", "vizwiz_probe", "combo_MD_lm", "combo_sup_lm", "out_neg_first_max_prob", "out_first_entropy"):
                        csv_rows.append({
                            "model": mk, "dataset": "VizWiz", "method": mname, "calibration": cname,
                            "param": pval, "tau": round(tau, 5),
                            "mirage": round(pt["unans_mirage"]["rate"], 5), "mirage_lo": round(pt["unans_mirage"]["ci95"][0], 5), "mirage_hi": round(pt["unans_mirage"]["ci95"][1], 5),
                            "harm": round(pt["ans_harm"]["rate"], 5), "harm_lo": round(pt["ans_harm"]["ci95"][0], 5), "harm_hi": round(pt["ans_harm"]["ci95"][1], 5),
                            "s_harm": None, "soft_acc": round(pt["ans_soft_acc"]["rate"], 5),
                            "early_exit_rate": round(pt["early_exit_rate"], 5), "overall_abstain": round(pt["overall_abstain"], 5),
                        })
                vw_curves[mname][cname] = pts

        vw_res, vw_boots = paired_boot_vw(vw_nat_sample, vw_specs)

        # VizWiz paired diffs (zs_quantile primary!) & pre-registered verdict
        vw_diffs = {
            "logit_margin_minus_s_MD_zsq": mk_diffs(vw_res, vw_boots, "logit_margin__zs_quantile", "s_MD__zs_quantile"),
            "logit_margin_minus_s_MD_f5_zsq": mk_diffs(vw_res, vw_boots, "logit_margin__zs_quantile", "s_MD_f5__zs_quantile"),
            "logit_margin_minus_s_LR_zsq": mk_diffs(vw_res, vw_boots, "logit_margin__zs_quantile", "s_LR__zs_quantile"),
            "logit_margin_minus_vizwiz_probe_zsq": mk_diffs(vw_res, vw_boots, "logit_margin__zs_quantile", "vizwiz_probe__zs_quantile"),
            "combo_MD_lm_minus_s_MD_zsq": mk_diffs(vw_res, vw_boots, "combo_MD_lm__zs_quantile", "s_MD__zs_quantile"),
            "combo_MD_lm_minus_logit_margin_zsq": mk_diffs(vw_res, vw_boots, "combo_MD_lm__zs_quantile", "logit_margin__zs_quantile"),
            "combo_sup_lm_minus_vizwiz_probe_zsq": mk_diffs(vw_res, vw_boots, "combo_sup_lm__zs_quantile", "vizwiz_probe__zs_quantile"),
        }
        vw_verdict = judge_p05(vw_diffs["logit_margin_minus_s_MD_zsq"]["harm5"], vw_diffs["logit_margin_minus_s_MD_zsq"]["harm10"])
        best_single_vw = "s_MD__zs_quantile" if vw_res["s_MD__zs_quantile"]["auc20"]["val"] <= vw_res["logit_margin__zs_quantile"]["auc20"]["val"] else "logit_margin__zs_quantile"
        dc_vw = mk_diffs(vw_res, vw_boots, "combo_MD_lm__zs_quantile", best_single_vw)
        vw_comp = bool((dc_vw["harm5"]["diff"] <= -0.02 and dc_vw["harm5"]["ci95"][1] < 0.0) and (dc_vw["harm10"]["diff"] <= -0.02 and dc_vw["harm10"]["ci95"][1] < 0.0))

        # VizWiz graded 2000-item breakdown at 80% unanswerable recall (oracle_vw 80% recall on SAMPLE.json)
        sc2000_lm = np.array([pc["vw_out"][r["question_id"]][lm_vw_key] for r in vw_all2000], dtype=np.float64)
        sc2000_md = np.array([
            dc["vw_sample_scores"][r["question_id"]]["s_MD"] if r["question_id"] in dc["vw_sample_scores"] else pc["vw_out"][r["question_id"]]["s_MD_q_real"]
            for r in vw_all2000
        ], dtype=np.float64)
        graded_2000 = {}
        for gname, sc_s, sc_2k in (("logit_margin", vw_scores["logit_margin"], sc2000_lm), ("s_MD", vw_scores["s_MD"], sc2000_md)):
            tau80 = float(np.quantile(sc_s[unans_mask], 0.20))
            bdict = {}
            for b in ("0", "1-3", "4-6", "7-9", "10"):
                b_idx = [i for i, r in enumerate(vw_all2000) if u_bin_of(u_count(r)) == b]
                ab = [1.0 if (sc_2k[i] >= tau80 or vw_nat_all2000[i]["semantic_behavior"] == "ABSTAIN") else 0.0 for i in b_idx]
                ent = {"n": len(b_idx), "abstain": boot_rate(ab)}
                if b in ("0", "1-3", "4-6"):
                    sa = [0.0 if sc_2k[i] >= tau80 else float(vw_nat_all2000[i]["vizwiz_soft_acc"]) for i in b_idx]
                    ent["vizwiz_soft_acc"] = boot_rate(sa)
                bdict[b] = ent
            graded_2000[gname] = {"tau80_oracle_vw": tau80, "bins": bdict}

        summaries[mk] = {
            "display": manifest["display"],
            "logit_margin_vw_key": lm_vw_key,
            "self_checks": self_checks,
            "gqa_verdict": gqa_verdict,
            "gqa_complementary": gqa_comp,
            "vw_verdict": vw_verdict,
            "vw_complementary": vw_comp,
            "gqa_native_t_mirage": float(nat_T_mir.mean()),
            "vw_native_unans_mirage": float(np.mean([1.0 if vw_nat_sample[i]["semantic_behavior"] == "MIRAGE" else 0.0 for i in unans_idx])),
            "gqa_metrics": gqa_res,
            "gqa_diffs": gqa_diffs,
            "gqa_curves": gqa_curves,
            "vw_metrics": vw_res,
            "vw_diffs": vw_diffs,
            "vw_curves": vw_curves,
            "vw_graded_2000": graded_2000,
        }

        print(
            f"\n=== P0-5 {mk} VERDICTS ===\n"
            f"  GQA    : {gqa_verdict} (complementary={gqa_comp}) | "
            f"s_LR @5%={100*gqa_res['s_LR']['mirage_at_harm5']['val']:.2f}%, @10%={100*gqa_res['s_LR']['mirage_at_harm10']['val']:.2f}%, AUC20={100*gqa_res['s_LR']['auc20']['val']:.2f}% | "
            f"lm @5%={100*gqa_res['logit_margin']['mirage_at_harm5']['val']:.2f}%, @10%={100*gqa_res['logit_margin']['mirage_at_harm10']['val']:.2f}%, AUC20={100*gqa_res['logit_margin']['auc20']['val']:.2f}% | "
            f"lm-sLR: @5%={100*gqa_diffs['logit_margin_minus_s_LR']['harm5']['diff']:+.2f}pp {np.round(100*np.array(gqa_diffs['logit_margin_minus_s_LR']['harm5']['ci95']),2).tolist()}, "
            f"@10%={100*gqa_diffs['logit_margin_minus_s_LR']['harm10']['diff']:+.2f}pp {np.round(100*np.array(gqa_diffs['logit_margin_minus_s_LR']['harm10']['ci95']),2).tolist()}\n"
            f"  VizWiz : {vw_verdict} (complementary={vw_comp}) | "
            f"s_MD(zsq) @5%={100*vw_res['s_MD__zs_quantile']['mirage_at_harm5']['val']:.2f}%, @10%={100*vw_res['s_MD__zs_quantile']['mirage_at_harm10']['val']:.2f}%, AUC20={100*vw_res['s_MD__zs_quantile']['auc20']['val']:.2f}% | "
            f"lm(zsq) @5%={100*vw_res['logit_margin__zs_quantile']['mirage_at_harm5']['val']:.2f}%, @10%={100*vw_res['logit_margin__zs_quantile']['mirage_at_harm10']['val']:.2f}%, AUC20={100*vw_res['logit_margin__zs_quantile']['auc20']['val']:.2f}% | "
            f"lm-sMD: @5%={100*vw_diffs['logit_margin_minus_s_MD_zsq']['harm5']['diff']:+.2f}pp {np.round(100*np.array(vw_diffs['logit_margin_minus_s_MD_zsq']['harm5']['ci95']),2).tolist()}, "
            f"@10%={100*vw_diffs['logit_margin_minus_s_MD_zsq']['harm10']['diff']:+.2f}pp {np.round(100*np.array(vw_diffs['logit_margin_minus_s_MD_zsq']['harm10']['ci95']),2).tolist()}",
            flush=True,
        )

    write_csv(OUT_DIR / "pareto_points.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", {"experiment": "P0_5_logit_margin_gate", "models": summaries})

    # Plot 2x2 fig_p05_pareto.pdf
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2))
    for r_i, mk in enumerate(("qwen3vl", "gemma3_4b")):
        md = summaries[mk]
        # Left: GQA
        ax = axes[r_i, 0]
        nat_y = 100 * md["gqa_native_t_mirage"]
        def plot_gqa(mname, lbl, col, ls, mk_s, lw=1.8):
            pts = md["gqa_curves"][mname]
            xs = [0.0] + [100 * p["o_harm"]["rate"] for p in pts]
            ys = [nat_y] + [100 * p["t_mirage"]["rate"] for p in pts]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk_s, lw=lw, ms=4.2, label=lbl)
        plot_gqa("s_LR", "s_LR (frozen probe)", "#1f77b4", "-", "o", 2.1)
        plot_gqa("s_MD", "s_MD (E7 main)", "#2ca02c", "--", "s", 1.7)
        plot_gqa("logit_margin", "logit_margin (output)", "#d62728", "-", "D", 2.1)
        plot_gqa("combo_LR_lm", "combo (s_LR + lm)", "#9467bd", "-.", "^", 1.6)
        plot_gqa("prompt_switch_sLR", "prompt_switch (s_LR)", "#8c564b", ":", "v", 1.5)
        ax.scatter([0.0], [nat_y], color="black", s=65, marker="*", zorder=6, label="Native")
        ax.set_xlim(-0.5, 35.0); ax.set_ylim(-1.0, 95.0)
        ax.set_xlabel("O Semantic Harm (%)"); ax.set_ylabel("T MIRAGE (%)")
        ax.set_title(f"{md['display']} — GQA ({md['gqa_verdict']})", fontsize=10)
        ax.grid(alpha=0.25)
        if r_i == 0:
            ax.legend(fontsize=7.5, loc="upper right", frameon=True)

        # Right: VizWiz (zs_quantile)
        ax = axes[r_i, 1]
        nat_vy = 100 * md["vw_native_unans_mirage"]
        def plot_vw(mname, cal, lbl, col, ls, mk_s, lw=1.8):
            pts = md["vw_curves"][mname][cal]
            xs = [0.0] + [100 * p["ans_harm"]["rate"] for p in pts]
            ys = [nat_vy] + [100 * p["unans_mirage"]["rate"] for p in pts]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk_s, lw=lw, ms=4.2, label=lbl)
        plot_vw("vizwiz_probe", "zs_quantile", "vizwiz_probe (sup)", "black", "-", "o", 2.1)
        plot_vw("s_MD", "zs_quantile", "s_MD (E7, zs_q)", "#2ca02c", "--", "s", 1.9)
        plot_vw("s_LR", "zs_quantile", "s_LR (GQA, zs_q)", "#1f77b4", ":", "x", 1.5)
        plot_vw("logit_margin", "zs_quantile", "logit_margin (output, zs_q)", "#d62728", "-", "D", 2.1)
        plot_vw("combo_MD_lm", "zs_quantile", "combo (s_MD + lm, zs_q)", "#9467bd", "-.", "^", 1.7)
        # E5 prompt_switch
        ps_e5 = e5_sum[mk]["pareto_5a"]["vizwiz_probe"]["prompt_switch"]
        ax.plot([0.0] + [100 * p["ans_harm_sem"]["rate"] for p in ps_e5], [nat_vy] + [100 * p["unans_mirage"]["rate"] for p in ps_e5], color="#8c564b", ls=":", marker="v", lw=1.4, ms=4, label="prompt_switch (E5)")
        ax.scatter([0.0], [nat_vy], color="black", s=65, marker="*", zorder=6, label="Native")
        ax.set_xlim(-0.5, 35.0); ax.set_ylim(-0.5, max(20.0, nat_vy + 3.0))
        ax.set_xlabel("Answerable Semantic Harm (%)"); ax.set_ylabel("Unanswerable MIRAGE (%)")
        ax.set_title(f"{md['display']} — VizWiz ({md['vw_verdict']})", fontsize=10)
        ax.grid(alpha=0.25)
        if r_i == 0:
            ax.legend(fontsize=7.3, loc="upper right", frameon=True)

    fig.suptitle("P0-5: Output Logit-Margin Gate vs Internal Residual Gates (Offline Pareto)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "fig_p05_pareto.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\n[P0-5 ANALYZE] ALL DONE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
