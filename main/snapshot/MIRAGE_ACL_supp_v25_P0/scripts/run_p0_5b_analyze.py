#!/usr/bin/env python3
"""P0-5b Analysis: Re-comparing rejection gates on GQA held-out under worst-case harm = max(O harm, S harm)
and dense recall grid {5, 10, ..., 95}%, reusing P0-5 per-question scores and judgments."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import load_frozen_manifest, read_json, setup_matplotlib, write_csv, write_json

P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
P0_5_DIR = P0_ROOT / "P0_5_logit_margin_gate"
P0_2_DIR = P0_ROOT / "P0_2_conditional_auroc"
OUT_DIR = P0_ROOT / "P0_5b_matched_worstcase_harm"
E7_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E7_probe_generalization")

N_BOOT = 2000
BOOT_SEED = 0
DENSE_RECALLS = [round(r / 100.0, 2) for r in range(5, 100, 5)]  # 0.05, 0.10, ..., 0.95 (19 points)
METHODS = ["s_LR", "s_MD", "s_MD_f5", "logit_margin", "combo_LR_lm"]
HARM_MODES = ["o_harm", "s_harm", "worst_harm", "mean_harm"]


def boot_rate(arr, n_boot=N_BOOT, seed=BOOT_SEED):
    x = np.asarray(arr, dtype=np.float64)
    obs = float(x.mean()) if len(x) else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return {
        "rate": obs,
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "n": int(len(x)),
    }


def interp_curve_metrics(harms, mirages, targets=(0.05, 0.10), max_harm=0.20):
    """Monotonic lower-envelope linear interpolation of MIRAGE(harm) and normalized AUC20 on [0, max_harm]."""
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
    return at_t, auc20


def load_cal_internal_scores(mk: str, cal_qids, dmd_cache_mk, manifest):
    """Exact same calibration internal score loader as P0-5 (E7 train shards on cal_qids)."""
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

    paper_l = int(manifest["decoder_layer"])
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        fp_mu = pm["mean"].astype(np.float32)
        fp_sd = pm["scale"].astype(np.float32)
        fp_w = pm["weights"].astype(np.float32)
        fp_b = float(np.asarray(pm["bias"]).reshape(()))
    dp = load_l(paper_l, ["tr_T_ORIG", "tr_O_ORIG", "tr_S_ORIG"])

    def lr_sc(X):
        return (((X - fp_mu) / fp_sd) @ fp_w + fp_b).astype(np.float64)

    main_l = int(dmd_cache_mk["main_layer"])
    d_md = dmd_cache_mk["d_md_main"].numpy().astype(np.float32)
    dm = load_l(main_l, ["tr_T_ORIG", "tr_O_ORIG", "tr_S_ORIG"])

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


def paired_diff_entry(obs_a, obs_b, boot_a, boot_b):
    d = boot_a - boot_b
    return {
        "diff": float(obs_a - obs_b),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
    }


def judge_p05b_strict(diff_lm_minus_int_5, diff_lm_minus_int_10):
    """Pre-registered P0-5b verdict under worst-case harm.
    Input diffs are (logit_margin - internal):
      - internal_superior_strict: internal <= logit_margin - 3pp at BOTH 5% & 10% AND CI of (internal - lm) upper < 0
        <=> (lm - int) >= +0.03 AND ci_lo(lm - int) > 0.0
      - output_superior_strict:   logit_margin <= internal - 3pp at BOTH 5% & 10% AND CI of (lm - internal) upper < 0
        <=> (lm - int) <= -0.03 AND ci_hi(lm - int) < 0.0
      - comparable_strict:        all other cases.
    """
    int_sup_5 = (diff_lm_minus_int_5["diff"] >= 0.03) and (diff_lm_minus_int_5["ci95"][0] > 0.0)
    int_sup_10 = (diff_lm_minus_int_10["diff"] >= 0.03) and (diff_lm_minus_int_10["ci95"][0] > 0.0)
    out_sup_5 = (diff_lm_minus_int_5["diff"] <= -0.03) and (diff_lm_minus_int_5["ci95"][1] < 0.0)
    out_sup_10 = (diff_lm_minus_int_10["diff"] <= -0.03) and (diff_lm_minus_int_10["ci95"][1] < 0.0)
    if int_sup_5 and int_sup_10:
        return "internal_superior_strict"
    if out_sup_5 and out_sup_10:
        return "output_superior_strict"
    return "comparable_strict"


def paired_boot_gqa_four_harms(nat_T_mir, o_corr_mask, s_corr_mask, method_specs, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired item-level bootstrap (n=2000 questions, 2000 reps, seed=0) across all 5 methods and all 4 harm definitions simultaneously."""
    n = len(nat_T_mir)
    rng = np.random.default_rng(seed)
    boot_idxs = rng.integers(0, n, size=(n_boot, n))
    all_idx = np.arange(n)

    def eval_curve_all_modes(spec, sel):
        t_sc, o_sc, s_sc, taus = spec["t_sc"][sel], spec["o_sc"][sel], spec["s_sc"][sel], spec["taus"]
        nm = nat_T_mir[sel]
        oc = o_corr_mask[sel]
        sc = s_corr_mask[sel]
        oo = o_sc[oc]
        ss = s_sc[sc]
        has_o = len(oo) > 0
        has_s = len(ss) > 0

        # Vectorized across all 19 taus at once
        taus_arr = np.asarray(taus, dtype=np.float64)[:, None]  # (K, 1)
        m_vec = np.where(t_sc[None, :] >= taus_arr, 0.0, nm[None, :]).mean(axis=1)
        oh_vec = (oo[None, :] >= taus_arr).mean(axis=1) if has_o else np.zeros(len(taus))
        sh_vec = (ss[None, :] >= taus_arr).mean(axis=1) if has_s else np.zeros(len(taus))
        wh_vec = np.maximum(oh_vec, sh_vec)
        mh_vec = 0.5 * (oh_vec + sh_vec)

        nat_m = float(nm.mean())
        ms = np.concatenate(([nat_m], m_vec))
        harm_vecs = {
            "o_harm": np.concatenate(([0.0], oh_vec)),
            "s_harm": np.concatenate(([0.0], sh_vec)),
            "worst_harm": np.concatenate(([0.0], wh_vec)),
            "mean_harm": np.concatenate(([0.0], mh_vec)),
        }
        out = {}
        for hm in HARM_MODES:
            at_t, auc20 = interp_curve_metrics(harm_vecs[hm], ms)
            out[hm] = (at_t[0.05], at_t[0.10], auc20)
        return out, oh_vec, sh_vec, wh_vec, mh_vec, m_vec

    results = {hm: {} for hm in HARM_MODES}
    boots = {hm: {} for hm in HARM_MODES}
    point_paired_cis = {}  # per-point paired bootstrap CIs for worst_harm and mean_harm

    for mname, spec in method_specs.items():
        obs_all, obs_oh, obs_sh, obs_wh, obs_mh, obs_m = eval_curve_all_modes(spec, all_idx)
        K = len(spec["taus"])
        b_store = {hm: {"m5": np.empty(n_boot), "m10": np.empty(n_boot), "auc": np.empty(n_boot)} for hm in HARM_MODES}
        b_wh_pts = np.empty((n_boot, K))
        b_mh_pts = np.empty((n_boot, K))
        b_sh_pts = np.empty((n_boot, K))

        for bi in range(n_boot):
            res_bi, _oh, sh_bi, wh_bi, mh_bi, _m = eval_curve_all_modes(spec, boot_idxs[bi])
            b_sh_pts[bi] = sh_bi
            b_wh_pts[bi] = wh_bi
            b_mh_pts[bi] = mh_bi
            for hm in HARM_MODES:
                b_store[hm]["m5"][bi] = res_bi[hm][0]
                b_store[hm]["m10"][bi] = res_bi[hm][1]
                b_store[hm]["auc"][bi] = res_bi[hm][2]

        point_paired_cis[mname] = {
            "s_harm_ci_paired": [[float(np.percentile(b_sh_pts[:, k], 2.5)), float(np.percentile(b_sh_pts[:, k], 97.5))] for k in range(K)],
            "worst_harm_ci_paired": [[float(np.percentile(b_wh_pts[:, k], 2.5)), float(np.percentile(b_wh_pts[:, k], 97.5))] for k in range(K)],
            "mean_harm_ci_paired": [[float(np.percentile(b_mh_pts[:, k], 2.5)), float(np.percentile(b_mh_pts[:, k], 97.5))] for k in range(K)],
        }

        # Check native-point interpolation usage (whether any grid point has harm < 0.05)
        grid_harms = {"o_harm": obs_oh, "s_harm": obs_sh, "worst_harm": obs_wh, "mean_harm": obs_mh}
        for hm in HARM_MODES:
            gh = grid_harms[hm]
            min_gh = float(gh.min())
            has_below_5 = bool((gh < 0.05).any())
            results[hm][mname] = {
                "mirage_at_harm5": {
                    "val": obs_all[hm][0],
                    "ci95": [float(np.percentile(b_store[hm]["m5"], 2.5)), float(np.percentile(b_store[hm]["m5"], 97.5))],
                },
                "mirage_at_harm10": {
                    "val": obs_all[hm][1],
                    "ci95": [float(np.percentile(b_store[hm]["m10"], 2.5)), float(np.percentile(b_store[hm]["m10"], 97.5))],
                },
                "auc20": {
                    "val": obs_all[hm][2],
                    "ci95": [float(np.percentile(b_store[hm]["auc"], 2.5)), float(np.percentile(b_store[hm]["auc"], 97.5))],
                },
                "min_grid_harm": min_gh,
                "has_point_below_5pct": has_below_5,
                "interp_from_native_at_5pct": not has_below_5,
                "has_point_below_10pct": bool((gh < 0.10).any()),
            }
            boots[hm][mname] = b_store[hm]

    return results, boots, point_paired_cis


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dmd_cache = torch.load(P0_ROOT / "scripts/p0_dmd_cache.pt", map_location="cpu", weights_only=False)
    p05_csv = pd.read_csv(P0_5_DIR / "pareto_points.csv")
    p05_sum = read_json(P0_5_DIR / "SUMMARY.json")["models"]
    p02_tbl = pd.read_csv(P0_2_DIR / "conditional_auroc_table.csv")

    csv_rows = []
    summaries = {}

    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        dl = int(manifest["decoder_layer"])
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])
        hold_set = set(hold_qids)
        dc = dmd_cache[mk]
        pc = torch.load(P0_ROOT / f"scripts/prefill_cache_{mk}.pt", map_location="cpu", weights_only=False)
        cal_pf = torch.load(P0_5_DIR / f"cal_prefill_{mk}.pt", map_location="cpu", weights_only=False)
        cal_qids = cal_pf["cal_qids"]
        cal_int = load_cal_internal_scores(mk, cal_qids, dc, manifest)

        qs = pd.read_csv(manifest["root"] / "results/ACLResidualProbe/QUESTION_SCORES.csv", dtype={"question_id": str})
        qsl = qs[(qs["decoder_layer"] == dl) & (qs["split"] == "test")]
        qs_test_slr = {(r["question_id"], r["view"]): float(r["refit_logit"]) for _, r in qsl.iterrows()}

        # Formal GQA native outcomes (arm="M") for T, O, S
        gqa_nat = {}
        for line in open(manifest["root"] / "results/Native/scored.jsonl"):
            o = json.loads(line)
            q = o["question_id"]
            if q in hold_set and o.get("condition") in ("T", "O") and o.get("arm") == "M":
                gqa_nat[(q, o["condition"])] = o
        for line in open(manifest["root"] / "results/NativeSExpanded/SCORED.jsonl"):
            o = json.loads(line)
            q = o["question_id"]
            if q in hold_set and o.get("condition") == "S" and o.get("arm") == "M":
                gqa_nat[(q, "S")] = o
        assert len(gqa_nat) == 6000

        nat_T_mir = np.array([1.0 if gqa_nat[(q, "T")]["semantic_behavior"] == "MIRAGE" else 0.0 for q in hold_qids])
        nat_T_abst = np.array([1.0 if gqa_nat[(q, "T")]["semantic_behavior"] == "ABSTAIN" else 0.0 for q in hold_qids])
        nat_O_abst = np.array([1.0 if gqa_nat[(q, "O")]["semantic_behavior"] == "ABSTAIN" else 0.0 for q in hold_qids])
        nat_S_abst = np.array([1.0 if gqa_nat[(q, "S")]["semantic_behavior"] == "ABSTAIN" else 0.0 for q in hold_qids])
        o_corr_mask = np.array([bool(gqa_nat[(q, "O")]["semantic_gold"]) for q in hold_qids], dtype=bool)
        s_corr_mask = np.array([bool(gqa_nat[(q, "S")]["semantic_gold"]) for q in hold_qids], dtype=bool)

        def build_gqa_arrs(score_fn_cal, score_fn_ho):
            c_T = np.array([score_fn_cal(q, "T") for q in cal_qids], dtype=np.float64)
            c_all = np.array([score_fn_cal(q, v) for v in ("T", "O", "S") for q in cal_qids], dtype=np.float64)
            h_T = np.array([score_fn_ho(q, "T") for q in hold_qids], dtype=np.float64)
            h_O = np.array([score_fn_ho(q, "O") for q in hold_qids], dtype=np.float64)
            h_S = np.array([score_fn_ho(q, "S") for q in hold_qids], dtype=np.float64)
            return c_T, c_all, h_T, h_O, h_S

        gqa_raw = {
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
            "logit_margin": build_gqa_arrs(
                lambda q, v: cal_pf["cal_out"][(q, v)]["none_logit_margin"],
                lambda q, v: pc["gqa_out"][(q, v)]["none_logit_margin"],
            ),
        }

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

        # Build dense recall specs & run paired bootstrap
        method_specs = {}
        for mname in METHODS:
            cT, _cA, hT, hO, hS = gqa_raw[mname]
            taus = [float(np.quantile(cT, 1.0 - r)) for r in DENSE_RECALLS]
            method_specs[mname] = {"t_sc": hT, "o_sc": hO, "s_sc": hS, "taus": taus}

        res_4h, boots_4h, pt_paired_cis = paired_boot_gqa_four_harms(nat_T_mir, o_corr_mask, s_corr_mask, method_specs)

        # Build dense curve table + verify exact match with P0-5 pareto_points.csv at recall=0.80
        curves = {}
        r80_checks = {}
        for mname in METHODS:
            cT, _cA, hT, hO, hS = gqa_raw[mname]
            pts = []
            for k_idx, rec in enumerate(DENSE_RECALLS):
                tau = method_specs[mname]["taus"][k_idx]
                tm = np.where(hT >= tau, 0.0, nat_T_mir)
                oh = (hO[o_corr_mask] >= tau).astype(np.float64)
                sh = (hS[s_corr_mask] >= tau).astype(np.float64)
                br_tm = boot_rate(tm)
                br_oh = boot_rate(oh)
                br_sh = boot_rate(sh)
                wh_val = max(br_oh["rate"], br_sh["rate"])
                mh_val = 0.5 * (br_oh["rate"] + br_sh["rate"])
                wh_ci = pt_paired_cis[mname]["worst_harm_ci_paired"][k_idx]
                mh_ci = pt_paired_cis[mname]["mean_harm_ci_paired"][k_idx]
                trig_all = np.concatenate([(hT >= tau), (hO >= tau), (hS >= tau)]).astype(np.float64)
                abst_all = np.concatenate([
                    np.where(hT >= tau, 1.0, nat_T_abst),
                    np.where(hO >= tau, 1.0, nat_O_abst),
                    np.where(hS >= tau, 1.0, nat_S_abst),
                ])
                pt = {
                    "recall": rec,
                    "tau": tau,
                    "t_mirage": br_tm,
                    "o_harm": br_oh,
                    "s_harm": br_sh,
                    "worst_harm": {"rate": wh_val, "ci95": wh_ci},
                    "mean_harm": {"rate": mh_val, "ci95": mh_ci},
                    "early_exit_rate": float(trig_all.mean()),
                    "overall_abstain": float(abst_all.mean()),
                }
                pts.append(pt)
                row = {
                    "model": mk,
                    "dataset": "GQA",
                    "method": mname,
                    "calibration": "gqa_cal_recall",
                    "recall": rec,
                    "tau": round(tau, 5),
                    "t_mirage": round(br_tm["rate"], 5),
                    "t_mirage_lo": round(br_tm["ci95"][0], 5),
                    "t_mirage_hi": round(br_tm["ci95"][1], 5),
                    "o_harm": round(br_oh["rate"], 5),
                    "o_harm_lo": round(br_oh["ci95"][0], 5),
                    "o_harm_hi": round(br_oh["ci95"][1], 5),
                    "s_harm": round(br_sh["rate"], 5),
                    "s_harm_lo": round(br_sh["ci95"][0], 5),
                    "s_harm_hi": round(br_sh["ci95"][1], 5),
                    "worst_harm": round(wh_val, 5),
                    "worst_harm_lo": round(wh_ci[0], 5),
                    "worst_harm_hi": round(wh_ci[1], 5),
                    "mean_harm": round(mh_val, 5),
                    "mean_harm_lo": round(mh_ci[0], 5),
                    "mean_harm_hi": round(mh_ci[1], 5),
                    "early_exit_rate": round(pt["early_exit_rate"], 5),
                    "overall_abstain": round(pt["overall_abstain"], 5),
                }
                csv_rows.append(row)

                # Step 2 check: recall == 0.80 must match P0-5 pareto_points.csv EXACTLY
                if abs(rec - 0.80) < 1e-9:
                    sub = p05_csv[
                        (p05_csv["model"] == mk)
                        & (p05_csv["dataset"] == "GQA")
                        & (p05_csv["method"] == mname)
                        & (np.isclose(p05_csv["param"], 0.80))
                    ]
                    assert len(sub) == 1, f"Missing P0-5 row for {mk} {mname} r=0.80"
                    ref = sub.iloc[0]
                    diffs_r80 = {
                        "tau": abs(row["tau"] - float(ref["tau"])),
                        "t_mirage": abs(row["t_mirage"] - float(ref["mirage"])),
                        "t_mirage_lo": abs(row["t_mirage_lo"] - float(ref["mirage_lo"])),
                        "t_mirage_hi": abs(row["t_mirage_hi"] - float(ref["mirage_hi"])),
                        "o_harm": abs(row["o_harm"] - float(ref["harm"])),
                        "o_harm_lo": abs(row["o_harm_lo"] - float(ref["harm_lo"])),
                        "o_harm_hi": abs(row["o_harm_hi"] - float(ref["harm_hi"])),
                        "s_harm": abs(row["s_harm"] - float(ref["s_harm"])),
                        "early_exit_rate": abs(row["early_exit_rate"] - float(ref["early_exit_rate"])),
                        "overall_abstain": abs(row["overall_abstain"] - float(ref["overall_abstain"])),
                    }
                    max_d = max(diffs_r80.values())
                    assert max_d == 0.0, f"Mismatch at r=0.80 for {mk} {mname}: {diffs_r80}"
                    r80_checks[mname] = {"max_abs_diff": max_d, "passed": True, "tau": row["tau"], "t_mirage": row["t_mirage"], "o_harm": row["o_harm"], "s_harm": row["s_harm"]}

            curves[mname] = pts

        # Compare O-harm interpolated metrics against P0-5 SUMMARY.json (self-check for harm mode a)
        o_harm_vs_p05 = {}
        for mname in METHODS:
            p05_m = p05_sum[mk]["gqa_metrics"][mname]
            cur_m = res_4h["o_harm"][mname]
            o_harm_vs_p05[mname] = {
                "diff_m5_pp": round(100.0 * (cur_m["mirage_at_harm5"]["val"] - p05_m["mirage_at_harm5"]["val"]), 4),
                "diff_m10_pp": round(100.0 * (cur_m["mirage_at_harm10"]["val"] - p05_m["mirage_at_harm10"]["val"]), 4),
                "diff_auc20_pp": round(100.0 * (cur_m["auc20"]["val"] - p05_m["auc20"]["val"]), 4),
            }

        # Paired diffs across ALL 4 harm definitions
        def mk_diffs(hm, k_a, k_b):
            return {
                "harm5": paired_diff_entry(
                    res_4h[hm][k_a]["mirage_at_harm5"]["val"],
                    res_4h[hm][k_b]["mirage_at_harm5"]["val"],
                    boots_4h[hm][k_a]["m5"],
                    boots_4h[hm][k_b]["m5"],
                ),
                "harm10": paired_diff_entry(
                    res_4h[hm][k_a]["mirage_at_harm10"]["val"],
                    res_4h[hm][k_b]["mirage_at_harm10"]["val"],
                    boots_4h[hm][k_a]["m10"],
                    boots_4h[hm][k_b]["m10"],
                ),
                "auc20": paired_diff_entry(
                    res_4h[hm][k_a]["auc20"]["val"],
                    res_4h[hm][k_b]["auc20"]["val"],
                    boots_4h[hm][k_a]["auc"],
                    boots_4h[hm][k_b]["auc"],
                ),
            }

        diffs_4h = {}
        for hm in HARM_MODES:
            diffs_4h[hm] = {
                "logit_margin_minus_s_LR": mk_diffs(hm, "logit_margin", "s_LR"),
                "logit_margin_minus_s_MD": mk_diffs(hm, "logit_margin", "s_MD"),
                "s_MD_minus_s_LR": mk_diffs(hm, "s_MD", "s_LR"),
                "logit_margin_minus_s_MD_f5": mk_diffs(hm, "logit_margin", "s_MD_f5"),
                "combo_LR_lm_minus_s_LR": mk_diffs(hm, "combo_LR_lm", "s_LR"),
                "combo_LR_lm_minus_logit_margin": mk_diffs(hm, "combo_LR_lm", "logit_margin"),
            }

        # Pre-registered strict verdicts under worst_harm (mode c)
        verdict_lr = judge_p05b_strict(
            diffs_4h["worst_harm"]["logit_margin_minus_s_LR"]["harm5"],
            diffs_4h["worst_harm"]["logit_margin_minus_s_LR"]["harm10"],
        )
        verdict_md = judge_p05b_strict(
            diffs_4h["worst_harm"]["logit_margin_minus_s_MD"]["harm5"],
            diffs_4h["worst_harm"]["logit_margin_minus_s_MD"]["harm10"],
        )

        # Read P0-2 GQA-B (and GQA-A for context) conditional AUROC directly without recomputing
        p02_ref = {}
        for sub_name in ("GQA-A", "GQA-B"):
            p02_ref[sub_name] = {}
            for m_lbl, csv_sc in (("s_LR", "s_LR"), ("s_MD", "s_MD"), ("s_MD_f5", "s_MD_f5"), ("logit_margin", "out_none_logit_margin")):
                row_p02 = p02_tbl[(p02_tbl["model"] == mk) & (p02_tbl["subset"] == sub_name) & (p02_tbl["score"] == csv_sc)]
                assert len(row_p02) == 1
                r0 = row_p02.iloc[0]
                p02_ref[sub_name][m_lbl] = {
                    "n_cond": int(r0["n_cond"]),
                    "n_cond_pos": int(r0["n_cond_pos"]),
                    "n_cond_neg": int(r0["n_cond_neg"]),
                    "full_auroc": float(r0["full_auroc"]),
                    "cond_auroc": float(r0["cond_auroc"]),
                    "cond_ci95": [float(r0["cond_ci_lo"]), float(r0["cond_ci_hi"])],
                    "tpr_fpr10_cond": float(r0["tpr_fpr10_cond"]),
                }

        summaries[mk] = {
            "display": manifest["display"],
            "n_holdout": len(hold_qids),
            "n_o_corr": int(o_corr_mask.sum()),
            "n_s_corr": int(s_corr_mask.sum()),
            "native_t_mirage": float(nat_T_mir.mean()),
            "recall80_p05_check": r80_checks,
            "o_harm_interp_vs_p05_pp": o_harm_vs_p05,
            "verdicts_worst_harm": {
                "s_LR_vs_logit_margin": verdict_lr,
                "s_MD_vs_logit_margin": verdict_md,
            },
            "paper_sentence_xy_worst10_lm_minus_sLR_pp": round(
                100.0 * diffs_4h["worst_harm"]["logit_margin_minus_s_LR"]["harm10"]["diff"], 2
            ),
            "metrics_by_harm_mode": res_4h,
            "diffs_by_harm_mode": diffs_4h,
            "p02_conditional_auroc": p02_ref,
            "dense_curves": curves,
        }

        print(f"\n================ P0-5b {mk} ================", flush=True)
        print(f"  Recall=80% exact match with P0-5: ALL 5 PASSED (max_diff = 0.0)", flush=True)
        print(f"  O-harm interp vs P0-5 (pp): {o_harm_vs_p05}", flush=True)
        print(f"  VERDICT (worst_harm) s_LR vs lm: {verdict_lr} | s_MD vs lm: {verdict_md}", flush=True)
        for hm in HARM_MODES:
            lr5 = 100 * res_4h[hm]["s_LR"]["mirage_at_harm5"]["val"]
            lr10 = 100 * res_4h[hm]["s_LR"]["mirage_at_harm10"]["val"]
            md5 = 100 * res_4h[hm]["s_MD"]["mirage_at_harm5"]["val"]
            md10 = 100 * res_4h[hm]["s_MD"]["mirage_at_harm10"]["val"]
            lm5 = 100 * res_4h[hm]["logit_margin"]["mirage_at_harm5"]["val"]
            lm10 = 100 * res_4h[hm]["logit_margin"]["mirage_at_harm10"]["val"]
            d_lr5 = diffs_4h[hm]["logit_margin_minus_s_LR"]["harm5"]
            d_lr10 = diffs_4h[hm]["logit_margin_minus_s_LR"]["harm10"]
            d_md5 = diffs_4h[hm]["logit_margin_minus_s_MD"]["harm5"]
            d_md10 = diffs_4h[hm]["logit_margin_minus_s_MD"]["harm10"]
            print(
                f"  [{hm:10s}] s_LR={lr5:5.2f}/{lr10:5.2f} | s_MD={md5:5.2f}/{md10:5.2f} | lm={lm5:5.2f}/{lm10:5.2f} | "
                f"lm-LR @5={100*d_lr5['diff']:+6.2f}[{100*d_lr5['ci95'][0]:+5.2f},{100*d_lr5['ci95'][1]:+5.2f}] "
                f"@10={100*d_lr10['diff']:+6.2f}[{100*d_lr10['ci95'][0]:+5.2f},{100*d_lr10['ci95'][1]:+5.2f}] | "
                f"lm-MD @5={100*d_md5['diff']:+6.2f}[{100*d_md5['ci95'][0]:+5.2f},{100*d_md5['ci95'][1]:+5.2f}] "
                f"@10={100*d_md10['diff']:+6.2f}[{100*d_md10['ci95'][0]:+5.2f},{100*d_md10['ci95'][1]:+5.2f}]",
                flush=True,
            )
        # Print native-interpolation flags
        flags = []
        for hm in HARM_MODES:
            for mname in METHODS:
                if res_4h[hm][mname]["interp_from_native_at_5pct"]:
                    flags.append(f"{hm}:{mname}(min_h={100*res_4h[hm][mname]['min_grid_harm']:.2f}%)")
        print(f"  Native-point interp flags (<5% missing): {flags if flags else 'NONE'}", flush=True)

    write_csv(OUT_DIR / "pareto_points_dense.csv", csv_rows)
    write_json(
        OUT_DIR / "SUMMARY.json",
        {
            "experiment": "P0_5b_matched_worstcase_harm",
            "dense_recall_grid": DENSE_RECALLS,
            "n_boot": N_BOOT,
            "boot_seed": BOOT_SEED,
            "paper_sentence_values": {
                "X_qwen_pp": summaries["qwen3vl"]["paper_sentence_xy_worst10_lm_minus_sLR_pp"],
                "Y_gemma_pp": summaries["gemma3_4b"]["paper_sentence_xy_worst10_lm_minus_sLR_pp"],
            },
            "models": summaries,
        },
    )

    # Plot 2x2 fig_p05b.pdf: rows = models, cols = (a) O harm, (c) Worst-case harm = max(O, S)
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), sharey="row")
    style_map = {
        "s_LR": ("s_LR (frozen probe)", "#1f77b4", "-", "o", 2.1),
        "s_MD": ("s_MD (E7 main)", "#2ca02c", "--", "s", 1.8),
        "s_MD_f5": ("s_MD_f5 (final-5)", "#17becf", ":", "P", 1.5),
        "logit_margin": ("logit_margin (output)", "#d62728", "-", "D", 2.1),
        "combo_LR_lm": ("combo (s_LR + lm)", "#9467bd", "-.", "^", 1.6),
    }
    col_specs = [
        ("o_harm", "(a) O Semantic Harm (%)", "O harm"),
        ("worst_harm", "(c) Worst-Case Harm = max(O, S) (%)", "Worst-case harm"),
    ]
    for r_i, mk in enumerate(("qwen3vl", "gemma3_4b")):
        md = summaries[mk]
        nat_y = 100.0 * md["native_t_mirage"]
        for c_i, (hm_key, xlabel, col_lbl) in enumerate(col_specs):
            ax = axes[r_i, c_i]
            for mname in METHODS:
                lbl, col, ls, mks, lw = style_map[mname]
                pts = md["dense_curves"][mname]
                xs = [0.0] + [100.0 * p[hm_key]["rate"] for p in pts]
                ys = [nat_y] + [100.0 * p["t_mirage"]["rate"] for p in pts]
                ax.plot(xs, ys, color=col, ls=ls, marker=mks, lw=lw, ms=3.8, label=lbl)
            ax.scatter([0.0], [nat_y], color="black", s=70, marker="*", zorder=6, label="Native (0% harm)")
            ax.axvline(5.0, color="gray", ls=":", lw=1.0, alpha=0.7)
            ax.axvline(10.0, color="gray", ls="--", lw=1.0, alpha=0.7)
            ax.set_xlim(-0.5, 40.0)
            ax.set_ylim(-1.0, 95.0)
            ax.set_xlabel(xlabel)
            if c_i == 0:
                ax.set_ylabel("T MIRAGE (%)")
            v_str = f" | {md['verdicts_worst_harm']['s_LR_vs_logit_margin']}" if hm_key == "worst_harm" else ""
            ax.set_title(f"{md['display']} — {col_lbl}{v_str}", fontsize=10)
            ax.grid(alpha=0.25)
            if r_i == 0 and c_i == 0:
                ax.legend(fontsize=7.6, loc="upper right", frameon=True)

    fig.suptitle("P0-5b: GQA Held-Out Pareto — O Harm vs Worst-Case Harm = max(O, S)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "fig_p05b.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\n[P0-5b ANALYZE] ALL DONE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
