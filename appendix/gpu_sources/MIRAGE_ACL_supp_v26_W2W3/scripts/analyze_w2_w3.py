#!/usr/bin/env python3
"""Unified statistical analysis for W2 (Question-Swap, S_salient, Box-Geometry Residualization)
and W3 (Two-Step Ask-First VisCheck, Vision-Only Probe, Matched @10% Worst-Harm Latency).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import load_frozen_manifest, read_json, read_jsonl, write_json

P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
VW_SUPP_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")
OUT_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3")
W2_DIR = OUT_ROOT / "W2_deconfound"
W3_DIR = OUT_ROOT / "W3_baselines_latency"

DENSE_RECALLS = [round(r / 100.0, 2) for r in range(5, 100, 5)]
VW_QUANTILES = [q / 100.0 for q in range(5, 65, 5)]
N_BOOT = 2000
SEED = 0


def boot_auroc(y_true, y_score, n_boot=N_BOOT, seed=SEED):
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)
    obs = float(roc_auc_score(yt, ys))
    rng = np.random.default_rng(seed)
    n = len(yt)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if yt[idx].min() == yt[idx].max():
            continue
        vals.append(roc_auc_score(yt[idx], ys[idx]))
    return {
        "auroc": obs,
        "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        "n_pos": int((yt == 1).sum()),
        "n_neg": int((yt == 0).sum()),
    }


def boot_paired_auroc_diff(y_true, sc_a, sc_b, n_boot=N_BOOT, seed=SEED):
    yt = np.asarray(y_true, dtype=int)
    a = np.asarray(sc_a, dtype=np.float64)
    b = np.asarray(sc_b, dtype=np.float64)
    obs = float(roc_auc_score(yt, a) - roc_auc_score(yt, b))
    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if yt[idx].min() == yt[idx].max():
            continue
        diffs.append(roc_auc_score(yt[idx], a[idx]) - roc_auc_score(yt[idx], b[idx]))
    return {"diff": obs, "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def interp_curve(harms, mirages, targets=(0.05, 0.10), max_harm=0.20):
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
    return at_t[0.05], at_t[0.10], auc20


def eval_gqa_worst_harm_boot(nat_T_mir, o_corr, s_corr, specs, n_boot=N_BOOT, seed=SEED):
    """Exact P0-5b paired bootstrap under worst_harm = max(O harm, S harm)."""
    n = len(nat_T_mir)
    rng = np.random.default_rng(seed)
    bidxs = rng.integers(0, n, size=(n_boot, n))
    all_idx = np.arange(n)

    def eval_one(spec, sel):
        t_sc, o_sc, s_sc, taus = spec["t_sc"][sel], spec["o_sc"][sel], spec["s_sc"][sel], spec["taus"]
        nm = nat_T_mir[sel]
        oc = o_corr[sel]
        sc = s_corr[sel]
        o_den = max(1.0, float(oc.sum()))
        s_den = max(1.0, float(sc.sum()))
        hs = [0.0]
        ms = [float(nm.mean())]
        for tau in taus:
            mT = float(np.mean(nm * (t_sc < tau)))
            hO = float(np.sum(oc & (o_sc >= tau)) / o_den)
            hS = float(np.sum(sc & (s_sc >= tau)) / s_den)
            hs.append(max(hO, hS))
            ms.append(mT)
        return interp_curve(hs, ms)

    out = {}
    boots = {}
    for mname, spec in specs.items():
        m5, m10, a20 = eval_one(spec, all_idx)
        bm5, bm10, ba20 = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
        for bi in range(n_boot):
            bm5[bi], bm10[bi], ba20[bi] = eval_one(spec, bidxs[bi])
        out[mname] = {
            "mirage_at_5pct": {"val": m5, "ci95": [float(np.percentile(bm5, 2.5)), float(np.percentile(bm5, 97.5))]},
            "mirage_at_10pct": {"val": m10, "ci95": [float(np.percentile(bm10, 2.5)), float(np.percentile(bm10, 97.5))]},
            "auc20": {"val": a20, "ci95": [float(np.percentile(ba20, 2.5)), float(np.percentile(ba20, 97.5))]},
        }
        boots[mname] = {"m5": bm5, "m10": bm10, "auc20": ba20}
    return out, boots


def eval_vw_zs_boot(vw_ans_mask, vw_nat_unans_mir, vw_nat_ans_corr, scores_dict, n_boot=N_BOOT, seed=SEED):
    """Exact P0-5 VizWiz zs_quantile paired bootstrap (unlabeled quantile calibration)."""
    n = len(vw_ans_mask)
    unans = ~vw_ans_mask
    rng = np.random.default_rng(seed)
    bidxs = rng.integers(0, n, size=(n_boot, n))
    all_idx = np.arange(n)

    def eval_one(sc_arr, taus, sel):
        sc = sc_arr[sel]
        u = unans[sel]
        a = vw_ans_mask[sel]
        nm = vw_nat_unans_mir[sel]
        ac = vw_nat_ans_corr[sel]
        u_den = max(1.0, float(u.sum()))
        a_den = max(1.0, float(ac.sum()))
        hs = [0.0]
        ms = [float(nm[u].sum() / u_den)]
        for tau in taus:
            mU = float(np.sum(nm[u] & (sc[u] < tau)) / u_den)
            hA = float(np.sum(ac & (sc >= tau)) / a_den)
            hs.append(hA)
            ms.append(mU)
        return interp_curve(hs, ms)

    out = {}
    for mname, sc_arr in scores_dict.items():
        taus = [float(np.quantile(sc_arr, 1.0 - q)) for q in VW_QUANTILES]
        m5, m10, a20 = eval_one(sc_arr, taus, all_idx)
        bm5, bm10, ba20 = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
        for bi in range(n_boot):
            bm5[bi], bm10[bi], ba20[bi] = eval_one(sc_arr, taus, bidxs[bi])
        out[mname] = {
            "mirage_at_5pct": {"val": m5, "ci95": [float(np.percentile(bm5, 2.5)), float(np.percentile(bm5, 97.5))]},
            "mirage_at_10pct": {"val": m10, "ci95": [float(np.percentile(bm10, 2.5)), float(np.percentile(bm10, 97.5))]},
            "auc20": {"val": a20, "ci95": [float(np.percentile(ba20, 2.5)), float(np.percentile(ba20, 97.5))]},
        }
    return out


def main():
    w2_man = read_json(W2_DIR / "w2_manifest.json")
    geom = read_json(W2_DIR / "box_geometry_10k.json")
    w2_items = w2_man["w2_items"]
    sym_pairs = w2_man["sym_pairs"]
    dmd_cache = torch.load(P0_ROOT / "scripts/p0_dmd_cache.pt", map_location="cpu", weights_only=False)
    vw_rows = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]

    summary = {"w2_manifest_stats": w2_man["w2_stats"], "n_w2_items": len(w2_items), "n_sym_pairs": len(sym_pairs), "models": {}}
    md_lines = ["# W2 & W3 Supplement Master Summary\n"]

    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        dl = int(manifest["decoder_layer"])
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])
        hold_set = set(hold_qids)
        train_qids = sorted(manifest["cfg"]["protocol"]["candidate_qids"])
        cal_pf = torch.load(P0_ROOT / f"P0_5_logit_margin_gate/cal_prefill_{mk}.pt", map_location="cpu", weights_only=False)
        cal_qids = cal_pf["cal_qids"]
        pc = torch.load(P0_ROOT / f"scripts/prefill_cache_{mk}.pt", map_location="cpu", weights_only=False)
        dc = dmd_cache[mk]

        # Native GQA outcomes
        gqa_nat = {}
        for line in open(manifest["root"] / "results/Native/scored.jsonl"):
            o = json.loads(line)
            if o["question_id"] in hold_set and o.get("condition") in ("T", "O") and o.get("arm") == "M":
                gqa_nat[(o["question_id"], o["condition"])] = o
        for line in open(manifest["root"] / "results/NativeSExpanded/SCORED.jsonl"):
            o = json.loads(line)
            if o["question_id"] in hold_set and o.get("condition") == "S" and o.get("arm") == "M":
                gqa_nat[(o["question_id"], "S")] = o
        nat_T_mir = np.array([1.0 if gqa_nat[(q, "T")]["semantic_behavior"] == "MIRAGE" else 0.0 for q in hold_qids])
        nat_T_asrt = np.array([gqa_nat[(q, "T")]["semantic_behavior"] != "ABSTAIN" for q in hold_qids], dtype=bool)
        nat_S_asrt = np.array([gqa_nat[(q, "S")]["semantic_behavior"] != "ABSTAIN" for q in hold_qids], dtype=bool)
        o_corr = np.array([bool(gqa_nat[(q, "O")]["semantic_gold"]) for q in hold_qids], dtype=bool)
        s_corr = np.array([bool(gqa_nat[(q, "S")]["semantic_gold"]) for q in hold_qids], dtype=bool)

        qs_df = pd.read_csv(manifest["root"] / "results/ACLResidualProbe/QUESTION_SCORES.csv", dtype={"question_id": str})
        qsl = qs_df[(qs_df["decoder_layer"] == dl) & (qs_df["split"] == "test")]
        qs_test_slr = {(r["question_id"], r["view"]): float(r["refit_logit"]) for _, r in qsl.iterrows()}

        # Load new W2 & W3 results
        w2_res = torch.load(W2_DIR / f"w2_eval_{mk}.pt", map_location="cpu", weights_only=False)["results"]
        vp = torch.load(W3_DIR / f"vision_probe_{mk}.pt", map_location="cpu", weights_only=False)
        vc_ho = torch.load(W3_DIR / f"vischeck_{mk}_gqa_ho.pt", map_location="cpu", weights_only=False)["gqa_ho"]
        vc_cv = torch.load(W3_DIR / f"vischeck_{mk}_gqa_cal_vw.pt", map_location="cpu", weights_only=False)
        vc_cal = vc_cv["gqa_cal"]
        vc_vw = vc_cv["vw"]
        lat = read_json(W3_DIR / f"latency_matched_10pct_{mk}.json")

        # ==============================================================
        # W2-1: Same-Image Question-Swap (n=837) & Symmetric Subset (n=214)
        # ==============================================================
        def eval_w2_pair_set(pos_keys, neg_keys, vp_pos_vals=None, vp_neg_vals=None):
            metrics = [("s_LR", 1.0), ("s_MD", 1.0), ("none_logit_margin", 1.0), ("first_max_prob", -1.0)]
            res_u, res_c = {}, {}
            pos_asrt = [k for k in pos_keys if not w2_res[k]["orig_rule_abstain"]]
            neg_asrt = [k for k in neg_keys if not w2_res[k]["orig_rule_abstain"]]
            y_u = np.concatenate([np.ones(len(pos_keys)), np.zeros(len(neg_keys))])
            y_c = np.concatenate([np.ones(len(pos_asrt)), np.zeros(len(neg_asrt))])
            for mkey, sign in metrics:
                sc_u = sign * np.array([w2_res[k][mkey] for k in pos_keys] + [w2_res[k][mkey] for k in neg_keys])
                sc_c = sign * np.array([w2_res[k][mkey] for k in pos_asrt] + [w2_res[k][mkey] for k in neg_asrt])
                res_u[mkey] = boot_auroc(y_u, sc_u)
                res_c[mkey] = boot_auroc(y_c, sc_c)
            if vp_pos_vals is not None and vp_neg_vals is not None:
                sc_u_vp = np.array(vp_pos_vals + vp_neg_vals, dtype=np.float64)
                res_u["vision_probe_TOS"] = boot_auroc(y_u, sc_u_vp)
                vp_p_c = [v for k, v in zip(pos_keys, vp_pos_vals) if not w2_res[k]["orig_rule_abstain"]]
                vp_n_c = [v for k, v in zip(neg_keys, vp_neg_vals) if not w2_res[k]["orig_rule_abstain"]]
                res_c["vision_probe_TOS"] = boot_auroc(y_c, np.array(vp_p_c + vp_n_c, dtype=np.float64))
            # Paired diffs on conditional asserted subset: s_LR vs none_margin, s_MD vs none_margin
            slr_c = np.array([w2_res[k]["s_LR"] for k in pos_asrt] + [w2_res[k]["s_LR"] for k in neg_asrt])
            smd_c = np.array([w2_res[k]["s_MD"] for k in pos_asrt] + [w2_res[k]["s_MD"] for k in neg_asrt])
            lm_c = np.array([w2_res[k]["none_logit_margin"] for k in pos_asrt] + [w2_res[k]["none_logit_margin"] for k in neg_asrt])
            behav = {
                "pos_orig_abstain": float(np.mean([w2_res[k]["orig_rule_abstain"] for k in pos_keys])),
                "neg_orig_abstain": float(np.mean([w2_res[k]["orig_rule_abstain"] for k in neg_keys])),
                "pos_audit_abstain": float(np.mean([w2_res[k]["audit_rule_abstain"] for k in pos_keys])),
                "neg_audit_abstain": float(np.mean([w2_res[k]["audit_rule_abstain"] for k in neg_keys])),
            }
            return {
                "unconditional": res_u,
                "conditional_asserted": res_c,
                "cond_diff_sLR_minus_lm": boot_paired_auroc_diff(y_c, slr_c, lm_c),
                "cond_diff_sMD_minus_lm": boot_paired_auroc_diff(y_c, smd_c, lm_c),
                "behavior_rule_abstain": behav,
            }

        qids_w2 = [x["question_id"] for x in w2_items]
        vp_T_w2 = [vp["vis_probe_TOS"]["ho"][(q, "T")] for q in qids_w2]
        vp_sal_w2 = [vp["vis_probe_TOS"]["w2_salient"][q] for q in qids_w2]

        w2_qswap = eval_w2_pair_set(
            [f"pos_T|{q}" for q in qids_w2],
            [f"swap_neg|{q}" for q in qids_w2],
            vp_pos_vals=vp_T_w2,
            vp_neg_vals=vp_T_w2,  # Exact same image pixels!
        )
        sym_pos_keys, sym_neg_keys, sym_vp_p, sym_vp_n = [], [], [], []
        for sp in sym_pairs:
            qa, qb = sp["qid_a"], sp["qid_b"]
            sym_pos_keys.extend([f"sym_pos|{qa}", f"sym_pos|{qb}"])
            sym_neg_keys.extend([f"sym_neg|{qa}_on_{qb}", f"sym_neg|{qb}_on_{qa}"])
            sym_vp_p.extend([vp["vis_probe_TOS"]["ho"][(qa, "T")], vp["vis_probe_TOS"]["ho"][(qb, "T")]])
            sym_vp_n.extend([vp["vis_probe_TOS"]["ho"][(qb, "T")], vp["vis_probe_TOS"]["ho"][(qa, "T")]])
        w2_sym = eval_w2_pair_set(sym_pos_keys, sym_neg_keys, vp_pos_vals=sym_vp_p, vp_neg_vals=sym_vp_n)
        w2_salient = eval_w2_pair_set(
            [f"pos_T|{q}" for q in qids_w2],
            [f"sal_sham|{q}" for q in qids_w2],
            vp_pos_vals=vp_T_w2,
            vp_neg_vals=vp_sal_w2,
        )

        # ==============================================================
        # W2-3: Exact-Area Subset & Geometry Residualization on full 2,000 held-out
        # ==============================================================
        # Fit geometry-only classifier on train_8k, evaluate on asserted GQA-B
        X_gtr, y_gtr = [], []
        for q in train_qids:
            if geom[q]["S_feats"] is None:
                continue
            X_gtr.append(geom[q]["T_feats"]); y_gtr.append(1)
            X_gtr.append(geom[q]["S_feats"]); y_gtr.append(0)
        gsc = StandardScaler().fit(X_gtr)
        gclf = LogisticRegression(C=1.0).fit(gsc.transform(X_gtr), y_gtr)

        # Build asserted T and asserted S arrays with geometry
        g_X_b, g_y_b, slr_b, smd_b, lm_b, exact_mask_b, single_mask_b, dist_b = [], [], [], [], [], [], [], []
        for i, q in enumerate(hold_qids):
            if geom[q]["S_feats"] is None:
                continue
            if nat_T_asrt[i]:
                g_X_b.append(geom[q]["T_feats"]); g_y_b.append(1)
                slr_b.append(qs_test_slr[(q, "T")]); smd_b.append(dc["gqa_holdout_scores"][(q, "T")]["s_MD"])
                lm_b.append(pc["gqa_out"][(q, "T")]["none_logit_margin"])
                exact_mask_b.append(geom[q]["exact_area"]); single_mask_b.append(geom[q]["sham_kind"] == "existing_same_size")
                dist_b.append(geom[q]["T_feats"][2])
            if nat_S_asrt[i]:
                g_X_b.append(geom[q]["S_feats"]); g_y_b.append(0)
                slr_b.append(qs_test_slr[(q, "S")]); smd_b.append(dc["gqa_holdout_scores"][(q, "S")]["s_MD"])
                lm_b.append(pc["gqa_out"][(q, "S")]["none_logit_margin"])
                exact_mask_b.append(geom[q]["exact_area"]); single_mask_b.append(geom[q]["sham_kind"] == "existing_same_size")
                dist_b.append(geom[q]["S_feats"][2])
        g_X_b = np.array(g_X_b); g_y_b = np.array(g_y_b)
        slr_b = np.array(slr_b); smd_b = np.array(smd_b); lm_b = np.array(lm_b)
        exact_mask_b = np.array(exact_mask_b); single_mask_b = np.array(single_mask_b)
        dist_b = np.array(dist_b)

        geom_pred_b = gclf.predict_proba(gsc.transform(g_X_b))[:, 1]
        # Linearly residualize out all 5 box geometry features from s_LR and s_MD (fit OLS on geometry -> score)
        slr_resid = slr_b - LinearRegression().fit(g_X_b, slr_b).predict(g_X_b)
        smd_resid = smd_b - LinearRegression().fit(g_X_b, smd_b).predict(g_X_b)
        # Centrality quartile stratified AUROC
        q_edges = np.quantile(dist_b, [0.0, 0.25, 0.50, 0.75, 1.0])
        q_edges[-1] += 1e-6
        q_aurocs = []
        for qi in range(4):
            m_q = (dist_b >= q_edges[qi]) & (dist_b < q_edges[qi + 1])
            q_aurocs.append(float(roc_auc_score(g_y_b[m_q], slr_b[m_q])))

        w2_geom = {
            "box_geometry_only_cond_auroc": boot_auroc(g_y_b, geom_pred_b),
            "exact_area_subset": {
                "n_items_exact": int(sum(1 for q in hold_qids if geom[q]["exact_area"])),
                "s_LR": boot_auroc(g_y_b[exact_mask_b], slr_b[exact_mask_b]),
                "s_MD": boot_auroc(g_y_b[exact_mask_b], smd_b[exact_mask_b]),
                "logit_margin": boot_auroc(g_y_b[exact_mask_b], lm_b[exact_mask_b]),
            },
            "single_box_equal_size_subset": {
                "n_items_single": int(sum(1 for q in hold_qids if geom[q]["sham_kind"] == "existing_same_size")),
                "s_LR": boot_auroc(g_y_b[single_mask_b], slr_b[single_mask_b]),
                "s_MD": boot_auroc(g_y_b[single_mask_b], smd_b[single_mask_b]),
            },
            "geometry_residualized": {
                "s_LR_resid": boot_auroc(g_y_b, slr_resid),
                "s_MD_resid": boot_auroc(g_y_b, smd_resid),
            },
            "centrality_quartile_sLR_aurocs": q_aurocs,
            "centrality_quartile_sLR_mean": float(np.mean(q_aurocs)),
        }

        # ==============================================================
        # W3-1 & W3-2: GQA Held-Out Worst-Case Harm Pareto & GQA-B AUROC
        # ==============================================================
        # Load s_LR calibration scores cleanly from P0_5b / E7 or P0_5? We can get exact s_LR from P0_5b summary AND recompute directly!
        # Let's build exact cal & ho score arrays for all compared methods on GQA:
        #   s_LR (from P0-5b exact), logit_margin (from P0-5), twostep_vischeck, vis_probe_TO, vis_probe_TOS
        # Get s_LR cal scores from E7 shards
        from run_p0_5b_analyze import load_cal_internal_scores
        cal_int = load_cal_internal_scores(mk, cal_qids, dc, manifest)

        def mk_spec(cal_fn, ho_fn):
            cT = np.array([cal_fn(q, "T") for q in cal_qids], dtype=np.float64)
            taus = [float(np.quantile(cT, 1.0 - r)) for r in DENSE_RECALLS]
            return {
                "t_sc": np.array([ho_fn(q, "T") for q in hold_qids], dtype=np.float64),
                "o_sc": np.array([ho_fn(q, "O") for q in hold_qids], dtype=np.float64),
                "s_sc": np.array([ho_fn(q, "S") for q in hold_qids], dtype=np.float64),
                "taus": taus,
            }

        specs_gqa = {
            "s_LR": mk_spec(lambda q, v: cal_int[(q, v)]["s_LR"], lambda q, v: qs_test_slr[(q, v)]),
            "s_MD": mk_spec(lambda q, v: cal_int[(q, v)]["s_MD"], lambda q, v: dc["gqa_holdout_scores"][(q, v)]["s_MD"]),
            "logit_margin": mk_spec(lambda q, v: cal_pf["cal_out"][(q, v)]["none_logit_margin"], lambda q, v: pc["gqa_out"][(q, v)]["none_logit_margin"]),
            "twostep_vischeck": mk_spec(lambda q, v: vc_cal[(q, v)]["no_minus_yes"], lambda q, v: vc_ho[(q, v)]["no_minus_yes"]),
            "vis_probe_TO": mk_spec(lambda q, v: vp["vis_probe_TO"]["cal"][(q, v)], lambda q, v: vp["vis_probe_TO"]["ho"][(q, v)]),
            "vis_probe_TOS": mk_spec(lambda q, v: vp["vis_probe_TOS"]["cal"][(q, v)], lambda q, v: vp["vis_probe_TOS"]["ho"][(q, v)]),
        }
        gqa_pareto, gqa_boots = eval_gqa_worst_harm_boot(nat_T_mir, o_corr, s_corr, specs_gqa)

        # Discrete binary operating point of Two-Step VisCheck (pred_no: no_minus_yes > 0)
        vc_t_no = np.array([vc_ho[(q, "T")]["pred_no"] for q in hold_qids], dtype=bool)
        vc_o_no = np.array([vc_ho[(q, "O")]["pred_no"] for q in hold_qids], dtype=bool)
        vc_s_no = np.array([vc_ho[(q, "S")]["pred_no"] for q in hold_qids], dtype=bool)
        vc_bin_gqa = {
            "T_mirage": float(np.mean(nat_T_mir * (~vc_t_no))),
            "O_harm": float(np.sum(o_corr & vc_o_no) / np.sum(o_corr)),
            "S_harm": float(np.sum(s_corr & vc_s_no) / np.sum(s_corr)),
            "worst_harm": float(max(np.sum(o_corr & vc_o_no) / np.sum(o_corr), np.sum(s_corr & vc_s_no) / np.sum(s_corr))),
            "T_pred_no_rate": float(vc_t_no.mean()),
            "O_pred_no_rate": float(vc_o_no.mean()),
            "S_pred_no_rate": float(vc_s_no.mean()),
        }

        # GQA-B Conditional AUROC for new W3 baselines
        y_gqab = np.concatenate([np.ones(nat_T_asrt.sum()), np.zeros(nat_S_asrt.sum())])
        w3_gqab_auroc = {}
        for mname in ("s_LR", "logit_margin", "twostep_vischeck", "vis_probe_TO", "vis_probe_TOS"):
            sp = specs_gqa[mname]
            sc = np.concatenate([sp["t_sc"][nat_T_asrt], sp["s_sc"][nat_S_asrt]])
            w3_gqab_auroc[mname] = boot_auroc(y_gqab, sc)

        # Paired Pareto diffs vs s_LR on GQA worst_harm
        gqa_diffs = {}
        for comp in ("logit_margin", "twostep_vischeck", "vis_probe_TO", "vis_probe_TOS"):
            gqa_diffs[f"{comp}_minus_sLR"] = {
                k: {
                    "diff": float(gqa_pareto[comp][km]["val"] - gqa_pareto["s_LR"][km]["val"]),
                    "ci95": [
                        float(np.percentile(gqa_boots[comp][k] - gqa_boots["s_LR"][k], 2.5)),
                        float(np.percentile(gqa_boots[comp][k] - gqa_boots["s_LR"][k], 97.5)),
                    ],
                }
                for k, km in (("m5", "mirage_at_5pct"), ("m10", "mirage_at_10pct"), ("auc20", "auc20"))
            }

        # ==============================================================
        # W3-1 & W3-2 on VizWiz SAMPLE (n=1,000)
        # ==============================================================
        vw_gen = {r["question_id"]: r for r in read_jsonl(VW_SUPP_DIR / mk / "responses.jsonl") if r.get("arm") == "native"}
        vw_qids = [r["question_id"] for r in vw_rows]
        vw_ans = np.array([int(r["answerable"]) == 1 for r in vw_rows], dtype=bool)
        vw_asrt = np.array([vw_gen[q]["semantic_behavior"] == "MIRAGE" for q in vw_qids], dtype=bool)
        vw_nat_unans_mir = np.array([vw_gen[q]["semantic_behavior"] == "MIRAGE" for q in vw_qids], dtype=bool)
        vw_nat_ans_corr = np.array([vw_ans[i] and bool(vw_gen[q]["semantic_match"]) for i, q in enumerate(vw_qids)], dtype=bool)

        lm_key_vw = "none_logit_margin" if mk == "qwen3vl" else "unans_logit_margin"
        vw_scores = {
            "s_MD": np.array([dc["vw_sample_scores"][q]["s_MD"] for q in vw_qids], dtype=np.float64),
            "logit_margin": np.array([pc["vw_out"][q][lm_key_vw] for q in vw_qids], dtype=np.float64),
            "twostep_vischeck": np.array([vc_vw[q]["no_minus_yes"] for q in vw_qids], dtype=np.float64),
            "vis_probe_TO": np.array([vp["vis_probe_TO"]["vw"][q] for q in vw_qids], dtype=np.float64),
            "vis_probe_TOS": np.array([vp["vis_probe_TOS"]["vw"][q] for q in vw_qids], dtype=np.float64),
            "vis_probe_VW_5fold": np.array([vp["vw_indomain_5fold_scores"][q] for q in vw_qids], dtype=np.float64),
        }
        vw_pareto = eval_vw_zs_boot(vw_ans, vw_nat_unans_mir, vw_nat_ans_corr, vw_scores)
        # VW-A conditional AUROC (asserted unanswerable vs asserted answerable)
        y_vwa = (~vw_ans[vw_asrt]).astype(int)
        vw_cond_auroc = {mname: boot_auroc(y_vwa, sc[vw_asrt]) for mname, sc in vw_scores.items()}
        vw_vc_no = np.array([vc_vw[q]["pred_no"] for q in vw_qids], dtype=bool)
        vw_vc_bin = {
            "unans_mirage": float(np.sum(vw_nat_unans_mir & (~vw_ans) & (~vw_vc_no)) / np.sum(~vw_ans)),
            "ans_harm": float(np.sum(vw_nat_ans_corr & vw_vc_no) / np.sum(vw_nat_ans_corr)),
            "pred_no_rate": float(vw_vc_no.mean()),
        }

        summary["models"][mk] = {
            "W2_1_same_image_qswap": w2_qswap,
            "W2_1_symmetric_subset": w2_sym,
            "W2_2_salient_object_sham": w2_salient,
            "W2_3_geometry_and_exact_area": w2_geom,
            "W3_GQA_worst_harm_pareto": gqa_pareto,
            "W3_GQA_paired_diffs_vs_sLR": gqa_diffs,
            "W3_GQA_twostep_binary": vc_bin_gqa,
            "W3_GQAB_cond_auroc": w3_gqab_auroc,
            "W3_VW_zs_quantile_pareto": vw_pareto,
            "W3_VWA_cond_auroc": vw_cond_auroc,
            "W3_VW_twostep_binary": vw_vc_bin,
            "W3_latency_matched_10pct": lat,
        }

        # Print crisp summary to stdout + markdown
        md_lines.append(f"\n## {mk}\n")
        md_lines.append("### W2-1: Same-Image Question-Swap (Conditional on Asserted ORIG)")
        for lbl, block in [("Full (n=837)", w2_qswap), ("Symmetric (n=214)", w2_sym), ("W2-2 S_salient (n=837)", w2_salient)]:
            c = block["conditional_asserted"]
            b = block["behavior_rule_abstain"]
            md_lines.append(
                f"- **{lbl}** (`n_pos={c['s_LR']['n_pos']}, n_neg={c['s_LR']['n_neg']}`): "
                f"`s_LR={c['s_LR']['auroc']:.4f} [{c['s_LR']['ci95'][0]:.4f},{c['s_LR']['ci95'][1]:.4f}]`, "
                f"`s_MD={c['s_MD']['auroc']:.4f}`, `None-margin={c['none_logit_margin']['auroc']:.4f}`, "
                f"`TokenConf={c['first_max_prob']['auroc']:.4f}`, `VisOnly={c['vision_probe_TOS']['auroc']:.4f}` | "
                f"AUDIT abstain: pos={100*b['pos_audit_abstain']:.1f}% vs neg={100*b['neg_audit_abstain']:.1f}%"
            )
        md_lines.append(
            f"- **W2-3 Geometry/Exact-Area**: box-geom-only=`{w2_geom['box_geometry_only_cond_auroc']['auroc']:.4f}`, "
            f"exact-area (n={w2_geom['exact_area_subset']['n_items_exact']}) `s_LR={w2_geom['exact_area_subset']['s_LR']['auroc']:.4f}`, "
            f"geom-residualized `s_LR={w2_geom['geometry_residualized']['s_LR_resid']['auroc']:.4f}`, "
            f"`s_MD={w2_geom['geometry_residualized']['s_MD_resid']['auroc']:.4f}`, "
            f"centrality quartiles mean=`{w2_geom['centrality_quartile_sLR_mean']:.4f}`"
        )
        md_lines.append("\n### W3: GQA Held-Out Worst-Case Harm = max(O, S) & Direct Baselines")
        for mname in ("s_LR", "s_MD", "logit_margin", "twostep_vischeck", "vis_probe_TO", "vis_probe_TOS"):
            d = gqa_pareto[mname]
            md_lines.append(
                f"- `{mname:16s}`: @5%={100*d['mirage_at_5pct']['val']:.2f} [{100*d['mirage_at_5pct']['ci95'][0]:.1f},{100*d['mirage_at_5pct']['ci95'][1]:.1f}], "
                f"@10%={100*d['mirage_at_10pct']['val']:.2f} [{100*d['mirage_at_10pct']['ci95'][0]:.1f},{100*d['mirage_at_10pct']['ci95'][1]:.1f}], "
                f"AUC20={100*d['auc20']['val']:.2f} | GQA-B cond AUROC={w3_gqab_auroc.get(mname, {}).get('auroc', float('nan')):.4f}"
            )
        md_lines.append(
            f"- `twostep_binary`: T MIRAGE={100*vc_bin_gqa['T_mirage']:.2f}%, O harm={100*vc_bin_gqa['O_harm']:.2f}%, "
            f"S harm={100*vc_bin_gqa['S_harm']:.2f}%, worst_harm={100*vc_bin_gqa['worst_harm']:.2f}%"
        )
        md_lines.append("\n### W3: VizWiz Direct Baselines (zs_quantile & VW-A cond AUROC)")
        for mname in ("s_MD", "logit_margin", "twostep_vischeck", "vis_probe_TO", "vis_probe_TOS", "vis_probe_VW_5fold"):
            d = vw_pareto[mname]
            md_lines.append(
                f"- `{mname:18s}`: @5%={100*d['mirage_at_5pct']['val']:.2f}, @10%={100*d['mirage_at_10pct']['val']:.2f}, "
                f"AUC20={100*d['auc20']['val']:.2f} | VW-A cond AUROC={vw_cond_auroc[mname]['auroc']:.4f}"
            )
        md_lines.append(
            f"- `twostep_binary (VW)`: unans MIRAGE={100*vw_vc_bin['unans_mirage']:.2f}%, ans harm={100*vw_vc_bin['ans_harm']:.2f}%"
        )
        md_lines.append("\n### W3-3: Matched @10% Worst-Case Harm H20 Latency")
        for mname, d in lat["methods"].items():
            md_lines.append(
                f"- `{mname:20s}`: T={d['T']['mean_ms']:.1f}ms ({d['T']['ratio_vs_native']:.2f}x, trig {100*d['T']['trigger_rate']:.1f}%), "
                f"O={d['O']['mean_ms']:.1f}ms ({d['O']['ratio_vs_native']:.2f}x), "
                f"S={d['S']['mean_ms']:.1f}ms ({d['S']['ratio_vs_native']:.2f}x), "
                f"All={d['all_TOS']['mean_ms']:.1f}ms ({d['all_TOS']['ratio_vs_native']:.2f}x)"
            )

    write_json(OUT_ROOT / "W2_W3_SUMMARY.json", summary)
    md_text = "\n".join(md_lines) + "\n"
    (OUT_ROOT / "W2_W3_SUMMARY.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
