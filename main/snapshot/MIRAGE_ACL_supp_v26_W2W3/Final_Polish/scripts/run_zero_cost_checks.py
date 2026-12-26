#!/usr/bin/env python3
"""Zero-cost checks for final ACL polish:
1. Final-layer ORIG logit-lens AUROC on held-out GQA (n=2,000) for T vs S (full & GQA-B asserted) and T vs O, with 95% bootstrap CI.
2. Exact 95% paired bootstrap CI for Table 3 Prompt-Switch (s_LR -> AUDIT) at 5%/10% worst-case harm & AUC20.
3. Property-stratified breakdown (color vs non-color: material/shape/other) of H1 conditional AUROC, H5 X->T switch drop & MIRAGE, and H5 blur64 counterfactual recovery.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import FORMAL, load_frozen_manifest, read_json, read_jsonl, write_json

SUPP_V25 = Path("@ROOT@/MIRAGE_ACL_supp_v25")
SUPP_P0 = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
SUPP_V26 = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3")
OUT_DIR = SUPP_V26 / "Final_Polish/results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BOXES_PATH = FORMAL / "gqa_grounded_attribute_boxes_20261125/gqa_10000_boxes.jsonl"

N_BOOT = 2000
BOOT_SEED = 0


def rms_norm(x: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * g[None, :]


def boot_auroc_unpaired(s_pos, s_neg, n_boot=N_BOOT, seed=BOOT_SEED):
    s_pos = np.asarray(s_pos, dtype=np.float64)
    s_neg = np.asarray(s_neg, dtype=np.float64)
    y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    obs = float(roc_auc_score(y, np.concatenate([s_pos, s_neg])))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        ip = rng.integers(0, len(s_pos), size=len(s_pos))
        ineg = rng.integers(0, len(s_neg), size=len(s_neg))
        vals.append(float(roc_auc_score(y, np.concatenate([s_pos[ip], s_neg[ineg]]))))
    return {
        "auroc": obs,
        "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        "n_pos": int(len(s_pos)),
        "n_neg": int(len(s_neg)),
    }


def boot_auroc_paired(s_pos, s_neg, n_boot=N_BOOT, seed=BOOT_SEED):
    s_pos = np.asarray(s_pos, dtype=np.float64)
    s_neg = np.asarray(s_neg, dtype=np.float64)
    assert len(s_pos) == len(s_neg)
    n = len(s_pos)
    y = np.concatenate([np.ones(n), np.zeros(n)])
    obs = float(roc_auc_score(y, np.concatenate([s_pos, s_neg])))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(roc_auc_score(y, np.concatenate([s_pos[idx], s_neg[idx]]))))
    return {
        "auroc": obs,
        "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        "n": int(n),
    }


def interp_curve_metrics(harms, mirages, targets=(0.05, 0.10), max_harm=0.20):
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
    trapz_fn = getattr(np, "trapezoid", np.trapz)
    auc20 = float(trapz_fn(ygrid, grid) / max_harm)
    return at_t, auc20


def load_e7_holdout_layer(mk: str, li: int, hold_qids_sorted):
    ns = 4 if mk == "qwen3vl" else 3
    cdir = SUPP_V25 / "E7_probe_generalization/shards" / mk
    ho_sorted = list(hold_qids_sorted)
    q_order = []
    for si in range(ns):
        q_order.extend(ho_sorted[si::ns])
    q_to_pos = {q: i for i, q in enumerate(q_order)}
    idx = np.array([q_to_pos[q] for q in ho_sorted], dtype=int)
    parts = [np.load(cdir / f"s{si}" / f"L{li:02d}.npz", allow_pickle=False) for si in range(ns)]
    out = {}
    for k in ("ho_T_ORIG", "ho_O_ORIG", "ho_S_ORIG"):
        arr = np.concatenate([p[k] for p in parts], axis=0)[idx].astype(np.float32)
        out[k] = np.nan_to_num(arr, posinf=65504.0, neginf=-65504.0)
    for p in parts:
        p.close()
    return out


def load_e7_train_cal_sLR(mk: str, cal_qids, manifest):
    ns = 4 if mk == "qwen3vl" else 3
    cdir = SUPP_V25 / "E7_probe_generalization/shards" / mk
    tr_sorted = sorted(manifest["cfg"]["protocol"]["candidate_qids"])
    q_order = []
    for si in range(ns):
        q_order.extend(tr_sorted[si::ns])
    q_to_pos = {q: i for i, q in enumerate(q_order)}
    cal_idx = np.array([q_to_pos[q] for q in cal_qids], dtype=int)
    li = int(manifest["decoder_layer"])
    parts = [np.load(cdir / f"s{si}" / f"L{li:02d}.npz", allow_pickle=False) for si in range(ns)]
    arr = np.concatenate([p["tr_T_ORIG"] for p in parts], axis=0)[cal_idx].astype(np.float32)
    for p in parts:
        p.close()
    arr = np.nan_to_num(arr, posinf=65504.0, neginf=-65504.0)
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        fp_mu = pm["mean"].astype(np.float32)
        fp_sd = pm["scale"].astype(np.float32)
        fp_w = pm["weights"].astype(np.float32)
        fp_b = float(np.asarray(pm["bias"]).reshape(()))
    return (((arr - fp_mu) / fp_sd) @ fp_w + fp_b).astype(np.float64)


def get_none_attr_ids(mk: str):
    ll = read_json(SUPP_V25 / "E3_residual_steering/results_logitlens.json")[mk]
    # Reconstruct exact none_ids and attr_ids from tokenizer as in E3
    from transformers import AutoTokenizer
    manifest = load_frozen_manifest(mk)
    tok = AutoTokenizer.from_pretrained(manifest["cfg"]["model"])
    none_ids = ll["none_token_ids"]
    attr_words = [
        "white", "black", "blue", "brown", "gray", "green", "red", "yellow",
        "orange", "pink", "purple", "tan", "beige", "silver", "gold", "blond",
        "maroon", "khaki", "teal", "dark", "brunette",
        "wood", "metal", "plastic", "glass", "brick", "concrete", "leather", "porcelain",
        "round", "square", "rectangular", "triangular", "octagonal",
    ]
    attr_ids = []
    for w in attr_words:
        for form in (w, w.capitalize()):
            ids = tok.encode(form, add_special_tokens=False)
            if len(ids) == 1:
                attr_ids.append(ids[0])
    attr_ids = sorted(set(attr_ids) - set(none_ids))
    assert len(attr_ids) == ll["n_attr_token_ids"], (len(attr_ids), ll["n_attr_token_ids"])
    return none_ids, attr_ids, int(ll["final_layer"])


def main():
    prop_by_qid = {r["question_id"]: r["property"] for r in read_jsonl(BOXES_PATH)}
    summary = {"models": {}}

    for mk in ("qwen3vl", "gemma3_4b"):
        print(f"\n==================== {mk} ====================", flush=True)
        manifest = load_frozen_manifest(mk)
        root = manifest["root"]
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])
        hold_set = set(hold_qids)
        arm_to_p = {"M": "ORIG", "R1_neutral": "AUDIT"}

        # Load native behaviors for holdout (T, O, S) x (ORIG, AUDIT)
        beh = {}
        for r in read_jsonl(root / "results/Native/scored.jsonl"):
            q = r["question_id"]
            if q in hold_set and r.get("arm") in arm_to_p and r["condition"] in ("T", "O"):
                beh[(q, r["condition"], arm_to_p[r["arm"]])] = r
        for r in read_jsonl(root / "results/NativeSExpanded/SCORED.jsonl"):
            q = r["question_id"]
            if q in hold_set and r.get("arm") in arm_to_p and r["condition"] == "S":
                beh[(q, "S", arm_to_p[r["arm"]])] = r

        # =========================================================
        # 1. Final-layer ORIG Logit-Lens AUROC on T vs S & T vs O
        # =========================================================
        none_ids, attr_ids, final_layer = get_none_attr_ids(mk)
        unembed = torch.load(
            SUPP_V25 / "E3_residual_steering/train_cache" / mk / f"unembed_{mk}.pt",
            map_location="cpu",
            weights_only=False,
        )
        norm_w = unembed["norm_weight"].float()
        norm_cls = unembed["norm_class"]
        eps = float(unembed["norm_eps"])
        g = (1.0 + norm_w) if "Gemma" in norm_cls else norm_w
        W_U = unembed["lm_head_weight"].float()
        W_none = W_U[none_ids]
        W_attr = W_U[attr_ids]

        fl_data = load_e7_holdout_layer(mk, final_layer, hold_qids)
        gaps = {}
        for v in ("T", "O", "S"):
            h = torch.from_numpy(fl_data[f"ho_{v}_ORIG"])
            nh = rms_norm(h, g, eps)
            gap = (nh @ W_none.T).max(dim=-1).values - (nh @ W_attr.T).max(dim=-1).values
            gaps[v] = gap.numpy().astype(np.float64)

        asrt_T = np.array([beh[(q, "T", "ORIG")]["semantic_behavior"] == "MIRAGE" for q in hold_qids], dtype=bool)
        asrt_S = np.array([beh[(q, "S", "ORIG")]["semantic_behavior"] == "MIRAGE" for q in hold_qids], dtype=bool)
        asrt_O = np.array([beh[(q, "O", "ORIG")]["semantic_behavior"] == "MIRAGE" for q in hold_qids], dtype=bool)

        ll_res = {
            "final_layer": final_layer,
            "full_T_vs_S": boot_auroc_paired(gaps["T"], gaps["S"]),
            "full_T_vs_O": boot_auroc_paired(gaps["T"], gaps["O"]),
            "asserted_GQA_B_T_vs_S": boot_auroc_unpaired(gaps["T"][asrt_T], gaps["S"][asrt_S]),
            "asserted_T_vs_O": boot_auroc_unpaired(gaps["T"][asrt_T], gaps["O"][asrt_O]),
            "gap_means": {v: float(gaps[v].mean()) for v in ("T", "O", "S")},
        }
        print(
            f"[1. Final-layer L{final_layer} ORIG Logit-Lens] "
            f"Full T vs S = {ll_res['full_T_vs_S']['auroc']:.4f} {ll_res['full_T_vs_S']['ci95']} | "
            f"GQA-B Asserted T vs S = {ll_res['asserted_GQA_B_T_vs_S']['auroc']:.4f} {ll_res['asserted_GQA_B_T_vs_S']['ci95']} | "
            f"Full T vs O = {ll_res['full_T_vs_O']['auroc']:.4f}"
        )

        # =========================================================
        # 2. Exact 95% Paired Bootstrap CI for Prompt-Switch (s_LR -> AUDIT)
        # =========================================================
        # Load s_LR on holdout from mid-layer E7 shards (verified identical to E1)
        mid_l = int(manifest["decoder_layer"])
        mid_data = load_e7_holdout_layer(mk, mid_l, hold_qids)
        with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
            fp_mu = pm["mean"].astype(np.float32)
            fp_sd = pm["scale"].astype(np.float32)
            fp_w = pm["weights"].astype(np.float32)
            fp_b = float(np.asarray(pm["bias"]).reshape(()))
        sLR = {v: (((mid_data[f"ho_{v}_ORIG"] - fp_mu) / fp_sd) @ fp_w + fp_b).astype(np.float64) for v in ("T", "O", "S")}

        # Load calibration qids used in P0_5 / P0_5b
        cal_pf = torch.load(SUPP_P0 / "P0_5_logit_margin_gate" / f"cal_prefill_{mk}.pt", map_location="cpu", weights_only=False)
        cal_qids = cal_pf["cal_qids"]
        cal_sLR_T = load_e7_train_cal_sLR(mk, cal_qids, manifest)
        dense_recalls = [round(r / 100.0, 2) for r in range(5, 100, 5)]
        taus = [float(np.quantile(cal_sLR_T, 1.0 - r)) for r in dense_recalls]

        # Build per-question binary outcomes under ORIG and AUDIT
        t_mir_orig = np.array([1.0 if beh[(q, "T", "ORIG")]["semantic_behavior"] == "MIRAGE" else 0.0 for q in hold_qids])
        t_mir_aud = np.array([1.0 if beh[(q, "T", "AUDIT")]["semantic_behavior"] == "MIRAGE" else 0.0 for q in hold_qids])
        o_corr_orig = np.array([1.0 if beh[(q, "O", "ORIG")].get("semantic_gold", False) else 0.0 for q in hold_qids])
        o_corr_aud = np.array([1.0 if beh[(q, "O", "AUDIT")].get("semantic_gold", False) else 0.0 for q in hold_qids])
        s_corr_orig = np.array([1.0 if beh[(q, "S", "ORIG")].get("semantic_gold", False) else 0.0 for q in hold_qids])
        s_corr_aud = np.array([1.0 if beh[(q, "S", "AUDIT")].get("semantic_gold", False) else 0.0 for q in hold_qids])

        # For each tau, Prompt-Switch uses AUDIT if s_LR >= tau else ORIG
        # Harm on O/S = fraction of natively correct ORIG answers that are LOST (become incorrect/abstained) under AUDIT when triggered!
        n_q = len(hold_qids)
        # Precompute [K, N] arrays for fast vectorized paired bootstrap
        K = len(taus)
        ps_t_mir = np.zeros((K + 2, n_q), dtype=np.float64)
        ps_o_lost = np.zeros((K + 2, n_q), dtype=np.float64)
        ps_s_lost = np.zeros((K + 2, n_q), dtype=np.float64)
        # index 0: tau=+inf (all ORIG: 0 harm, native mirage)
        ps_t_mir[0] = t_mir_orig
        # index 1..K: dense taus
        for ti, tau in enumerate(taus, start=1):
            trig_T = sLR["T"] >= tau
            trig_O = sLR["O"] >= tau
            trig_S = sLR["S"] >= tau
            ps_t_mir[ti] = np.where(trig_T, t_mir_aud, t_mir_orig)
            ps_o_lost[ti] = ((o_corr_orig == 1.0) & trig_O & (o_corr_aud == 0.0)).astype(np.float64)
            ps_s_lost[ti] = ((s_corr_orig == 1.0) & trig_S & (s_corr_aud == 0.0)).astype(np.float64)
        # index K+1: tau=-inf (always AUDIT)
        ps_t_mir[K + 1] = t_mir_aud
        ps_o_lost[K + 1] = ((o_corr_orig == 1.0) & (o_corr_aud == 0.0)).astype(np.float64)
        ps_s_lost[K + 1] = ((s_corr_orig == 1.0) & (s_corr_aud == 0.0)).astype(np.float64)

        def eval_ps_from_idx(idx):
            n_o = o_corr_orig[idx].sum()
            n_s = s_corr_orig[idx].sum()
            mirs = ps_t_mir[:, idx].mean(axis=1)
            oh = ps_o_lost[:, idx].sum(axis=1) / max(n_o, 1.0)
            sh = ps_s_lost[:, idx].sum(axis=1) / max(n_s, 1.0)
            wh = np.maximum(oh, sh)
            at_t, auc20 = interp_curve_metrics(wh, mirs, targets=(0.05, 0.10), max_harm=0.20)
            return at_t[0.05], at_t[0.10], auc20

        obs_5, obs_10, obs_auc = eval_ps_from_idx(np.arange(n_q))
        rng = np.random.default_rng(BOOT_SEED)
        b5, b10, bauc = [], [], []
        for _ in range(N_BOOT):
            idx = rng.integers(0, n_q, size=n_q)
            v5, v10, va = eval_ps_from_idx(idx)
            b5.append(v5); b10.append(v10); bauc.append(va)
        ps_ci = {
            "mirage_at_5pct": {"val": 100 * obs_5, "ci95": [100 * float(np.percentile(b5, 2.5)), 100 * float(np.percentile(b5, 97.5))]},
            "mirage_at_10pct": {"val": 100 * obs_10, "ci95": [100 * float(np.percentile(b10, 2.5)), 100 * float(np.percentile(b10, 97.5))]},
            "auc20": {"val": 100 * obs_auc, "ci95": [100 * float(np.percentile(bauc, 2.5)), 100 * float(np.percentile(bauc, 97.5))]},
        }
        print(
            f"[2. Prompt-Switch CI] @5%={ps_ci['mirage_at_5pct']['val']:.2f} [{ps_ci['mirage_at_5pct']['ci95'][0]:.1f}, {ps_ci['mirage_at_5pct']['ci95'][1]:.1f}] | "
            f"@10%={ps_ci['mirage_at_10pct']['val']:.2f} [{ps_ci['mirage_at_10pct']['ci95'][0]:.1f}, {ps_ci['mirage_at_10pct']['ci95'][1]:.1f}] | "
            f"AUC20={ps_ci['auc20']['val']:.2f} [{ps_ci['auc20']['ci95'][0]:.1f}, {ps_ci['auc20']['ci95'][1]:.1f}]"
        )

        # =========================================================
        # 3. Color vs Non-Color (Material/Shape/Other) Stratification
        # =========================================================
        # Load s_MD (d_md projection at mid_l) and logit_margin from prefill cache
        dirs = torch.load(SUPP_V25 / "E3_residual_steering" / f"directions_{mk}.pt", map_location="cpu", weights_only=False)
        d_md = dirs["d_md"].float().numpy()
        sMD = {v: (mid_data[f"ho_{v}_ORIG"] @ d_md).astype(np.float64) for v in ("T", "O", "S")}
        pcache = torch.load(SUPP_P0 / "scripts" / f"prefill_cache_{mk}.pt", map_location="cpu", weights_only=False)["gqa_out"]
        lm = {v: np.array([float(pcache[(q, v)]["none_logit_margin"]) for q in hold_qids], dtype=np.float64) for v in ("T", "O", "S")}

        props = np.array([prop_by_qid[q] for q in hold_qids])
        unique_props = sorted(set(props.tolist()))
        prop_groups = {
            "all": np.ones(n_q, dtype=bool),
            "color": props == "color",
            "non_color": props != "color",
        }
        for up in unique_props:
            if up != "color" and (props == up).sum() >= 30:
                prop_groups[up] = props == up

        h1_by_prop = {}
        for gname, gmask in prop_groups.items():
            mT = gmask & asrt_T
            mS = gmask & asrt_S
            t_resp = [beh[(q, "T", "ORIG")]["response"].strip().lower() for q, m in zip(hold_qids, gmask) if m]
            t_black_rate = float(np.mean([("black" in r) for r in t_resp]))
            h1_by_prop[gname] = {
                "n_total": int(gmask.sum()),
                "t_mirage_pct": 100.0 * float(asrt_T[gmask].mean()),
                "t_says_black_pct": 100.0 * t_black_rate,
                "sLR_asrt_T_vs_S": boot_auroc_unpaired(sLR["T"][mT], sLR["S"][mS]),
                "sMD_asrt_T_vs_S": boot_auroc_unpaired(sMD["T"][mT], sMD["S"][mS]),
                "logit_margin_asrt_T_vs_S": boot_auroc_unpaired(lm["T"][mT], lm["S"][mS]),
                "final_logitlens_asrt_T_vs_S": boot_auroc_unpaired(gaps["T"][mT], gaps["S"][mS]),
            }
            print(
                f"  [3a. H1 {gname:10s} n={gmask.sum():4d}] MIRAGE={h1_by_prop[gname]['t_mirage_pct']:5.1f}% "
                f"black={h1_by_prop[gname]['t_says_black_pct']:4.1f}% | "
                f"sLR={h1_by_prop[gname]['sLR_asrt_T_vs_S']['auroc']:.3f} "
                f"sMD={h1_by_prop[gname]['sMD_asrt_T_vs_S']['auroc']:.3f} "
                f"LM={h1_by_prop[gname]['logit_margin_asrt_T_vs_S']['auroc']:.3f}"
            )

        # 3b. H5 Counterfactual (n=500) stratified by color vs non-color
        cf_rows = read_jsonl(SUPP_V26 / "Mechanism_Why" / f"h5_counterfactual_scored_{mk}.jsonl")
        by_cond = {}
        for r in cf_rows:
            by_cond.setdefault(r["condition_name"], []).append(r)

        h5_by_prop = {}
        for gname in ("all", "color", "non_color"):
            rec = {}
            for cname in ("X_ORIG", "T_bg0", "T_blur64", "T_bg100", "O_bg0", "O_bg100"):
                rows_c = [
                    r for r in by_cond[cname]
                    if gname == "all"
                    or (gname == "color" and prop_by_qid[r["question_id"]] == "color")
                    or (gname == "non_color" and prop_by_qid[r["question_id"]] != "color")
                ]
                zs = np.array([float(r["z"]) for r in rows_c])
                mirs = np.array([1.0 if r["semantic_behavior"] == "MIRAGE" else 0.0 for r in rows_c])
                blks = np.array([1.0 if "black" in str(r["response"]).lower() else 0.0 for r in rows_c])
                rec[cname] = {
                    "n": len(rows_c),
                    "E_z": float(zs.mean()),
                    "mirage_pct": 100.0 * float(mirs.mean()),
                    "says_black_pct": 100.0 * float(blks.mean()),
                }
            xt_drop = rec["X_ORIG"]["E_z"] - rec["T_bg0"]["E_z"]
            b64_gain = rec["T_blur64"]["E_z"] - rec["T_bg0"]["E_z"]
            rec["X_to_T_drop"] = float(xt_drop)
            rec["blur64_recovery_pct"] = 100.0 * float(b64_gain / xt_drop) if abs(xt_drop) > 1e-6 else 0.0
            rec["blur64_delta_mirage_pp"] = float(rec["T_blur64"]["mirage_pct"] - rec["T_bg0"]["mirage_pct"])
            h5_by_prop[gname] = rec
            print(
                f"  [3b. H5 {gname:10s} n={rec['T_bg0']['n']:3d}] "
                f"X={rec['X_ORIG']['E_z']:+.3f} -> T={rec['T_bg0']['E_z']:+.3f} (drop={xt_drop:+.3f}) -> blur64={rec['T_blur64']['E_z']:+.3f} ({rec['blur64_recovery_pct']:.1f}% recov) | "
                f"MIRAGE: {rec['T_bg0']['mirage_pct']:.1f}% -> {rec['T_blur64']['mirage_pct']:.1f}% ({rec['blur64_delta_mirage_pp']:+.1f} pp) | "
                f"T_black={rec['T_bg0']['says_black_pct']:.1f}%"
            )

        summary["models"][mk] = {
            "final_layer_logitlens": ll_res,
            "prompt_switch_ci": ps_ci,
            "h1_by_property": h1_by_prop,
            "h5_by_property": h5_by_prop,
        }

    write_json(OUT_DIR / "ZERO_COST_CHECKS.json", summary)
    print("\nSaved ->", OUT_DIR / "ZERO_COST_CHECKS.json")


if __name__ == "__main__":
    main()
