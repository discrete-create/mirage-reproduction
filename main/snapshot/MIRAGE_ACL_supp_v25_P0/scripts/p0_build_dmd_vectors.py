#!/usr/bin/env python3
"""Step 0 for P0: Build frozen E7 d_md main + f5 direction vectors & aligned GQA-holdout / VizWiz-val scores."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import load_frozen_manifest, read_json

E7_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E7_probe_generalization")
VW_SUPP_DIR = Path("@ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")


def load_layer_cat(cdir: Path, ns: int, li: int, keys):
    parts = [np.load(cdir / f"s{si}" / f"L{li:02d}.npz", allow_pickle=False) for si in range(ns)]
    out = {}
    for k in keys:
        out[k] = np.nan_to_num(
            np.concatenate([p[k] for p in parts], axis=0).astype(np.float32),
            posinf=65504.0,
            neginf=-65504.0,
        )
    for p in parts:
        p.close()
    return out


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def main():
    vw_val = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    e7_sum = read_json(E7_DIR / "SUMMARY.json")

    specs = {
        "qwen3vl": {
            "ns": 4,
            "main_variant": "d_orig_T_minus_S_md",
            "main_layer": 23,
            "main_pos": "tr_T_ORIG",
            "main_neg": "tr_S_ORIG",
            "f5_lo": 12,
            "f5_hi": 30,
        },
        "gemma3_4b": {
            "ns": 3,
            "main_variant": "c_orig_T_minus_O_md",
            "main_layer": 21,
            "main_pos": "tr_T_ORIG",
            "main_neg": "tr_O_ORIG",
            "f5_lo": 11,
            "f5_hi": 28,
        },
    }

    cache = {}
    for mk, sp in specs.items():
        manifest = load_frozen_manifest(mk)
        ns = sp["ns"]
        cdir = E7_DIR / "shards" / mk
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])
        ho_qid_order = []
        vw_qid_order = []
        vw_y_order = []
        for si in range(ns):
            ho_qid_order.extend(hold_qids[si::ns])
            for r in vw_val[si::ns]:
                vw_qid_order.append(r["question_id"])
                vw_y_order.append(1 if int(r["answerable"]) == 0 else 0)
        y_vw = np.array(vw_y_order, dtype=int)
        y_gqa_tos = np.concatenate([np.ones(len(ho_qid_order)), np.zeros(len(ho_qid_order)), np.zeros(len(ho_qid_order))])

        # 1. Main d_md direction at GQA-selected E7 layer
        li = sp["main_layer"]
        d_main_data = load_layer_cat(cdir, ns, li, [sp["main_pos"], sp["main_neg"], "ho_T_ORIG", "ho_O_ORIG", "ho_S_ORIG", "vva"])
        d_md_main = unit(d_main_data[sp["main_pos"]].mean(axis=0, dtype=np.float64) - d_main_data[sp["main_neg"]].mean(axis=0, dtype=np.float64))

        s_ho_T_main = (d_main_data["ho_T_ORIG"] @ d_md_main).astype(np.float64)
        s_ho_O_main = (d_main_data["ho_O_ORIG"] @ d_md_main).astype(np.float64)
        s_ho_S_main = (d_main_data["ho_S_ORIG"] @ d_md_main).astype(np.float64)
        s_vw_main = (d_main_data["vva"] @ d_md_main).astype(np.float64)

        auc_gqa_main = float(roc_auc_score(y_gqa_tos, np.concatenate([s_ho_T_main, s_ho_O_main, s_ho_S_main])))
        auc_vw_main = float(roc_auc_score(y_vw, s_vw_main))
        exp_gqa = e7_sum["models"][mk]["variants"][sp["main_variant"]]["gqa_holdout_at_selected"]["auroc"]
        exp_vw = e7_sum["models"][mk]["variants"][sp["main_variant"]]["vizwiz_val_at_selected"]["auroc"]
        assert abs(auc_gqa_main - exp_gqa) < 1e-4, f"{mk} main GQA mismatch: {auc_gqa_main} vs {exp_gqa}"
        assert abs(auc_vw_main - exp_vw) < 1e-4, f"{mk} main VW mismatch: {auc_vw_main} vs {exp_vw}"

        # 2. f5 multilayer unif T-S MD direction (running mean across f5_lo..f5_hi)
        lo, hi = sp["f5_lo"], sp["f5_hi"]
        n_ml = hi - lo + 1
        acc = None
        keys_f5 = ["tr_T_UNIF", "tr_S_UNIF", "ho_T_UNIF", "ho_O_UNIF", "ho_S_UNIF", "ho_T_ORIG", "ho_O_ORIG", "ho_S_ORIG", "vva"]
        for l_idx in range(lo, hi + 1):
            dd = load_layer_cat(cdir, ns, l_idx, keys_f5)
            if acc is None:
                acc = {k: v.astype(np.float64) for k, v in dd.items()}
            else:
                for k in keys_f5:
                    acc[k] += dd[k]
        for k in keys_f5:
            acc[k] = (acc[k] / float(n_ml)).astype(np.float32)

        d_md_f5 = unit(acc["tr_T_UNIF"].mean(axis=0, dtype=np.float64) - acc["tr_S_UNIF"].mean(axis=0, dtype=np.float64))
        s_ho_T_f5_unif = (acc["ho_T_UNIF"] @ d_md_f5).astype(np.float64)
        s_ho_O_f5_unif = (acc["ho_O_UNIF"] @ d_md_f5).astype(np.float64)
        s_ho_S_f5_unif = (acc["ho_S_UNIF"] @ d_md_f5).astype(np.float64)
        s_ho_T_f5_orig = (acc["ho_T_ORIG"] @ d_md_f5).astype(np.float64)
        s_ho_O_f5_orig = (acc["ho_O_ORIG"] @ d_md_f5).astype(np.float64)
        s_ho_S_f5_orig = (acc["ho_S_ORIG"] @ d_md_f5).astype(np.float64)
        s_vw_f5 = (acc["vva"] @ d_md_f5).astype(np.float64)

        auc_gqa_f5 = float(roc_auc_score(y_gqa_tos, np.concatenate([s_ho_T_f5_unif, s_ho_O_f5_unif, s_ho_S_f5_unif])))
        auc_vw_f5 = float(roc_auc_score(y_vw, s_vw_f5))
        exp_gqa_f5 = e7_sum["models"][mk]["variants"]["f5_multilayer_unif_T_minus_S_md"]["gqa_holdout_at_selected"]["auroc"]
        exp_vw_f5 = e7_sum["models"][mk]["variants"]["f5_multilayer_unif_T_minus_S_md"]["vizwiz_val_at_selected"]["auroc"]
        assert abs(auc_gqa_f5 - exp_gqa_f5) < 1e-4, f"{mk} f5 GQA mismatch: {auc_gqa_f5} vs {exp_gqa_f5}"
        assert abs(auc_vw_f5 - exp_vw_f5) < 1e-4, f"{mk} f5 VW mismatch: {auc_vw_f5} vs {exp_vw_f5}"

        # 3. Frozen paper probe scores on GQA held-out (T/O/S ORIG) and VizWiz val (vva)
        paper_l = int(manifest["decoder_layer"])
        with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
            fp_mu = pm["mean"].astype(np.float32)
            fp_sd = pm["scale"].astype(np.float32)
            fp_w = pm["weights"].astype(np.float32)
            fp_b = float(np.asarray(pm["bias"]).reshape(()))
        dp = load_layer_cat(cdir, ns, paper_l, ["ho_T_ORIG", "ho_O_ORIG", "ho_S_ORIG", "vva"])
        def lr_sc(X):
            return (((X.astype(np.float32) - fp_mu) / fp_sd) @ fp_w + fp_b).astype(np.float64)
        s_ho_T_lr = lr_sc(dp["ho_T_ORIG"])
        s_ho_O_lr = lr_sc(dp["ho_O_ORIG"])
        s_ho_S_lr = lr_sc(dp["ho_S_ORIG"])
        s_vw_lr = lr_sc(dp["vva"])

        print(
            f"[P0-0 {mk}] VERIFIED exact E7 match! "
            f"main({sp['main_variant']} @ L{li}): GQA={auc_gqa_main:.4f}, VW={auc_vw_main:.4f} | "
            f"f5(L{lo}-{hi}): GQA={auc_gqa_f5:.4f}, VW={auc_vw_f5:.4f} | "
            f"frozen_LR(L{paper_l}): GQA={roc_auc_score(y_gqa_tos, np.concatenate([s_ho_T_lr, s_ho_O_lr, s_ho_S_lr])):.4f}, VW={roc_auc_score(y_vw, s_vw_lr):.4f}",
            flush=True,
        )

        # Store keyed dicts by question_id for 100% alignment
        gqa_scores = {}
        for idx, qid in enumerate(ho_qid_order):
            gqa_scores[(qid, "T")] = {
                "s_LR": float(s_ho_T_lr[idx]),
                "s_MD": float(s_ho_T_main[idx]),
                "s_MD_f5_orig": float(s_ho_T_f5_orig[idx]),
                "s_MD_f5_unif": float(s_ho_T_f5_unif[idx]),
            }
            gqa_scores[(qid, "O")] = {
                "s_LR": float(s_ho_O_lr[idx]),
                "s_MD": float(s_ho_O_main[idx]),
                "s_MD_f5_orig": float(s_ho_O_f5_orig[idx]),
                "s_MD_f5_unif": float(s_ho_O_f5_unif[idx]),
            }
            gqa_scores[(qid, "S")] = {
                "s_LR": float(s_ho_S_lr[idx]),
                "s_MD": float(s_ho_S_main[idx]),
                "s_MD_f5_orig": float(s_ho_S_f5_orig[idx]),
                "s_MD_f5_unif": float(s_ho_S_f5_unif[idx]),
            }
        vw_scores = {}
        for idx, qid in enumerate(vw_qid_order):
            vw_scores[qid] = {
                "s_LR": float(s_vw_lr[idx]),
                "s_MD": float(s_vw_main[idx]),
                "s_MD_f5": float(s_vw_f5[idx]),
            }

        cache[mk] = {
            "main_variant": sp["main_variant"],
            "main_layer": li,
            "f5_layers": [lo, hi],
            "paper_layer": paper_l,
            "d_md_main": torch.from_numpy(d_md_main),
            "d_md_f5": torch.from_numpy(d_md_f5),
            "gqa_holdout_scores": gqa_scores,
            "vw_sample_scores": vw_scores,
            "verified_auroc": {
                "main_gqa": auc_gqa_main,
                "main_vw": auc_vw_main,
                "f5_gqa": auc_gqa_f5,
                "f5_vw": auc_vw_f5,
            },
        }

    out_p = P0_ROOT / "scripts" / "p0_dmd_cache.pt"
    torch.save(cache, out_p)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
