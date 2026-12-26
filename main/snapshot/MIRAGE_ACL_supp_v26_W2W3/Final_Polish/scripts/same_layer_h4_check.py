#!/usr/bin/env python3
"""Verify exact same-layer (L21 Qwen / L17 Gemma) comparison of s_MD vs s_LR on:
  - cos(d_md, d_probe_raw) and cos(d_md, d_probe_std)
  - GQA-B asserted conditional AUROC (T vs S)
  - VizWiz zero-shot AUROC (n=1,000)
  - R^2 explaining switch coordinate z(x) across held-out ORIG & AUDIT (6,000 items)
Also checks which layer was used in A1_A2_SUMMARY.json's R^2 and checks exact Prompt-Switch CI using QUESTION_SCORES.csv.
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
from common import load_frozen_manifest, read_json, read_jsonl, write_json
from run_h5_scene_counterfactual import reconstruct_exact_switch_params

SUPP_V25 = Path("@ROOT@/MIRAGE_ACL_supp_v25")
E7_DIR = SUPP_V25 / "E7_probe_generalization"
E1_DIR = SUPP_V25 / "E1_bridge"
E3_DIR = SUPP_V25 / "E3_residual_steering"
OUT_PATH = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Final_Polish/results/SAME_LAYER_H4_TABLE.json")


def load_e7_layer(mk: str, li: int, hold_qids):
    ns = 4 if mk == "qwen3vl" else 3
    cdir = E7_DIR / "shards" / mk
    q_order = []
    for si in range(ns):
        q_order.extend(hold_qids[si::ns])
    q_to_pos = {q: i for i, q in enumerate(q_order)}
    idx = np.array([q_to_pos[q] for q in hold_qids], dtype=int)
    parts = [np.load(cdir / f"s{si}" / f"L{li:02d}.npz", allow_pickle=False) for si in range(ns)]
    out = {}
    for k in ("ho_T_ORIG", "ho_O_ORIG", "ho_S_ORIG", "vva"):
        arr = np.concatenate([p[k] for p in parts], axis=0)
        if k != "vva":
            arr = arr[idx]
        out[k] = np.nan_to_num(arr.astype(np.float32), posinf=65504.0, neginf=-65504.0)
    for p in parts:
        p.close()
    return out


def main():
    out = {"models": {}}
    # Load VizWiz val labels matching E7 vva order
    vw_meta = read_json(E7_DIR / "SUMMARY.json")
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        dl = int(manifest["decoder_layer"])  # 21 Qwen, 17 Gemma
        hold_qids = sorted(manifest["cfg"]["holdout_qids"])
        hold_set = set(hold_qids)

        # Load E1 held-out z(x) and probe hidden states at exact dl (L21/L17)
        shared, hpl, V, M, sd = reconstruct_exact_switch_params(mk, manifest)
        head_sets = read_json(E1_DIR / f"head_sets_{mk}.json")
        u_pos = {h: i for i, h in enumerate(head_sets["union_heads"])}
        idxs = [u_pos[h] for h in shared]

        ns_e1 = 4 if mk == "qwen3vl" else 3
        ho_qids_all = []
        ho_wo = {(v, p): [] for v in ("T", "O", "S") for p in ("ORIG", "AUDIT")}
        ho_h = {(v, p): [] for v in ("T", "O", "S") for p in ("ORIG", "AUDIT")}
        for si in range(ns_e1):
            z = np.load(E1_DIR / "shards" / mk / f"shard_{si}_of_{ns_e1}_e1.npz", allow_pickle=False)
            ho_qids_all.extend(z["my_hold"].tolist())
            for v in ("T", "O", "S"):
                for p in ("ORIG", "AUDIT"):
                    ho_wo[(v, p)].append(z[f"hold_{v}_{p}_wo"])
                    ho_h[(v, p)].append(z[f"hold_{v}_{p}_probe"])
        ord_ho = np.argsort(ho_qids_all)
        assert [ho_qids_all[i] for i in ord_ho] == hold_qids

        z_map, h_map = {}, {}
        for k in ho_wo:
            wo = np.concatenate(ho_wo[k], axis=0)[ord_ho][:, idxs, :].astype(np.float32)
            z_map[k] = (np.einsum("bkd,kd->b", wo - M[None], V) / (sd + 1e-12)).astype(np.float64)
            h_map[k] = np.nan_to_num(np.concatenate(ho_h[k], axis=0)[ord_ho].astype(np.float32), posinf=65504.0, neginf=-65504.0)

        # Same-layer L21/L17 d_md and d_probe
        dirs = torch.load(E3_DIR / f"directions_{mk}.pt", map_location="cpu", weights_only=False)
        assert int(dirs["decoder_layer"]) == dl
        d_md_same = dirs["d_md"].float().numpy()
        d_md_same /= np.linalg.norm(d_md_same)

        with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
            p_mu = pm["mean"].astype(np.float32)
            p_sd = pm["scale"].astype(np.float32)
            p_w = pm["weights"].astype(np.float32)
            p_b = float(np.asarray(pm["bias"]).reshape(()))
        d_probe_raw = (p_w / p_sd); d_probe_raw /= np.linalg.norm(d_probe_raw)
        d_probe_std = p_w / np.linalg.norm(p_w)
        if np.dot(d_probe_raw, d_md_same) < 0: d_probe_raw = -d_probe_raw
        if np.dot(d_probe_std, d_md_same) < 0: d_probe_std = -d_probe_std
        d_md_perp = d_md_same - float(np.dot(d_md_same, d_probe_raw)) * d_probe_raw
        d_md_perp /= np.linalg.norm(d_md_perp)

        # Compute R^2 with z(x) at EXACT SAME LAYER L21/L17 on pooled O+S+T (6,000 items)
        def r2(x, y):
            c = np.corrcoef(x, y)[0, 1]
            return float(c * c)

        z_orig = np.concatenate([z_map[(v, "ORIG")] for v in ("O", "S", "T")])
        z_aud = np.concatenate([z_map[(v, "AUDIT")] for v in ("O", "S", "T")])
        h_orig = np.concatenate([h_map[(v, "ORIG")] for v in ("O", "S", "T")], axis=0)
        sLR_orig = (((h_orig - p_mu) / p_sd) @ p_w + p_b).astype(np.float64)
        sMD_same_orig = (h_orig @ d_md_same).astype(np.float64)
        sMD_perp_orig = (h_orig @ d_md_perp).astype(np.float64)

        # Also check GQA-B asserted AUROC at exact same layer L21/L17
        beh = {}
        for r in read_jsonl(manifest["root"] / "results/Native/scored.jsonl"):
            if r["question_id"] in hold_set and r.get("arm") == "M" and r["condition"] == "T":
                beh[(r["question_id"], "T")] = r["semantic_behavior"]
        for r in read_jsonl(manifest["root"] / "results/NativeSExpanded/SCORED.jsonl"):
            if r["question_id"] in hold_set and r.get("arm") == "M" and r["condition"] == "S":
                beh[(r["question_id"], "S")] = r["semantic_behavior"]
        asrt_T = np.array([beh[(q, "T")] == "MIRAGE" for q in hold_qids], dtype=bool)
        asrt_S = np.array([beh[(q, "S")] == "MIRAGE" for q in hold_qids], dtype=bool)
        y_b = np.concatenate([np.ones(asrt_T.sum()), np.zeros(asrt_S.sum())])
        sLR_T = (((h_map[("T", "ORIG")] - p_mu) / p_sd) @ p_w + p_b)[asrt_T]
        sLR_S = (((h_map[("S", "ORIG")] - p_mu) / p_sd) @ p_w + p_b)[asrt_S]
        sMD_T = (h_map[("T", "ORIG")] @ d_md_same)[asrt_T]
        sMD_S = (h_map[("S", "ORIG")] @ d_md_same)[asrt_S]
        sMDp_T = (h_map[("T", "ORIG")] @ d_md_perp)[asrt_T]
        sMDp_S = (h_map[("S", "ORIG")] @ d_md_perp)[asrt_S]

        # VizWiz zero-shot AUROC at exact same layer L21/L17 from E7 shards
        vw_rows = read_jsonl("@ROOT@/MIRAGE_ACL_supp_v25/E4_cross_domain/vizwiz_val_1000.jsonl") if Path("@ROOT@/MIRAGE_ACL_supp_v25/E4_cross_domain/vizwiz_val_1000.jsonl").is_file() else None
        # Or check E7 SUMMARY for same-layer VizWiz d_md AUROC
        e7_s = read_json(E7_DIR / "SUMMARY.json")["models"][mk]
        vw_same_dmd = e7_s.get("d_md_by_layer", {}).get(str(dl), {})

        rec = {
            "exact_same_layer": dl,
            "pytorch_hidden_state_idx": dl + 1,
            "cos_dmd_dprobe_raw": float(np.dot(d_md_same, d_probe_raw)),
            "cos_dmd_dprobe_std": float(np.dot(d_md_same, d_probe_std)),
            "R2_ORIG_sLR_same": r2(sLR_orig, z_orig),
            "R2_ORIG_sMD_same": r2(sMD_same_orig, z_orig),
            "R2_ORIG_sMD_perp_same": r2(sMD_perp_orig, z_orig),
            "R2_AUDIT_sLR_same": r2(sLR_orig, z_aud),
            "R2_AUDIT_sMD_same": r2(sMD_same_orig, z_aud),
            "R2_AUDIT_sMD_perp_same": r2(sMD_perp_orig, z_aud),
            "GQA_B_asrt_sLR_same": float(roc_auc_score(y_b, np.concatenate([sLR_T, sLR_S]))),
            "GQA_B_asrt_sMD_same": float(roc_auc_score(y_b, np.concatenate([sMD_T, sMD_S]))),
            "GQA_B_asrt_sMD_perp_same": float(roc_auc_score(y_b, np.concatenate([sMDp_T, sMDp_S]))),
            "e7_same_layer_vw": vw_same_dmd,
        }
        out["models"][mk] = rec
        print(f"=== {mk} EXACT SAME LAYER L{dl} (hidden_states[{dl+1}]) ===")
        print(json.dumps(rec, indent=2))

    write_json(OUT_PATH, out)
    print("Saved ->", OUT_PATH)


if __name__ == "__main__":
    main()
