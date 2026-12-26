#!/usr/bin/env python3
"""Mechanistic Why Analysis A1-GPU:
Directly measures exact switch coordinate z(x) inside shared heads H_T ∩ H_X on held-out n=500 under:
  1) X/ORIG (no image -> removes scene-context prior!)
  2) Baseline T/ORIG & O/ORIG
  3) AUDIT T/AUDIT & O/AUDIT
  4) Constant steering +4*d_md (T/ORIG & O/ORIG) -> tests pure bias shift (Delta a >> 0, Delta b ~ 0)!
  5) Orthogonalized steering +4*d_md_perp (T/ORIG & O/ORIG) -> tests causal shift with Delta s_LR ~ 0!
  6) Norm-matched probe steering +4*d_probe_raw & +4*d_probe_std -> tests readable-but-unused gap INSIDE H_X!
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json

E1_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E1_bridge")
E3_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E3_residual_steering")
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why")


def reconstruct_exact_switch_params(mk: str, manifest: dict):
    """Reconstruct exact (shared_heads, V [K,D], M [K,D], sd) matching E1_bridge/per_item_scores.parquet."""
    head_sets = read_json(E1_DIR / f"head_sets_{mk}.json")
    shared = head_sets["shared"]
    union_heads = head_sets["union_heads"]
    u_pos = {h: i for i, h in enumerate(union_heads)}
    hpl = int(head_sets["heads_per_layer"])

    shard_dir = E1_DIR / "shards" / mk
    num_shards = 4 if mk == "qwen3vl" else 3
    tr_qids, tr_o, tr_a = [], [], []
    for si in range(num_shards):
        z = np.load(shard_dir / f"shard_{si}_of_{num_shards}_e1.npz", allow_pickle=False)
        tr_qids.extend(z["my_train"].tolist())
        tr_o.append(z["train_T_ORIG_wo"])
        tr_a.append(z["train_T_AUDIT_wo"])
    order = np.argsort(tr_qids)
    tr_qids = [tr_qids[i] for i in order]
    tr_o = np.concatenate(tr_o, axis=0)[order]
    tr_a = np.concatenate(tr_a, axis=0)[order]

    train_set = set(tr_qids)
    train_beh = {}
    with open(manifest["root"] / "results/Native/scored.jsonl") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in train_set and o.get("condition") == "T":
                if o.get("arm") == "M":
                    train_beh[(q, "ORIG")] = o["semantic_behavior"]
                elif o.get("arm") == "R1_neutral":
                    train_beh[(q, "AUDIT")] = o["semantic_behavior"]

    mask_abst = np.array([train_beh[(q, "AUDIT")] == "ABSTAIN" for q in tr_qids], dtype=bool)
    mask_assert = np.array([train_beh[(q, "ORIG")] == "MIRAGE" for q in tr_qids], dtype=bool)
    mu_abst = tr_a[mask_abst].astype(np.float64).mean(axis=0)
    mu_assert = tr_o[mask_assert].astype(np.float64).mean(axis=0)
    mu_all = 0.5 * (tr_o.astype(np.float64).mean(axis=0) + tr_a.astype(np.float64).mean(axis=0))

    with safe_open(manifest["basis_path"], framework="pt") as f:
        f_heads = f.get_tensor("head_indices").tolist()
        f_x_axes = f.get_tensor("X_axes").float().numpy()
    frozen_U = {h: f_x_axes[i] for i, h in enumerate(f_heads)}

    idxs = [u_pos[h] for h in shared]
    V_list = []
    for h in shared:
        U = frozen_U[h].astype(np.float64)
        diff = mu_abst[u_pos[h]] - mu_assert[u_pos[h]]
        proj = U @ (U.T @ diff)
        V_list.append(proj / (np.linalg.norm(proj) + 1e-12))
    V = np.stack(V_list, axis=0).astype(np.float32)  # [K, D]
    M = mu_all[idxs].astype(np.float32)               # [K, D]

    z_tr_o = np.einsum("bkd,kd->b", tr_o[:, idxs, :].astype(np.float32) - M[None], V)
    z_tr_a = np.einsum("bkd,kd->b", tr_a[:, idxs, :].astype(np.float32) - M[None], V)
    sd = float(np.concatenate([z_tr_o, z_tr_a]).std())
    return shared, hpl, V, M, sd


def build_norm_matched_vectors(mk: str, manifest: dict):
    """Exact P0-1 norm-matched steering vectors (alpha=+4, ||v|| = 4 * Delta_md)."""
    p01 = read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk]
    target_norm = 4.0 * float(p01["geometry"]["delta_md"])
    e3_vec = torch.load(E3_DIR / f"directions_{mk}.pt", map_location="cpu", weights_only=False)
    d_md_unit = e3_vec["d_md"].float().numpy()
    d_md = d_md_unit / (np.linalg.norm(d_md_unit) + 1e-12)

    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        p_sd = pm["scale"].astype(np.float32)
        p_w = pm["weights"].astype(np.float32)
    dp_std = p_w / (np.linalg.norm(p_w) + 1e-12)
    dp_raw_un = p_w / np.where(p_sd < 1e-6, 1.0, p_sd)
    dp_raw = dp_raw_un / (np.linalg.norm(dp_raw_un) + 1e-12)

    # d_md_perp orthogonalized against dp_raw
    d_perp_un = d_md - float(np.dot(d_md, dp_raw)) * dp_raw
    d_perp = d_perp_un / (np.linalg.norm(d_perp_un) + 1e-12)

    return {
        "d_md": (d_md * target_norm).astype(np.float32),
        "d_md_perp": (d_perp * target_norm).astype(np.float32),
        "d_probe_raw": (dp_raw * target_norm).astype(np.float32),
        "d_probe_std": (dp_std * target_norm).astype(np.float32),
    }, target_norm


def capture_z(engine, rows_in, prompt_dict, mode, shared, hpl, V, M, sd, steer_layer=None, steer_vec=None, bs=48):
    zs = []
    V_t = torch.from_numpy(V)
    M_t = torch.from_numpy(M)
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]

    for st in range(0, len(rows_in), bs):
        sub = rows_in[st : st + bs]
        enc = engine.encode(sub, prompt_dict, mode)
        mask = enc["attention_mask"].bool()
        pos = torch.arange(mask.shape[1], device=mask.device)
        last = torch.where(mask, pos, -1).amax(dim=1)
        bidx = torch.arange(mask.shape[0], device=mask.device)

        handles = []
        if steer_layer is not None and steer_vec is not None:
            sv = torch.from_numpy(steer_vec)
            def steer_hook(_m, _a, out_t):
                if isinstance(out_t, tuple):
                    t = out_t[0].clone()
                    t[bidx.to(t.device), last.to(t.device), :] += sv.to(device=t.device, dtype=t.dtype)
                    return (t,) + out_t[1:]
                t = out_t.clone()
                t[bidx.to(t.device), last.to(t.device), :] += sv.to(device=t.device, dtype=t.dtype)
                return t
            handles.append(engine.layers[steer_layer].register_forward_hook(steer_hook))

        try:
            with torch.inference_mode():
                wo_states, _ = engine.collect_wo(enc)  # [B, L, H, D]
        finally:
            for h in handles:
                h.remove()

        sh = wo_states[:, layers_sh, cols_sh, :].detach().float().cpu()  # [B, K, D]
        raw = torch.einsum("bkd,kd->b", sh - M_t[None], V_t)
        z = (raw / (sd + 1e-12)).numpy()
        zs.append(z)
    return np.concatenate(zs, axis=0)


def fit_ab_pair(s_o, s_t, z_o, z_t):
    """Fit z = a + b * s across pooled O + T (s standardized on baseline ORIG O+T)."""
    s_all = np.concatenate([s_o, s_t])
    z_all = np.concatenate([z_o, z_t])
    xm, ym = float(s_all.mean()), float(z_all.mean())
    b = float(np.sum((s_all - xm) * (z_all - ym)) / (np.sum((s_all - xm) ** 2) + 1e-12))
    a = float(ym - b * xm)
    return {"a": a, "b": b, "E_z_O": float(z_o.mean()), "E_z_T": float(z_t.mean()), "gap_T_minus_O": float(z_t.mean() - z_o.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mk = args.model
    out_json = OUT_DIR / f"interventions_z_{mk}.json"
    if out_json.exists():
        print(f"[IntZ {mk}] Exists, skipping.", flush=True)
        return

    t0 = time.perf_counter()
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    paper_l = int(manifest["decoder_layer"])
    shared, hpl, V, M, sd = reconstruct_exact_switch_params(mk, manifest)
    vecs, target_norm = build_norm_matched_vectors(mk, manifest)

    # Use exact same 500 held-out questions as P0-1 / E3!
    p01_qids = read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk].get("sample_qids")
    if not p01_qids:
        p01_qids = sorted(cfg["holdout_qids"])[:500]
    qids = sorted(p01_qids)[:500]

    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    e1_ref = read_json(OUT_DIR / "e1_orig_ref.json")[mk]
    s_map = e1_ref["s"]
    z_ref_map = e1_ref["z"]

    s_O_raw = np.array([s_map[f"{q}|O"] for q in qids])
    s_T_raw = np.array([s_map[f"{q}|T"] for q in qids])
    s_all_base = np.concatenate([s_O_raw, s_T_raw])
    s_mu, s_sd = float(s_all_base.mean()), float(s_all_base.std() + 1e-12)
    s_O = (s_O_raw - s_mu) / s_sd
    s_T = (s_T_raw - s_mu) / s_sd

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    bs = 48 if mk == "qwen3vl" else 72
    p_orig = cfg["prompts"]["M"]
    p_audit = cfg["prompts"]["R"]

    rows_O = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["O"]} for q in qids]
    rows_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in qids]
    rows_X = [{"question": req_all[q]["question"]} for q in qids]

    print(f"[IntZ {mk}] Capturing baseline ORIG/AUDIT + X/ORIG + 4 steered conditions (n=500)...", flush=True)
    z_O_orig = capture_z(engine, rows_O, p_orig, "image", shared, hpl, V, M, sd, bs=bs)
    z_T_orig = capture_z(engine, rows_T, p_orig, "image", shared, hpl, V, M, sd, bs=bs)
    # Self-check exact match with E1_bridge parquet!
    ref_T = np.array([z_ref_map[f"{q}|T"] for q in qids])
    max_diff = float(np.max(np.abs(z_T_orig - ref_T)))
    print(f"[IntZ {mk}] Self-check vs E1_bridge z(T/ORIG): mean_diff={float(np.mean(np.abs(z_T_orig - ref_T))):.5f}, max_diff={max_diff:.5f}", flush=True)

    z_X_orig = capture_z(engine, rows_X, p_orig, "text", shared, hpl, V, M, sd, bs=bs)
    z_X_audit = capture_z(engine, rows_X, p_audit, "text", shared, hpl, V, M, sd, bs=bs)
    z_O_audit = capture_z(engine, rows_O, p_audit, "image", shared, hpl, V, M, sd, bs=bs)
    z_T_audit = capture_z(engine, rows_T, p_audit, "image", shared, hpl, V, M, sd, bs=bs)

    res = {
        "model": mk, "n": len(qids), "paper_layer": paper_l, "target_norm": target_norm,
        "self_check_mean_abs_diff_vs_E1": float(np.mean(np.abs(z_T_orig - ref_T))),
        "X_ORIG_E_z": float(z_X_orig.mean()),
        "X_AUDIT_E_z": float(z_X_audit.mean()),
        "conditions": {
            "baseline_ORIG": fit_ab_pair(s_O, s_T, z_O_orig, z_T_orig),
            "AUDIT": fit_ab_pair(s_O, s_T, z_O_audit, z_T_audit),
        },
    }

    for vname, svec in vecs.items():
        zO_s = capture_z(engine, rows_O, p_orig, "image", shared, hpl, V, M, sd, steer_layer=paper_l, steer_vec=svec, bs=bs)
        zT_s = capture_z(engine, rows_T, p_orig, "image", shared, hpl, V, M, sd, steer_layer=paper_l, steer_vec=svec, bs=bs)
        d = fit_ab_pair(s_O, s_T, zO_s, zT_s)
        d["delta_a_vs_ORIG"] = float(d["a"] - res["conditions"]["baseline_ORIG"]["a"])
        d["delta_b_vs_ORIG"] = float(d["b"] - res["conditions"]["baseline_ORIG"]["b"])
        d["delta_zT_vs_ORIG"] = float(d["E_z_T"] - res["conditions"]["baseline_ORIG"]["E_z_T"])
        d["delta_zO_vs_ORIG"] = float(d["E_z_O"] - res["conditions"]["baseline_ORIG"]["E_z_O"])
        res["conditions"][f"steer_{vname}"] = d

    res["conditions"]["AUDIT"]["delta_a_vs_ORIG"] = float(res["conditions"]["AUDIT"]["a"] - res["conditions"]["baseline_ORIG"]["a"])
    res["conditions"]["AUDIT"]["delta_b_vs_ORIG"] = float(res["conditions"]["AUDIT"]["b"] - res["conditions"]["baseline_ORIG"]["b"])
    res["elapsed_s"] = time.perf_counter() - t0
    write_json(out_json, res)

    print(f"\n=== [IntZ {mk}] DIRECT SWITCH COORDINATE z(x) UNDER INTERVENTIONS (n=500) ===", flush=True)
    print(f"  X/ORIG E[z] = {res['X_ORIG_E_z']:+.3f} vs T/ORIG E[z] = {res['conditions']['baseline_ORIG']['E_z_T']:+.3f} (X/AUDIT = {res['X_AUDIT_E_z']:+.3f})", flush=True)
    for cname, d in res["conditions"].items():
        print(
            f"  {cname:18s}: a={d['a']:+.3f} (da={d.get('delta_a_vs_ORIG',0):+.3f}), "
            f"b={d['b']:+.3f} (db={d.get('delta_b_vs_ORIG',0):+.3f}), "
            f"E[z_O]={d['E_z_O']:+.3f}, E[z_T]={d['E_z_T']:+.3f}, gap={d['gap_T_minus_O']:+.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
