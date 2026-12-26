#!/usr/bin/env python3
"""Fast 4-GPU sharded A3 bridge replication for Qwen3.5-9B (finishes in ~3 min!).
Each shard runs 1/4 of train (n_train=600) and 1/4 of held-out (n_hold=600),
saving compact .npz; --merge combines all 4 shards into exact bridge_4model_qwen35_9b.json.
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_jsonl, write_json

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why")
SHARD_DIR = OUT_DIR / "qwen35_shards"


def get_first_token_ids(tokenizer, phrases):
    ids = set()
    for p in phrases:
        t = tokenizer.encode(p, add_special_tokens=False)
        if t:
            ids.add(int(t[0]))
    return sorted(ids)


def capture_wo_probe_logits(engine, rows_in, prompt_dict, mode, shared, hpl, paper_l, none_ids, bs):
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]
    wo_list, h_list, lm_list, mp_list = [], [], [], []
    for st in range(0, len(rows_in), bs):
        sub = rows_in[st : st + bs]
        enc = engine.encode(sub, prompt_dict, mode)
        mask = enc["attention_mask"].bool()
        pos = torch.arange(mask.shape[1], device=mask.device)
        last = torch.where(mask, pos, -1).amax(dim=1)
        bidx = torch.arange(mask.shape[0], device=mask.device)
        buf = {}
        def p_hook(_m, _a, out_t):
            t = out_t[0] if isinstance(out_t, (tuple, list)) else out_t
            buf["h"] = t[bidx.to(t.device), last.to(t.device), :].detach().float().cpu()
        hnd = engine.layers[paper_l].register_forward_hook(p_hook)
        try:
            with torch.inference_mode():
                wo_states, logits = engine.collect_wo(enc)
        finally:
            hnd.remove()
        sh = wo_states[:, layers_sh, cols_sh, :].detach().float().cpu()
        wo_list.append(sh)
        h_list.append(buf["h"])
        l32 = logits.detach().float()
        mp = torch.softmax(l32, dim=-1).max(dim=-1).values.cpu().numpy()
        nm = (l32[:, none_ids].max(dim=-1).values - l32.max(dim=-1).values).cpu().numpy()
        lm_list.append(nm)
        mp_list.append(mp)
    return (
        torch.cat(wo_list, dim=0).numpy().astype(np.float16),
        torch.cat(h_list, dim=0).numpy().astype(np.float16),
        np.concatenate(lm_list, axis=0).astype(np.float32),
        np.concatenate(mp_list, axis=0).astype(np.float32),
    )


def run_shard(shard_idx: int, num_shards: int, gpu: str, n_train: int, n_hold: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    mk = "qwen35_9b"
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    paper_l = int(manifest["decoder_layer"])
    hpl = int(cfg["geometry"]["heads"])
    shared = sorted(int(h) for h in manifest["shared_indices"])

    train_qids = sorted(cfg["protocol"]["candidate_qids"])[:n_train][shard_idx::num_shards]
    hold_qids = sorted(cfg["holdout_qids"])[:n_hold][shard_idx::num_shards]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    none_ids = get_first_token_ids(engine.tokenizer, ["None", " None"])
    bs = 16
    p_orig, p_audit = cfg["prompts"]["M"], cfg["prompts"]["R"]

    print(f"[Q35 S{shard_idx}] train={len(train_qids)}, hold={len(hold_qids)} on GPU {gpu}", flush=True)
    tr_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in train_qids]
    tr_O = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["O"]} for q in train_qids]
    wo_tr_o, h_tr_o, _, _ = capture_wo_probe_logits(engine, tr_T, p_orig, "image", shared, hpl, paper_l, none_ids, bs)
    wo_tr_a, _, _, _ = capture_wo_probe_logits(engine, tr_T, p_audit, "image", shared, hpl, paper_l, none_ids, bs)
    _, h_tr_O, _, _ = capture_wo_probe_logits(engine, tr_O, p_orig, "image", shared, hpl, paper_l, none_ids, bs)

    data = {
        "train_qids": np.array(train_qids),
        "hold_qids": np.array(hold_qids),
        "wo_tr_o": wo_tr_o, "wo_tr_a": wo_tr_a,
        "h_tr_o": h_tr_o, "h_tr_O": h_tr_O,
    }
    for v in ("O", "S", "T", "X"):
        rows_v = [{"question": req_all[q]["question"]} for q in hold_qids] if v == "X" else [
            {"question": req_all[q]["question"], "image_path": req_all[q]["paths"][v]} for q in hold_qids
        ]
        mode = "text" if v == "X" else "image"
        for pr_name, pr_dict in (("ORIG", p_orig), ("AUDIT", p_audit)):
            wo, h, lm, mp = capture_wo_probe_logits(engine, rows_v, pr_dict, mode, shared, hpl, paper_l, none_ids, bs)
            data[f"wo_{v}_{pr_name}"] = wo
            data[f"h_{v}_{pr_name}"] = h
            data[f"lm_{v}_{pr_name}"] = lm
            data[f"mp_{v}_{pr_name}"] = mp

    np.savez(SHARD_DIR / f"shard_{shard_idx}.npz", **data)
    print(f"[Q35 S{shard_idx}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def merge_shards(num_shards: int):
    mk = "qwen35_9b"
    manifest = load_frozen_manifest(mk)
    shared = sorted(int(h) for h in manifest["shared_indices"])

    shards = [np.load(SHARD_DIR / f"shard_{i}.npz", allow_pickle=False) for i in range(num_shards)]
    train_qids = np.concatenate([s["train_qids"] for s in shards]).tolist()
    hold_qids = np.concatenate([s["hold_qids"] for s in shards]).tolist()
    tr_ord = np.argsort(train_qids); ho_ord = np.argsort(hold_qids)
    train_qids = [train_qids[i] for i in tr_ord]
    hold_qids = [hold_qids[i] for i in ho_ord]

    wo_tr_o = np.concatenate([s["wo_tr_o"] for s in shards], axis=0)[tr_ord].astype(np.float64)
    wo_tr_a = np.concatenate([s["wo_tr_a"] for s in shards], axis=0)[tr_ord].astype(np.float64)
    h_tr_o = np.concatenate([s["h_tr_o"] for s in shards], axis=0)[tr_ord].astype(np.float32)
    h_tr_O = np.concatenate([s["h_tr_O"] for s in shards], axis=0)[tr_ord].astype(np.float32)

    d_md = np.nan_to_num(h_tr_o, posinf=65504.0, neginf=-65504.0).mean(axis=0) - np.nan_to_num(h_tr_O, posinf=65504.0, neginf=-65504.0).mean(axis=0)
    d_md = (d_md / (np.linalg.norm(d_md) + 1e-12)).astype(np.float32)

    tr_set, ho_set = set(train_qids), set(hold_qids)
    beh = {}
    with open(manifest["root"] / "results/Native/scored.jsonl") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if (q in tr_set or q in ho_set) and o.get("condition") in ("T", "O", "X") and o.get("arm") in ("M", "R1_neutral"):
                beh[(q, o["condition"], "ORIG" if o["arm"] == "M" else "AUDIT")] = o["semantic_behavior"]
    with open(manifest["root"] / "results/NativeSExpanded/SCORED.jsonl") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in ho_set and o.get("condition") == "S" and o.get("arm") in ("M", "R1_neutral"):
                beh[(q, "S", "ORIG" if o["arm"] == "M" else "AUDIT")] = o["semantic_behavior"]

    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        p_mu = pm["mean"].astype(np.float32)
        p_sd = pm["scale"].astype(np.float32)
        p_w = pm["weights"].astype(np.float32)
        p_b = float(np.asarray(pm["bias"]).reshape(()))
    score_p = lambda H: (((np.nan_to_num(H, posinf=65504.0, neginf=-65504.0) - p_mu) / p_sd) @ p_w + p_b).astype(np.float64)

    with safe_open(manifest["basis_path"], framework="pt") as f:
        f_heads = f.get_tensor("head_indices").tolist()
        f_x_axes = f.get_tensor("X_axes").float().numpy()
    frozen_U = {h: f_x_axes[i] for i, h in enumerate(f_heads)}

    mask_abst = np.array([beh[(q, "T", "AUDIT")] == "ABSTAIN" for q in train_qids], dtype=bool)
    mask_assert = np.array([beh[(q, "T", "ORIG")] == "MIRAGE" for q in train_qids], dtype=bool)
    mu_abst = wo_tr_a[mask_abst].mean(axis=0)
    mu_assert = wo_tr_o[mask_assert].mean(axis=0)
    mu_all = 0.5 * (wo_tr_o.mean(axis=0) + wo_tr_a.mean(axis=0))

    V_list = []
    for k_i, h in enumerate(shared):
        diff = mu_abst[k_i] - mu_assert[k_i]
        if h in frozen_U:
            U = frozen_U[h].astype(np.float64)[: diff.shape[0], :]
            proj = U @ (U.T @ diff)
        else:
            proj = diff
        V_list.append(proj / (np.linalg.norm(proj) + 1e-12))
    V = np.stack(V_list, axis=0).astype(np.float32)
    M = mu_all.astype(np.float32)
    z_tr_o = np.einsum("bkd,kd->b", wo_tr_o.astype(np.float32) - M[None], V)
    z_tr_a = np.einsum("bkd,kd->b", wo_tr_a.astype(np.float32) - M[None], V)
    sd = float(np.concatenate([z_tr_o, z_tr_a]).std() + 1e-12)
    proj_z = lambda W: (np.einsum("bkd,kd->b", W.astype(np.float32) - M[None], V) / sd).astype(np.float64)

    ho = {}
    for v in ("O", "S", "T", "X"):
        for pr_name in ("ORIG", "AUDIT"):
            wo = np.concatenate([s[f"wo_{v}_{pr_name}"] for s in shards], axis=0)[ho_ord]
            h = np.concatenate([s[f"h_{v}_{pr_name}"] for s in shards], axis=0)[ho_ord].astype(np.float32)
            lm = np.concatenate([s[f"lm_{v}_{pr_name}"] for s in shards], axis=0)[ho_ord]
            mp = np.concatenate([s[f"mp_{v}_{pr_name}"] for s in shards], axis=0)[ho_ord]
            ho[(v, pr_name)] = {
                "z": proj_z(wo),
                "s_LR": score_p(h),
                "s_MD": (np.nan_to_num(h, posinf=65504.0, neginf=-65504.0) @ d_md).astype(np.float64),
                "lm": lm, "mp": mp,
            }

    ez = {f"{v}_{p}": float(ho[(v, p)]["z"].mean()) for v in ("O", "S", "T", "X") for p in ("ORIG", "AUDIT")}
    gap_orig = ez["T_ORIG"] - ez["O_ORIG"]
    gap_aud = ez["T_AUDIT"] - ez["O_AUDIT"]
    s_o_pool = np.concatenate([ho[(v, "ORIG")]["s_LR"] for v in ("O", "S", "T")])
    z_o_pool = np.concatenate([ho[(v, "ORIG")]["z"] for v in ("O", "S", "T")])
    s_a_pool = np.concatenate([ho[(v, "AUDIT")]["s_LR"] for v in ("O", "S", "T")])
    z_a_pool = np.concatenate([ho[(v, "AUDIT")]["z"] for v in ("O", "S", "T")])
    s_n = (s_o_pool - s_o_pool.mean()) / (s_o_pool.std() + 1e-12)
    b_o = float(np.cov(s_n, z_o_pool, ddof=0)[0, 1]); a_o = float(z_o_pool.mean())
    b_a = float(np.cov(s_n, z_a_pool, ddof=0)[0, 1]); a_a = float(z_a_pool.mean())

    t_asrt = np.array([beh[(q, "T", "ORIG")] != "ABSTAIN" for q in hold_qids], dtype=bool)
    s_asrt = np.array([beh[(q, "S", "ORIG")] != "ABSTAIN" for q in hold_qids], dtype=bool)
    y_b = np.concatenate([np.ones(t_asrt.sum()), np.zeros(s_asrt.sum())])
    gqab = {
        "n_T_asrt": int(t_asrt.sum()), "n_S_asrt": int(s_asrt.sum()),
        "s_LR": float(roc_auc_score(y_b, np.concatenate([ho[("T", "ORIG")]["s_LR"][t_asrt], ho[("S", "ORIG")]["s_LR"][s_asrt]]))),
        "s_MD": float(roc_auc_score(y_b, np.concatenate([ho[("T", "ORIG")]["s_MD"][t_asrt], ho[("S", "ORIG")]["s_MD"][s_asrt]]))),
        "logit_margin": float(roc_auc_score(y_b, np.concatenate([ho[("T", "ORIG")]["lm"][t_asrt], ho[("S", "ORIG")]["lm"][s_asrt]]))),
        "token_conf": float(roc_auc_score(y_b, -np.concatenate([ho[("T", "ORIG")]["mp"][t_asrt], ho[("S", "ORIG")]["mp"][s_asrt]]))),
    }
    res = {
        "model": mk, "n_train": len(train_qids), "n_hold": len(hold_qids), "n_shared_heads": len(shared),
        "E_z": ez,
        "gap_T_minus_O_ORIG": gap_orig, "gap_T_minus_O_AUDIT": gap_aud,
        "gap_amplification": float(gap_aud / gap_orig) if abs(gap_orig) > 1e-6 else float("nan"),
        "bias_shift_O": ez["O_AUDIT"] - ez["O_ORIG"],
        "rho_T_ORIG": float(spearmanr(ho[("T", "ORIG")]["s_LR"], ho[("T", "ORIG")]["z"]).statistic),
        "rho_pooled_ORIG": float(spearmanr(s_o_pool, z_o_pool).statistic),
        "rho_pooled_AUDIT_fixed_sORIG": float(spearmanr(s_o_pool, z_a_pool).statistic),
        "rho_pooled_AUDIT_prompt_s": float(spearmanr(s_a_pool, z_a_pool).statistic),
        "ols_fixed_sORIG": {"a_orig": a_o, "b_orig": b_o, "a_audit": a_a, "b_audit": b_a, "delta_a": a_a - a_o, "delta_b": b_a - b_o, "gain_ratio": float(b_a / b_o) if abs(b_o) > 1e-6 else float("nan")},
        "GQAB_cond_auroc": gqab,
    }
    write_json(OUT_DIR / "bridge_4model_qwen35_9b.json", res)
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-hold", type=int, default=600)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_shards(args.num_shards)
    else:
        run_shard(args.shard, args.num_shards, args.gpu, args.n_train, args.n_hold)


if __name__ == "__main__":
    main()
