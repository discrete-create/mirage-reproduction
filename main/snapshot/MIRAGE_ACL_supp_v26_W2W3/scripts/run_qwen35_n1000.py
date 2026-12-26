#!/usr/bin/env python3
"""5-GPU parallel FULL A3 bridge replication for Qwen3.5-9B (n_train=1,200, n_hold=1,000 — exact parity with Gemma-4-12B!).
Uses engine.generate(enc, capture=True, cap=1, audit=True) (use_cache=True fast fla path, ~50x faster than use_cache=False).
Also computes full n=2,000 GQA-B conditional AUROC for s_LR and n=1,000 GQA-B conditional AUROC for s_LR/margin/conf.
Zero pandas dependency.
"""
import argparse
import csv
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
S_DIR = OUT_DIR / "qwen35_n1000"
PREWARM_TRITON = "@ROOT@/MIRAGE_exp/formal/mattr_qwen35_9b_gqa_pairs_neutral_20261202_mainline_20261204/triton_cache"


def get_first_token_ids(tokenizer, phrases):
    ids = set()
    for p in phrases:
        t = tokenizer.encode(p, add_special_tokens=False)
        if t:
            ids.add(int(t[0]))
    return sorted(ids)


def capture_fast(engine, rows_in, lengths, prompt_dict, mode, shared, hpl, none_ids, bs=48):
    """Fast use_cache=True prefill capture via engine.generate(cap=1, capture=True, audit=True)."""
    order = np.argsort(lengths)
    inv_order = np.argsort(order)
    rows_s = [rows_in[i] for i in order]
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]
    wo_list, lm_list, mp_list = [], [], []
    for st in range(0, len(rows_s), bs):
        sub = rows_s[st : st + bs]
        enc = engine.encode(sub, prompt_dict, mode)
        with torch.inference_mode():
            _, wo_states, logits, _ = engine.generate(enc, capture=True, cap=1, audit=True, measure=False)
        wo_list.append(wo_states[:, layers_sh, cols_sh, :].detach().float().cpu())
        l32 = logits.detach().float()
        mp_list.append(torch.softmax(l32, dim=-1).max(dim=-1).values.cpu().numpy())
        lm_list.append((l32[:, none_ids].max(dim=-1).values - l32.max(dim=-1).values).cpu().numpy())
    return (
        torch.cat(wo_list, dim=0).numpy()[inv_order].astype(np.float16),
        np.concatenate(lm_list, axis=0)[inv_order].astype(np.float32),
        np.concatenate(mp_list, axis=0)[inv_order].astype(np.float32),
    )


def patch_qwen_conv3d_to_linear(model):
    """Exact stride==kernel Conv3d -> F.linear replacement bypassing PyTorch 2.9+cu128 cuDNN Conv3d slowdown."""
    vis = getattr(getattr(model, "model", model), "visual", None)
    if vis is None or not hasattr(vis, "patch_embed") or not hasattr(vis.patch_embed, "proj"):
        return
    pe = vis.patch_embed
    proj = pe.proj
    if not isinstance(proj, torch.nn.Conv3d):
        return
    if tuple(proj.kernel_size) != tuple(proj.stride) or any(p != 0 for p in proj.padding):
        return
    w = proj.weight.detach().reshape(proj.out_channels, -1).contiguous()
    b = proj.bias.detach().contiguous() if proj.bias is not None else None
    def fast_fwd(hidden_states):
        return torch.nn.functional.linear(hidden_states.to(device=w.device, dtype=w.dtype), w, b)
    pe.forward = fast_fwd
    print(f"[FastPatchEmbed] Replaced Conv3d {tuple(proj.weight.shape)} -> exact F.linear", flush=True)


def run_shard(shard_idx: int, num_shards: int, gpu: str, n_train: int, n_hold: int, bs: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    os.environ["TRITON_CACHE_DIR"] = PREWARM_TRITON
    S_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = S_DIR / f"shard_{shard_idx}.npz"
    if out_npz.is_file():
        print(f"[Q35-1K S{shard_idx}] Already exists, skipping.", flush=True)
        return
    t0 = time.perf_counter()

    mk = "qwen35_9b"
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    hpl = int(cfg["geometry"]["heads"])
    shared = sorted(int(h) for h in manifest["shared_indices"])

    train_qids = sorted(cfg["protocol"]["candidate_qids"])[:n_train][shard_idx::num_shards]
    hold_qids = sorted(cfg["holdout_qids"])[:n_hold][shard_idx::num_shards]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    est_len = lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20])))

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    patch_qwen_conv3d_to_linear(engine.model)
    none_ids = get_first_token_ids(engine.tokenizer, ["None", " None"])
    p_orig, p_audit = cfg["prompts"]["M"], cfg["prompts"]["R"]
    tr_lens = [est_len(q) for q in train_qids]
    ho_lens = [est_len(q) for q in hold_qids]
    print(f"[Q35-1K S{shard_idx}] Loaded on GPU {gpu} ({time.perf_counter()-t0:.1f}s), train={len(train_qids)}, hold={len(hold_qids)}, bs={bs}", flush=True)

    tr_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in train_qids]
    wo_tr_o, _, _ = capture_fast(engine, tr_T, tr_lens, p_orig, "image", shared, hpl, none_ids, bs=bs)
    wo_tr_a, _, _ = capture_fast(engine, tr_T, tr_lens, p_audit, "image", shared, hpl, none_ids, bs=bs)
    print(f"[Q35-1K S{shard_idx}] train done ({time.perf_counter()-t0:.1f}s)", flush=True)

    data = {"train_qids": np.array(train_qids), "hold_qids": np.array(hold_qids), "wo_tr_o": wo_tr_o, "wo_tr_a": wo_tr_a}
    passes = [("O", "ORIG"), ("O", "AUDIT"), ("T", "ORIG"), ("T", "AUDIT"), ("S", "ORIG"), ("S", "AUDIT"), ("X", "ORIG"), ("X", "AUDIT")]
    for v, pr_name in passes:
        pr_dict = p_orig if pr_name == "ORIG" else p_audit
        rows_v = [{"question": req_all[q]["question"]} for q in hold_qids] if v == "X" else [
            {"question": req_all[q]["question"], "image_path": req_all[q]["paths"][v]} for q in hold_qids
        ]
        mode = "text" if v == "X" else "image"
        lens_v = [len(req_all[q]["question"]) for q in hold_qids] if v == "X" else ho_lens
        bs_v = 100 if v == "X" else bs
        wo, lm, mp = capture_fast(engine, rows_v, lens_v, pr_dict, mode, shared, hpl, none_ids, bs=bs_v)
        data[f"wo_{v}_{pr_name}"] = wo
        data[f"lm_{v}_{pr_name}"] = lm
        data[f"mp_{v}_{pr_name}"] = mp
        print(f"[Q35-1K S{shard_idx}] {v}_{pr_name} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    np.savez(out_npz, **data)
    print(f"[Q35-1K S{shard_idx}] ALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def merge_shards(num_shards: int):
    mk = "qwen35_9b"
    manifest = load_frozen_manifest(mk)
    dl = int(manifest["decoder_layer"])
    shared = sorted(int(h) for h in manifest["shared_indices"])

    shards = [np.load(S_DIR / f"shard_{i}.npz", allow_pickle=False) for i in range(num_shards)]
    train_qids = np.concatenate([s["train_qids"] for s in shards]).tolist()
    hold_qids = np.concatenate([s["hold_qids"] for s in shards]).tolist()
    tr_ord = np.argsort(train_qids)
    ho_ord = np.argsort(hold_qids)
    train_qids = [train_qids[i] for i in tr_ord]
    hold_qids = [hold_qids[i] for i in ho_ord]

    wo_tr_o = np.concatenate([s["wo_tr_o"] for s in shards], axis=0)[tr_ord].astype(np.float64)
    wo_tr_a = np.concatenate([s["wo_tr_a"] for s in shards], axis=0)[tr_ord].astype(np.float64)

    all_hold_2000 = sorted(manifest["cfg"]["holdout_qids"])
    all_set = set(train_qids) | set(all_hold_2000)
    beh = {}
    with open(manifest["root"] / "results/Native/scored.jsonl") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in all_set and o.get("condition") in ("T", "O", "X") and o.get("arm") in ("M", "R1_neutral"):
                beh[(q, o["condition"], "ORIG" if o["arm"] == "M" else "AUDIT")] = o["semantic_behavior"]
    with open(manifest["root"] / "results/NativeSExpanded/SCORED.jsonl") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in all_set and o.get("condition") == "S" and o.get("arm") in ("M", "R1_neutral"):
                beh[(q, "S", "ORIG" if o["arm"] == "M" else "AUDIT")] = o["semantic_behavior"]

    slr_map = {}
    with open(manifest["root"] / "results/ACLResidualProbe/QUESTION_SCORES.csv") as f:
        for r in csv.DictReader(f):
            if r["decoder_layer"] and int(float(r["decoder_layer"])) == dl and r["split"] == "test":
                slr_map[(r["question_id"], r["view"])] = float(r["refit_logit"])

    t_asrt_2k = [q for q in all_hold_2000 if beh[(q, "T", "ORIG")] != "ABSTAIN"]
    s_asrt_2k = [q for q in all_hold_2000 if beh[(q, "S", "ORIG")] != "ABSTAIN"]
    y_2k = np.concatenate([np.ones(len(t_asrt_2k)), np.zeros(len(s_asrt_2k))])
    slr_2k = np.array([slr_map[(q, "T")] for q in t_asrt_2k] + [slr_map[(q, "S")] for q in s_asrt_2k])
    gqab_slr_full2k = float(roc_auc_score(y_2k, slr_2k))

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
        U = frozen_U[h].astype(np.float64)[: diff.shape[0], :]
        proj = U @ (U.T @ diff)
        V_list.append(proj / (np.linalg.norm(proj) + 1e-12))
    V = np.stack(V_list, axis=0).astype(np.float32)
    M = mu_all.astype(np.float32)
    z_tr_o = np.einsum("bkd,kd->b", wo_tr_o.astype(np.float32) - M[None], V)
    z_tr_a = np.einsum("bkd,kd->b", wo_tr_a.astype(np.float32) - M[None], V)
    sd = float(np.concatenate([z_tr_o, z_tr_a]).std() + 1e-12)
    proj_z = lambda W: (np.einsum("bkd,kd->b", W.astype(np.float32) - M[None], V) / sd).astype(np.float64)

    ho = {}
    for v, pr_name in (("O", "ORIG"), ("O", "AUDIT"), ("T", "ORIG"), ("T", "AUDIT"), ("S", "ORIG"), ("S", "AUDIT"), ("X", "ORIG"), ("X", "AUDIT")):
        wo = np.concatenate([s[f"wo_{v}_{pr_name}"] for s in shards], axis=0)[ho_ord]
        lm = np.concatenate([s[f"lm_{v}_{pr_name}"] for s in shards], axis=0)[ho_ord]
        mp = np.concatenate([s[f"mp_{v}_{pr_name}"] for s in shards], axis=0)[ho_ord]
        ho[(v, pr_name)] = {"z": proj_z(wo), "lm": lm, "mp": mp}

    ez = {f"{v}_{p}": float(ho[(v, p)]["z"].mean()) for v, p in ho}
    gap_orig = ez["T_ORIG"] - ez["O_ORIG"]
    gap_aud = ez["T_AUDIT"] - ez["O_AUDIT"]

    s_T = np.array([slr_map[(q, "T")] for q in hold_qids])
    s_O = np.array([slr_map[(q, "O")] for q in hold_qids])
    s_S = np.array([slr_map[(q, "S")] for q in hold_qids])
    # Exact same pooled (O + S + T) convention as Gemma-4-12B + also report O+T for continuity
    s_pool_OST = np.concatenate([s_O, s_S, s_T])
    z_o_OST = np.concatenate([ho[("O", "ORIG")]["z"], ho[("S", "ORIG")]["z"], ho[("T", "ORIG")]["z"]])
    z_a_OST = np.concatenate([ho[("O", "AUDIT")]["z"], ho[("S", "AUDIT")]["z"], ho[("T", "AUDIT")]["z"]])
    sn_OST = (s_pool_OST - s_pool_OST.mean()) / (s_pool_OST.std() + 1e-12)
    b_o = float(np.cov(sn_OST, z_o_OST, ddof=0)[0, 1])
    a_o = float(z_o_OST.mean())
    b_a = float(np.cov(sn_OST, z_a_OST, ddof=0)[0, 1])
    a_a = float(z_a_OST.mean())

    s_pool_OT = np.concatenate([s_O, s_T])
    z_o_OT = np.concatenate([ho[("O", "ORIG")]["z"], ho[("T", "ORIG")]["z"]])
    z_a_OT = np.concatenate([ho[("O", "AUDIT")]["z"], ho[("T", "AUDIT")]["z"]])
    sn_OT = (s_pool_OT - s_pool_OT.mean()) / (s_pool_OT.std() + 1e-12)
    b_o_ot = float(np.cov(sn_OT, z_o_OT, ddof=0)[0, 1])
    b_a_ot = float(np.cov(sn_OT, z_a_OT, ddof=0)[0, 1])

    t_asrt = np.array([beh[(q, "T", "ORIG")] != "ABSTAIN" for q in hold_qids], dtype=bool)
    s_asrt = np.array([beh[(q, "S", "ORIG")] != "ABSTAIN" for q in hold_qids], dtype=bool)
    y_b = np.concatenate([np.ones(t_asrt.sum()), np.zeros(s_asrt.sum())])
    gqab = {
        "s_LR_full2000": gqab_slr_full2k,
        "n_T_asrt": int(t_asrt.sum()),
        "n_S_asrt": int(s_asrt.sum()),
        "s_LR": float(roc_auc_score(y_b, np.concatenate([s_T[t_asrt], s_S[s_asrt]]))),
        "logit_margin": float(roc_auc_score(y_b, np.concatenate([ho[("T", "ORIG")]["lm"][t_asrt], ho[("S", "ORIG")]["lm"][s_asrt]]))),
        "token_conf": float(roc_auc_score(y_b, -np.concatenate([ho[("T", "ORIG")]["mp"][t_asrt], ho[("S", "ORIG")]["mp"][s_asrt]]))),
    }
    res = {
        "model": mk,
        "n_train": len(train_qids),
        "n_hold": len(hold_qids),
        "n_shared_heads": len(shared),
        "E_z": ez,
        "gap_T_minus_O_ORIG": gap_orig,
        "gap_T_minus_O_AUDIT": gap_aud,
        "gap_amplification": float(gap_aud / gap_orig) if abs(gap_orig) > 1e-6 else float("nan"),
        "bias_shift_O": ez["O_AUDIT"] - ez["O_ORIG"],
        "rho_T_ORIG": float(spearmanr(s_T, ho[("T", "ORIG")]["z"]).statistic),
        "rho_pooled_OST_ORIG": float(spearmanr(s_pool_OST, z_o_OST).statistic),
        "rho_pooled_OST_AUDIT_fixed_sORIG": float(spearmanr(s_pool_OST, z_a_OST).statistic),
        "rho_pooled_OT_ORIG": float(spearmanr(s_pool_OT, z_o_OT).statistic),
        "ols_fixed_sORIG": {
            "a_orig": a_o, "b_orig": b_o, "a_audit": a_a, "b_audit": b_a,
            "delta_a": a_a - a_o, "delta_b": b_a - b_o,
            "gain_ratio": float(b_a / b_o) if abs(b_o) > 1e-6 else float("nan"),
        },
        "ols_fixed_sORIG_OT": {
            "a_orig": float(z_o_OT.mean()), "b_orig": b_o_ot,
            "a_audit": float(z_a_OT.mean()), "b_audit": b_a_ot,
            "delta_a": float(z_a_OT.mean() - z_o_OT.mean()), "delta_b": b_a_ot - b_o_ot,
            "gain_ratio": float(b_a_ot / b_o_ot) if abs(b_o_ot) > 1e-6 else float("nan"),
        },
        "GQAB_cond_auroc": gqab,
    }
    write_json(OUT_DIR / "bridge_4model_qwen35_9b.json", res)
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--num-shards", type=int, default=5)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-hold", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_shards(args.num_shards)
    else:
        run_shard(args.shard, args.num_shards, args.gpu, args.n_train, args.n_hold, args.bs)


if __name__ == "__main__":
    main()
