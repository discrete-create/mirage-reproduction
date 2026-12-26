#!/usr/bin/env python3
"""Sharded GPU capture for E1 (bridge) + reusable all-head X/AUDIT covariance & E2 diff-norms + E3 train T residuals."""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import FORMAL, load_frozen_manifest, read_jsonl, write_json

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
SHAM_REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"


def build_e1_head_sets(manifest: dict) -> dict:
    cfg = manifest["cfg"]
    hpl = int(cfg["geometry"]["heads"])
    shared = sorted(int(h) for h in manifest["shared_indices"])
    shared_set = set(shared)
    per_layer = Counter(h // hpl for h in shared)

    ctrl_b = {}
    for seed in range(5):
        rng = np.random.default_rng(1000 + seed)
        chosen = []
        for layer, cnt in sorted(per_layer.items()):
            pool = [layer * hpl + col for col in range(hpl) if (layer * hpl + col) not in shared_set]
            assert len(pool) >= cnt, f"Layer {layer}: pool {len(pool)} < cnt {cnt}"
            picks = rng.choice(pool, size=cnt, replace=False).tolist()
            chosen.extend(int(x) for x in picks)
        ctrl_b[f"ctrl_b_{seed}"] = sorted(chosen)

    union_heads = sorted(shared_set.union(*ctrl_b.values()))
    return {
        "shared": shared,
        "ctrl_b": ctrl_b,
        "union_heads": union_heads,
        "heads_per_layer": hpl,
        "n_layers": int(cfg["geometry"]["layers"]),
        "head_dim": int(cfg["geometry"]["head_dim"]),
    }


def capture_batch_all(engine, enc, layer_indices: list[int]):
    """Single prefill forward capturing:
      - all-head pre-o_proj states at t* [B, n_layers, heads_per_layer, head_dim]
      - decoder layer output residuals at t* for each layer in layer_indices: dict[layer -> [B, hidden]]
    """
    mask = enc["attention_mask"].bool()
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, positions, -1).amax(dim=1)
    batch = torch.arange(mask.shape[0], device=mask.device)
    res_map = {}
    handles = []
    for lidx in layer_indices:
        def make_hook(li):
            def hook(_mod, _args, output):
                st = output[0] if isinstance(output, (tuple, list)) else output
                res_map[li] = st[batch.to(st.device), last.to(st.device), :].detach().float().cpu()
            return hook
        handles.append(engine.layers[lidx].register_forward_hook(make_hook(lidx)))
    try:
        with torch.inference_mode():
            wo_states, _ = engine.collect_wo(enc)
    finally:
        for h in handles:
            h.remove()
    # wo_states shape: [B, n_layers, heads_per_layer, head_dim]
    return wo_states.detach().cpu(), res_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mk = args.model
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    head_sets = build_e1_head_sets(manifest)
    union_heads = head_sets["union_heads"]
    union_idx_t = torch.tensor(union_heads, dtype=torch.long)

    out_dir = SUPP_ROOT / "E1_bridge" / "shards" / mk
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.shard_idx == 0:
        write_json(SUPP_ROOT / "E1_bridge" / f"head_sets_{mk}.json", head_sets)

    shard_done = out_dir / f"shard_{args.shard_idx}_of_{args.num_shards}.done.json"
    if shard_done.is_file():
        print(f"[{mk} s{args.shard_idx}] Already complete, skipping.", flush=True)
        return

    # Load requests (merge sham_expanded S paths)
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    sham_req = {r["question_id"]: r for r in read_jsonl(SHAM_REQUESTS)}
    for qid, sr in sham_req.items():
        if qid in req:
            req[qid]["paths"]["S"] = sr["paths"]["S"]

    train_qids = sorted(cfg["protocol"]["candidate_qids"])
    holdout_qids = sorted(cfg["holdout_qids"])
    assert len(train_qids) == 8000 and len(holdout_qids) == 2000

    my_train = train_qids[args.shard_idx :: args.num_shards]
    my_hold = holdout_qids[args.shard_idx :: args.num_shards]

    n_layers = int(cfg["geometry"]["layers"])
    n_heads_total = n_layers * int(cfg["geometry"]["heads"])
    head_dim = int(cfg["geometry"]["head_dim"])
    probe_layer = int(manifest["decoder_layer"])
    # E3 logit-lens layers: probe_layer, probe_layer+4, ..., n_layers-1 (always include probe_layer and n_layers-1)
    ll_layers = sorted(set(list(range(probe_layer, n_layers, 4)) + [n_layers - 1]))

    prompt_m = cfg["prompts"]["M"]
    prompt_r = cfg["prompts"]["R"]

    from common import load_model_stack
    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )

    bs_img = 32 if mk == "qwen3vl" else 64
    bs_txt = 128 if mk == "qwen3vl" else 128

    t0 = time.perf_counter()
    try:
        # ------------------------------------------------------------------
        # PASS 1: Train X/AUDIT (text-only, all heads) -> exact cov + per-sample cache in RAM for E2 diff norms
        # ------------------------------------------------------------------
        x_audit_sum = np.zeros((n_heads_total, head_dim), dtype=np.float64)
        x_audit_xx = np.zeros((n_heads_total, head_dim, head_dim), dtype=np.float64)
        x_audit_all_fp16 = np.empty((len(my_train), n_heads_total, head_dim), dtype=np.float16)

        for start in range(0, len(my_train), bs_txt):
            bq = my_train[start : start + bs_txt]
            in_rows = [req[q] for q in bq]
            enc = engine.encode(in_rows, prompt_r, "text")
            wo, _ = capture_batch_all(engine, enc, [])
            flat = wo.flatten(1, 2)  # [B, n_heads_total, head_dim] on CPU
            x_audit_all_fp16[start : start + len(bq)] = flat.to(torch.float16).numpy()
            fg = flat.to(device="cuda:0", dtype=torch.float32)
            x_audit_sum += fg.sum(dim=0, dtype=torch.float64).cpu().numpy()
            x_audit_xx += torch.einsum("bhd,bhe->hde", fg, fg).double().cpu().numpy()
            del fg
        print(f"[{mk} s{args.shard_idx}] Pass 1 (train X/AUDIT, n={len(my_train)}) done in {time.perf_counter()-t0:.1f}s", flush=True)

        # ------------------------------------------------------------------
        # PASS 2: Train T/ORIG and T/AUDIT (for E1 z-axis + E2 ||X/AUDIT - T/ORIG|| + E3 T residuals)
        # ------------------------------------------------------------------
        t1 = time.perf_counter()
        e2_diff_norm_sum = np.zeros((n_heads_total,), dtype=np.float64)
        train_t_wo = {
            "ORIG": np.empty((len(my_train), len(union_heads), head_dim), dtype=np.float16),
            "AUDIT": np.empty((len(my_train), len(union_heads), head_dim), dtype=np.float16),
        }
        # Save E3 train T residuals at ll_layers (float16)
        train_t_res = {
            p: {l: np.empty((len(my_train), int(cfg["geometry"]["hidden_size"])), dtype=np.float16) for l in ll_layers}
            for p in ("ORIG", "AUDIT")
        }

        for start in range(0, len(my_train), bs_img):
            bq = my_train[start : start + bs_img]
            in_rows = [{**req[q], "image_path": req[q]["paths"]["T"]} for q in bq]
            with engine.image_cache():
                for pname, prompt in (("ORIG", prompt_m), ("AUDIT", prompt_r)):
                    enc = engine.encode(in_rows, prompt, "image")
                    wo, res_map = capture_batch_all(engine, enc, ll_layers)
                    flat = wo.flatten(1, 2)
                    train_t_wo[pname][start : start + len(bq)] = flat[:, union_idx_t, :].to(torch.float16).numpy()
                    for l in ll_layers:
                        train_t_res[pname][l][start : start + len(bq)] = res_map[l].to(torch.float16).numpy()
                    if pname == "ORIG":
                        xa = x_audit_all_fp16[start : start + len(bq)].astype(np.float32)
                        to = flat.float().numpy()
                        norms = np.linalg.norm(xa - to, axis=-1)  # [B, n_heads_total]
                        e2_diff_norm_sum += norms.sum(axis=0, dtype=np.float64)
            if ((start // bs_img) % 15 == 0) or (start + bs_img >= len(my_train)):
                print(f"[{mk} s{args.shard_idx}] Pass 2 train T {min(start+bs_img, len(my_train))}/{len(my_train)} ({time.perf_counter()-t1:.1f}s)", flush=True)

        del x_audit_all_fp16

        # ------------------------------------------------------------------
        # PASS 3: Held-out T, O, S × ORIG, AUDIT (for E1)
        # ------------------------------------------------------------------
        t2 = time.perf_counter()
        hold_probe_res = {}
        hold_wo = {}
        for view in ("T", "O", "S"):
            for pname in ("ORIG", "AUDIT"):
                hold_probe_res[(view, pname)] = np.empty((len(my_hold), int(cfg["geometry"]["hidden_size"])), dtype=np.float32)
                hold_wo[(view, pname)] = np.empty((len(my_hold), len(union_heads), head_dim), dtype=np.float16)

        for view in ("T", "O", "S"):
            for start in range(0, len(my_hold), bs_img):
                bq = my_hold[start : start + bs_img]
                in_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in bq]
                with engine.image_cache():
                    for pname, prompt in (("ORIG", prompt_m), ("AUDIT", prompt_r)):
                        enc = engine.encode(in_rows, prompt, "image")
                        wo, res_map = capture_batch_all(engine, enc, [probe_layer])
                        flat = wo.flatten(1, 2)
                        hold_wo[(view, pname)][start : start + len(bq)] = flat[:, union_idx_t, :].to(torch.float16).numpy()
                        hold_probe_res[(view, pname)][start : start + len(bq)] = res_map[probe_layer].numpy()
            print(f"[{mk} s{args.shard_idx}] Pass 3 holdout view={view} done ({time.perf_counter()-t2:.1f}s)", flush=True)

    finally:
        engine.close()
        torch.cuda.empty_cache()

    # Save shard outputs cleanly
    np.savez(
        out_dir / f"shard_{args.shard_idx}_of_{args.num_shards}_e1.npz",
        my_train=np.array(my_train),
        my_hold=np.array(my_hold),
        union_heads=np.array(union_heads, dtype=np.int64),
        x_audit_sum=x_audit_sum,
        x_audit_xx=x_audit_xx,
        e2_diff_norm_sum=e2_diff_norm_sum,
        train_T_ORIG_wo=train_t_wo["ORIG"],
        train_T_AUDIT_wo=train_t_wo["AUDIT"],
        hold_T_ORIG_probe=hold_probe_res[("T", "ORIG")],
        hold_T_AUDIT_probe=hold_probe_res[("T", "AUDIT")],
        hold_O_ORIG_probe=hold_probe_res[("O", "ORIG")],
        hold_O_AUDIT_probe=hold_probe_res[("O", "AUDIT")],
        hold_S_ORIG_probe=hold_probe_res[("S", "ORIG")],
        hold_S_AUDIT_probe=hold_probe_res[("S", "AUDIT")],
        hold_T_ORIG_wo=hold_wo[("T", "ORIG")],
        hold_T_AUDIT_wo=hold_wo[("T", "AUDIT")],
        hold_O_ORIG_wo=hold_wo[("O", "ORIG")],
        hold_O_AUDIT_wo=hold_wo[("O", "AUDIT")],
        hold_S_ORIG_wo=hold_wo[("S", "ORIG")],
        hold_S_AUDIT_wo=hold_wo[("S", "AUDIT")],
    )
    # Save E3 train T residuals separately so E3 can load them directly
    e3_cache_dir = SUPP_ROOT / "E3_residual_steering" / "train_cache" / mk
    e3_cache_dir.mkdir(parents=True, exist_ok=True)
    e3_dict = {"my_train": np.array(my_train), "ll_layers": np.array(ll_layers, dtype=np.int64)}
    for pname in ("ORIG", "AUDIT"):
        for l in ll_layers:
            e3_dict[f"T_{pname}_L{l}"] = train_t_res[pname][l]
    np.savez(e3_cache_dir / f"T_shard_{args.shard_idx}_of_{args.num_shards}.npz", **e3_dict)

    write_json(shard_done, {
        "model": mk,
        "gpu": args.gpu,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "n_train": len(my_train),
        "n_hold": len(my_hold),
        "ll_layers": ll_layers,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    print(f"[{mk} s{args.shard_idx}] ALL DONE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
