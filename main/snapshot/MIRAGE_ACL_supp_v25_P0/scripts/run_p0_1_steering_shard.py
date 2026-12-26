#!/usr/bin/env python3
"""P0-1 sharded GPU steering: Norm-matched d_probe_raw & d_probe_std vs d_md, d_md_perp_probe, and d_rand[1..5] with exact post-hook manipulation check."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    load_frozen_manifest,
    load_model_stack,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from v25_rules import classify_gqa_rule

E3_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E3_residual_steering")
P0_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0/P0_1_dprobe_normmatched")


def build_specs():
    """20 specs per (view, prompt) -> 80 total conditions x 500 items."""
    specs = [("baseline", 0.0)]
    for dname in ("d_probe_raw", "d_probe_std"):
        for alpha in (-2.0, 2.0, 4.0):
            specs.append((dname, alpha))
    for alpha in (2.0, 4.0):
        specs.append(("d_md", alpha))
    specs.append(("d_md_perp_probe", 4.0))
    for ri in range(1, 6):
        for alpha in (2.0, 4.0):
            specs.append((f"d_rand_{ri}", alpha))
    assert len(specs) == 20
    return specs


def steered_generate_with_check(engine, enc, layer_idx: int, vec: torch.Tensor, probe_params, cap: int = 16):
    """Prefill-only residual steering + exact post-hook probe manipulation check (s_before, s_after)."""
    mask = enc["attention_mask"].bool()
    pos = torch.arange(mask.shape[1], device=mask.device)
    t_star = torch.where(mask, pos, -1).amax(dim=1)
    bidx = torch.arange(mask.shape[0], device=mask.device)
    vec_dev = vec.to(device=engine.device)
    p_mu, p_sd, p_w, p_b = probe_params

    s_rec = {}

    def hook(_module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        hs = output[0] if is_tuple else output
        if hs.shape[1] > 1:
            hs = hs.clone()
            b_d = bidx.to(hs.device)
            t_d = t_star.to(hs.device)
            h_before = hs[b_d, t_d].detach().float()
            v = vec_dev.to(dtype=hs.dtype, device=hs.device)
            hs[b_d, t_d] = hs[b_d, t_d] + v
            h_after = hs[b_d, t_d].detach().float()
            # Manipulation check on actual post-hook hidden state at t*
            sb = (((h_before - p_mu.to(hs.device)) / p_sd.to(hs.device)) @ p_w.to(hs.device) + p_b).cpu().numpy()
            sa = (((h_after - p_mu.to(hs.device)) / p_sd.to(hs.device)) @ p_w.to(hs.device) + p_b).cpu().numpy()
            s_rec["s_before"] = sb
            s_rec["s_after"] = sa
            return (hs,) + output[1:] if is_tuple else hs
        return output

    handle = engine.layers[layer_idx].register_forward_hook(hook)
    try:
        res, _, _, _ = engine.generate(enc, cap=cap)
        return res, s_rec["s_before"], s_rec["s_after"]
    finally:
        handle.remove()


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
    shard_dir = P0_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = shard_dir / f"shard_{args.shard_idx}_of_{args.num_shards}.jsonl"
    done_json = shard_dir / f"shard_{args.shard_idx}_of_{args.num_shards}.done.json"
    if done_json.is_file() and out_jsonl.is_file():
        print(f"[P0-1 {mk} s{args.shard_idx}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    layer_idx = int(manifest["decoder_layer"])
    dirs = torch.load(E3_DIR / f"directions_{mk}.pt", map_location="cpu", weights_only=False)
    subset = read_json(E3_DIR / "subset_ids_seed0.json")["question_ids"]
    my_qids = subset[args.shard_idx :: args.num_shards]

    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        p_mu = pm["mean"].astype(np.float64)
        p_sd = pm["scale"].astype(np.float64)
        p_w = pm["weights"].astype(np.float64)
        p_b = float(np.asarray(pm["bias"]).reshape(()))

    # Build unit directions oriented toward higher probe score s (T / missing evidence)
    raw_grad = p_w / p_sd
    d_probe_raw = (raw_grad / np.linalg.norm(raw_grad)).astype(np.float32)
    d_probe_std = (p_w / np.linalg.norm(p_w)).astype(np.float32)
    if float(np.dot(d_probe_std, raw_grad)) < 0:
        d_probe_std = -d_probe_std

    # Verify E3's d_probe matches d_probe_raw
    cos_e3_raw = float(np.dot(dirs["d_probe"].numpy().astype(np.float64), d_probe_raw.astype(np.float64)))
    cos_raw_std = float(np.dot(d_probe_raw.astype(np.float64), d_probe_std.astype(np.float64)))

    d_md = dirs["d_md"].float().numpy()
    d_md_perp = d_md - float(np.dot(d_md, d_probe_raw)) * d_probe_raw
    d_md_perp = (d_md_perp / np.linalg.norm(d_md_perp)).astype(np.float32)

    delta_md = float(dirs["delta_md"])
    specs = build_specs()
    unit_map = {
        "baseline": np.zeros_like(d_md, dtype=np.float32),
        "d_probe_raw": d_probe_raw,
        "d_probe_std": d_probe_std,
        "d_md": d_md.astype(np.float32),
        "d_md_perp_probe": d_md_perp,
    }
    for ri in range(1, 6):
        unit_map[f"d_rand_{ri}"] = dirs["d_rands"][f"d_rand_{ri}"].float().numpy()

    vec_map = {
        (dname, alpha): torch.from_numpy(unit_map[dname] * float(alpha * delta_md))
        for dname, alpha in specs
    }

    if args.shard_idx == 0:
        print(
            f"[P0-1 {mk}] delta_md={delta_md:.4f}, cos(E3_d_probe, d_probe_raw)={cos_e3_raw:.6f}, "
            f"cos(d_probe_raw, d_probe_std)={cos_raw_std:.4f}, cos(d_md, d_probe_raw)={float(np.dot(d_md, d_probe_raw)):.4f}, "
            f"cos(d_md, d_probe_std)={float(np.dot(d_md, d_probe_std)):.4f}",
            flush=True,
        )

    probe_params = (
        torch.from_numpy(p_mu.astype(np.float32)),
        torch.from_numpy(p_sd.astype(np.float32)),
        torch.from_numpy(p_w.astype(np.float32)),
        p_b,
    )

    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in req and o["condition"] == "O" and o["arm"] == "M":
                gold_map[q] = o.get("gold", "")

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    prompt_m = cfg["prompts"]["M"]
    prompt_r = cfg["prompts"]["R"]
    cap = 16
    bs = 48 if mk == "qwen3vl" else 80

    rows = []
    t0 = time.perf_counter()
    try:
        # Sanity check: baseline (alpha=0 hooked) == unhooked on 3 samples
        if args.shard_idx == 0:
            s3 = my_qids[:3]
            enc3 = engine.encode([{**req[q], "image_path": req[q]["paths"]["T"]} for q in s3], prompt_m, "image")
            r_unhooked, _, _, _ = engine.generate(enc3, cap=cap)
            r_zero, sb3, sa3 = steered_generate_with_check(engine, enc3, layer_idx, torch.zeros_like(dirs["d_md"]), probe_params, cap=cap)
            for a, b in zip(r_unhooked, r_zero):
                assert a["response"] == b["response"] and a["finish_reason"] == b["finish_reason"], (a, b)
            assert float(np.max(np.abs(sa3 - sb3))) < 1e-4
            print(f"[P0-1 {mk}] Alpha=0 hook sanity check PASSED on 3 samples.", flush=True)

        for start in range(0, len(my_qids), bs):
            bq = my_qids[start : start + bs]
            for view in ("T", "O"):
                in_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in bq]
                with engine.image_cache():
                    for pname, prompt in (("ORIG", prompt_m), ("AUDIT", prompt_r)):
                        enc = engine.encode(in_rows, prompt, "image")
                        for dname, alpha in specs:
                            vec = vec_map[(dname, alpha)]
                            res_list, sb, sa = steered_generate_with_check(engine, enc, layer_idx, vec, probe_params, cap=cap)
                            for i, (q, item) in enumerate(zip(bq, res_list)):
                                prop = req[q]["property"]
                                gold = gold_map.get(q, "")
                                rc = classify_gqa_rule(item["response"], item["finish_reason"], prop, gold)
                                rows.append({
                                    "model_key": mk,
                                    "question_id": q,
                                    "view": view,
                                    "condition": view,
                                    "prompt": pname,
                                    "direction": dname,
                                    "alpha": alpha,
                                    "vec_norm": float(torch.linalg.norm(vec).item()),
                                    "s_before": float(sb[i]),
                                    "s_after": float(sa[i]),
                                    "delta_s": float(sa[i] - sb[i]),
                                    "question": req[q]["question"],
                                    "property": prop,
                                    "gold": gold,
                                    "response": item["response"],
                                    "finish_reason": item["finish_reason"],
                                    **rc,
                                })
            done = min(start + bs, len(my_qids))
            print(f"[P0-1 {mk} s{args.shard_idx}] {done}/{len(my_qids)} qids ({len(rows)} gens, {time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(out_jsonl, rows)
    write_json(done_json, {
        "model": mk,
        "gpu": args.gpu,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "n_qids": len(my_qids),
        "n_rows": len(rows),
        "delta_md": delta_md,
        "cos_e3_raw": cos_e3_raw,
        "cos_raw_std": cos_raw_std,
        "cos_md_raw": float(np.dot(d_md, d_probe_raw)),
        "cos_md_std": float(np.dot(d_md, d_probe_std)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    print(f"[P0-1 {mk} s{args.shard_idx}] DONE ({len(rows)} rows in {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
