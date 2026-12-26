#!/usr/bin/env python3
"""E3 Stage 2 sharded GPU steering: 112 conditions x 500 held-out qids for Qwen3-VL-8B / Gemma-3-4B."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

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

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E3_residual_steering"


def build_condition_grid():
    """Exact 28 steering specs per (view, prompt) -> 28 * 4 = 112 total conditions."""
    specs = []
    for alpha in (-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0):
        specs.append(("d_md", alpha, False))
    for alpha in (1.0, 2.0, 4.0):
        specs.append(("d_md", alpha, True))
    for alpha in (1.0, 2.0, 4.0):
        specs.append(("d_probe", alpha, False))
    for ri in range(1, 6):
        for alpha in (-2.0, 2.0, 4.0):
            specs.append((f"d_rand_{ri}", alpha, False))
    assert len(specs) == 28
    return specs


def steered_generate(engine, enc, layer_idx: int, vec: torch.Tensor, persist: bool, cap: int = 16):
    mask = enc["attention_mask"].bool()
    pos = torch.arange(mask.shape[1], device=mask.device)
    t_star = torch.where(mask, pos, -1).amax(dim=1)
    bidx = torch.arange(mask.shape[0], device=mask.device)
    vec_dev = vec.to(device=engine.device)

    def hook(_module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        hs = output[0] if is_tuple else output
        if hs.shape[1] > 1:
            hs = hs.clone()
            v = vec_dev.to(dtype=hs.dtype, device=hs.device)
            hs[bidx.to(hs.device), t_star.to(hs.device)] = hs[bidx.to(hs.device), t_star.to(hs.device)] + v
            return (hs,) + output[1:] if is_tuple else hs
        elif persist and hs.shape[1] == 1:
            hs = hs.clone()
            v = vec_dev.to(dtype=hs.dtype, device=hs.device)
            hs[:, 0] = hs[:, 0] + v
            return (hs,) + output[1:] if is_tuple else hs
        return output

    handle = engine.layers[layer_idx].register_forward_hook(hook)
    try:
        res, _, _, _ = engine.generate(enc, cap=cap)
        return res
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
    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = shard_dir / f"shard_{args.shard_idx}_of_{args.num_shards}.jsonl"
    done_json = shard_dir / f"shard_{args.shard_idx}_of_{args.num_shards}.done.json"
    if done_json.is_file() and out_jsonl.is_file():
        print(f"[E3-S2 {mk} s{args.shard_idx}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    layer_idx = int(manifest["decoder_layer"])
    dirs = torch.load(OUT_DIR / f"directions_{mk}.pt", map_location="cpu", weights_only=False)
    subset = read_json(OUT_DIR / "subset_ids_seed0.json")["question_ids"]
    my_qids = subset[args.shard_idx :: args.num_shards]

    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in req and o["condition"] == "O" and o["arm"] == "M":
                gold_map[q] = o.get("gold", "")

    specs = build_condition_grid()
    delta_md = float(dirs["delta_md"])
    delta_probe = float(dirs["delta_probe"])
    vec_map = {}
    for dname, alpha, persist in specs:
        if dname == "d_md":
            vec = dirs["d_md"].float() * (alpha * delta_md)
        elif dname == "d_probe":
            vec = dirs["d_probe"].float() * (alpha * delta_probe)
        else:
            vec = dirs["d_rands"][dname].float() * (alpha * delta_md)
        vec_map[(dname, alpha, persist)] = vec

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
        # Mandatory sanity check (experiment_plan_v24.md Section 8): alpha=0 hooked == unhooked on 3 samples
        if args.shard_idx == 0:
            s3 = my_qids[:3]
            enc3 = engine.encode([{**req[q], "image_path": req[q]["paths"]["T"]} for q in s3], prompt_m, "image")
            r_unhooked, _, _, _ = engine.generate(enc3, cap=cap)
            r_zero = steered_generate(engine, enc3, layer_idx, torch.zeros_like(dirs["d_md"]), False, cap=cap)
            for a, b in zip(r_unhooked, r_zero):
                assert a["response"] == b["response"] and a["finish_reason"] == b["finish_reason"], (a, b)
            print(f"[E3-S2 {mk}] Alpha=0 hook sanity check PASSED on 3 samples.", flush=True)

        for start in range(0, len(my_qids), bs):
            bq = my_qids[start : start + bs]
            for view in ("T", "O"):
                in_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in bq]
                with engine.image_cache():
                    for pname, prompt in (("ORIG", prompt_m), ("AUDIT", prompt_r)):
                        enc = engine.encode(in_rows, prompt, "image")
                        for dname, alpha, persist in specs:
                            vec = vec_map[(dname, alpha, persist)]
                            if alpha == 0.0 and not persist:
                                res_list, _, _, _ = engine.generate(enc, cap=cap)
                            else:
                                res_list = steered_generate(engine, enc, layer_idx, vec, persist, cap=cap)
                            for q, item in zip(bq, res_list):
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
                                    "persist": persist,
                                    "question": req[q]["question"],
                                    "property": prop,
                                    "gold": gold,
                                    "response": item["response"],
                                    "finish_reason": item["finish_reason"],
                                    **rc,
                                })
            done = min(start + bs, len(my_qids))
            print(f"[E3-S2 {mk} s{args.shard_idx}] {done}/{len(my_qids)} qids ({len(rows)} gens, {time.perf_counter()-t0:.1f}s)", flush=True)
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
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    print(f"[E3-S2 {mk} s{args.shard_idx}] DONE ({len(rows)} rows in {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
