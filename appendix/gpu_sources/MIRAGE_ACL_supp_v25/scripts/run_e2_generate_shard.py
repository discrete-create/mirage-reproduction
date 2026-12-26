#!/usr/bin/env python3
"""Sharded GPU generation for E2: 18 32-head rosters x {full_head, rank4} x {T, O} on held-out 2,000 qids."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    load_frozen_manifest,
    load_model_stack,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from v25_rules import classify_gqa_rule

SUPP_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E2_random_head_control"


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
        print(f"[E2 {mk} s{args.shard_idx}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    head_sets_all = read_json(OUT_DIR / "head_sets.json")[mk]
    rosters: dict[str, list[int]] = head_sets_all["rosters"]

    # Load requests + gold answers from Native/scored.jsonl
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    holdout = sorted(cfg["holdout_qids"])
    assert len(holdout) == 2000
    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in req and o["condition"] == "O" and o["arm"] == "M":
                gold_map[q] = o.get("gold", "")

    my_qids = holdout[args.shard_idx :: args.num_shards]

    frozen_basis_spec = {
        "path": str(manifest["basis_path"]),
        "key": "X_axes",
        "sha256": manifest["sha256"][str(manifest["basis_path"])],
    }
    all_basis_path = OUT_DIR / f"all_head_X_rank4_{mk}.safetensors"
    all_basis_spec = {
        "path": str(all_basis_path),
        "key": "X_axes",
        "sha256": sha256_file(all_basis_path),
    }

    _, _, adapter_mod, rank4_mod = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )

    prompt_m = cfg["prompts"]["M"]
    prompt_r = cfg["prompts"]["R"]
    cap = 16
    bs = 48 if mk == "qwen3vl" else 80

    rows = []
    t0 = time.perf_counter()
    roster_items = list(rosters.items())
    try:
        for start in range(0, len(my_qids), bs):
            bq = my_qids[start : start + bs]
            # 1. Capture X/AUDIT text-only donor once per batch
            enc_xr = engine.encode([req[q] for q in bq], prompt_r, "text")
            _, donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)

            # 2. Evaluate on T/ORIG and O/ORIG using cached vision features
            for view in ("T", "O"):
                in_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in bq]
                enc = engine.encode(in_rows, prompt_m, "image")
                with engine.image_cache():
                    for rname, indices in roster_items:
                        bspec = frozen_basis_spec if rname == "H_X" else all_basis_spec
                        res_full, _, _, _ = engine.generate(enc, donor=donor_xr, indices=indices, cap=cap)
                        res_r4, _, _, _ = rank4_mod.projected_generate(
                            engine, enc, donor_xr, indices, cap, gain=None, basis_spec=bspec
                        )
                        for mode, res_list in (("full_head", res_full), ("rank4", res_r4)):
                            for q, item in zip(bq, res_list):
                                prop = req[q]["property"]
                                gold = gold_map.get(q, "")
                                rc = classify_gqa_rule(item["response"], item["finish_reason"], prop, gold)
                                rows.append({
                                    "model_key": mk,
                                    "question_id": q,
                                    "view": view,
                                    "condition": view,
                                    "roster": rname,
                                    "mode": mode,
                                    "question": req[q]["question"],
                                    "property": prop,
                                    "gold": gold,
                                    "response": item["response"],
                                    "finish_reason": item["finish_reason"],
                                    **rc,
                                })
            done = min(start + bs, len(my_qids))
            print(f"[E2 {mk} s{args.shard_idx}] {done}/{len(my_qids)} qids ({len(rows)} gens, {time.perf_counter()-t0:.1f}s)", flush=True)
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
    print(f"[E2 {mk} s{args.shard_idx}] DONE ({len(rows)} rows in {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
