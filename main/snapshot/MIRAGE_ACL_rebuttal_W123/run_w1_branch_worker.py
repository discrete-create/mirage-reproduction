#!/usr/bin/env python3
"""Parallel branch worker for W1-C1 / W1-C2 (zero race with main W1 runner)."""
import argparse, json, os, sys
from pathlib import Path
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")

from common import load_frozen_manifest, load_model_stack, read_jsonl
from run_w1_deconfound_mattr import (
    OUT_DIR, build_base_row_from_native, capture_donors_fast,
    load_orig_scores, run_mattr_branch,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--branch", required=True, choices=["C1", "C2"])
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mdir = OUT_DIR / args.model
    mdir.mkdir(parents=True, exist_ok=True)
    bdir = mdir / ("W1_C1_intact_O_flips" if args.branch == "C1" else "W1_C2_intact_O_noflip_KL")
    if (bdir / "SUMMARY.json").is_file():
        print(f"[{args.model}:{args.branch}] Already done.", flush=True)
        return

    manifest = load_frozen_manifest(args.model)
    root, cfg = manifest["root"], manifest["cfg"]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    prompt_m, prompt_r = cfg["prompts"]["M"], cfg["prompts"]["R"]

    tr_o_m, tr_o_r = {}, {}
    with open(root / "results/Native/scored.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train" or r["condition"] != "O":
                continue
            if r["arm"] == "M": tr_o_m[r["question_id"]] = r
            elif r["arm"] == "R1_neutral": tr_o_r[r["question_id"]] = r

    _, _, adapter_mod, _ = load_model_stack(args.model)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    bs = 16 if args.model == "qwen3vl" else 32
    orig = load_orig_scores(root, engine.n_heads)

    try:
        if args.branch == "C1":
            qids = sorted(
                q for q in tr_o_m
                if q in tr_o_r and tr_o_m[q]["semantic_behavior"] == "MIRAGE" and tr_o_r[q]["semantic_behavior"] == "ABSTAIN"
            )[:1000]
            bname, mode = "W1_C1_intact_O_flips", "nll"
        else:
            qids = sorted(
                q for q in tr_o_m
                if q in tr_o_r
                and tr_o_m[q]["semantic_behavior"] == "MIRAGE"
                and tr_o_r[q]["semantic_behavior"] == "MIRAGE"
                and tr_o_m[q]["response"].strip().lower() == tr_o_r[q]["response"].strip().lower()
            )[:1000]
            bname, mode = "W1_C2_intact_O_noflip_KL", "kl"

        base_rows, donor_rows = [], []
        for q in qids:
            br = build_base_row_from_native(engine, req[q], tr_o_m[q], prompt_m, req[q]["paths"]["O"])
            if br is not None:
                base_rows.append(br)
                donor_rows.append({"group_id": q, "question": req[q]["question"], "image_path": req[q]["paths"]["O"]})
        print(f"[{args.model}:{args.branch}] valid pairs: {len(base_rows)}", flush=True)
        dcache = capture_donors_fast(engine, donor_rows, prompt_r, bs=bs)
        run_mattr_branch(bname, bdir, engine, base_rows, dcache, orig, steps=args.steps, mode=mode)
        print(f"[{args.model}:{args.branch}] DONE!", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
