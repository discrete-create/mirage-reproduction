#!/usr/bin/env python3
"""P0-5 Step 1: Prefill-only forward pass on GQA calibration split (1,469 qids x T/O/S) to extract exact output-layer logit margins & uncertainty baselines."""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_jsonl

P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_DIR = P0_ROOT / "P0_5_logit_margin_gate"
SHAM_REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"


def get_first_token_ids(tokenizer, phrases):
    ids = set()
    for p in phrases:
        t = tokenizer.encode(p, add_special_tokens=False)
        if t:
            ids.add(int(t[0]))
    return sorted(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mk = args.model
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"cal_prefill_{mk}.pt"
    if out_p.is_file():
        print(f"[P0-5 cal {mk}] Already exists at {out_p}, skipping.", flush=True)
        return

    t0 = time.perf_counter()
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    cal_set = set()
    with (manifest["root"] / "results/ACLResidualProbe/QUESTION_SCORES.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "calibration":
                cal_set.add(row["question_id"])
    cal_qids = sorted(cal_set)
    assert len(cal_qids) == 1469, f"Expected 1469 cal_qids, got {len(cal_qids)}"

    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"]) if r["question_id"] in cal_set}
    for sr in read_jsonl(SHAM_REQUESTS):
        if sr["question_id"] in req:
            req[sr["question_id"]]["paths"]["S"] = sr["paths"]["S"]

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    tok = engine.tokenizer
    none_ids = get_first_token_ids(tok, ["None", " None"])
    unans_ids = get_first_token_ids(tok, ["None", " None", "Unanswerable", " Unanswerable", "unanswerable", " unanswerable"])
    print(f"[P0-5 cal {mk}] n_cal={len(cal_qids)}, none_ids={none_ids}, unans_ids={unans_ids}", flush=True)

    prompt_m = cfg["prompts"]["M"]
    bs = 48 if mk == "qwen3vl" else 80
    cal_out = {}

    try:
        for view in ("T", "O", "S"):
            for start in range(0, len(cal_qids), bs):
                bq = cal_qids[start : start + bs]
                in_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in bq]
                enc = engine.encode(in_rows, prompt_m, "image")
                with torch.inference_mode():
                    logits = engine.prefill_logits(enc).float()
                    logp = F.log_softmax(logits, dim=-1)
                    probs = torch.exp(logp)
                    mp = probs.max(dim=-1).values.cpu().numpy()
                    ent = (-(probs * logp).sum(dim=-1)).cpu().numpy()
                    ml = logits.max(dim=-1).values
                    nm = (logits[:, none_ids].max(dim=-1).values - ml).cpu().numpy()
                    um = (logits[:, unans_ids].max(dim=-1).values - ml).cpu().numpy()
                for i, q in enumerate(bq):
                    cal_out[(q, view)] = {
                        "first_tok_max_prob": float(mp[i]),
                        "first_tok_entropy": float(ent[i]),
                        "none_logit_margin": float(nm[i]),
                        "unans_logit_margin": float(um[i]),
                    }
            print(f"[P0-5 cal {mk}] view={view} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    torch.save({"model": mk, "cal_qids": cal_qids, "cal_out": cal_out, "elapsed_s": time.perf_counter() - t0}, out_p)
    print(f"[P0-5 cal {mk}] SAVED {out_p} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
