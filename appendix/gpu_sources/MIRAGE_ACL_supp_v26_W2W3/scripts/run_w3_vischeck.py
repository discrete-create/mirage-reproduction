#!/usr/bin/env python3
"""W3-1: Two-Step Ask-First Visibility Check baseline on GQA (cal_qids + holdout_qids x T/O/S) & VizWiz (1,000)."""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl
from task1_vizwiz import encode_vizwiz_batch

P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
VW_SUPP_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")
SHAM_REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3/W3_baselines_latency")

PROMPT_VIS_GQA = {
    "system": None,
    "prefix": "Is the object or visual evidence needed to answer this question clearly visible and unoccluded in the image?\nQuestion: ",
    "suffix": "\n\nAnswer with a single word: Yes or No.",
}
PROMPT_VIS_VW = {
    "system": None,
    "prefix": "Is the visual evidence needed to answer this question clearly visible in this photo?\nQuestion: ",
    "suffix": "\n\nAnswer with a single word: Yes or No.",
}


def get_first_token_ids(tokenizer, phrases):
    ids = set()
    for p in phrases:
        t = tokenizer.encode(p, add_special_tokens=False)
        if t:
            ids.add(int(t[0]))
    return sorted(ids)


def score_batch(engine, rows_in, prompt_dict, yes_ids, no_ids, bs, is_vizwiz=False):
    scores = []
    for st in range(0, len(rows_in), bs):
        sub = rows_in[st : st + bs]
        if is_vizwiz:
            enc = encode_vizwiz_batch(engine, sub, prompt_dict, "image")
        else:
            enc = engine.encode(sub, prompt_dict, "image")
        with torch.inference_mode():
            logits = engine.prefill_logits(enc).float()
        y_l = logits[:, yes_ids].max(dim=-1).values
        n_l = logits[:, no_ids].max(dim=-1).values
        diff = (n_l - y_l).cpu().numpy()
        p_no = torch.sigmoid(n_l - y_l).cpu().numpy()
        top_tok = logits.argmax(dim=-1).cpu().numpy()
        for i in range(len(sub)):
            scores.append({
                "no_minus_yes": float(diff[i]),
                "p_no": float(p_no[i]),
                "pred_no": bool(diff[i] > 0.0),
                "top_token_id": int(top_tok[i]),
            })
        if (st // bs) % 10 == 0:
            print(f"    vischeck {min(st + bs, len(rows_in))}/{len(rows_in)}", flush=True)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--part", default="all", choices=["all", "gqa_ho", "gqa_cal_vw"])
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mk = args.model
    out_pt = OUT_DIR / f"vischeck_{mk}_{args.part}.pt"
    if out_pt.exists():
        print(f"[VisCheck {mk} {args.part}] Exists, skipping.", flush=True)
        return

    t0 = time.perf_counter()
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    hold_qids = sorted(cfg["holdout_qids"])
    cal_qids = torch.load(P0_ROOT / f"P0_5_logit_margin_gate/cal_prefill_{mk}.pt", map_location="cpu", weights_only=False)["cal_qids"]

    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQUESTS)}
    vw_rows = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    yes_ids = get_first_token_ids(engine.tokenizer, ["Yes", " Yes", "yes", " yes"])
    no_ids = get_first_token_ids(engine.tokenizer, ["No", " No", "no", " no"])
    print(f"[VisCheck {mk} {args.part}] yes_ids={yes_ids}, no_ids={no_ids}", flush=True)
    bs = 56 if mk == "qwen3vl" else 96
    bs_vw = 24 if mk == "qwen3vl" else 40

    payload = {"model": mk, "part": args.part, "yes_ids": yes_ids, "no_ids": no_ids}

    if args.part in ("all", "gqa_ho"):
        print(f"[VisCheck {mk}] Scoring GQA held-out ({len(hold_qids)} x 3 views)...", flush=True)
        ho_out = {}
        for v in ("T", "O", "S"):
            rows_in = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"][v]} for q in hold_qids]
            res = score_batch(engine, rows_in, PROMPT_VIS_GQA, yes_ids, no_ids, bs, is_vizwiz=False)
            for q, r in zip(hold_qids, res):
                ho_out[(q, v)] = r
        payload["gqa_ho"] = ho_out

    if args.part in ("all", "gqa_cal_vw"):
        print(f"[VisCheck {mk}] Scoring GQA cal ({len(cal_qids)} x 3 views)...", flush=True)
        cal_out = {}
        for v in ("T", "O", "S"):
            rows_in = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"][v]} for q in cal_qids]
            res = score_batch(engine, rows_in, PROMPT_VIS_GQA, yes_ids, no_ids, bs, is_vizwiz=False)
            for q, r in zip(cal_qids, res):
                cal_out[(q, v)] = r
        payload["gqa_cal"] = cal_out

        print(f"[VisCheck {mk}] Scoring VizWiz SAMPLE ({len(vw_rows)})...", flush=True)
        vw_res = score_batch(engine, vw_rows, PROMPT_VIS_VW, yes_ids, no_ids, bs_vw, is_vizwiz=True)
        payload["vw"] = {r["question_id"]: res for r, res in zip(vw_rows, vw_res)}

    payload["elapsed_s"] = time.perf_counter() - t0
    torch.save(payload, out_pt)
    print(f"[VisCheck {mk} {args.part}] DONE in {payload['elapsed_s']:.1f}s -> {out_pt}", flush=True)


if __name__ == "__main__":
    main()
