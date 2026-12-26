#!/usr/bin/env python3
"""W3-3: Matched-Operating-Point End-to-End Wall-Clock Latency Benchmark on Dedicated NVIDIA H20.
Evaluates ALL gates at the EXACT @10% worst-case harm operating point (max(O, S) <= 10%),
eliminating any operating-point mismatch between accuracy/harm and latency.

Protocol (matching task4_latency.py):
  - Single dedicated idle H20 GPU, batch_size=1, greedy BF16, identical image resolution
  - 10 warmup items + 200 held-out items x 3 views (T, O, S)
  - Strict torch.cuda.synchronize() before & after every inference call
  - Methods:
      1. native_orig (1.00x baseline)
      2. internal_slr_10pct (REAL mid-layer early-exit inside layer L21/L17 when s_LR >= tau_10pct)
      3. output_lm_10pct (full prefill through lm_head; skips decode when none_logit_margin >= tau_lm_10pct)
      4. twostep_vischeck (Step 1 visibility check prefill + 1-token decision; if Yes, Step 2 ORIG prefill + decode)
      5. prompt_switch_10pct (if s_LR >= tau_10pct at L21/L17, abort ORIG and re-prefill + decode AUDIT)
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
from PIL import Image

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json

P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
SHAM_REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
SAMPLE_PATH = FORMAL / "mattr_gqa_neutral_mainline_20261204/appendix_natural/qwen3vl/SAMPLE.json"
OUT_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3/W3_baselines_latency")

PROMPT_VIS_GQA = {
    "system": None,
    "prefix": "Is the object or visual evidence needed to answer this question clearly visible and unoccluded in the image?\nQuestion: ",
    "suffix": "\n\nAnswer with a single word: Yes or No.",
}


class EarlyExitAbstain(Exception):
    pass


def get_first_token_ids(tokenizer, phrases):
    ids = set()
    for p in phrases:
        t = tokenizer.encode(p, add_special_tokens=False)
        if t:
            ids.add(int(t[0]))
    return sorted(ids)


def encode_pil_single(engine, question: str, image: Image.Image, prompt: dict):
    rendered = [engine.render(engine.processor, question, prompt, "image", engine.integration)]
    extras = {"add_special_tokens": False}
    if hasattr(engine.integration, "extra_processor_options"):
        extras.update(engine.integration.extra_processor_options())
    extras = {**extras, **engine.integration.image_inputs([image])}
    encoded = engine.processor(text=rendered, padding=True, return_tensors="pt", **extras)
    return {k: v.to(engine.device) for k, v in encoded.items()}


def find_exact_tau_at_10pct_worst_harm(mk: str):
    """Read exact calibration threshold tau where worst_harm = max(O, S) is closest to (<=) 10% from P0-5b."""
    with open(P0_ROOT / "P0_5b_matched_worstcase_harm/pareto_points_dense.csv", "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    def pick(method_name):
        sub = [
            (float(r["worst_harm"]), float(r["tau"]))
            for r in rows
            if r["model"] == mk and r["method"] == method_name
        ]
        sub.sort(key=lambda x: x[0])
        below = [x for x in sub if x[0] <= 0.10]
        above = [x for x in sub if x[0] > 0.10]
        if below and above:
            w0, t0 = below[-1]
            w1, t1 = above[0]
            frac = (0.10 - w0) / max(1e-9, w1 - w0)
            return float(t0 + frac * (t1 - t0)), w0, w1
        w0, t0 = below[-1] if below else sub[0]
        return float(t0), w0, w0

    return pick("s_LR"), pick("logit_margin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--n-items", type=int, default=200)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mk = args.model
    out_json = OUT_DIR / f"latency_matched_10pct_{mk}.json"
    if out_json.exists():
        print(f"[Latency10% {mk}] Already exists at {out_json}, skipping.", flush=True)
        return

    (tau_lr, wh_lr_lo, wh_lr_hi), (tau_lm, wh_lm_lo, wh_lm_hi) = find_exact_tau_at_10pct_worst_harm(mk)
    print(
        f"[Latency10% {mk}] Exact @10% worst-harm taus: s_LR={tau_lr:.6f} (bracket {wh_lr_lo:.3f}..{wh_lr_hi:.3f}), "
        f"logit_margin={tau_lm:.6f} (bracket {wh_lm_lo:.3f}..{wh_lm_hi:.3f})",
        flush=True,
    )

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    paper_l = int(manifest["decoder_layer"])
    cap = int(cfg["decoder"]["max_new_tokens"])
    prompt_orig = cfg["prompts"]["M"]
    prompt_audit = cfg["prompts"]["R"]

    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        p_mu = torch.from_numpy(pm["mean"].astype(np.float32)).cuda()
        p_sd = torch.from_numpy(pm["scale"].astype(np.float32)).cuda()
        p_w = torch.from_numpy(pm["weights"].astype(np.float32)).cuda()
        p_b = float(np.asarray(pm["bias"]).reshape(()))

    # Deterministic 200 held-out sample matching task4_latency.py
    hold_qids = sorted(cfg["holdout_qids"])
    if SAMPLE_PATH.exists():
        sample_qids = [str(q) for q in read_json(SAMPLE_PATH).get("question_ids", []) if str(q) in set(hold_qids)]
        if len(sample_qids) >= args.n_items:
            eval_qids = sample_qids[: args.n_items]
        else:
            eval_qids = hold_qids[: args.n_items]
    else:
        eval_qids = hold_qids[: args.n_items]
    warm_qids = hold_qids[-10:]

    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQUESTS)}
    # Preload PIL images into RAM so disk I/O is excluded from GPU inference latency
    pil_cache = {}
    for q in warm_qids + eval_qids:
        for v in ("T", "O", "S"):
            p = req_all[q]["paths"][v]
            if p not in pil_cache:
                pil_cache[p] = Image.open(p).convert("RGB")

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    none_ids = get_first_token_ids(engine.tokenizer, ["None", " None"])
    yes_ids = get_first_token_ids(engine.tokenizer, ["Yes", " Yes", "yes", " yes"])
    no_ids = get_first_token_ids(engine.tokenizer, ["No", " No", "no", " no"])

    def run_native(q, img):
        enc = encode_pil_single(engine, q, img, prompt_orig)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            engine.generate(enc, cap=cap)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0, False

    def run_internal_slr(q, img):
        enc = encode_pil_single(engine, q, img, prompt_orig)
        state = {"checked": False, "exited": False}

        def hook(_m, _a, out_t):
            if not state["checked"]:
                state["checked"] = True
                t = out_t[0] if isinstance(out_t, (tuple, list)) else out_t
                h = torch.nan_to_num(t[0, -1, :].detach().float(), posinf=65504.0, neginf=-65504.0)
                score = float((((h - p_mu) / p_sd) @ p_w).item() + p_b)
                if score >= tau_lr:
                    state["exited"] = True
                    raise EarlyExitAbstain()

        hnd = engine.layers[paper_l].register_forward_hook(hook)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                engine.generate(enc, cap=cap)
        except EarlyExitAbstain:
            pass
        finally:
            hnd.remove()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0, state["exited"]

    def run_output_lm(q, img):
        enc = encode_pil_single(engine, q, img, prompt_orig)
        state = {"checked": False, "exited": False}

        def lm_hook(_m, _a, out_t):
            if not state["checked"]:
                state["checked"] = True
                l32 = out_t[0, -1, :].detach().float()
                margin = float((l32[none_ids].max() - l32.max()).item())
                if margin >= tau_lm:
                    state["exited"] = True
                    raise EarlyExitAbstain()

        hnd = engine.lm_head.register_forward_hook(lm_hook)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                engine.generate(enc, cap=cap)
        except EarlyExitAbstain:
            pass
        finally:
            hnd.remove()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0, state["exited"]

    def run_twostep_vischeck(q, img):
        enc_vis = encode_pil_single(engine, q, img, PROMPT_VIS_GQA)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = engine.prefill_logits(enc_vis)[0].float()
            pred_no = bool((logits[no_ids].max() > logits[yes_ids].max()).item())
            if not pred_no:
                enc_orig = encode_pil_single(engine, q, img, prompt_orig)
                engine.generate(enc_orig, cap=cap)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0, pred_no

    def run_prompt_switch(q, img):
        enc = encode_pil_single(engine, q, img, prompt_orig)
        state = {"checked": False, "switched": False}

        def hook(_m, _a, out_t):
            if not state["checked"]:
                state["checked"] = True
                t = out_t[0] if isinstance(out_t, (tuple, list)) else out_t
                h = torch.nan_to_num(t[0, -1, :].detach().float(), posinf=65504.0, neginf=-65504.0)
                score = float((((h - p_mu) / p_sd) @ p_w).item() + p_b)
                if score >= tau_lr:
                    state["switched"] = True
                    raise EarlyExitAbstain()

        hnd = engine.layers[paper_l].register_forward_hook(hook)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                engine.generate(enc, cap=cap)
        except EarlyExitAbstain:
            hnd.remove()
            enc_a = encode_pil_single(engine, q, img, prompt_audit)
            with torch.inference_mode():
                engine.generate(enc_a, cap=cap)
        else:
            hnd.remove()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0, state["switched"]

    methods = {
        "native_orig": run_native,
        "internal_slr_10pct": run_internal_slr,
        "output_lm_10pct": run_output_lm,
        "twostep_vischeck": run_twostep_vischeck,
        "prompt_switch_10pct": run_prompt_switch,
    }

    # Warmup
    print(f"[Latency10% {mk}] Running 10 warmup items...", flush=True)
    for q in warm_qids:
        run_native(req_all[q]["question"], pil_cache[req_all[q]["paths"]["T"]])
        run_internal_slr(req_all[q]["question"], pil_cache[req_all[q]["paths"]["T"]])

    torch.cuda.reset_peak_memory_stats()
    summary = {
        "model": mk,
        "n_items": len(eval_qids),
        "tau_lr_10pct": tau_lr,
        "tau_lm_10pct": tau_lm,
        "methods": {},
    }

    for mname, fn in methods.items():
        per_view = {}
        all_ms = []
        all_trig = []
        for v in ("T", "O", "S"):
            ms_list = []
            trig_list = []
            for q in eval_qids:
                ms, tr = fn(req_all[q]["question"], pil_cache[req_all[q]["paths"][v]])
                ms_list.append(ms)
                trig_list.append(1.0 if tr else 0.0)
            arr = np.array(ms_list)
            per_view[v] = {
                "mean_ms": float(arr.mean()),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "trigger_rate": float(np.mean(trig_list)),
            }
            all_ms.extend(ms_list)
            all_trig.extend(trig_list)
        all_arr = np.array(all_ms)
        per_view["all_TOS"] = {
            "mean_ms": float(all_arr.mean()),
            "p50_ms": float(np.percentile(all_arr, 50)),
            "p95_ms": float(np.percentile(all_arr, 95)),
            "trigger_rate": float(np.mean(all_trig)),
        }
        summary["methods"][mname] = per_view
        print(
            f"  [{mk} {mname:20s}] T={per_view['T']['mean_ms']:.1f}ms (trig {100*per_view['T']['trigger_rate']:.1f}%), "
            f"O={per_view['O']['mean_ms']:.1f}ms, S={per_view['S']['mean_ms']:.1f}ms, "
            f"All={per_view['all_TOS']['mean_ms']:.1f}ms",
            flush=True,
        )

    # Compute relative ratios vs native_orig
    nat = summary["methods"]["native_orig"]
    for mname, d in summary["methods"].items():
        for v in ("T", "O", "S", "all_TOS"):
            d[v]["ratio_vs_native"] = float(d[v]["mean_ms"] / nat[v]["mean_ms"])
    summary["peak_mem_mb"] = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    write_json(out_json, summary)
    print(f"[Latency10% {mk}] DONE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
