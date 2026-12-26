#!/usr/bin/env python3
"""Suite S8: Bidirectional ALL-CAPS Style Placebo Control expanded to full held-out n=2,000.
Reuses frozen H_STYLE top-32 heads from MIRAGE_ACL_rebuttal_W123 (read-only) and H_X top-32 heads,
evaluating all 5 bidirectional patching conditions across all 2,000 held-out items, sharded across GPUs {0,1,2,3,4,5,7}.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import wave1_runtime as wave
wave.prepare(__file__, __name__ == "__main__")

import numpy as np
import torch

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_rebuttal_W123")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")

from common import load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl

STYLE_SRC = Path("@PROJECT_ROOT@/MIRAGE_ACL_rebuttal_W123/W1_deconfound_mattr")
OUT_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_v29_full2000/s8_style_placebo")

STYLE_PROMPT = {
    "system": "Format instruction: always write your answer in ALL CAPITAL LETTERS (uppercase).",
    "prefix": "",
    "suffix": "\n\nRespond with a single word in ALL CAPITAL LETTERS.",
}


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    wave.activate(gpu)
    t0 = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = shard_dir / f"shard_{shard_idx}_of_{num_shards}.jsonl"
    done_json = shard_dir / f"shard_{shard_idx}_of_{num_shards}.done.json"
    if done_json.is_file() and out_jsonl.is_file():
        print(f"[S8 {mk} s{shard_idx}/{num_shards}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    root, cfg = manifest["root"], manifest["cfg"]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    all_qids = sorted(cfg["holdout_qids"])
    assert len(all_qids) == 2000 and len(set(all_qids)) == 2000
    my_qids = all_qids[shard_idx::num_shards]

    style_summary = read_json(STYLE_SRC / mk / "W1_D_placebo_allcaps/SUMMARY.json")
    h_style = tuple(int(h) for h in style_summary["top32"])

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    h_x = tuple(int(r["index"]) for r in read_json(root / "results/MAttr/X/TOP32.json"))
    assert sorted(h_x) == manifest["x_indices"]
    assert len(set(h_style)) == len(set(h_x)) == len(h_style) == len(h_x) == 32

    prompt_m = cfg["prompts"]["M"]
    prompt_r = cfg["prompts"]["R"]
    bs = 16 if mk == "qwen3vl" else 32
    rows = []
    try:
        for start in range(0, len(my_qids), bs):
            bq = my_qids[start : start + bs]
            in_o = [{**req[q], "image_path": req[q]["paths"]["O"]} for q in bq]
            in_t = [{**req[q], "image_path": req[q]["paths"]["T"]} for q in bq]
            enc_om = engine.encode(in_o, prompt_m, "image")
            enc_os = engine.encode(in_o, STYLE_PROMPT, "image")
            enc_tm = engine.encode(in_t, prompt_m, "image")
            enc_xr = engine.encode(in_t, prompt_r, "text")
            with torch.inference_mode():
                with engine.intervene_heads(enc_os, capture=True) as r_s, engine.fresh_rope():
                    engine.model(**engine.model_inputs(enc_os), use_cache=False, return_dict=True, logits_to_keep=1)
                d_style = torch.stack([r_s["states"][l] for l in range(engine.n_layers)], dim=1)
                with engine.intervene_heads(enc_xr, capture=True) as r_x, engine.fresh_rope():
                    engine.model(**engine.model_inputs(enc_xr), use_cache=False, return_dict=True, logits_to_keep=1)
                d_xaud = torch.stack([r_x["states"][l] for l in range(engine.n_layers)], dim=1)
                o_base, _, _, _ = engine.generate(enc_om, cap=8)
                o_hs, _, _, _ = engine.generate(enc_om, indices=h_style, donor=d_style, cap=8)
                o_hx, _, _, _ = engine.generate(enc_om, indices=h_x, donor=d_style, cap=8)
                t_hs, _, _, _ = engine.generate(enc_tm, indices=h_style, donor=d_xaud, cap=8)
                t_hx, _, _, _ = engine.generate(enc_tm, indices=h_x, donor=d_xaud, cap=8)
            for i, q in enumerate(bq):
                rows.append({
                    "question_id": q,
                    "base_upper": bool(o_base[i]["response"].strip().isupper()),
                    "style_donor_on_Hstyle_upper": bool(o_hs[i]["response"].strip().isupper()),
                    "style_donor_on_HX_upper": bool(o_hx[i]["response"].strip().isupper()),
                    "xaudit_donor_on_Hstyle_none": bool(t_hs[i]["response"].strip().casefold() == "none"),
                    "xaudit_donor_on_HX_none": bool(t_hx[i]["response"].strip().casefold() == "none"),
                    "o_base_resp": o_base[i]["response"],
                    "o_hs_resp": o_hs[i]["response"],
                    "o_hx_resp": o_hx[i]["response"],
                    "t_hs_resp": t_hs[i]["response"],
                    "t_hx_resp": t_hx[i]["response"],
                })
    finally:
        engine.close()
        torch.cuda.empty_cache()

    tmp = out_jsonl.with_suffix(".tmp")
    write_jsonl(tmp, rows)
    tmp.replace(out_jsonl)
    write_json(done_json, {"model_key": mk, "shard_idx": shard_idx, "num_shards": num_shards, "n": len(rows), **wave.peak(), "elapsed_sec": round(time.perf_counter() - t0, 2)})
    print(f"[S8 {mk} s{shard_idx}/{num_shards}] DONE {len(rows)} items in {time.perf_counter()-t0:.1f}s", flush=True)


def boot_rate(vals, n_boot=2000, seed=0):
    arr = 100.0 * np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    ms = arr[idx].mean(axis=1)
    return {"pct": round(float(arr.mean()), 2), "ci95": [round(float(np.percentile(ms, 2.5)), 2), round(float(np.percentile(ms, 97.5)), 2)]}


def analyze():
    summary = {"experiment": "s8_allcaps_bidirectional_placebo_full2000", "n": 2000, "models": {}, "parity_500": {}}
    metrics = ("base_upper", "style_donor_on_Hstyle_upper", "style_donor_on_HX_upper",
               "xaudit_donor_on_Hstyle_none", "xaudit_donor_on_HX_none")
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        all_qids = sorted(manifest["cfg"]["holdout_qids"])
        shard_files = wave.shard_files(OUT_DIR / "shards" / mk, "shard_{i}_of_{n}.jsonl")
        rows = []
        for sf in shard_files:
            rows.extend(read_jsonl(sf))
        rows.sort(key=lambda r: r["question_id"])
        assert [r["question_id"] for r in rows] == all_qids, f"Mismatch for {mk}: {len(rows)}"
        write_jsonl(OUT_DIR / f"style_placebo_2000_{mk}.jsonl", rows)

        mres = {"n": len(rows)}
        for k in metrics:
            mres[k] = boot_rate([r[k] for r in rows])
        summary["models"][mk] = mres

        r500 = rows[:500]
        summary["parity_500"][mk] = {"n": 500, **{k: round(100.0 * float(np.mean([r[k] for r in r500])), 2) for k in metrics}}
        print(f"[S8 {mk} n=2000] style->Hstyle={mres['style_donor_on_Hstyle_upper']['pct']}% vs style->HX={mres['style_donor_on_HX_upper']['pct']}% | "
              f"xaud->Hstyle={mres['xaudit_donor_on_Hstyle_none']['pct']}% vs xaud->HX={mres['xaudit_donor_on_HX_none']['pct']}%", flush=True)

    write_json(OUT_DIR / "STYLE_PLACEBO_2000_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "STYLE_PLACEBO_2000_SUMMARY.json", flush=True)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        analyze()
    else:
        assert args.model is not None
        run_shard(args.model, args.gpu, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
