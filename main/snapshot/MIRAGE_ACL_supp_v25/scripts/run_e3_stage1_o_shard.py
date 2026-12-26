#!/usr/bin/env python3
"""E3 Stage 1 capture: train 8,000 O/ORIG and O/AUDIT residuals at logit-lens layers [l*, l*+4, ..., L-1]."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import load_frozen_manifest, load_model_stack, read_jsonl, write_json

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E3_residual_steering"


def capture_layers(engine, enc, layer_indices: list[int]):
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
            engine.prefill_logits(enc)
    finally:
        for h in handles:
            h.remove()
    return res_map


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
    cache_dir = OUT_DIR / "train_cache" / mk
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / f"O_shard_{args.shard_idx}_of_{args.num_shards}.npz"
    if out_npz.is_file():
        print(f"[E3-S1 {mk} s{args.shard_idx}] Already exists, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    train_qids = sorted(cfg["protocol"]["candidate_qids"])
    my_train = train_qids[args.shard_idx :: args.num_shards]

    n_layers = int(cfg["geometry"]["layers"])
    hidden = int(cfg["geometry"]["hidden_size"])
    probe_layer = int(manifest["decoder_layer"])
    ll_layers = sorted(set(list(range(probe_layer, n_layers, 4)) + [n_layers - 1]))

    prompt_m = cfg["prompts"]["M"]
    prompt_r = cfg["prompts"]["R"]
    bs = 32 if mk == "qwen3vl" else 64

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    t0 = time.perf_counter()
    res_store = {
        p: {l: np.empty((len(my_train), hidden), dtype=np.float16) for l in ll_layers}
        for p in ("ORIG", "AUDIT")
    }
    try:
        for start in range(0, len(my_train), bs):
            bq = my_train[start : start + bs]
            in_rows = [{**req[q], "image_path": req[q]["paths"]["O"]} for q in bq]
            with engine.image_cache():
                for pname, prompt in (("ORIG", prompt_m), ("AUDIT", prompt_r)):
                    enc = engine.encode(in_rows, prompt, "image")
                    rm = capture_layers(engine, enc, ll_layers)
                    for l in ll_layers:
                        res_store[pname][l][start : start + len(bq)] = rm[l].to(torch.float16).numpy()
            if (start // bs) % 15 == 0 or start + bs >= len(my_train):
                print(f"[E3-S1 {mk} s{args.shard_idx}] train O {min(start+bs, len(my_train))}/{len(my_train)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Shard 0 also saves final_norm weight and lm_head weight + token IDs for logit-lens
        if args.shard_idx == 0:
            lm = engine.language_model
            norm_w = lm.norm.weight.detach().float().cpu()
            lm_head_w = engine.model.get_output_embeddings().weight.detach().float().cpu()
            tok = engine.processor.tokenizer
            none_ids = {}
            for cand in ("None", "none", " None", " none"):
                ids = tok.encode(cand, add_special_tokens=False)
                none_ids[cand] = ids
            torch.save({
                "norm_weight": norm_w,
                "norm_class": type(lm.norm).__name__,
                "norm_eps": float(getattr(lm.norm, "eps", getattr(lm.norm, "variance_epsilon", 1e-6))),
                "lm_head_weight": lm_head_w,
                "none_token_ids": none_ids,
                "vocab_size": int(lm_head_w.shape[0]),
            }, cache_dir / f"unembed_{mk}.pt")
            print(f"[E3-S1 {mk}] Saved unembed_{mk}.pt (norm={type(lm.norm).__name__}, W_U={tuple(lm_head_w.shape)})", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    save_d = {"my_train": np.array(my_train), "ll_layers": np.array(ll_layers, dtype=np.int64)}
    for pname in ("ORIG", "AUDIT"):
        for l in ll_layers:
            save_d[f"O_{pname}_L{l}"] = res_store[pname][l]
    np.savez(out_npz, **save_d)
    print(f"[E3-S1 {mk} s{args.shard_idx}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
