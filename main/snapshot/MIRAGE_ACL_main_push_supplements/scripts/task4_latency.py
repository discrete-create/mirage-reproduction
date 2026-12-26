#!/usr/bin/env python3
"""Task 4: End-to-End Wall-Clock Latency & Peak Memory Systems Benchmark.

Protocol:
  - Single dedicated GPU, batch_size=1 (online serving), greedy BF16, identical image resolution
  - 10 CUDA warmup questions + 200 held-out questions (T and O views)
  - Strict torch.cuda.synchronize() before & after every phase
  - Compares:
      1. native_orig
      2. hard_prompt_switch (empirical holdout probe trigger -> real vision+AUDIT multimodal re-prefill + decode)
      3. soft_gated_rank4 (1x multimodal ORIG prefill + 1x short text X/AUDIT prefill to t* + O(d+32*4*dh) projection, no donor decode)
      4. vcd (standard double vision forward + contrastive decoding, alpha=1.0, beta=0.1)
  - Reports mean, P50, P95 latency (ms/sample), Prefill vs Decode split, overhead vs Native, speedup vs Hard Prompt-Switch, and peak GPU memory (MB).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from common import (
    FORMAL, MODEL_ORDER, OUT_ROOT, PALETTE,
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    setup_matplotlib, sha256_file, write_csv, write_json, write_jsonl,
)
from vcd_utils import add_diffusion_noise_pil, vcd_generate

OUT_DIR = OUT_ROOT / "04_latency"
SAMPLE_PATH = FORMAL / "mattr_gqa_neutral_mainline_20261204/appendix_natural/qwen3vl/SAMPLE.json"
VIEWS = ("T", "O")


def encode_pil_single(engine, question: str, image: Image.Image | None, prompt: dict, mode: str):
    rendered = [engine.render(engine.processor, question, prompt, mode, engine.integration)]
    extras = {"add_special_tokens": False}
    if hasattr(engine.integration, "extra_processor_options"):
        extras.update(engine.integration.extra_processor_options())
    if mode == "image":
        extras = {**extras, **engine.integration.image_inputs([image])}
    encoded = engine.processor(text=rendered, padding=True, return_tensors="pt", **extras)
    return {k: v.to(engine.device) for k, v in encoded.items()}


def timed_generate_with_split(engine, encoded, cap: int, *, run_fn=None) -> tuple[float, float, float, int]:
    """Run generation (native or wrapped) with exact CUDA-synchronized prefill vs decode split.

    Installs a forward hook on lm_head: the first forward pass during generate() is prefill
    (seq_len > 1 or first call), marking the exact prefill/decode boundary with cuda.synchronize().
    Returns: (total_ms, prefill_ms, decode_ms, n_gen_tokens).
    """
    state = {"prefill_t": None}

    def lm_hook(_module, _args, _output):
        if state["prefill_t"] is None:
            torch.cuda.synchronize()
            state["prefill_t"] = time.perf_counter()

    h = engine.lm_head.register_forward_hook(lm_hook)
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if run_fn is None:
            rows, _, _, _ = engine.generate(encoded, cap=cap)
        else:
            rows = run_fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    finally:
        h.remove()

    tp = state["prefill_t"] if state["prefill_t"] is not None else t1
    total_ms = (t1 - t0) * 1000.0
    prefill_ms = (tp - t0) * 1000.0
    decode_ms = max(0.0, (t1 - tp) * 1000.0)
    n_toks = int(rows[0]["generated_tokens"])
    return total_ms, prefill_ms, decode_ms, n_toks


@torch.inference_mode()
def capture_donor_prefill_only(engine, encoded_xr, x_indices: list[int]) -> torch.Tensor:
    """Capture H_X donor states at t* in ONE pure text prefill (NO decode, NO lm_head argmax loop)."""
    width = encoded_xr["input_ids"].shape[1]
    attn_layers = getattr(engine, "attention_layers", tuple(range(len(engine.layers))))
    slots_needed = sorted({h // engine.heads_per_layer for h in x_indices})
    donor = torch.zeros((1, len(attn_layers), engine.heads_per_layer, engine.head_dim), dtype=torch.bfloat16, device=engine.device)
    handles = []

    def make_hook(slot):
        def pre_hook(_mod, args):
            live = args[0][:, width - 1].unflatten(-1, (engine.heads_per_layer, engine.head_dim))
            donor[:, slot].copy_(live)
        return pre_hook

    try:
        for slot in slots_needed:
            proj = engine.layers[attn_layers[slot]].self_attn.o_proj
            handles.append(proj.register_forward_pre_hook(make_hook(slot)))
        engine.prefill_logits(encoded_xr)
    finally:
        for h in handles:
            h.remove()
    return donor


def run_benchmark(model_key: str, gpu: str, n_eval: int = 200, n_warmup: int = 10):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    manifest = load_frozen_manifest(model_key)
    cfg = manifest["cfg"]
    sample_qids = sorted(read_json(SAMPLE_PATH)["question_ids"])
    eval_qids = sample_qids[:n_eval]
    warmup_qids = sample_qids[n_eval : n_eval + n_warmup]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}

    # Load frozen probe parameters to GPU for live O(d) scoring
    with np.load(manifest["probe_npz"], allow_pickle=False) as m:
        p_mean = torch.from_numpy(m["mean"].astype(np.float32)).cuda()
        p_scale = torch.from_numpy(m["scale"].astype(np.float32)).cuda()
        p_weights = torch.from_numpy(m["weights"].astype(np.float32)).cuda()
        p_bias = float(np.asarray(m["bias"]).reshape(()))
    tau = float(manifest["threshold"])
    probe_block_idx = manifest["completed_blocks"] - 1
    x_indices = manifest["x_indices"]
    x_layers = sorted({r["layer"] for r in manifest["x_top32_rows"]})
    heads_le_probe = [r["component_id"] for r in manifest["x_top32_rows"] if int(r["layer"]) <= manifest["decoder_layer"]]

    basis_spec = {
        "path": str(manifest["basis_path"]),
        "key": manifest["basis_key"],
        "sha256": manifest["sha256"][str(manifest["basis_path"])],
    }

    _, _, adapter_mod, rank4_mod = load_model_stack(model_key)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    # Warm up basis cache on GPU
    _ = rank4_mod.load_explicit_basis(str(engine.device), **basis_spec)
    prompt_m = cfg["prompts"]["M"]
    prompt_r = cfg["prompts"]["R"]
    cap = int(cfg["decoder"]["max_new_tokens"])

    def bench_one_question(q: str, view: str, measure: bool = True) -> dict:
        row = req[q]
        question = row["question"]
        with Image.open(row["paths"][view]) as im:
            img_orig = im.convert("RGB")
        seed = int(hashlib.sha256(f"vcd:{q}:{view}".encode()).hexdigest()[:8], 16)
        img_noisy = add_diffusion_noise_pil(img_orig, noise_step=500, seed=seed)

        # Pre-encode inputs (CPU preprocessing excluded from pure GPU forward timing, but logged)
        enc_m = encode_pil_single(engine, question, img_orig, prompt_m, "image")
        enc_r = encode_pil_single(engine, question, img_orig, prompt_r, "image")
        enc_xr = encode_pil_single(engine, question, None, prompt_r, "text")
        enc_noisy = encode_pil_single(engine, question, img_noisy, prompt_m, "image")
        img_tokens = int((enc_m["input_ids"] == engine.image_token_id).sum().item())

        # 1. Native ORIG
        nat_tot, nat_pre, nat_dec, nat_toks = timed_generate_with_split(engine, enc_m, cap)

        # 2. Hard Prompt-Switch (AUDIT)
        # Step 1: Live ORIG prefill + probe scoring at layer l*
        probe_out = {}
        last_idx = enc_m["input_ids"].shape[1] - 1

        def probe_hook(_mod, _args, output):
            st = output[0] if isinstance(output, (tuple, list)) else output
            if st.shape[1] > 1:
                feat = st[0, last_idx, :].float()
                score = torch.dot((feat - p_mean) / p_scale, p_weights) + p_bias
                probe_out["score"] = float(score.item())

        h_probe = engine.layers[probe_block_idx].register_forward_hook(probe_hook)
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                # Check trigger via ORIG prefill (if not triggered, would continue directly into decode;
                # to get exact non-triggered vs triggered wall-clock cleanly without double-running decode):
                engine.prefill_logits(enc_m)
            torch.cuda.synchronize()
            t_first_pre = (time.perf_counter() - t0) * 1000.0
        finally:
            h_probe.remove()

        score_val = probe_out["score"]
        triggered = score_val > tau
        if triggered:
            # Real AUDIT multimodal re-prefill (vision + AUDIT system prompt) + AUDIT decode
            aud_tot, aud_pre, aud_dec, hp_toks = timed_generate_with_split(engine, enc_r, cap)
            hp_pre = t_first_pre + aud_pre
            hp_dec = aud_dec
            hp_tot = hp_pre + hp_dec
        else:
            # Non-triggered: single ORIG prefill + probe + ORIG decode (no re-prefill!)
            hp_pre = t_first_pre
            hp_dec = nat_dec
            hp_tot = hp_pre + hp_dec
            hp_toks = nat_toks

        # 3. Soft-Gated Rank-4
        # (a) Lightweight short-text X/AUDIT prefill to t* (NO donor decode)
        torch.cuda.synchronize()
        td0 = time.perf_counter()
        donor_xr = capture_donor_prefill_only(engine, enc_xr, x_indices)
        torch.cuda.synchronize()
        donor_pre_ms = (time.perf_counter() - td0) * 1000.0

        # (b) 1x multimodal ORIG prefill + live probe hook + O(d + 32*4*dh) Rank-4 projection + decode
        live_gate = float(1.0 / (1.0 + np.exp(-np.clip(score_val - tau, -700.0, 700.0))))

        def run_soft():
            # Attach live probe hook too so probe compute overhead is included in the multimodal pass
            hp = engine.layers[probe_block_idx].register_forward_hook(probe_hook)
            try:
                rows, _, _, _ = rank4_mod.projected_generate(
                    engine, enc_m, donor_xr, x_indices, cap, gain=[live_gate], basis_spec=basis_spec
                )
            finally:
                hp.remove()
            return rows

        sg_mm_tot, sg_mm_pre, sg_dec, sg_toks = timed_generate_with_split(engine, enc_m, cap, run_fn=run_soft)
        sg_pre = donor_pre_ms + sg_mm_pre
        sg_tot = donor_pre_ms + sg_mm_tot

        # 4. VCD (double vision forward + contrastive decoding)
        vcd_tot, vcd_pre, vcd_dec, vcd_toks = timed_generate_with_split(
            engine, enc_m, cap, run_fn=lambda: vcd_generate(engine, enc_m, enc_noisy, cap=cap, alpha=1.0, beta=0.1)
        )

        return {
            "question_id": q,
            "view": view,
            "image_tokens": img_tokens,
            "probe_score": score_val,
            "hard_triggered": triggered,
            "soft_gate": live_gate,
            "native": {"total_ms": nat_tot, "prefill_ms": nat_pre, "decode_ms": nat_dec, "tokens": nat_toks},
            "hard_prompt_switch": {"total_ms": hp_tot, "prefill_ms": hp_pre, "decode_ms": hp_dec, "tokens": hp_toks},
            "soft_gated_rank4": {
                "total_ms": sg_tot, "prefill_ms": sg_pre, "donor_text_prefill_ms": donor_pre_ms,
                "mm_prefill_ms": sg_mm_pre, "decode_ms": sg_dec, "tokens": sg_toks,
            },
            "vcd": {"total_ms": vcd_tot, "prefill_ms": vcd_pre, "decode_ms": vcd_dec, "tokens": vcd_toks},
        }

    try:
        # 10 warmup questions
        print(f"[{model_key}] Running {len(warmup_qids)} warmup questions on GPU {gpu}...", flush=True)
        for q in warmup_qids:
            bench_one_question(q, "T", measure=False)

        # Measure per-method peak memory cleanly on the first 10 eval questions (T view)
        peak_mem_mb = {}
        for mname in ("native", "hard_prompt_switch", "soft_gated_rank4", "vcd"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            q0 = eval_qids[0]
            row = req[q0]
            with Image.open(row["paths"]["T"]) as im:
                im_o = im.convert("RGB")
            im_n = add_diffusion_noise_pil(im_o, noise_step=500, seed=42)
            enc_m = encode_pil_single(engine, row["question"], im_o, prompt_m, "image")
            enc_r = encode_pil_single(engine, row["question"], im_o, prompt_r, "image")
            enc_xr = encode_pil_single(engine, row["question"], None, prompt_r, "text")
            enc_noisy = encode_pil_single(engine, row["question"], im_n, prompt_m, "image")
            if mname == "native":
                engine.generate(enc_m, cap=cap)
            elif mname == "hard_prompt_switch":
                with torch.inference_mode():
                    engine.prefill_logits(enc_m)
                engine.generate(enc_r, cap=cap)
            elif mname == "soft_gated_rank4":
                d_xr = capture_donor_prefill_only(engine, enc_xr, x_indices)
                rank4_mod.projected_generate(engine, enc_m, d_xr, x_indices, cap, gain=[0.8], basis_spec=basis_spec)
            elif mname == "vcd":
                vcd_generate(engine, enc_m, enc_noisy, cap=cap, alpha=1.0, beta=0.1)
            torch.cuda.synchronize()
            peak_mem_mb[mname] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

        # Main benchmark: 200 questions x T and O views
        records = []
        t_start = time.perf_counter()
        for view in VIEWS:
            for idx_i, q in enumerate(eval_qids):
                rec = bench_one_question(q, view, measure=True)
                records.append(rec)
                if (idx_i + 1) % 50 == 0 or idx_i + 1 == len(eval_qids):
                    print(f"[{model_key}] {view} {idx_i+1}/{len(eval_qids)} ({time.perf_counter()-t_start:.1f}s)", flush=True)

        mdir = OUT_DIR / model_key
        mdir.mkdir(parents=True, exist_ok=True)
        resp_path = mdir / "responses.jsonl"
        write_jsonl(resp_path, records)

        # Aggregate stats per view & method
        metrics = {}
        for view in VIEWS:
            v_recs = [r for r in records if r["view"] == view]
            trig_rate = sum(r["hard_triggered"] for r in v_recs) / len(v_recs)
            metrics[view] = {"n": len(v_recs), "empirical_trigger_rate_pct": round(100.0 * trig_rate, 2), "methods": {}}
            nat_mean = float(np.mean([r["native"]["total_ms"] for r in v_recs]))
            hp_mean = float(np.mean([r["hard_prompt_switch"]["total_ms"] for r in v_recs]))
            for mname in ("native", "hard_prompt_switch", "soft_gated_rank4", "vcd"):
                tots = np.array([r[mname]["total_ms"] for r in v_recs], dtype=np.float64)
                pres = np.array([r[mname]["prefill_ms"] for r in v_recs], dtype=np.float64)
                decs = np.array([r[mname]["decode_ms"] for r in v_recs], dtype=np.float64)
                toks = np.array([r[mname]["tokens"] for r in v_recs], dtype=np.float64)
                entry = {
                    "mean_total_ms": round(float(tots.mean()), 2),
                    "p50_total_ms": round(float(np.percentile(tots, 50)), 2),
                    "p95_total_ms": round(float(np.percentile(tots, 95)), 2),
                    "mean_prefill_ms": round(float(pres.mean()), 2),
                    "mean_decode_ms": round(float(decs.mean()), 2),
                    "mean_tokens": round(float(toks.mean()), 2),
                    "overhead_vs_native_x": round(float(tots.mean() / nat_mean), 3),
                    "speedup_vs_hard_switch_x": round(float(hp_mean / tots.mean()), 3),
                    "peak_mem_mb": peak_mem_mb[mname],
                }
                if mname == "soft_gated_rank4":
                    entry["mean_donor_text_prefill_ms"] = round(
                        float(np.mean([r[mname]["donor_text_prefill_ms"] for r in v_recs])), 2
                    )
                    entry["mean_mm_prefill_ms"] = round(
                        float(np.mean([r[mname]["mm_prefill_ms"] for r in v_recs])), 2
                    )
                metrics[view]["methods"][mname] = entry

        summary = {
            "model_key": model_key,
            "model": manifest["display"],
            "gpu_name": torch.cuda.get_device_name(0),
            "batch_size": 1,
            "dtype": "BF16",
            "n_warmup": n_warmup,
            "n_eval": n_eval,
            "decoder_layer": manifest["decoder_layer"],
            "threshold": tau,
            "min_Hx_layer": min(x_layers),
            "max_Hx_layer": max(x_layers),
            "n_Hx_heads_at_or_before_probe_layer": len(heads_le_probe),
            "Hx_heads_at_or_before_probe_layer": heads_le_probe,
            "inputs_sha256": manifest["sha256"],
            "responses_sha256": sha256_file(resp_path),
            "metrics": metrics,
        }
        write_json(mdir / "SUMMARY.json", summary)
        print(f"\n=== [{manifest['display']}] Task 4 Latency (batch=1, n={n_eval}, Hx<=l*: {len(heads_le_probe)}/32) ===", flush=True)
        for view in VIEWS:
            vm = metrics[view]
            print(f"  View {view} (trig={vm['empirical_trigger_rate_pct']:.2f}%):")
            for mn, d in vm["methods"].items():
                print(
                    f"    {mn:20s}: mean={d['mean_total_ms']:6.2f}ms (P50={d['p50_total_ms']:6.2f}, P95={d['p95_total_ms']:6.2f}) "
                    f"[pre={d['mean_prefill_ms']:6.2f} + dec={d['mean_decode_ms']:6.2f}] | "
                    f"{d['overhead_vs_native_x']:.2f}x native | {d['speedup_vs_hard_switch_x']:.2f}x vs hard | peak={d['peak_mem_mb']:.0f}MB"
                )
    finally:
        engine.close()


def aggregate_and_plot():
    all_s = {}
    csv_rows = []
    for mk in MODEL_ORDER:
        p = OUT_DIR / mk / "SUMMARY.json"
        if not p.is_file():
            continue
        s = read_json(p)
        all_s[mk] = s
        for v in VIEWS:
            vm = s["metrics"][v]
            for mn, d in vm["methods"].items():
                csv_rows.append({
                    "model_key": mk,
                    "model": s["model"],
                    "view": v,
                    "method": mn,
                    "n": vm["n"],
                    "trigger_rate_pct": vm["empirical_trigger_rate_pct"],
                    **d,
                })
    if not all_s:
        return
    write_csv(OUT_DIR / "SUMMARY.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", all_s)

    # Plot grouped bar chart (T view and O view)
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    methods = ["native", "soft_gated_rank4", "hard_prompt_switch", "vcd"]
    labels = ["Native ORIG", "Soft-Gated Rank-4", "Hard Prompt-Switch", "VCD"]
    colors = [PALETTE["gray"], PALETTE["teal"], PALETTE["blue"], PALETTE["red"]]
    mks = [m for m in MODEL_ORDER if m in all_s]
    x = np.arange(len(mks))
    w = 0.19

    for ax_i, view in enumerate(VIEWS):
        ax = axes[ax_i]
        for mi, (mn, lbl, col) in enumerate(zip(methods, labels, colors)):
            vals = [all_s[mk]["metrics"][view]["methods"][mn]["mean_total_ms"] for mk in mks]
            bars = ax.bar(x + (mi - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.5)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([all_s[mk]["model"].replace("-Instruct", "").replace("-IT", "") for mk in mks])
        ax.set_ylabel("Mean End-to-End Latency (ms / sample)")
        ax.set_title(f"({'a' if view == 'T' else 'b'}) View {view} Online Latency (batch=1, BF16)")
        if ax_i == 0:
            ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "latency_comparison.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "latency_comparison.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_ORDER)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n-eval", type=int, default=200)
    parser.add_argument("--n-warmup", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.model:
        run_benchmark(args.model, args.gpu, n_eval=2 if args.dry_run else args.n_eval, n_warmup=1 if args.dry_run else args.n_warmup)
    if args.aggregate:
        aggregate_and_plot()


if __name__ == "__main__":
    main()
