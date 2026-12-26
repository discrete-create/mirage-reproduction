#!/usr/bin/env python3
"""Task 5B: Attention Mass Routing Statistics for Top-5 Shared Hub Heads on Qwen3-VL-8B & Gemma-3-4B.

Evaluates the 400 stratified holdout questions across all 4 views (O / S / T / X).
Extracts attention weights at the final prefill token t* for the Top-5 shared hub heads and
partitions attention mass into 4 mutually exclusive, exhaustive token regions (sum = 1.0):
  1. Target-bbox visual tokens (exact patch-grid overlap with frozen GQA target_box_xyxy)
  2. Background visual tokens (vision tokens outside target bbox)
  3. Question text tokens (content tokens in user prompt)
  4. BOS / Special / Format tokens (BOS, vision/turn delimiters, role markers, generation prompt)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from common import (
    FORMAL, OUT_ROOT, PALETTE,
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    setup_matplotlib, sha256_file, write_csv, write_json,
)

OUT_DIR = OUT_ROOT / "05_mechanistic_deepdive" / "5B_attention_mass"
SAMPLE_PATH = FORMAL / "mattr_gqa_neutral_mainline_20261204/appendix_natural/qwen3vl/SAMPLE.json"
VIEWS = ("O", "S", "T", "X")
TARGET_MODELS = ("qwen3vl", "gemma3_4b")


def rank_shared_top5(manifest: dict) -> list[dict]:
    t_map = {int(r["index"]): r for r in manifest["t_top32_rows"]}
    x_map = {int(r["index"]): r for r in manifest["x_top32_rows"]}
    shared = sorted(set(t_map) & set(x_map))
    ranked = []
    for idx in shared:
        tr, xr = t_map[idx], x_map[idx]
        ranked.append({
            "index": idx,
            "component_id": xr["component_id"],
            "layer": int(xr["layer"]),
            "head": int(xr["head"]),
            "t_rank": int(tr["rank"]),
            "x_rank": int(xr["rank"]),
            "rank_sum": int(tr["rank"]) + int(xr["rank"]),
            "t_score": float(tr["score"]),
            "x_score": float(xr["score"]),
        })
    ranked.sort(key=lambda r: (r["rank_sum"], -(r["t_score"] + r["x_score"]), r["index"]))
    return ranked[:5]


def build_target_patch_mask(
    model_key: str,
    n_vis: int,
    bbox_xyxy: list[int],
    src_dims: list[int],
    grid_thw: list[int] | None,
) -> np.ndarray:
    """Return boolean mask of length n_vis marking vision tokens overlapping target_box_xyxy."""
    w_img, h_img = float(src_dims[0]), float(src_dims[1])
    nx1, ny1, nx2, ny2 = bbox_xyxy[0] / w_img, bbox_xyxy[1] / h_img, bbox_xyxy[2] / w_img, bbox_xyxy[3] / h_img

    if model_key == "qwen3vl":
        assert grid_thw is not None and len(grid_thw) == 3
        t_g, h_g, w_g = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
        # Qwen3-VL merges 2x2 patches
        merge = int(round(math.sqrt((t_g * h_g * w_g) / n_vis)))
        h_m, w_m = h_g // merge, w_g // merge
        if h_m * w_m != n_vis:
            raise ValueError(f"Qwen3-VL grid mismatch: {grid_thw} merge={merge} vs n_vis={n_vis}")
    elif model_key == "gemma3_4b":
        side = int(round(math.sqrt(n_vis)))
        if side * side != n_vis:
            raise ValueError(f"Gemma-3 expected square vision grid, got n_vis={n_vis}")
        h_m, w_m = side, side
    else:
        raise ValueError(f"Unsupported model for 5B grid mapping: {model_key}")

    mask = np.zeros(n_vis, dtype=bool)
    for r in range(h_m):
        py1, py2 = r / h_m, (r + 1) / h_m
        if py2 <= ny1 or py1 >= ny2:
            continue
        for c in range(w_m):
            px1, px2 = c / w_m, (c + 1) / w_m
            if px2 <= nx1 or px1 >= nx2:
                continue
            mask[r * w_m + c] = True

    if not mask.any():
        # Guarantee at least center patch if bbox is sub-pixel
        rc = min(h_m - 1, max(0, int(((ny1 + ny2) * 0.5) * h_m)))
        cc = min(w_m - 1, max(0, int(((nx1 + nx2) * 0.5) * w_m)))
        mask[rc * w_m + cc] = True
    return mask


def classify_token_regions(
    engine,
    model_key: str,
    input_ids_1d: list[int],
    attn_mask_1d: list[int],
    question_text: str,
    prompt_m: dict,
    bbox_xyxy: list[int],
    src_dims: list[int],
    grid_thw: list[int] | None,
) -> dict[str, np.ndarray]:
    """Partition active (non-padding) positions into 4 disjoint masks summing to full active mask."""
    seq_len = len(input_ids_1d)
    active = np.asarray(attn_mask_1d, dtype=bool)
    ids = np.asarray(input_ids_1d, dtype=np.int64)

    vis_all = active & (ids == engine.image_token_id)
    vis_positions = np.flatnonzero(vis_all)
    vis_target = np.zeros(seq_len, dtype=bool)
    vis_bg = np.zeros(seq_len, dtype=bool)
    if len(vis_positions) > 0:
        tmask = build_target_patch_mask(model_key, len(vis_positions), bbox_xyxy, src_dims, grid_thw)
        vis_target[vis_positions[tmask]] = True
        vis_bg[vis_positions[~tmask]] = True

    # Locate exact question text tokens inside the active sequence using tokenizer subsequence match
    # (includes prompt prefix + question + prompt suffix user text, excluding chat template/special markers)
    user_text = prompt_m["prefix"] + question_text + prompt_m["suffix"]
    q_toks = engine.tokenizer.encode(user_text, add_special_tokens=False)
    q_mask = np.zeros(seq_len, dtype=bool)
    matched = False
    if q_toks:
        qlen = len(q_toks)
        # Search from right to left (user content is after vision tokens)
        for pos in range(seq_len - qlen, -1, -1):
            if active[pos : pos + qlen].all() and input_ids_1d[pos : pos + qlen] == q_toks:
                q_mask[pos : pos + qlen] = True
                matched = True
                break
    if not matched:
        # Fallback: match bare question_text tokens or mark non-special non-vision tokens after last vision/BOS
        bare_toks = engine.tokenizer.encode(question_text, add_special_tokens=False)
        special_set = set(engine.tokenizer.all_special_ids)
        if bare_toks:
            blen = len(bare_toks)
            for pos in range(seq_len - blen, -1, -1):
                if active[pos : pos + blen].all() and input_ids_1d[pos : pos + blen] == bare_toks:
                    q_mask[pos : pos + blen] = True
                    matched = True
                    break
        if not matched:
            for pos in range(seq_len):
                if active[pos] and not vis_all[pos] and int(ids[pos]) not in special_set:
                    q_mask[pos] = True
    # Ensure strict disjointness from vision tokens
    q_mask &= (~vis_all) & active

    # Remaining active tokens are BOS / special / chat format / generation prompt tokens
    special_bos = active & (~vis_all) & (~q_mask)

    # Sanity check exact partition
    assert np.array_equal(vis_target | vis_bg | q_mask | special_bos, active)
    assert not (vis_target & vis_bg).any()
    assert not ((vis_target | vis_bg) & q_mask).any()
    assert not ((vis_target | vis_bg | q_mask) & special_bos).any()
    return {
        "vis_target": vis_target,
        "vis_bg": vis_bg,
        "question_text": q_mask,
        "special_bos": special_bos,
    }


def run_model(model_key: str, gpu: str, dry_run: bool = False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    manifest = load_frozen_manifest(model_key)
    top5 = rank_shared_top5(manifest)
    cfg = manifest["cfg"]
    qids = sorted(read_json(SAMPLE_PATH)["question_ids"])
    if dry_run:
        qids = qids[:4]

    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    s_cfg = read_json(manifest["root"] / "results/NativeSExpanded/CONFIG.json")
    s_req = {r["question_id"]: r for r in read_jsonl(s_cfg["requests"])}
    for q in qids:
        if not req[q]["paths"].get("S"):
            req[q] = {**req[q], "paths": {**req[q]["paths"], "S": s_req[q]["paths"]["S"]}}

    _, _, adapter_mod, _ = load_model_stack(model_key)
    # Load with eager attention so output_attentions=True returns exact attention weights
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, "eager"
    )
    try:
        prompt_m = cfg["prompts"]["M"]
        bs = 4 if model_key == "qwen3vl" else 8
        # Accumulate per (view, head_cid) lists of region weights
        stats = defaultdict(lambda: defaultdict(list))
        t0 = time.perf_counter()

        for view in VIEWS:
            mode = "text" if view == "X" else "image"
            for start in range(0, len(qids), bs):
                bq = qids[start : start + bs]
                rows = [{**req[q], "image_path": req[q]["paths"].get(view) if mode == "image" else None} for q in bq]
                encoded = engine.encode(rows, prompt_m, mode)
                with torch.inference_mode():
                    out = engine.model(**encoded, output_attentions=True, use_cache=False)
                attns = out.attentions  # tuple of n_layers tensors [B, H, L, L]
                input_ids_cpu = encoded["input_ids"].cpu().tolist()
                attn_mask_cpu = encoded["attention_mask"].cpu().tolist()
                grid_thw_cpu = encoded["image_grid_thw"].cpu().tolist() if "image_grid_thw" in encoded else [None] * len(bq)

                for bi, q in enumerate(bq):
                    regions = classify_token_regions(
                        engine, model_key, input_ids_cpu[bi], attn_mask_cpu[bi],
                        req[q]["question"], prompt_m, req[q]["target_box_xyxy"],
                        req[q]["source_dimensions"], grid_thw_cpu[bi],
                    )
                    # Left-padded -> last non-padding token is seq_len - 1
                    last_pos = len(input_ids_cpu[bi]) - 1
                    assert attn_mask_cpu[bi][last_pos] == 1
                    for hinfo in top5:
                        l_idx, h_idx, cid = hinfo["layer"], hinfo["head"], hinfo["component_id"]
                        w = attns[l_idx][bi, h_idx, last_pos, :].float().cpu().numpy()
                        vt = float(w[regions["vis_target"]].sum())
                        vb = float(w[regions["vis_bg"]].sum())
                        qt = float(w[regions["question_text"]].sum())
                        sb = float(w[regions["special_bos"]].sum())
                        tot = vt + vb + qt + sb
                        if abs(tot - 1.0) > 1e-2:
                            raise ValueError(f"Attention mass sum != 1 ({tot:.4f}) on {model_key}/{view}/{q}/{cid}")
                        stats[view, cid]["vis_target"].append(vt)
                        stats[view, cid]["vis_bg"].append(vb)
                        stats[view, cid]["question_text"].append(qt)
                        stats[view, cid]["special_bos"].append(sb)
                        stats[view, cid]["vis_total"].append(vt + vb)
                        stats[view, cid]["target_frac_of_vis"].append(vt / (vt + vb) if (vt + vb) > 1e-8 else 0.0)
                del out, attns
                if (start // bs) % 10 == 0 or start + bs >= len(qids):
                    print(f"[{model_key}|5B] {view} {min(start+bs, len(qids))}/{len(qids)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        mdir = OUT_DIR / model_key
        mdir.mkdir(parents=True, exist_ok=True)
        csv_rows = []
        head_summary = {}
        view_mean = {}

        for view in VIEWS:
            v_agg = defaultdict(list)
            for hinfo in top5:
                cid = hinfo["component_id"]
                st = stats[view, cid]
                entry = {
                    "model_key": model_key,
                    "model": manifest["display"],
                    "view": view,
                    "component_id": cid,
                    "layer": hinfo["layer"],
                    "head": hinfo["head"],
                    "n": len(st["vis_target"]),
                    "vis_target_pct": round(100.0 * float(np.mean(st["vis_target"])), 2),
                    "vis_bg_pct": round(100.0 * float(np.mean(st["vis_bg"])), 2),
                    "vis_total_pct": round(100.0 * float(np.mean(st["vis_total"])), 2),
                    "question_text_pct": round(100.0 * float(np.mean(st["question_text"])), 2),
                    "special_bos_pct": round(100.0 * float(np.mean(st["special_bos"])), 2),
                    "target_share_of_vis_pct": round(100.0 * float(np.mean(st["target_frac_of_vis"])), 2),
                }
                csv_rows.append(entry)
                head_summary[f"{view}/{cid}"] = entry
                for k in ("vis_target_pct", "vis_bg_pct", "vis_total_pct", "question_text_pct", "special_bos_pct", "target_share_of_vis_pct"):
                    v_agg[k].append(entry[k])
            view_mean[view] = {k: round(float(np.mean(v)), 2) for k, v in v_agg.items()}
            csv_rows.append({
                "model_key": model_key,
                "model": manifest["display"],
                "view": view,
                "component_id": "TOP5_MEAN",
                "layer": "",
                "head": "",
                "n": len(qids),
                **view_mean[view],
            })

        write_csv(mdir / "attention_mass_routing.csv", csv_rows)
        summary = {
            "model_key": model_key,
            "model": manifest["display"],
            "n_questions": len(qids),
            "sample_sha256": sha256_file(SAMPLE_PATH),
            "top5_shared_heads": top5,
            "inputs_sha256": manifest["sha256"],
            "view_mean_top5": view_mean,
            "by_view_and_head": head_summary,
        }
        write_json(mdir / "SUMMARY.json", summary)
        print(f"\n=== [{manifest['display']}] Task 5B Top-5 Shared Heads Attention Mass (n={len(qids)}) ===", flush=True)
        for view in VIEWS:
            vm = view_mean[view]
            print(
                f"  {view}: TargetVis={vm['vis_target_pct']:5.2f}% | BgVis={vm['vis_bg_pct']:5.2f}% "
                f"| Question={vm['question_text_pct']:5.2f}% | Special/BOS={vm['special_bos_pct']:5.2f}% "
                f"(Target/AllVis={vm['target_share_of_vis_pct']:5.2f}%)"
            )
    finally:
        engine.close()


def aggregate_and_plot():
    all_s = {}
    all_rows = []
    import csv
    for mk in TARGET_MODELS:
        p = OUT_DIR / mk / "SUMMARY.json"
        if not p.is_file():
            continue
        all_s[mk] = read_json(p)
        with (OUT_DIR / mk / "attention_mass_routing.csv").open("r", encoding="utf-8-sig") as f:
            all_rows.extend(csv.DictReader(f))
    if not all_s:
        return
    write_csv(OUT_DIR / "ATTENTION_MASS_ROUTING.csv", all_rows)
    write_json(OUT_DIR / "SUMMARY.json", all_s)

    # Publication-ready stacked bar chart across O / S / T / X for both models
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, len(all_s), figsize=(5.8 * len(all_s), 4.3), sharey=True)
    if len(all_s) == 1:
        axes = [axes]
    view_labels = ["O\n(Original)", "S\n(Sham Box)", "T\n(Target Box)", "X\n(No Image)"]
    regions = [
        ("vis_target_pct", "Target-BBox Visual", PALETTE["red"]),
        ("vis_bg_pct", "Background Visual", PALETTE["blue"]),
        ("question_text_pct", "Question Text", PALETTE["teal"]),
        ("special_bos_pct", "BOS / Special / Format", PALETTE["gray"]),
    ]
    x = np.arange(len(VIEWS))
    for ax, mk in zip(axes, [m for m in TARGET_MODELS if m in all_s]):
        s = all_s[mk]
        bottom = np.zeros(len(VIEWS))
        for key, lbl, col in regions:
            vals = np.array([s["view_mean_top5"][v][key] for v in VIEWS])
            ax.bar(x, vals, bottom=bottom, width=0.58, label=lbl, color=col, edgecolor="white", linewidth=0.6)
            for xi, (b, v) in enumerate(zip(bottom, vals)):
                if v >= 5.5:
                    ax.text(xi, b + v / 2.0, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(view_labels)
        ax.set_ylim(0, 102)
        ax.set_title(f"{s['model']} (Top-5 Shared Hub Heads)")
        ax.set_ylabel("Mean Attention Mass at $t^*$ (%)")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.08, -0.16), ncol=4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "attention_mass_routing.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "attention_mass_routing.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=TARGET_MODELS)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.model:
        run_model(args.model, args.gpu, dry_run=args.dry_run)
    if args.aggregate:
        aggregate_and_plot()


if __name__ == "__main__":
    main()
