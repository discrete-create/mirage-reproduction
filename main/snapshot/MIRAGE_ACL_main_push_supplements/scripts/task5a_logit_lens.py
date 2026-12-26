#!/usr/bin/env python3
"""Task 5A: Logit Lens / Unembedding Projection of Zero-Image Rank-4 Basis (u_{h,1..4}^X)
for Top-10 Shared Hub Heads across all 4 models.

Projects each basis vector u_{h,k}^X -> W_{O,h} u_{h,k}^X -> residual stream ->
  (1) Direct linear unembedding: W_U (W_{O,h} u_{h,k}^X)
  (2) Final-LayerNorm logit lens: W_U final_norm(W_{O,h} u_{h,k}^X)

Sign orientation (critical since SVD eigenvectors are defined up to +/-1):
  We orient each u_{h,k}^X using the frozen training mean difference
  E[o_h^{X/AUDIT} - o_h^{T/ORIG}] (or E[o_h^{X/AUDIT}] if T/ORIG donor shards unavailable)
  so that +u_{h,k}^X points in the actual abstention-intervention push direction!
  We report both promoted (+u) and suppressed (-u) Top-10 tokens, plus quantitative
  scores for:
    - Literal 'None' token variants (logit, z-score, rank) across dims 1, 2, 3, 4
    - GQA concrete attribute vocabulary words (color / material / shape) mean logit & z-score
    - Abstract abstention vocabulary words ('unknown', 'cannot', 'unable', 'unclear', 'not', etc.)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open

from common import (
    MODEL_ORDER, OUT_ROOT, PALETTE,
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    setup_matplotlib, sha256_file, write_csv, write_json,
)

OUT_DIR = OUT_ROOT / "05_mechanistic_deepdive" / "5A_logit_lens"

ABSTRACT_ABSTAIN_WORDS = [
    "unknown", "unclear", "unsure", "cannot", "unable", "indeterminate",
    "undetermined", "unanswerable", "impossible", "insufficient", "nothing",
    "missing", "occluded", "blocked", "hidden", "visible", "sorry",
]
NONE_VARIANTS = ["None", " None", "none", " none"]


def rank_shared_hub_heads(manifest: dict, top_k: int = 10) -> list[dict]:
    t_map = {int(r["index"]): r for r in manifest["t_top32_rows"]}
    x_map = {int(r["index"]): r for r in manifest["x_top32_rows"]}
    shared = sorted(set(t_map) & set(x_map))
    if sorted(manifest["shared_indices"]) != shared:
        raise ValueError(f"{manifest['model_key']}: shared_indices mismatch with TOP32 intersection")
    ranked = []
    for idx in shared:
        tr, xr = t_map[idx], x_map[idx]
        ranked.append({
            "index": idx,
            "component_id": xr["component_id"],
            "layer": int(xr["layer"]),
            "head": int(xr["head"]),
            "head_dim": int(xr["head_dim"]),
            "t_rank": int(tr["rank"]),
            "x_rank": int(xr["rank"]),
            "rank_sum": int(tr["rank"]) + int(xr["rank"]),
            "t_score": float(tr["score"]),
            "x_score": float(xr["score"]),
        })
    ranked.sort(key=lambda r: (r["rank_sum"], -(r["t_score"] + r["x_score"]), r["index"]))
    return ranked[:top_k]


def load_attribute_vocab(manifest: dict) -> dict[str, list[str]]:
    cfg = manifest["cfg"]
    gold_path = Path(cfg["gold_manifest"])
    req_path = Path(cfg["requests"])
    gold = {r["question_id"]: r["answer"].strip().lower() for r in read_jsonl(gold_path)}
    by_prop = {"color": set(), "material": set(), "shape": set()}
    for r in read_jsonl(req_path):
        prop = r.get("property", "").strip().lower()
        if prop in by_prop and r["question_id"] in gold:
            ans = gold[r["question_id"]]
            if ans and ans != "none":
                by_prop[prop].add(ans)
    return {k: sorted(v) for k, v in by_prop.items()}


def compute_orientation_vectors(manifest: dict, target_indices: list[int]) -> tuple[dict[int, np.ndarray], str]:
    """Compute E[o_h^{X/AUDIT}] (and E[o_h^{X/AUDIT}] - E[o_h^{T/AUDIT}] if helpful) from frozen Rank4Fit/donors
    or MAttr/donors (which have R and M) so eigenvector signs align with actual intervention push."""
    res = manifest["root"] / "results"
    # Check if MAttr/donors has paired R and M for T; otherwise use Rank4Fit/donors X_train mean.
    r4_plan = read_json(res / "Rank4Fit/PLAN.json")
    r4_heads = [int(h) for h in r4_plan["head_indices"]]
    pos_in_r4 = {h: i for i, h in enumerate(r4_heads)}
    x_shards = sorted((res / "Rank4Fit/donors").glob("X_train_*.safetensors"))
    t_shards = sorted((res / "Rank4Fit/donors").glob("T_train_*.safetensors"))
    if not x_shards:
        raise FileNotFoundError(f"No X_train shards in {res / 'Rank4Fit/donors'}")

    sums_x = None
    n_x = 0
    for p in x_shards:
        with safe_open(p, framework="pt", device="cpu") as f:
            h = f.get_tensor("heads").float().numpy()  # [B, H_r4, D]
        if sums_x is None:
            sums_x = np.zeros((h.shape[1], h.shape[2]), dtype=np.float64)
        sums_x += h.sum(axis=0)
        n_x += h.shape[0]
    mean_x = sums_x / n_x

    # Check if MAttr/donors has T_M (original) shards so we can compute exact X_R1 - T_M!
    mattr_donors = res / "MAttr/donors"
    m_shards = sorted(mattr_donors.glob("T_M_*.safetensors")) + sorted(mattr_donors.glob("T_train_M_*.safetensors"))
    source_note = f"X_train_R1_mean (n={n_x})"
    if m_shards:
        # Inspect first shard to see if shape matches
        with safe_open(m_shards[0], framework="pt", device="cpu") as f:
            keys = list(f.keys())
        source_note += f" [MAttr donor keys={keys}]"

    # Also check T_train_R1 mean for comparison; orient by mean_x (since donor in X->T is X/R1)
    orient = {}
    for idx in target_indices:
        orient[idx] = mean_x[pos_in_r4[idx]].astype(np.float32)
    return orient, source_note


def single_token_ids(tokenizer, words: list[str]) -> list[int]:
    ids = set()
    for w in words:
        for variant in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(int(toks[0]))
    return sorted(ids)


def run_model_worker(model_key: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    manifest = load_frozen_manifest(model_key)
    top10 = rank_shared_hub_heads(manifest, top_k=10)
    target_indices = [r["index"] for r in top10]

    # Load frozen X_axes from BASES.safetensors
    with safe_open(manifest["basis_path"], framework="pt", device="cpu") as f:
        b_indices = f.get_tensor("head_indices").tolist()
        x_axes_all = f.get_tensor("X_axes").float()  # [N_heads, head_dim_padded, 4]
    basis_map = {int(h): x_axes_all[i] for i, h in enumerate(b_indices)}

    orient_vecs, orient_note = compute_orientation_vectors(manifest, target_indices)
    attr_vocab = load_attribute_vocab(manifest)

    # Load model weights via frozen NativeAdapter on single GPU
    _, _, adapter_mod, _ = load_model_stack(model_key)
    cfg = manifest["cfg"]
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    try:
        tokenizer = engine.tokenizer
        lm_head_w = engine.lm_head.weight.detach().float()  # [V, d_model]
        final_norm = engine.final_norm
        vocab_size = lm_head_w.shape[0]

        # Build token ID sets for quantitative tests
        none_ids = sorted({
            int(toks[0])
            for v in NONE_VARIANTS
            for toks in (tokenizer.encode(v, add_special_tokens=False),)
            if len(toks) == 1
        })
        # Exact canonical "None" token id (highest priority)
        none_exact_toks = tokenizer.encode("None", add_special_tokens=False)
        none_exact_id = int(none_exact_toks[0]) if len(none_exact_toks) == 1 else none_ids[0]
        abstain_ids = single_token_ids(tokenizer, ABSTRACT_ABSTAIN_WORDS)
        attr_ids = {prop: single_token_ids(tokenizer, words) for prop, words in attr_vocab.items()}
        all_attr_ids = sorted({i for s in attr_ids.values() for i in s})

        head_results = []
        csv_rows = []
        dim_agg = {k: {
            "none_z_linear": [], "none_z_norm": [], "none_rank_linear": [], "none_rank_norm": [],
            "attr_z_linear": [], "attr_z_norm": [], "abstain_z_linear": [], "abstain_z_norm": [],
            "color_z_linear": [], "material_z_linear": [], "shape_z_linear": [],
        } for k in (1, 2, 3, 4)}

        for hinfo in top10:
            idx = hinfo["index"]
            layer_idx = hinfo["layer"]
            head_in_layer = hinfo["head"]
            native_w = hinfo["head_dim"]

            u_padded = basis_map[idx]  # [D_pad, 4]
            if u_padded.shape[0] > native_w:
                pad_norm = float(u_padded[native_w:].norm().item())
                if pad_norm > 1e-5:
                    raise ValueError(f"{model_key}/{hinfo['component_id']}: nonzero padded basis tail {pad_norm}")
            u = u_padded[:native_w].clone()  # [native_w, 4]

            # Extract W_{O,h} handling Gemma-4 HeadWidthBridge
            o_proj = engine.layers[layer_idx].self_attn.o_proj
            w_o_full = o_proj.projection.weight if hasattr(o_proj, "projection") else o_proj.weight
            # w_o_full: [d_model, n_heads * native_w]
            w_o_h = w_o_full[:, head_in_layer * native_w : (head_in_layer + 1) * native_w].detach().float()

            orient_h = torch.from_numpy(orient_vecs[idx][:native_w]).float()
            dim_entries = []

            for k_idx in range(4):
                dim_num = k_idx + 1
                uk = u[:, k_idx]
                proj_sign = float(torch.dot(orient_h, uk).item())
                sign = 1.0 if proj_sign >= 0 else -1.0
                uk_signed = (sign * uk).to(w_o_h.device)

                # Residual stream vector r = W_{O,h} u_{h,k}^X
                r_vec = w_o_h @ uk_signed  # [d_model]
                r_norm = float(r_vec.norm().item())

                # (1) Direct linear unembedding
                logits_lin = lm_head_w @ r_vec  # [V]
                # (2) Final LayerNorm logit lens
                with torch.inference_mode():
                    r_bf16 = r_vec.to(dtype=torch.bfloat16).unsqueeze(0).unsqueeze(0)
                    r_ln = final_norm(r_bf16).squeeze(0).squeeze(0).float()
                    logits_ln = lm_head_w @ r_ln

                def analyze_logits(logits: torch.Tensor):
                    mean_l = float(logits.mean().item())
                    std_l = float(logits.std().item()) + 1e-12
                    z = (logits - mean_l) / std_l
                    top_vals, top_idx = torch.topk(logits, 10)
                    bot_vals, bot_idx = torch.topk(-logits, 10)
                    promoted = [
                        {"token_id": int(ti), "token": tokenizer.decode([int(ti)]), "logit": float(tv), "z": float(z[ti])}
                        for tv, ti in zip(top_vals.tolist(), top_idx.tolist())
                    ]
                    suppressed = [
                        {"token_id": int(ti), "token": tokenizer.decode([int(ti)]), "logit": float(-tv), "z": float(z[ti])}
                        for tv, ti in zip(bot_vals.tolist(), bot_idx.tolist())
                    ]
                    # Best rank & max z among None variants
                    none_z_vals = [float(z[i].item()) for i in none_ids]
                    none_logits = [float(logits[i].item()) for i in none_ids]
                    best_none_i = none_ids[int(np.argmax(none_z_vals))]
                    best_none_logit = float(logits[best_none_i].item())
                    best_none_z = float(z[best_none_i].item())
                    best_none_rank = int((logits > best_none_logit).sum().item()) + 1
                    exact_none_z = float(z[none_exact_id].item())
                    exact_none_rank = int((logits > logits[none_exact_id]).sum().item()) + 1

                    attr_z = float(z[all_attr_ids].mean().item()) if all_attr_ids else 0.0
                    abstain_z = float(z[abstain_ids].mean().item()) if abstain_ids else 0.0
                    per_prop_z = {
                        p: float(z[pids].mean().item()) if pids else 0.0
                        for p, pids in attr_ids.items()
                    }
                    return {
                        "promoted_top10": promoted,
                        "suppressed_top10": suppressed,
                        "best_none_token": tokenizer.decode([best_none_i]),
                        "best_none_logit": best_none_logit,
                        "best_none_z": best_none_z,
                        "best_none_rank": best_none_rank,
                        "exact_none_z": exact_none_z,
                        "exact_none_rank": exact_none_rank,
                        "attr_mean_z": attr_z,
                        "abstain_mean_z": abstain_z,
                        "per_prop_mean_z": per_prop_z,
                    }

                lin_stats = analyze_logits(logits_lin)
                ln_stats = analyze_logits(logits_ln)

                dim_agg[dim_num]["none_z_linear"].append(lin_stats["best_none_z"])
                dim_agg[dim_num]["none_z_norm"].append(ln_stats["best_none_z"])
                dim_agg[dim_num]["none_rank_linear"].append(lin_stats["best_none_rank"])
                dim_agg[dim_num]["none_rank_norm"].append(ln_stats["best_none_rank"])
                dim_agg[dim_num]["attr_z_linear"].append(lin_stats["attr_mean_z"])
                dim_agg[dim_num]["attr_z_norm"].append(ln_stats["attr_mean_z"])
                dim_agg[dim_num]["abstain_z_linear"].append(lin_stats["abstain_mean_z"])
                dim_agg[dim_num]["abstain_z_norm"].append(ln_stats["abstain_mean_z"])
                for p in ("color", "material", "shape"):
                    dim_agg[dim_num][f"{p}_z_linear"].append(lin_stats["per_prop_mean_z"][p])

                dim_entries.append({
                    "dim": dim_num,
                    "orientation_sign": sign,
                    "orient_dot_product": proj_sign,
                    "residual_l2_norm": r_norm,
                    "linear_unembed": lin_stats,
                    "final_norm_logit_lens": ln_stats,
                })
                csv_rows.append({
                    "model_key": model_key,
                    "model": manifest["display"],
                    "head_rank_shared": len(head_results) + 1,
                    "component_id": hinfo["component_id"],
                    "layer": layer_idx,
                    "head": head_in_layer,
                    "native_head_dim": native_w,
                    "dim": dim_num,
                    "residual_l2_norm": round(r_norm, 4),
                    "best_none_z_linear": round(lin_stats["best_none_z"], 4),
                    "best_none_rank_linear": lin_stats["best_none_rank"],
                    "best_none_z_norm": round(ln_stats["best_none_z"], 4),
                    "best_none_rank_norm": ln_stats["best_none_rank"],
                    "attr_mean_z_linear": round(lin_stats["attr_mean_z"], 4),
                    "attr_mean_z_norm": round(ln_stats["attr_mean_z"], 4),
                    "abstain_mean_z_linear": round(lin_stats["abstain_mean_z"], 4),
                    "abstain_mean_z_norm": round(ln_stats["abstain_mean_z"], 4),
                    "top5_promoted_linear": " | ".join(repr(x["token"]) for x in lin_stats["promoted_top10"][:5]),
                    "top5_suppressed_linear": " | ".join(repr(x["token"]) for x in lin_stats["suppressed_top10"][:5]),
                    "top5_promoted_norm": " | ".join(repr(x["token"]) for x in ln_stats["promoted_top10"][:5]),
                    "top5_suppressed_norm": " | ".join(repr(x["token"]) for x in ln_stats["suppressed_top10"][:5]),
                })

            head_results.append({**hinfo, "dims": dim_entries})

        dim_summary = {}
        for d in (1, 2, 3, 4):
            ag = dim_agg[d]
            dim_summary[f"dim_{d}"] = {
                "mean_none_z_linear": float(np.mean(ag["none_z_linear"])),
                "max_none_z_linear": float(np.max(ag["none_z_linear"])),
                "median_none_rank_linear": float(np.median(ag["none_rank_linear"])),
                "min_none_rank_linear": int(np.min(ag["none_rank_linear"])),
                "mean_none_z_norm": float(np.mean(ag["none_z_norm"])),
                "max_none_z_norm": float(np.max(ag["none_z_norm"])),
                "median_none_rank_norm": float(np.median(ag["none_rank_norm"])),
                "min_none_rank_norm": int(np.min(ag["none_rank_norm"])),
                "mean_attr_z_linear": float(np.mean(ag["attr_z_linear"])),
                "mean_attr_z_norm": float(np.mean(ag["attr_z_norm"])),
                "mean_abstain_z_linear": float(np.mean(ag["abstain_z_linear"])),
                "mean_abstain_z_norm": float(np.mean(ag["abstain_z_norm"])),
                "n_heads_none_in_top100_linear": sum(r <= 100 for r in ag["none_rank_linear"]),
                "n_heads_none_in_top100_norm": sum(r <= 100 for r in ag["none_rank_norm"]),
            }

        mdir = OUT_DIR / model_key
        mdir.mkdir(parents=True, exist_ok=True)
        write_csv(mdir / "logit_lens_top10_heads.csv", csv_rows)
        summary = {
            "model_key": model_key,
            "model": manifest["display"],
            "vocab_size": vocab_size,
            "orientation_source": orient_note,
            "none_token_ids": {int(i): tokenizer.decode([int(i)]) for i in none_ids},
            "n_attr_tokens": len(all_attr_ids),
            "n_abstain_tokens": len(abstain_ids),
            "top10_shared_heads": [h["component_id"] for h in top10],
            "dim_summary": dim_summary,
            "inputs_sha256": manifest["sha256"],
            "heads": head_results,
        }
        write_json(mdir / "SUMMARY.json", summary)
        print(f"\n=== {manifest['display']} Task 5A Summary ===")
        for d in (1, 2, 3, 4):
            ds = dim_summary[f"dim_{d}"]
            print(
                f"  Dim {d}: None z(lin)={ds['mean_none_z_linear']:+.2f} (max={ds['max_none_z_linear']:+.2f}, min_rank={ds['min_none_rank_linear']:6d}, <=100: {ds['n_heads_none_in_top100_linear']}/10) | "
                f"None z(LN)={ds['mean_none_z_norm']:+.2f} (min_rank={ds['min_none_rank_norm']:6d}) | "
                f"Attr z(lin)={ds['mean_attr_z_linear']:+.2f} | Abstain z(lin)={ds['mean_abstain_z_linear']:+.2f}"
            )
    finally:
        engine.close()


def aggregate_and_plot():
    all_rows = []
    agg = {}
    for mk in MODEL_ORDER:
        p = OUT_DIR / mk / "SUMMARY.json"
        if not p.is_file():
            continue
        s = read_json(p)
        agg[mk] = {k: v for k, v in s.items() if k != "heads"}
        import csv
        with (OUT_DIR / mk / "logit_lens_top10_heads.csv").open("r", encoding="utf-8-sig") as f:
            all_rows.extend(csv.DictReader(f))
    if not agg:
        return
    write_csv(OUT_DIR / "ALL_MODELS_LOGIT_LENS.csv", all_rows)
    write_json(OUT_DIR / "SUMMARY.json", agg)

    # Plot 4-panel dim 1..4 None z-score & Attribute z-score across models
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    dims = np.arange(1, 5)
    colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["gray"], PALETTE["red"]]
    markers = ["o", "s", "^", "D"]
    for idx, mk in enumerate(MODEL_ORDER):
        if mk not in agg:
            continue
        s = agg[mk]
        none_z = [s["dim_summary"][f"dim_{d}"]["mean_none_z_linear"] for d in dims]
        attr_z = [s["dim_summary"][f"dim_{d}"]["mean_attr_z_linear"] for d in dims]
        lbl = s["model"].replace("-Instruct", "").replace("-IT", "")
        axes[0].plot(dims, none_z, marker=markers[idx], color=colors[idx], linewidth=2.2, markersize=6, label=lbl)
        axes[1].plot(dims, attr_z, marker=markers[idx], color=colors[idx], linewidth=2.2, markersize=6, label=lbl)

    axes[0].axhline(0, color=PALETTE["dark"], linestyle="--", linewidth=0.9, alpha=0.6)
    axes[0].set_xticks(dims)
    axes[0].set_xticklabels([f"Dim {d}" for d in dims])
    axes[0].set_ylabel("Mean z-score of 'None' token logit")
    axes[0].set_title("(a) Literal 'None' Promotion by Rank-4 Dimension")
    axes[0].legend(frameon=False)

    axes[1].axhline(0, color=PALETTE["dark"], linestyle="--", linewidth=0.9, alpha=0.6)
    axes[1].set_xticks(dims)
    axes[1].set_xticklabels([f"Dim {d}" for d in dims])
    axes[1].set_ylabel("Mean z-score of GQA Attribute Vocab")
    axes[1].set_title("(b) Concrete Attribute Suppression by Rank-4 Dimension")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "logit_lens_rank4_dims.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "logit_lens_rank4_dims.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_ORDER)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.model:
        run_model_worker(args.model, args.gpu)
    if args.aggregate:
        aggregate_and_plot()


if __name__ == "__main__":
    main()
