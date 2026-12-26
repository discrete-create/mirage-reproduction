#!/usr/bin/env python3
"""Build all 18 32-head rosters for E2 (H_X, layer-matched x5, late-layer x5, norm-matched x5, W1-B, W1-D)."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors import safe_open

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import load_frozen_manifest, read_json, write_json

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E2_random_head_control"
W1_ROOT = Path("@ROOT@/MIRAGE_ACL_rebuttal_W123/W1_deconfound_mattr")


def build_for_model(mk: str) -> dict:
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    n_layers = int(cfg["geometry"]["layers"])
    hpl = int(cfg["geometry"]["heads"])
    n_heads = n_layers * hpl
    hx = sorted(int(h) for h in manifest["x_indices"])
    hx_set = set(hx)
    assert len(hx) == 32

    all_basis_path = OUT_DIR / f"all_head_X_rank4_{mk}.safetensors"
    with safe_open(all_basis_path, framework="pt") as f:
        diff_norms = f.get_tensor("e2_mean_diff_norm").float().numpy()
    assert len(diff_norms) == n_heads

    rosters = {"H_X": hx}

    # 1. Layer-matched random (5 draws, seed=0..4): exact same per-layer head count as H_X, sampled uniformly within each layer
    hx_per_layer = Counter(h // hpl for h in hx)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        chosen = []
        for layer, cnt in sorted(hx_per_layer.items()):
            pool = [layer * hpl + col for col in range(hpl)]
            picks = rng.choice(pool, size=cnt, replace=False).tolist()
            chosen.extend(int(x) for x in picks)
        rosters[f"layer_matched_{seed}"] = sorted(chosen)

    # 2. Late-layer random (5 draws, seed=0..4): uniform from layer >= floor(L/3)
    late_start = n_layers // 3
    late_pool = [l * hpl + col for l in range(late_start, n_layers) for col in range(hpl)]
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        picks = rng.choice(late_pool, size=32, replace=False).tolist()
        rosters[f"late_layer_{seed}"] = sorted(int(x) for x in picks)

    # 3. Norm-matched random (5 draws, seed=0..4): stratified by train mean ||o^{X/AUDIT} - o^{T/ORIG}|| matching H_X's norm distribution
    # Use 8 equal-sized strata of H_X (4 heads per stratum), matching non-H_X heads falling in each stratum's norm quantile window
    hx_sorted_by_norm = sorted(hx, key=lambda h: float(diff_norms[h]))
    non_hx_sorted = sorted([h for h in range(n_heads) if h not in hx_set], key=lambda h: float(diff_norms[h]))
    # Partition non_hx into 8 strata centered around each H_X stratum's norm interval
    hx_norm_edges = [-np.inf] + [
        0.5 * (float(diff_norms[hx_sorted_by_norm[4 * k - 1]]) + float(diff_norms[hx_sorted_by_norm[4 * k]]))
        for k in range(1, 8)
    ] + [np.inf]

    # Build candidate pools per stratum; if a stratum has < 8 non-H_X heads, expand smoothly to nearest unused non-H_X heads
    strata_pools = []
    for k in range(8):
        lo, hi = hx_norm_edges[k], hx_norm_edges[k + 1]
        pool = [h for h in non_hx_sorted if lo <= float(diff_norms[h]) < hi]
        if len(pool) < 8:
            mid = float(np.mean([diff_norms[h] for h in hx_sorted_by_norm[4 * k : 4 * (k + 1)]]))
            pool = sorted(non_hx_sorted, key=lambda h: abs(float(diff_norms[h]) - mid))[:16]
        strata_pools.append(pool)

    for seed in range(5):
        rng = np.random.default_rng(200 + seed)
        chosen_set = set()
        for k in range(8):
            avail = [h for h in strata_pools[k] if h not in chosen_set]
            if len(avail) < 4:
                mid = float(np.mean([diff_norms[h] for h in hx_sorted_by_norm[4 * k : 4 * (k + 1)]]))
                avail = [h for h in sorted(non_hx_sorted, key=lambda h: abs(float(diff_norms[h]) - mid)) if h not in chosen_set][:12]
            picks = rng.choice(avail, size=4, replace=False).tolist()
            chosen_set.update(int(x) for x in picks)
        assert len(chosen_set) == 32
        rosters[f"norm_matched_{seed}"] = sorted(chosen_set)

    # 4. W1-B and W1-D reference heads
    for key, br in (("W1_B_prompt_free", "W1_B_prompt_free"), ("W1_D_placebo", "W1_D_placebo_allcaps")):
        d = read_json(W1_ROOT / mk / br / "SUMMARY.json")
        rosters[key] = sorted(int(x) for x in d["top32"])
        assert len(rosters[key]) == 32

    diagnostics = {}
    for name, heads in rosters.items():
        norms = diff_norms[heads]
        diagnostics[name] = {
            "n_heads": len(heads),
            "overlap_with_HX": len(set(heads) & hx_set),
            "mean_layer": float(np.mean([h // hpl for h in heads])),
            "min_layer": int(min(h // hpl for h in heads)),
            "max_layer": int(max(h // hpl for h in heads)),
            "diff_norm_mean": float(norms.mean()),
            "diff_norm_median": float(np.median(norms)),
            "diff_norm_std": float(norms.std()),
        }

    return {
        "model_key": mk,
        "n_layers": n_layers,
        "heads_per_layer": hpl,
        "late_layer_start": late_start,
        "rosters": rosters,
        "diagnostics": diagnostics,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for mk in ("qwen3vl", "gemma3_4b"):
        res = build_for_model(mk)
        out[mk] = res
        print(f"=== {mk} head sets ===")
        for name in ("H_X", "layer_matched_0", "late_layer_0", "norm_matched_0", "W1_B_prompt_free", "W1_D_placebo"):
            d = res["diagnostics"][name]
            print(
                f"  {name:18s}: overlap_HX={d['overlap_with_HX']:2d}, mean_L={d['mean_layer']:5.2f}, "
                f"norm_mean={d['diff_norm_mean']:6.3f}, norm_med={d['diff_norm_median']:6.3f}"
            )
    write_json(OUT_DIR / "head_sets.json", out)
    print(f"Saved {OUT_DIR / 'head_sets.json'}")


if __name__ == "__main__":
    main()
