"""Replay Appendix Tables 26–27 on bundled scored items using seed-0 paired intervals."""
import argparse
from pathlib import Path

import numpy as np

import natural_swap_stats as swaps
import scene_blocking_stats as scene
import upstream_stats as upstream
from common import read_json, write_json
from replay_io import paired_groups, read_rows

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen3vl", "gemma3_4b")
N_BOOT = 2000
SEED = 0


def bootstrap_draws(n):
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))


def run_swaps(ref, original_bootstrap=False):
    # The archived script used 5,000 draws with seed 42.
    old_draws = swaps.bootstrap_draws
    if not original_bootstrap:
        swaps.bootstrap_draws = bootstrap_draws
    try:
        results = {}
        for model in MODELS:
            setup = read_json(ref / f"setup_{model}.json")
            ids = setup["heldout_qids"]
            unequal = set(setup["unequal_area_qids"])
            groups = paired_groups(read_rows(ref / f"{model}.jsonl.gz"), ids)
            results[model] = {
                "all": swaps.analyze_swaps(groups, ids),
                "equal_area": swaps.analyze_swaps(groups, [q for q in ids if q not in unequal]),
            }
        return results
    finally:
        swaps.bootstrap_draws = old_draws


def run_scene(ref, original_bootstrap=False):
    results = {}
    for model in MODELS:
        ids = read_json(ref / f"design_{model}.json")["qids"]
        groups = paired_groups(read_rows(ref / f"scored_{model}.jsonl.gz"), ids)
        rng = np.random.default_rng(20261211 if original_bootstrap else SEED)
        n = scene.N_BOOT if original_bootstrap else N_BOOT
        indices = rng.integers(len(ids), size=(n, len(ids)))
        def values(group):
            rows = [group[q] for q in ids]
            return {**{k: np.array([r[k] for r in rows]) for k in ("z", "none_margin")},
                    "abstain": 100 * np.array([r["semantic_behavior"] == "ABSTAIN" for r in rows]),
                    "mirage": 100 * np.array([r["semantic_behavior"] == "MIRAGE" for r in rows])}
        y = {arm: values(group) for arm, group in groups.items()}
        blocks = [(scene.R4, scene.B, scene.T), (scene.FULL, scene.B, scene.T),
                  (scene.ORTH, scene.B, scene.T), (scene.M_BLOCK, scene.MB, scene.MF)]
        blocks.extend((arm, scene.B, scene.T) for arm in scene.SEED_ARMS)
        results[model] = {
            "n": len(ids),
            "blur_restoration": {
                blur: {k: scene.boot_mean(a - y[native][k], indices) for k, a in y[blur].items()}
                for blur, native in ((scene.B, scene.T), (scene.MB, scene.MF), (scene.OB, scene.O))},
            "attenuation_pct": {
                arm: {k: scene.boot_ratio(y[blur][k] - a, y[blur][k] - y[native][k], indices)
                      for k, a in y[arm].items()} for arm, blur, native in blocks},
            "rescue_pct": {k: scene.boot_ratio(a - y[scene.T][k], y[scene.B][k] - y[scene.T][k], indices)
                           for k, a in y[scene.RESCUE].items()},
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("upstream", "scene", "swaps"))
    parser.add_argument("--reference", type=Path, default=ROOT / "reference")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--original-bootstrap", action="store_true",
                        help="For scene and swaps, use the archived draw count and seed.")
    args = parser.parse_args()
    data = args.reference / args.stage
    if args.stage == "upstream":
        upstream.summarize(data, args.out)
    elif args.stage == "scene":
        write_json(args.out, run_scene(data, args.original_bootstrap))
    else:
        write_json(args.out, run_swaps(data, args.original_bootstrap))
