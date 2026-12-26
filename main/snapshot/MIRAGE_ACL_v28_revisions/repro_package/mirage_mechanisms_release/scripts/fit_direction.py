"""Extract the steering mean difference from the frozen last-prefill training shards."""
import argparse
from pathlib import Path
import json

import numpy as np


def fit_direction(cache, n_shards, layer, prompt, ids):
    def read_side(side):
        all_ids, chunks = [], []
        for i in range(n_shards):
            with np.load(cache / f"{side}_shard_{i}_of_{n_shards}.npz", allow_pickle=False) as shard:
                all_ids.extend(shard["my_train"].tolist())
                chunks.append(shard[f"{side}_{prompt}_L{layer}"].astype(np.float32))
        if len(all_ids) != len(ids) or set(all_ids) != ids:
            raise ValueError(f"{side} cache does not cover the named training cohort")
        return np.concatenate(chunks)[np.argsort(all_ids)]

    positive, negative = read_side("T"), read_side("O")
    delta = positive.mean(axis=0, dtype=np.float64) - negative.mean(axis=0, dtype=np.float64)
    norm = np.linalg.norm(delta)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("The direction requires a nonzero finite class-mean difference")
    return (delta / norm).astype(np.float32), norm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--prompt", choices=("ORIG", "AUDIT"), default="ORIG")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids = {r["question_id"] for r in json.loads(args.train.read_text())}
    direction, norm = fit_direction(args.cache, args.shards, args.layer, args.prompt, ids)
    np.savez(args.out, d_md=direction, delta_md=norm)
