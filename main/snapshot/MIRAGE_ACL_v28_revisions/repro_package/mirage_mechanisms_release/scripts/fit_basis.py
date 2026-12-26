"""Fit the frozen X/AUDIT rank-four basis from ordered BF16 pre-W_O captures."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from threadpoolctl import threadpool_limits

from basis_math import fit


def fit_basis(shards, ids, heads, width):
    sums = np.zeros((len(heads), width), dtype=np.float64)
    products = np.zeros((len(heads), width, width), dtype=np.float64)
    observed = set()
    with threadpool_limits(limits=8, user_api="blas"):
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as shard:
                qids = json.loads(shard.metadata()["question_ids"])
                values = shard.get_tensor("heads").double().numpy().transpose(1, 0, 2).copy()
            if len(qids) != len(set(qids)) or not observed.isdisjoint(qids):
                raise ValueError(f"Duplicate question in {path}")
            if values.shape != (len(heads), len(qids), width) or not np.isfinite(values).all():
                raise ValueError(f"Invalid head tensor in {path}")
            observed.update(qids)
            sums += values.sum(axis=1)
            products += values.transpose(0, 2, 1) @ values
        if observed != ids:
            raise ValueError("Capture IDs do not match the training cohort")
        axes, retained = fit({"X": (sums, products)}, "X", len(ids), rank=4)
    return axes.astype(np.float32), retained


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--head-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("shards", type=Path, nargs="+", help="Safetensors captures in training-plan order")
    args = parser.parse_args()
    ids = {row["question_id"] for row in json.loads(args.train.read_text())}
    spec = json.loads(args.head_manifest.read_text())
    heads = sorted(set(spec["H_T"]) | set(spec["H_X"]))
    basis, _ = fit_basis(args.shards, ids, heads, spec["geometry"]["head_dim"])
    save_file({"head_indices": np.array(heads, dtype=np.int64), "X_axes": basis}, args.out)
