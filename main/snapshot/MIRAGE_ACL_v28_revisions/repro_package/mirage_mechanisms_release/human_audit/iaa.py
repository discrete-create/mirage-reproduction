"""Compare saved annotation sheets and resample the same item across raters."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VALID = ("ABSTAIN", "ASSERT_ATTRIBUTE", "OTHER")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate annotation ID in {path}")
    return index


def agreement(a, b):
    left = np.array([VALID.index(x) for x in a])
    right = np.array([VALID.index(x) for x in b])
    n = len(left)
    draws = np.random.default_rng(0).integers(0, n, size=(2000, n))

    def estimate(x, y):
        observed = (x == y).mean(axis=-1)
        chance = sum((x == i).mean(axis=-1) * (y == i).mean(axis=-1) for i in range(len(VALID)))
        kappa = np.divide(observed - chance, 1 - chance,
                          out=np.full_like(observed, np.nan), where=chance != 1)
        return observed, kappa

    observed, kappa = estimate(left, right)
    b_observed, b_kappa = estimate(left[draws], right[draws])
    return {"n": n, "n_agree": int((left == right).sum()), "agreement": float(observed),
            "agreement_ci95": np.quantile(b_observed, [.025, .975]).tolist(),
            "kappa": float(kappa) if np.isfinite(kappa) else None,
            "kappa_ci95": np.nanquantile(b_kappa, [.025, .975]).tolist()
            if np.isfinite(b_kappa).any() else None,
            "kappa_valid_resamples": int(np.isfinite(b_kappa).sum())}


def audit(paths):
    r1, r2, blind, small = [read(path) for path in paths]
    ids = sorted(set(r1) & set(r2))
    if not ids:
        raise ValueError("No matched items")
    text_mismatch = {name: [i for i in ids if i in rows and
                       any(r1[i][k] != rows[i][k] for k in ("question", "response"))]
                     for name, rows in (("rater2", r2), ("blind", blind), ("blind_100", small))}
    first = [r1[i]["human_label"].strip() for i in ids]
    second = [r2[i]["annotator2_label"].strip() for i in ids]
    raw = [r1[i]["raw_label"].strip() for i in ids]
    return {
        "n_rows": {name: len(rows) for name, rows in
                   (("rater1", r1), ("rater2", r2), ("blind", blind), ("blind_100", small))},
        "rater_only_ids": {"rater1": sorted(set(r1) - set(r2)), "rater2": sorted(set(r2) - set(r1))},
        "same_file_order_r1_r2": list(r1) == list(r2),
        "full_blind_same_ids": set(blind) == set(r1) == set(r2),
        "small_blind_subset": set(small) <= set(blind),
        "filled_labels_in_blind": {
            "full": sum(bool(r["annotator2_label"].strip()) for r in blind.values()),
            "subset": sum(bool(r["annotator2_label"].strip()) for r in small.values())},
        "question_or_response_mismatches": text_mismatch,
        "label_counts": {"rater1_final": Counter(first), "rater2_completed": Counter(second),
                         "rater1_csv_raw_label_column": Counter(raw)},
        "rater1_final_vs_rater2": agreement(first, second),
        "rater1_csv_raw_label_column_vs_rater2": agreement(raw, second),
        "rater1_final_vs_rater2_binary_abstain": agreement(
            [x if x == "ABSTAIN" else "OTHER" for x in first],
            [x if x == "ABSTAIN" else "OTHER" for x in second]),
        "rater1_vs_rater2_disagreements": [i for i, a, b in zip(ids, first, second) if a != b],
        "raw_column_disagreements": [
            {"id": i, "rater1_final": a, "rater1_csv_raw_label_column": c,
             "response": r1[i]["response"], "rater2_completed": b}
            for i, a, b, c in zip(ids, first, second, raw) if b != c],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rater1", "rater2", "blind", "blind_100"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=HERE / (name + ".csv"))
    args = parser.parse_args()
    print(json.dumps(audit((args.rater1, args.rater2, args.blind, args.blind_100)), indent=2))
