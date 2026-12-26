"""Replay frozen prompt-switch and measured rank-four trade-offs on GQA holdout."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from bootstrap_math import interp_curve_metrics
from common import write_json
from pareto_math import build_full_hard_sweep, build_hard_curve
from probe import select_threshold
from replay_io import read_rows

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ("T", "O", "S")
MODELS = ("qwen3vl", "gemma3_4b", "qwen35_9b", "gemma4_12b")
HARM_TARGETS = (.05, .10)


def event_arrays(ids, refs, soft, selected):
    orig = [np.array([refs[v,q]["M"]["semantic_behavior"] == "MIRAGE" if v == "T"
                      else refs[v,q]["M"]["semantic_gold"] for q in ids], dtype=bool) for v in VIEWS]
    alt = [np.array([refs[v,q]["R1_neutral"]["semantic_behavior"] == "MIRAGE" if v == "T"
                     else refs[v,q]["R1_neutral"]["semantic_gold"] for q in ids], dtype=bool) for v in VIEWS]
    events = []
    for triggered in selected:
        after = [np.where(trig, a, o) for trig, a, o in zip(triggered, alt, orig, strict=True)]
        events.append([after[0], orig[1] & ~after[1], orig[2] & ~after[2]])
    soft_events = {}
    for arm, rows in soft.items():
        if set(rows) != {(v, q) for v in VIEWS for q in ids}:
            if arm == "x_r1_rank4_always" and set(rows) == {("T", q) for q in ids}:
                continue
            raise ValueError(f"Incomplete measured soft arm {arm}")
        after = [np.array([rows[v,q]["semantic_behavior"] == "MIRAGE" if v == "T"
                           else rows[v,q]["semantic_gold"] for q in ids], dtype=bool) for v in VIEWS]
        soft_events[arm] = [after[0], orig[1] & ~after[1], orig[2] & ~after[2]]
    return np.asarray(events), soft_events, orig


def bootstrap_hard(events, orig, image_ids, grouped):
    rng = np.random.default_rng(0)
    identity = np.arange(len(image_ids))
    _, group = np.unique(image_ids, return_inverse=True)
    groups = [identity[group == i] for i in range(group.max() + 1)] if grouped else None
    n = len(groups) if grouped else len(identity)
    matrices = [[a for a in events[:, v]] for v in range(3)]

    def evaluate(idx):
        y = [np.asarray(a)[:, idx].sum(axis=1) for a in matrices]
        harm = np.maximum(y[1] / max(1, orig[1][idx].sum()), y[2] / max(1, orig[2][idx].sum()))
        p, auc = interp_curve_metrics(harm, y[0] / len(idx), targets=HARM_TARGETS)
        return np.array([p[t] for t in HARM_TARGETS] + [auc])

    point = evaluate(identity)
    samples = np.empty((2000, 3))
    for b in range(len(samples)):
        idx = rng.integers(0, n, size=n)
        samples[b] = evaluate(np.concatenate([groups[i] for i in idx]) if grouped else idx)
    return {key: {"estimate": float(value), "ci95": np.quantile(col, [.025, .975]).tolist()}
            for key, value, col in zip(("mirage_at_5pct_harm", "mirage_at_10pct_harm", "auc20"), point, samples.T)}


def soft_intervals(soft, orig):
    n = len(orig[0])
    draws = np.random.default_rng(0).integers(0, n, size=(2000,n))
    def stat(a, den):
        p = a.sum() / den.sum()
        bs = a[draws].sum(axis=1) / den[draws].sum(axis=1)
        return {"estimate": float(p), "ci95": np.quantile(bs, [.025,.975]).tolist()}
    return {arm: {view: stat(a, d) for view, a, d in
                  zip(VIEWS, events, (np.ones(n), orig[1], orig[2]), strict=True)}
            for arm, events in soft.items()}


def replay(root, model):
    with np.load(root / f"scores_{model}.npz", allow_pickle=False) as data:
        ids, images = data["question_ids"].tolist(), data["image_ids"]
        calibration = data["calibration_scores"]
        test = data["test_scores"].astype(float)
    refs, soft = defaultdict(dict), defaultdict(dict)
    for row in read_rows(root / f"native_{model}.jsonl.gz"):
        refs[row["condition"], row["question_id"]][row["arm"]] = row
    for row in read_rows(root / f"soft_{model}.jsonl.gz"):
        soft[row["arm"]][row["condition"], row["question_id"]] = row
    assets = {"test_ids": ids, "test_scores": test, "calibration_scores": calibration,
              "select_threshold": select_threshold}
    hard = build_hard_curve(model, assets, refs)
    front = build_full_hard_sweep(model, assets, refs)
    selected = [np.zeros_like(test, dtype=bool)] + [test > r["threshold"] for r in hard]
    selected += [np.ones_like(test, dtype=bool)]
    events, soft_events, orig = event_arrays(ids, refs, soft, [m.T for m in selected])
    intervals = {level: bootstrap_hard(events, orig, images, grouped)
                 for level, grouped in (("question", False), ("image", True))}
    return {"hard_calibrated": hard, "hard_full_holdout": front, "hard_intervals": intervals,
            "soft_intervals": soft_intervals(soft_events, orig)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "reference/pareto")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    write_json(args.out, {model: replay(args.reference, model) for model in args.models})
