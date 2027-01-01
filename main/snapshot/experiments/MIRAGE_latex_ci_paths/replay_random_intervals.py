"""Reproduce the shared-path random-control intervals from paired, scored archive rows."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
ARCHIVE = BASE / "experiments/intersection_circuit_validation"
SOURCE = ARCHIVE / "summary/paths/secondary.csv"
TEX = BASE / "MIRAGE_latex_current/tables/shared_paths.tex"
sys.path.insert(0, str(BASE / "experiments/p0_asserted_circuit_response"))
from paired_stats import Bootstrap

MODELS = {"Qwen3-VL-8B": "qwen3vl", "Gemma-3-4B": "gemma3_4b"}
EXPERIMENTS = {
    "Steering": "E3",
    "Sham swap": "E4",
    "Blur": "E5",
    "Pre-masked blur": "E5_clean",
    "Mean-fill repl.": "E6",
}
METRICS = ("ABSTAIN", "margin")
DIRECTIONS = ("block", "rescue")
RUBRIC_REV = "004acea2e23056bc79415cfa69b9f3ea4254e6d0"


def read_panel(model, experiment):
    path = ARCHIVE / "per_sample_results/paths" / model / "secondary" / experiment / "scored.jsonl"
    arms = {"A": {}, "B": {}}
    with path.open() as raw:
        for line in raw:
            row = json.loads(line)
            name = row["condition_name"]
            if name in ("A", "B") or re.fullmatch(r"random_\d+_(block|rescue)", name):
                arm = arms.setdefault(name, {})
                qid = row["question_id"]
                assert qid not in arm and row["judge_revision"] == RUBRIC_REV
                arm[qid] = row
    seeds = sorted(name.split("_")[1] for name in arms if name.startswith("random_") and name.endswith("_block"))
    assert len(seeds) == 5 and len(arms) == 12
    assert all(f"random_{seed}_rescue" in arms for seed in seeds)
    qids = sorted(arms["A"])
    assert len(qids) == 2000
    assert all(set(rows) == set(qids) for rows in arms.values())
    images = [arms["A"][qid]["source_image_id"] for qid in qids]
    assert len(set(images)) == 1768
    assert all([rows[qid]["source_image_id"] for qid in qids] == images for rows in arms.values())
    margin = next(f for f in ("none_margin", "none_logit_margin")
                  if all(row.get(f) is not None for rows in arms.values() for row in rows.values()))
    panels = {
        "ABSTAIN": {name: np.array([100.0 * (rows[qid]["semantic_label"] == "ABSTAIN") for qid in qids])
                    for name, rows in arms.items()},
        "margin": {name: np.array([rows[qid][margin] for qid in qids])
                   for name, rows in arms.items()},
    }
    return path, images, panels, seeds


def intervals():
    with SOURCE.open() as f:
        archived = {(r["model"], r["experiment"], r["metric"], r["direction"]): r
                    for r in csv.DictReader(f) if r["family"] == "random_mean"}
    values = {}
    bootstrap = None
    bootstrap_images = None
    for model in MODELS.values():
        for experiment in EXPERIMENTS.values():
            path, images, panels, seeds = read_panel(model, experiment)
            if images != bootstrap_images:
                bootstrap = Bootstrap(np.array(images))
                bootstrap_images = images
                weight_matrix = bootstrap.weights.astype(np.float64)

            def boot_sum(row):
                grouped = np.bincount(bootstrap.index, weights=row, minlength=len(bootstrap.groups))
                return weight_matrix @ grouped

            for metric, panel in panels.items():
                free = panel["B"] - panel["A"]
                free_draw_sum = boot_sum(free)
                valid = np.abs(free_draw_sum / bootstrap.den) > 1e-12
                for direction in DIRECTIONS:
                    seed_panel = np.stack([panel[f"random_{seed}_{direction}"] for seed in seeds])
                    effects = panel["B"] - seed_panel if direction == "block" else seed_panel - panel["A"]
                    mean_effect = effects.mean(axis=0)
                    point = float(100 * mean_effect.mean() / free.mean())
                    draws = 100 * boot_sum(mean_effect)[valid] / free_draw_sum[valid]
                    lo, hi = tuple(map(float, np.quantile(draws, [0.025, 0.975])))
                    key = model, experiment, metric, direction
                    old = archived[key]
                    assert int(old["n"]) == 2000 and int(old["n_images"]) == 1768
                    assert float(old["random_seed_count"]) == 5
                    assert int(old["valid_draws"]) == valid.sum()
                    assert np.isclose(point, float(old["ratio_pct"]), atol=1e-10)
                    assert np.allclose([lo, hi], json.loads(old["ratio_ci"]), atol=1e-10)
                    values[key] = {
                        "model": model, "experiment": experiment, "metric": metric, "direction": direction,
                        "point": point, "low": lo, "high": hi, "valid_draws": int(valid.sum()),
                        "n": 2000, "n_images": 1768, "seed_count": 5, "seeds": ",".join(seeds),
                        "source": str(path.relative_to(BASE)), "free": float(free.mean()),
                    }
    assert len(values) == 40
    return values


def update_tex(values, text):
    lines = text.splitlines(keepends=True)
    used = set()
    metric = None
    experiment = None
    for i, line in enumerate(lines):
        if line.startswith("Intervention & Model & Free effect"):
            metric = "ABSTAIN" if "(pp)" in line else "margin"
        if not any(f" & {model} & " in line for model in MODELS):
            continue
        cells = line.split("&")
        intervention = cells[0].strip()
        if intervention:
            experiment = EXPERIMENTS.get(intervention)
        if experiment is None:
            continue
        model = MODELS[cells[1].strip()]
        for col, direction in ((4, "block"), (6, "rescue")):
            key = model, experiment, metric, direction
            value = values[key]
            expr, trailing = cells[col].rstrip(), cells[col][len(cells[col].rstrip()):]
            if col == 6:
                expr, sep, postfix = expr.rpartition(r"\\")
                assert sep and not postfix
                trailing = expr[len(expr.rstrip()):] + sep + trailing
                expr = expr.rstrip()
            expr = re.sub(r"\\ciUnequal\{\d+\.\d+\}\{\d+\.\d+\}$", "", expr)
            match = re.fullmatch(r"\s*\\tabnum\{2\.54\}\{(\$-\$)?(\d+\.\d)\}", expr)
            assert match, expr
            displayed = float(match[2]) * (-1 if match[1] else 1)
            assert abs(displayed - value["point"]) <= .05 + 1e-10, (key, displayed, value["point"])
            precision = 2 if metric == "margin" and value["high"] - value["low"] < .25 else 1
            upper = round(value["high"], precision) - displayed
            lower = displayed - round(value["low"], precision)
            assert upper >= -1e-10 and lower >= -1e-10
            value.update(displayed=displayed, upper_offset=round(upper, precision), lower_offset=round(lower, precision),
                         interval_decimals=precision)
            cells[col] = expr + rf"\ciUnequal{{{max(upper, 0):.{precision}f}}}{{{max(lower, 0):.{precision}f}}}" + trailing
            used.add(key)
        lines[i] = "&".join(cells)
    assert used == set(values)
    return "".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    values = intervals()
    before = TEX.read_text()
    after = update_tex(values, before)
    with (OUT / "random_intervals.csv").open("w") as f:
        rows = list(values.values())
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if args.apply:
        TEX.write_text(after)
    print("Validated 40 matched random-control confidence intervals against original cluster draws.")
