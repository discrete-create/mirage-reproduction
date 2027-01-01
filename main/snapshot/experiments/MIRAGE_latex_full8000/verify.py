"""Read-only CPU checks for the full-development switch and paired swaps."""
import json
import math
import os
from pathlib import Path
import resource
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
if __name__ == "__main__":
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = min([4_000_000_000] + [v for v in (soft, hard) if v != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))

import numpy as np

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "MIRAGE_latex_swaps_2000"
REPLAY = ROOT.parent / "MIRAGE_latex_r2_full2000"
BRIDGE = ROOT.parent / "MIRAGE_v13_reproduction/extra/bridge"
SWITCH = ROOT.parents[1] / "MIRAGE_ACL_v28_revisions/expB_swap_decomp"
MODELS = {"qwen35_9b": (19, 48), "gemma4_12b": (28, 32)}
DIRECTIONS = ("d_md", "d_cov_probe", "d_probe_raw", "d_probe_std")
DOSES = (0.25, 0.5)
PAIRS = (("T", "S"), ("S", "T"))
METRICS = ("z", "none_margin")
SUMMARY = "SWAPS_2000_SUMMARY.json"
N = 2000


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(items):
    obj = dict(items)
    check(len(obj) == len(items), "duplicate JSON key")
    return obj


def read(path):
    try:
        return json.loads(path.read_text(), object_pairs_hook=unique_object)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def keys(obj, expected, where):
    check(isinstance(obj, dict), f"{where}: expected object")
    check(set(obj) == set(expected), f"{where}: unexpected or missing keys {set(obj) ^ set(expected)}")


def number(value, where):
    check(type(value) in (int, float) and math.isfinite(value), f"{where}: invalid number {value!r}")
    return value


def close(value, expected, where):
    check(math.isclose(number(value, where), expected, rel_tol=1e-8, abs_tol=1e-10),
          f"{where}: got {value}, expected {expected}")


def interval(record, where, bounds=None):
    keys(record, ("estimate", "ci95"), where)
    point = number(record["estimate"], where)
    ci = record["ci95"]
    check(isinstance(ci, list) and len(ci) == 2, f"{where}: invalid CI")
    low, high = (number(x, where) for x in ci)
    check(low <= high, f"{where}: reversed CI")
    if bounds:
        check(all(bounds[0] <= x <= bounds[1] for x in (point, low, high)), f"{where}: out of range")


def verify_switch(model):
    name = f"switch_{model}.npz"
    with np.load(SWITCH / name, allow_pickle=False) as old, np.load(ROOT / name, allow_pickle=False) as new:
        fields = ("shared", "vectors", "means", "sd")
        check(len(new.files) == len(fields) and set(new.files) == set(fields), name)
        for field in fields:
            value = new[field]
            check(value.shape == old[field].shape and value.dtype == old[field].dtype
                  and np.isfinite(value).all(), f"{name}/{field}: shape, dtype or finiteness")
        check(np.array_equal(new["shared"], old["shared"]), f"{name}: head order")
        check(np.allclose(np.linalg.norm(new["vectors"], axis=1), 1, atol=1e-6, rtol=0),
              f"{name}: non-unit vectors")
        check(new["sd"].item() > 0, f"{name}: nonpositive sd")


def verify_replay(model):
    name = f"{model}_2000_r2.json"
    old = read(REPLAY / name)
    new = read(ROOT / name)
    keys(new, (set(old) - {"historical_slr_max_errors"}) | {"n_train", "n_prompt_fit", "ols_fixed_sORIG"}, name)
    check(new["n_prompt_fit"] == N, f"{name}/n_prompt_fit")
    for field in ("model", "layer", "n_holdout", "n_states_per_prompt", "table25_slr_key"):
        check(new[field] == old[field] and type(new[field]) is type(old[field]), f"{name}/{field}")
    check(type(new["n_train"]) is int and new["n_train"] == 8000, f"{name}/n_train")
    keys(new["scores"], old["scores"], f"{name}/scores")
    for prompt, scores in new["scores"].items():
        keys(scores, old["scores"][prompt], f"{name}/{prompt}")
        for key, value in scores.items():
            check(0 <= number(value, key) <= 1, f"{name}/{prompt}/{key}: R² outside [0,1]")
    ols = new["ols_fixed_sORIG"]
    bridge = read(BRIDGE / f"bridge_4model_{model}.json")
    keys(ols, bridge["ols_fixed_sORIG"], f"{name}/ols_fixed_sORIG")
    for key, value in ols.items():
        number(value, f"{name}/{key}")
    for term in ("a", "b"):
        close(ols[f"delta_{term}"], ols[f"{term}_audit"] - ols[f"{term}_orig"], f"{name}/delta_{term}")
    check(abs(ols["b_orig"]) > 1e-6, f"{name}: undefined gain ratio")
    close(ols["gain_ratio"], ols["b_audit"] / ols["b_orig"], f"{name}/gain_ratio")


def load_native(root, model, batches):
    folder = root / "native" / model
    names = [f"{i:04d}.json" for i in range(len(batches))]
    check({p.name for p in folder.glob("*.json")} == set(names), f"{folder}: missing or extra shards")
    conditions = {"T/ORIG", "S/ORIG"}
    for direction in DIRECTIONS:
        conditions.update(f"{r}<-{d}/{direction}" for r, d in PAIRS)
        conditions.update(f"fd/{direction}/{a}/{s}" for a in DOSES for s in (-1, 1))
    data = {c: np.empty((2, N), dtype=np.float64) for c in conditions}
    offset = 0
    provenance = None
    for name, ids in zip(names, batches):
        path = folder / name
        panel = read(path)
        keys(panel, ("question_ids", "rows", "provenance"), path)
        check(panel["question_ids"] == ids, f"{path}: question order")
        receipt = panel["provenance"]
        keys(receipt, ("design", "runtime"), path)
        check(receipt["design"] and isinstance(receipt["runtime"], dict) and receipt["runtime"],
              f"{path}: missing provenance")
        if provenance is None:
            provenance = receipt
        check(provenance == receipt, f"{path}: inconsistent provenance")
        keys(panel["rows"], conditions, path)
        for condition, rows in panel["rows"].items():
            where = f"{path}/{condition}"
            check(isinstance(rows, list) and len(rows) == len(ids), f"{where}: row count")
            for i, record in enumerate(rows):
                keys(record, (*METRICS, "response", "finish_reason"), where)
                check(isinstance(record["response"], str) and record["finish_reason"] == "length",
                      f"{where}/{ids[i]}: invalid native response")
                for j, metric in enumerate(METRICS):
                    data[condition][j, offset + i] = number(record[metric], f"{where}/{ids[i]}/{metric}")
        offset += len(ids)
    return data


def verify_stat(record, point, samples, where):
    interval(record, where)
    close(record["estimate"], point, where)
    for actual, expected in zip(record["ci95"], np.quantile(samples, [0.025, 0.975])):
        close(actual, expected, f"{where}/ci95")


def verify_swaps(summary, baseline, data, delta_md, draws, label):
    keys(summary, ("n", "native_mirage_pct", "directions", "sigma"), label)
    check(type(summary["n"]) is int and summary["n"] == N, f"{label}/n")
    interval(summary["native_mirage_pct"], label, (0, 100))
    keys(summary["sigma"], DIRECTIONS, label)
    keys(summary["directions"], DIRECTIONS, label)
    for field in ("native_mirage_pct", "sigma"):
        check(summary[field] == baseline[field], f"{label}/{field}: changed")
    for direction in DIRECTIONS:
        where = f"{label}/{direction}"
        check(number(summary["sigma"][direction], where) > 0, f"{where}: nonpositive sigma")
        result = summary["directions"][direction]
        fixed = ("mean_projection", "abs_mean_projection", "cohen_dz", "mirage_2sigma_delta_pp")
        keys(result, (*fixed, "fd", "swap"), where)
        check(result["mirage_2sigma_delta_pp"] == baseline["directions"][direction]["mirage_2sigma_delta_pp"],
              f"{where}: behavior changed")
        interval(result["mirage_2sigma_delta_pp"], where, (-100, 100))
        interval(result["mean_projection"], where)
        close(result["abs_mean_projection"], abs(result["mean_projection"]["estimate"]), where)
        number(result["cohen_dz"], where)
        keys(result["fd"], map(str, DOSES), where)
        keys(result["swap"], (f"{r}<-{d}" for r, d in PAIRS), where)
        for dose in DOSES:
            fd = result["fd"][str(dose)]
            keys(fd, METRICS, where)
            diff = data[f"fd/{direction}/{dose}/1"] - data[f"fd/{direction}/{dose}/-1"]
            for metric, slope in zip(METRICS, diff / (2 * dose * delta_md)):
                verify_stat(fd[metric], slope.mean(), slope[draws].mean(axis=1),
                            f"{where}/fd/{dose}/{metric}")
        for receiver, donor in PAIRS:
            pair = f"{receiver}<-{donor}"
            swap = result["swap"][pair]
            keys(swap, METRICS, where)
            reference = data[f"{receiver}/ORIG"]
            gaps = data[f"{donor}/ORIG"] - reference
            changes = data[f"{pair}/{direction}"] - reference
            for metric, gap, change in zip(METRICS, gaps, changes):
                path = f"{where}/{pair}/{metric}"
                keys(swap[metric], ("delta", "transfer_pct"), path)
                boot_change = change[draws].mean(axis=1)
                boot_gap = gap[draws].mean(axis=1)
                verify_stat(swap[metric]["delta"], change.mean(), boot_change, f"{path}/delta")
                transfer = swap[metric]["transfer_pct"]
                if abs(gap.mean()) > 1e-12 and np.all(np.abs(boot_gap) > 1e-12):
                    verify_stat(transfer, 100 * change.mean() / gap.mean(),
                                100 * boot_change / boot_gap, f"{path}/transfer_pct")
                else:
                    check(transfer is None, f"{path}: undefined transfer must be null")


def main():
    old, new = (read(root / SUMMARY) for root in (OLD, ROOT))
    keys(old, MODELS, OLD / SUMMARY)
    keys(new, MODELS, ROOT / SUMMARY)
    draws = np.random.default_rng(0).integers(0, N, (N, N))
    for model, (layer, size) in MODELS.items():
        verify_switch(model)
        verify_replay(model)
        design = read(OLD / f"design_{model}.json")
        batches = design["batch_plan"]
        ids = [q for batch in batches for q in batch]
        expected_sizes = [min(size, total - i) for total in (300, 1700) for i in range(0, total, size)]
        check(design["model"] == model and design["layer"] == layer and design["batch_size"] == size
              and design["eps_multiples"] == list(DOSES) and [len(b) for b in batches] == expected_sizes
              and len(set(ids)) == len(ids) == N, f"{model}: invalid historical design")
        step = number(design["delta_md"], model)
        check(step > 0, f"{model}: invalid delta_md")
        for root, summary in ((OLD, old), (ROOT, new)):
            data = load_native(root, model, batches)
            verify_swaps(summary[model], old[model], data, step, draws, f"{root.name}/{model}")
            with np.load(SWITCH / f"directions_{model}.npz") as bank:
                vectors = {key: bank[key] for key in DIRECTIONS}
            chunks = []
            for i in range(len(batches)):
                with np.load(root / "native" / model / f"{i:04d}.npz") as panel:
                    chunks.append(panel["h_T"].astype(np.float64) - panel["h_S"].astype(np.float64))
            delta = np.concatenate(chunks)
            for key, vector in vectors.items():
                projection = delta @ vector
                record = summary[model]["directions"][key]
                verify_stat(record["mean_projection"], projection.mean(), projection[draws].mean(1), key)
                close(record["cohen_dz"], projection.mean() / projection.std(ddof=1), key)
        print(f"{model}: OK ({len(batches)} shards per version, {N} questions, {len(data)} conditions)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, OverflowError, MemoryError) as error:
        sys.exit(f"FAIL: {error}")
