"""Paired bootstrap and ARR tables for complete live runs and Table 27 caches."""
import numpy as np

from run_swaps import ARCHIVE, MODELS, OUT, atomic_json, unit
from common import read_json, read_jsonl

DISPLAY = {
    "qwen3vl": "Qwen3-VL-8B", "gemma3_4b": "Gemma-3-4B",
    "qwen35_9b": "Qwen3.5-9B", "gemma4_12b": "Gemma-4-12B",
}
REPS = 2000
SEED = 0
EPSILONS = (.25, .5)
RANDOMS = [f"rand_{i}" for i in range(5)]


def mean(x, draws):
    return x.mean(), x[draws].mean(axis=1)


def pooled_sigma(t, s):
    return np.concatenate((t, s), axis=-1).std(axis=-1)


def projection(t, s, draws):
    delta = t - s
    sample = delta[draws]
    sd = delta.std(ddof=1)
    sd_boot = sample.std(axis=1, ddof=1)
    return {
        "mean_delta_proj": mean(delta, draws),
        "std_delta_proj": (sd, sd_boot),
        "median_delta_proj": (np.median(delta), np.median(sample, axis=1)),
        "cohens_dz": (delta.mean() / sd, sample.mean(axis=1) / sd_boot),
        "sigma_u": (pooled_sigma(t, s), pooled_sigma(t[draws], s[draws])),
    }


def transfer(change, gap, draws):
    delta, delta_boot = mean(change, draws)
    denominator, gap_boot = mean(gap, draws)
    if denominator == 0 or np.any(gap_boot == 0):
        return None
    return 100.0 * delta / denominator, 100.0 * delta_boot / gap_boot


def collapse(entry):
    if isinstance(entry, dict):
        return {k: collapse(v) for k, v in entry.items()}
    if entry is None:
        return None
    point, boot = entry
    assert np.isfinite(point) and np.isfinite(boot).all()
    return {"estimate": float(point), "ci95": np.quantile(boot, [.025, .975]).tolist()}


def average_entries(entries):
    first = entries[0]
    if isinstance(first, dict):
        return {k: average_entries([e[k] for e in entries]) for k in first}
    if any(e is None for e in entries):
        return None
    points, resamples = zip(*entries, strict=True)
    return np.mean(points), np.mean(resamples, axis=0)


def contrast(a, b):
    if isinstance(a, dict):
        return {k: contrast(a[k], b[k]) for k in a}
    if a is None or b is None:
        return None
    return a[0] - b[0], a[1] - b[1]


def outcome(rows):
    return {metric: np.array([r[key] for r in rows], dtype=np.float64)
            for metric, key in (("z", "z"), ("m_dyn", "none_margin"))}


def swap_estimates(values, name, draws):
    result = {}
    for receiver, donor in (("T", "S"), ("S", "T")):
        swap_name = f"{receiver}<-{donor}"
        baseline, target = (values[f"{v}/ORIG"] for v in (receiver, donor))
        result[swap_name] = {}
        for metric, orig in baseline.items():
            change = values[f"{swap_name}/{name}"][metric] - orig
            gap = target[metric] - orig
            result[swap_name][metric] = {"delta": mean(change, draws), "transfer_pct": transfer(change, gap, draws)}
    return result


def archived(model):
    setup = read_json(ARCHIVE / f"setup_{model}.json")
    with np.load(ARCHIVE / f"residuals_{model}.npz") as f:
        qids = f["question_ids"].tolist()
        residuals = {v: f[f"h_{v}"].astype(np.float64) for v in ("T", "S")}
        units = {k: f[k].astype(np.float64) for k in f.files if k not in ("question_ids", "h_T", "h_S")}
    assert len(set(qids)) == 500 and sorted(qids) == setup["heldout_qids"]
    index = {}
    for row in read_jsonl(ARCHIVE / f"raw_{model}_B.jsonl"):
        group = index.setdefault(row["condition_name"], {})
        assert row["question_id"] not in group
        group[row["question_id"]] = row
    assert all(set(group) == set(qids) for group in index.values())
    values = {name: outcome([mapping[q] for q in qids]) for name, mapping in index.items()}
    draws = np.random.default_rng(SEED).integers(0, len(qids), (REPS, len(qids)))
    result = {name: {
        "projection": projection(residuals["T"] @ vec, residuals["S"] @ vec, draws),
        "swap": swap_estimates(values, name, draws),
    } for name, vec in units.items()}
    return qids, residuals, values, collapse(result)


def analyze_live(model, archived_data):
    expected = MODELS[model][-1]
    setup = read_json(OUT / f"setup_{model}.json")
    result_dir = OUT / f"batches_{model}"
    rows = {}
    h = {"T": [], "S": []}
    qids = []
    for start in range(0, expected, setup["batch"]):
        path = result_dir / f"{start:04d}.json"
        batch = read_json(path)
        qids.extend(batch["question_ids"])
        for condition, r in batch["rows"].items():
            rows.setdefault(condition, []).extend(r)
        with np.load(path.with_suffix(".npz")) as f:
            for v in h:
                h[v].append(f[f"h_{v}"])
    assert len(set(qids)) == expected
    assert all(len(r) == expected for r in rows.values())
    with np.load(OUT / f"directions_{model}.npz") as f:
        assert qids == f["question_ids"].tolist()
        units = {k: f[k].astype(np.float64) for k in f.files if k.startswith(("d_", "rand_"))}
    values = {key: outcome(r) for key, r in rows.items()}
    h = {k: np.concatenate(v).astype(np.float64) for k, v in h.items()}
    judge_scores = {}
    judge = OUT / f"judge_{model}/SCORED.jsonl"
    if judge.is_file():
        id_position = {q: i for i, q in enumerate(qids)}
        for r in read_jsonl(judge):
            group = judge_scores.setdefault(r["condition_name"], {})
            q = r["question_id"]
            assert q not in group and r["response"] == rows[r["condition_name"]][id_position[q]]["response"]
            group[q] = r["semantic_behavior"] == "MIRAGE"
        judge_scores = {key: 100. * np.array([r[q] for q in qids]) for key, r in judge_scores.items()}

    draws = np.random.default_rng(SEED).integers(0, expected, (REPS, expected))
    baselines = {view: {metric: mean(x, draws) for metric, x in values[f"{view}/ORIG"].items()}
                 for view in ("T", "S")}
    gaps = {metric: mean(x - values["S/ORIG"][metric], draws) for metric, x in values["T/ORIG"].items()}
    result = {}
    for name, vec in units.items():
        t, s = h["T"] @ vec, h["S"] @ vec
        slopes, decomposition, norms = {}, {}, {}
        swaps = swap_estimates(values, name, draws)
        for alpha in EPSILONS:
            eps = alpha * setup["delta_md"]
            minus, plus = (values[f"fd/{name}/{alpha}/{sign}"] for sign in (-1, 1))
            finite_diffs = {k: (plus[k] - x) / (2.0 * eps) for k, x in minus.items()}
            slopes[str(alpha)] = {k: mean(diff, draws) for k, diff in finite_diffs.items()}
            true_t = values[f"T<-S/{name}"]
            decomposition[str(alpha)] = {}
            for k, diff in finite_diffs.items():
                shift = s - t
                actual = true_t[k] - values["T/ORIG"][k]
                predicted = diff * shift
                shift_mean, shift_boot = mean(shift, draws)
                diff_mean, diff_boot = mean(diff, draws)
                prod_mean, prod_boot = mean(predicted, draws)
                decomposition[str(alpha)][k] = {
                    "paired_first_order_prediction": (prod_mean, prod_boot),
                    "product_of_means": (shift_mean * diff_mean, shift_boot * diff_boot),
                    "projection_sensitivity_covariance": (prod_mean - shift_mean * diff_mean,
                                                          prod_boot - shift_boot * diff_boot),
                    "observed_minus_first_order": mean(actual - predicted, draws),
                }
        for multiple in (1, 2):
            k = f"std/{name}/{multiple}"
            if k not in values:
                continue
            norms[str(multiple)] = {metric: mean(x - values["T/ORIG"][metric], draws)
                                    for metric, x in values[k].items()}
            if judge_scores:
                norms[str(multiple)]["mirage_delta_pp"] = mean(judge_scores[k] - judge_scores["T/ORIG"], draws)

        result[name] = {"projection": projection(t, s, draws), "finite_difference": slopes,
                        "swap": swaps, "std_intervention": norms, "T_from_S_decomposition": decomposition}

    if all(name in result for name in RANDOMS):
        result["d_rand"] = average_entries([result[name] for name in RANDOMS])
    out = {
        "setup": setup, "n": expected, "question_ids": qids,
        "baseline": collapse(baselines), "natural_gap_T_minus_S": collapse(gaps),
        "directions": collapse(result),
        "covariance_minus_raw": collapse(contrast(result["d_cov_probe"], result["d_probe_raw"])),
        "covariance_minus_md": collapse(contrast(result["d_cov_probe"], result["d_md"])),
        "training_direction_cosine": {
            name: float(unit(units["d_cov_probe"]) @ unit(units[name]))
            for name in ("d_md", "d_probe_raw", "d_probe_std")
        },
        "memory": read_json(OUT / f"memory_{model}.json"),
        "finite_difference_epsilon": {str(a): a * setup["delta_md"] for a in EPSILONS},
    }
    if judge_scores:
        out["baseline"]["T"]["mirage_pct"] = collapse(mean(judge_scores["T/ORIG"], draws))
        out["semantic_judge"] = read_json(OUT / f"judge_{model}/provenance.json")
        out["semantic_judge_memory"] = read_json(OUT / f"memory_judge_{model}.json")
    if archived_data:
        aq, ah, av, _ = archived_data
        assert qids == aq
        differences = {}
        for v in h:
            differences[f"h_{v}"] = {"max_abs": float(np.max(np.abs(h[v] - ah[v]))),
                                     "fraction_exact_rows": float(np.mean(np.all(h[v] == ah[v], axis=1)))}
        for metric in ("z", "m_dyn"):
            diffs = [np.abs(values[k][metric] - av[k][metric]) for k in sorted(values.keys() & av.keys())]
            differences[metric] = {"max_abs": float(np.max(diffs)), "mean_abs": float(np.mean(diffs))}
        out["table27_archive_live_agreement"] = differences
    return out


def fmt(x, digits=3):
    if x is None:
        return "—"
    digits = max(digits, 6) if 0 < abs(x["estimate"]) < 0.01 else digits
    lo, hi = x["ci95"]
    return f'{x["estimate"]:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]'


def table(lines, headers, rows):
    lines.extend(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


def names_for_report(directions):
    order = ("d_md", "d_md_perp", "d_lambda10_std", "d_probe_raw", "d_probe_std", "d_cov_probe", "d_rand")
    return [name for name in order if name in directions]


def write_report(summary):
    lines = ["# Natural 1D projection swaps and local sensitivity", "",
             "All brackets contain 95% percentile intervals from 2,000 question-paired bootstrap draws with seed 0. "
             "A draw reuses the same sampled question indices across views, perturbations, directions, and transfer-ratio numerator and denominator. "
             "Positive transfer moves the receiver toward the donor mean. Negative transfer moves it away.", "",
             "The archived analysis uses the original Table 27 tensors and first-token outcomes. "
             "The live analysis uses the exact archived question order for B1 and the first 300 sorted held-out IDs for B2. "
             "The residual hook edits the last prompt-token output of the specified decoder block. "
             "The dynamic margin uses raw first-token logit(None) minus the maximum raw logit of any other token.", "",
             "The covariance direction applies the sample covariance of pooled, jointly centered T/O/S residuals from the formal probe fit split. "
             "Multiplying the raw probe weight or its unit vector and then normalizing gives the same intervention direction to the numerical precision recorded in SUMMARY.json. "
             "B2 uses training T-minus-O residual means. Gemma-4 uses the frozen L28 probe coefficients from SELECTED.json, which matches the edited layer.", "",
             "Cohen’s d is paired d_z, the mean paired projection difference divided by its sample SD. "
             "Natural SD is the population SD across both views. B1 dosage uses the exact archived natural SD, held fixed in the bootstrap. "
             "The random control averages five direction-level estimates within each draw. Three directions come from Table 27, and two continue its seed-42 Gaussian stream.", "",
             "The local finite differences use the measured changes for both signs at each nominal L2 dose. "
             "The first-order prediction for T ← S averages the per-question product of the T-local slope and the S-minus-T projection. "
             "SUMMARY.json also records the product of means, its covariance correction, and the observed swap change minus this prediction.", ""]
    for model, data in summary["models"].items():
        lines.extend([f'## {DISPLAY[model]} L{MODELS[model][1]}', ""])
        live = data.get("live")
        if live is None:
            lines.extend(["Live estimates pending.", ""])
        else:
            directions = live["directions"]
            names = names_for_report(directions)
            lines.extend([f'{live["n"]} held-out pairs. The natural T-minus-S switch gap is '
                          f'{fmt(live["natural_gap_T_minus_S"]["z"])} and the margin gap is '
                          f'{fmt(live["natural_gap_T_minus_S"]["m_dyn"])}.', ""])
            table(lines, ["Direction", "Mean Δ projection", "SD Δ", "Median Δ", "Cohen’s d_z", "Natural SD"],
                  ([k, *(fmt(directions[k]["projection"][metric]) for metric in
                         ("mean_delta_proj", "std_delta_proj", "median_delta_proj", "cohens_dz", "sigma_u"))]
                   for k in names))
            table(lines, ["Direction", "T ← S switch %", "T ← S margin %", "S ← T switch %", "S ← T margin %"],
                  ([k, *(fmt(directions[k]["swap"][view][metric]["transfer_pct"], 2)
                         for view in ("T<-S", "S<-T") for metric in ("z", "m_dyn"))] for k in names))
            comparison = live["covariance_minus_raw"]["swap"]
            lines.extend([f'Covariance minus raw probe switch transfer is '
                          f'{fmt(comparison["T<-S"]["z"]["transfer_pct"])} pp for T ← S and '
                          f'{fmt(comparison["S<-T"]["z"]["transfer_pct"])} pp for S ← T. '
                          f'The covariance direction has cosine '
                          f'{live["training_direction_cosine"]["d_md"]:.5f} with the mean-difference direction.', ""])
            lines.extend([f'The finite-difference doses are {live["finite_difference_epsilon"]["0.25"]:.6g} '
                          f'and {live["finite_difference_epsilon"]["0.5"]:.6g} residual L2 units.', ""])
            table(lines, ["Direction", "dz/dε at 0.25Δ", "dm/dε at 0.25Δ", "dz/dε at 0.5Δ", "dm/dε at 0.5Δ"],
                  ([k, *(fmt(directions[k]["finite_difference"][alpha][metric], 5)
                         for alpha in ("0.25", "0.5") for metric in ("z", "m_dyn"))] for k in names))
            table(lines, ["Direction", "T ← S predicted Δz at 0.25Δ", "Observed Δz", "Observed − predicted"],
                  ([k, fmt(directions[k]["T_from_S_decomposition"]["0.25"]["z"]["paired_first_order_prediction"]),
                    fmt(directions[k]["swap"]["T<-S"]["z"]["delta"]),
                    fmt(directions[k]["T_from_S_decomposition"]["0.25"]["z"]["observed_minus_first_order"])]
                   for k in names))
            if directions["d_md"]["std_intervention"]:
                table(lines, ["Direction", "Dose", "Δ E[z]", "Δ margin", "Δ MIRAGE (pp)"],
                      ([k, f'{m}σ', *(fmt(directions[k]["std_intervention"][m].get(metric))
                                    for metric in ("z", "m_dyn", "mirage_delta_pp"))]
                       for k in names for m in ("1", "2")))
                if "semantic_judge" not in live:
                    lines.extend(["Semantic scoring pending.", ""])
                else:
                    lines.extend([f'T/ORIG MIRAGE is {fmt(live["baseline"]["T"]["mirage_pct"])}%. '
                                  'The exact Table 27 rubric scores the greedy 12-token generations with local Torchcast Decision 4B v1.3.', ""])
            if "table27_archive_live_agreement" in live:
                a = live["table27_archive_live_agreement"]
                lines.extend([f'Across archived conditions rerun live, mean absolute discrepancies are '
                              f'{a["z"]["mean_abs"]:.7g} for z and {a["m_dyn"]["mean_abs"]:.7g} for margin. '
                              f'Exactly matching pre-edit residual rows are {100*a["h_T"]["fraction_exact_rows"]:.2f}% '
                              f'for T and {100*a["h_S"]["fraction_exact_rows"]:.2f}% for S.', ""])
            for metric, gap in live["natural_gap_T_minus_S"].items():
                if gap["ci95"][0] <= 0 <= gap["ci95"][1]:
                    lines.extend([f'The bootstrap interval for the {metric} denominator crosses zero, '
                                  'so its transfer percentages are unstable. Absolute changes are in SUMMARY.json.', ""])
        if "archived_table27" in data:
            lines.extend(["### Exact Table 27 cache with updated intervals", ""])
            archive = data["archived_table27"]
            table(lines, ["Direction", "T ← S switch %", "T ← S margin %", "S ← T switch %", "S ← T margin %"],
                  ([k, *(fmt(archive[k]["swap"][view][metric]["transfer_pct"], 2)
                         for view in ("T<-S", "S<-T") for metric in ("z", "m_dyn"))]
                   for k in (*[name for name in names_for_report(archive)], "rand_0", "rand_1", "rand_2")))
    tmp = OUT / "REPORT.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT / "REPORT.md")


def main():
    summary = {"bootstrap": {"reps": REPS, "seed": SEED, "unit": "paired question ID",
                             "method": "percentile", "confidence_level": 0.95},
               "definitions": {
                   "delta_proj": "(h_T - h_S) dot u",
                   "cohens_dz": "mean paired projection difference / sample SD of paired differences",
                   "sigma_u": "population SD of pooled held-out T and S projections",
                   "transfer_pct": "100 * mean(swap - receiver) / mean(donor - receiver)",
                   "d_cov_probe": "normalized product of the joint T/O/S fit covariance and the raw LR probe direction",
                   "d_rand": "average of five seed-42 Gaussian unit direction estimates within each shared draw",
               },
               "models": {}}
    for model in MODELS:
        data = summary["models"][model] = {}
        archive = None
        if MODELS[model][-1] == 500:
            archive = archived(model)
            data["archived_table27"] = archive[-1]
        if (OUT / f"setup_{model}.json").is_file() and (OUT / f"memory_{model}.json").is_file():
            data["live"] = analyze_live(model, archive)
    summary["status"] = ("complete" if all("live" in data for data in summary["models"].values())
                         and all("semantic_judge" in summary["models"][m]["live"] for m in ("qwen3vl", "gemma3_4b"))
                         else "partial")
    atomic_json(OUT / "SUMMARY.json", summary)
    write_report(summary)


if __name__ == "__main__":
    main()
