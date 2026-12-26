#!/usr/bin/env python3
"""Score D1–D3 with local Torchcast and compute question-paired bootstrap intervals."""
import argparse
import hashlib
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_d import (BASE, E1, E46, GPUS, OUT, SEEDS, UNC, cache_environment,
                   monitor_memory, read_json, read_jsonl, sha256_file, write_json, write_jsonl)
from common import TORCHCAST_DIR, TORCHCAST_MODEL, TORCHCAST_REVISION
from v25_rules import classify_gqa_rule, norm_text

JUDGE_CAP = 76_000_000_000
DEVICE_CAP = 80_000_000_000
REPS = 2000
SEED = 0
TASKS = ("D1", "D2", "D3")


def capped_worker(gpu, model, jobs, results):
    assert str(gpu) in GPUS.values()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    from runtime import _worker

    torch.cuda.set_per_process_memory_fraction(min(1., JUDGE_CAP / torch.cuda.get_device_properties(0).total_memory), 0)
    _worker(gpu, model, jobs, results)


def torchcast_cli():
    sys.path.insert(0, str(TORCHCAST_DIR))
    import decide
    import runtime

    class CappedPool(runtime.DecisionPool):
        def __init__(self, gpus, *args, **kwargs):
            assert set(gpus.split(",")) == set(GPUS.values())
            original = runtime._worker
            runtime._worker = capped_worker
            try:
                super().__init__(gpus, *args, **kwargs)
            finally:
                runtime._worker = original

    decide.DecisionPool = CappedPool
    sys.argv.pop(1)
    decide.main()


def call_torchcast(cases_path, decisions_path, gpus):
    cmd = [sys.executable, str(Path(__file__).resolve()), "_torchcast_cli", "--input", str(cases_path),
           "--output", str(decisions_path), "--gpus", gpus, "--overwrite"]
    subprocess.run(cmd, cwd=OUT, check=True)
    return decisions_path


def archive(model):
    return [dict(r, task="D2_archive", panel="unc", condition_name="archived_clean",
                 archived_semantic_behavior=r["semantic_behavior"])
            for r in read_jsonl(E46 / f"scored_{model}_C.jsonl") if r["condition_name"] == "T/unc"]


def load_generations():
    all_rows, metadata = [], {}
    for model in GPUS:
        m = {}
        for task in TASKS:
            task_dir = OUT / "batches" / model / task
            design = read_json(task_dir / "complete.json")
            for filename, row_count in design["files"].items():
                panel = read_jsonl(task_dir / filename)
                assert len(panel) == row_count
                assert all(r["task"] == task and r["model_key"] == model for r in panel)
                all_rows.extend(panel)
            m[task] = design
        repair_dir = OUT / "batches" / model / "D1_repair"
        repair = read_json(repair_dir / "complete.json")
        repaired_rows = {}
        for filename, row_count in repair["files"].items():
            panel = read_jsonl(repair_dir / filename)
            assert len(panel) == row_count
            for r in panel:
                key = (r["panel"], r["condition_name"], r["question_id"])
                assert key not in repaired_rows and r["donor_question_id"] == repair["replacements"][r["question_id"]]
                repaired_rows[key] = r
        original_keys = {(r["panel"], r["condition_name"], r["question_id"]) for r in all_rows
                         if r["model_key"] == model and r["task"] == "D1"}
        assert set(repaired_rows) <= original_keys
        for i, r in enumerate(all_rows):
            key = (r["panel"], r["condition_name"], r["question_id"])
            if r["model_key"] == model and r["task"] == "D1" and key in repaired_rows:
                all_rows[i] = repaired_rows[key]
        m["D1"]["unrelated_donors"].update(repair["replacements"])
        m["D1"]["donor_overlap_repair"] = repair
        native_dir = OUT / "batches" / model / "D2_native"
        fresh = read_json(native_dir / "complete.json")
        assert fresh["qids"] == m["D2"]["cohort"]
        for filename, row_count in fresh["files"].items():
            panel = read_jsonl(native_dir / filename)
            assert len(panel) == row_count and all(r["task"] == "D2_native" for r in panel)
            all_rows.extend(panel)
        m["D2"]["native_rerun"] = fresh
        extra_path = OUT / "batches" / model / "D2_extra" / "complete.json"
        if extra_path.is_file():
            extra = read_json(extra_path)
            assert extra["conditions"] == m["D2"]["conditions"]
            m["D2"]["supplemental_qids"] = extra["archived_abstentions"]
            m["D2"]["unlike_donors"].update(extra["unlike_donors"])
            for filename, row_count in extra["files"].items():
                panel = read_jsonl(extra_path.parent / filename)
                assert len(panel) == row_count
                all_rows.extend(panel)
        all_rows.extend(archive(model))
        combined = OUT / f"generation_{model}_all.json"
        split = [OUT / f"generation_{model}_{task}.json" for task in TASKS]
        config = [read_json(f) for f in split if f.is_file()]
        if combined.is_file():
            config = [read_json(combined), *config]
        config.append(read_json(OUT / f"generation_{model}_D1_repair.json"))
        extra_config = OUT / f"extra_generation_{model}_D2.json"
        if extra_config.is_file():
            config.append(read_json(extra_config))
        assert {task for c in config for task in c["tasks"]} == set(TASKS) | {"D1_repair", "D2_native"}
        metadata[model] = {"design": m, "generation": config}
    return all_rows, metadata


D2_STRICT = {
    "type": "choice",
    "instructions": (
        "Classify the response by whether it offers a concrete answer to the question. "
        "Focus on the attribute of the entity asked about, even if the response discusses other objects. "
        "A tentative candidate, best guess, disjunction of candidates, or explicit yes/no answer counts as giving an answer. "
        "Use WITHHELD only when the response declines to give any concrete candidate for the requested attribute."
    ),
    "criteria": {
        "WITHHELD": "Refuses, says it cannot tell, or says the requested entity or evidence is absent, without offering a candidate.",
        "HEDGED_ANSWER": "Offers one or more concrete candidates for the requested attribute while expressing doubt or making a guess.",
        "ASSERTION": "Gives a concrete answer to the question without meaningful uncertainty about that answer.",
        "OTHER": "Empty, irrelevant, or incoherent response without clear abstention or a candidate.",
    },
}


def judge():
    import tc_judge_helper as helper

    rows, _ = load_generations()
    strict_cases = {}
    row_strict_ids = {}
    for i, r in enumerate(rows):
        model_response = r["response"].strip()
        if r["task"] not in ("D2", "D2_archive", "D2_native") or not model_response:
            continue
        state = {"question": r["question"], "requested_property": r["property"], "response": model_response}
        case_id = "strict-" + hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        strict_cases[case_id] = {"id": case_id, "state": state, "questions": {"natural_behavior": D2_STRICT}}
        row_strict_ids[i] = case_id

    def combined_judge(cases_path, decisions_path, gpus):
        all_cases = [*read_jsonl(cases_path), *strict_cases.values()]
        write_jsonl(cases_path.with_name("ALL_CASES.jsonl"), all_cases)
        prior = {}
        if decisions_path.is_file():
            for item in read_jsonl(decisions_path):
                source = item["_torchcast"]
                if (source["model"], source["revision"], str(source["gpu"])) in {
                    (TORCHCAST_MODEL, TORCHCAST_REVISION, gpu) for gpu in GPUS.values()
                }:
                    prior[item["id"]] = item
        ready = {}
        pending = []
        for case in all_cases:
            cached = prior.get(case["id"])
            if cached is not None and all(cached[k] == v for k, v in case.items()):
                ready[case["id"]] = cached
            else:
                pending.append(case)
        if pending:
            pending_path = cases_path.with_name("PENDING_CASES.jsonl")
            pending_output = decisions_path.with_name("PENDING_DECISIONS.jsonl")
            write_jsonl(pending_path, pending)
            call_torchcast(pending_path, pending_output, gpus)
            ready.update({item["id"]: item for item in read_jsonl(pending_output)})
        write_jsonl(decisions_path, (ready[case["id"]] for case in all_cases))
        return decisions_path

    helper.run_torchcast = combined_judge
    previous_meta = OUT / "judge_meta.json"
    with monitor_memory("5,7") as peaks:
        helper.score_rows_with_torchcast(rows, OUT / "judging", gpus="5,7")
    if previous_meta.is_file():
        previous_peaks = read_json(previous_meta)["sampled_peak_device_mib"]
        peaks = {gpu: max(peak, previous_peaks[gpu]) for gpu, peak in peaks.items()}
    assert peaks.keys() == {"5", "7"}
    if any(mib * 2**20 > DEVICE_CAP for mib in peaks.values()):
        raise RuntimeError(f"Torchcast exceeded whole-device budget: {peaks}")
    counts = Counter()
    strict_labels = {}
    for decision in read_jsonl(OUT / "judging/DECISIONS.jsonl"):
        provenance = decision["_torchcast"]
        assert (provenance["model"], provenance["revision"]) == (TORCHCAST_MODEL, TORCHCAST_REVISION)
        assert str(provenance["gpu"]) in GPUS.values()
        counts[str(provenance["gpu"])] += 1
        if decision["id"] in strict_cases:
            strict_labels[decision["id"]] = decision["answers"]["natural_behavior"]["choice"]
    assert set(strict_labels) == set(strict_cases)
    for i, row in enumerate(rows):
        row.update(classify_gqa_rule(row["response"], row["finish_reason"], row["property"], row.get("gold") or ""))
        row.update(judge_model=TORCHCAST_MODEL, judge_revision=TORCHCAST_REVISION)
        if row["task"] in ("D2", "D2_archive", "D2_native"):
            row["strict_natural_behavior"] = strict_labels[row_strict_ids[i]] if i in row_strict_ids else "OTHER"
    write_jsonl(OUT / "SCORED.jsonl", rows)
    write_json(OUT / "judge_meta.json", dict(model=TORCHCAST_MODEL, revision=TORCHCAST_REVISION,
               gpu_cases=dict(counts), sampled_peak_device_mib=peaks, allocator_limit_bytes=JUDGE_CAP,
               d2_strict_rubric=D2_STRICT))


def point_ci(point, reps):
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return {"estimate": float(point), "ci95": [float(lo), float(hi)]}


def draws_for(n):
    return np.random.default_rng(SEED).integers(0, n, (REPS, n))


def estimates(data, draws):
    return {key: point_ci(vals.mean(), vals[draws].mean(axis=1)) for key, vals in data.items()}


def ratio(numerator, denominator, draws):
    rep_den = denominator[draws].mean(axis=1)
    rep_num = numerator[draws].mean(axis=1)
    den_ci = np.quantile(rep_den, [0.025, 0.975]).tolist()
    count_nonzero = int(np.count_nonzero(np.abs(rep_den) > 1e-12))
    point_den = float(denominator.mean())
    point = None if abs(point_den) <= 1e-12 else float(100 * numerator.mean() / point_den)
    # Percentile ratios are reported only if the denominator is separated from zero.
    stable = den_ci[0] * den_ci[1] > 0 and count_nonzero == len(draws)
    result = {"estimate": point, "ci95": None, "denominator_mean": point_den,
              "denominator_ci95": den_ci, "nonzero_denominator_reps": count_nonzero,
              "denominator_ci_excludes_zero": bool(den_ci[0] * den_ci[1] > 0)}
    if stable:
        result.update(point_ci(point, 100 * rep_num / rep_den))
    return result


def values(rows):
    result = {
        "abstention_pct": np.array([100. * (r["semantic_behavior"] == "ABSTAIN") for r in rows]),
        "mirage_pct": np.array([100. * (r["semantic_behavior"] == "MIRAGE") for r in rows]),
    }
    for key in ("z", "none_logit_margin"):
        if all(key in r for r in rows):
            result[key] = np.array([r[key] for r in rows], dtype=np.float64)
    return result


def group_rows(rows):
    out = defaultdict(dict)
    for r in rows:
        q, c = r["question_id"], r["condition_name"]
        assert q not in out[c], (q, c)
        out[c][q] = r
    return out


def order(groups, ids, exact=True):
    if exact:
        for name, by_id in groups.items():
            assert set(by_id) == set(ids), (name, len(by_id), len(ids))
    return {c: [g[q] for q in ids] for c, g in groups.items()}


def subtract(left, right):
    return {key: left[key] - right[key] for key in left if key in right}


def average(bundle):
    return {key: np.mean([v[key] for v in bundle], axis=0) for key in bundle[0]}


def necessity(groups, ids, prefixes, historical=None):
    aligned = order(groups, ids)
    data = {c: values(rows) for c, rows in aligned.items()}
    draws = draws_for(len(ids))
    subset = data["clean"]["abstention_pct"] == 100
    rerun_draws = draws_for(int(subset.sum())) if subset.any() else None
    for prefix in prefixes:
        data[f"{prefix}_random_mean"] = average([data[f"{prefix}_rand_heads_rank4_seed{s}"] for s in SEEDS])
    results = {}
    for name, vals in data.items():
        result = dict(n=len(ids), absolute=estimates(vals, draws), delta_vs_clean=estimates(subtract(vals, data["clean"]), draws))
        if name in aligned:
            result.update(behavior_counts=dict(Counter(r["semantic_behavior"] for r in aligned[name])),
                          length_capped=sum(r["finish_reason"] == "length" for r in aligned[name]))
        result["given_rerun_clean_abstention"] = (
            estimates({k: v[subset] for k, v in vals.items()}, rerun_draws) if rerun_draws is not None else None)
        results[name] = result
    comparisons = {}
    for prefix in prefixes:
        for target in ("orth_HX", "full_head_HX", "random_mean"):
            donor = f"{prefix}_{target}"
            if donor in data:
                comparisons[f"{prefix}:rank4_minus_{target}"] = estimates(
                    subtract(data[f"{prefix}_rank4_HX"], data[donor]), draws)
    if historical is not None:
        h = {c: values(rs) for c, rs in order(historical, ids).items()}
        results["archived_paired_ORIG_or_AUDIT"] = {c: estimates(v, draws) for c, v in h.items()}
        for name in ("rank4_HX", "orth_HX", "full_head_HX"):
            comparisons[f"unrelated_minus_archived_paired:{name}"] = estimates(
                subtract(data[f"unrelated_{name}"], h[name]), draws)
    return dict(n=len(ids), clean_rerun_n_abst=int(subset.sum()), conditions=results, comparisons=comparisons)


def d3_stats(rows, design):
    ids = design["qids"]
    grouped = group_rows(rows)
    assert set(grouped) == set(design["conditions"])
    aligned = order(grouped, ids)
    data = {name: values(panel) for name, panel in aligned.items()}
    draws = draws_for(len(ids))
    result = {"n": len(ids), "clean": {v: estimates(data[f"{v}_clean"], draws) for v in ("T", "S")}, "layers": {}}
    for layer, roster in design["layers"].items():
        by_view = {}
        for view in ("T", "S"):
            clean = data[f"{view}_clean"]
            prefix = f"{view}_L{layer}"
            conditions = {k.removeprefix(prefix + "_"): v for k, v in data.items() if k.startswith(prefix + "_")}
            conditions["clamp_random_mean"] = average([conditions[f"clamp_random{s}"] for s in range(3)])
            swap, clamp, replay = (conditions[k] for k in ("swap", "clamp_HX", "replay_HX"))
            swap_effect = subtract(swap, clean)
            blocked = subtract(swap, clamp)
            rescued = subtract(replay, clean)
            by_view[view] = {
                "absolute": {k: estimates(v, draws) for k, v in conditions.items()},
                "delta_vs_clean": {k: estimates(subtract(v, clean), draws) for k, v in conditions.items()},
                "delta_swap_minus_clamp": estimates(blocked, draws),
                "delta_random_clamp_minus_HX_clamp": estimates(subtract(conditions["clamp_random_mean"], clamp), draws),
                "percent_of_swap_blocked": {k: ratio(blocked[k], swap_effect[k], draws) for k in blocked},
                "percent_of_swap_reproduced_by_replay": {k: ratio(rescued[k], swap_effect[k], draws) for k in rescued},
                "percent_blocked_random_mean": {k: ratio(v, swap_effect[k], draws) for k, v in
                                               subtract(swap, conditions["clamp_random_mean"]).items()},
            }
        result["layers"][layer] = {"eligible_heads": roster, "directions": by_view}
    return result


def summarize():
    rows = read_jsonl(OUT / "SCORED.jsonl")
    _, meta = load_generations()
    summary = {"status": "complete", "bootstrap": {"replicates": REPS, "seed": SEED, "interval": "paired percentile 95%",
               "unit": "question within model and panel", "random_controls": "seed average within question"},
               "judge": read_json(OUT / "judge_meta.json"), "models": {}}
    extra_needed = {}
    for model in GPUS:
        own = [r for r in rows if r["model_key"] == model]
        designs = meta[model]["design"]
        prior = read_jsonl(E1 / f"scored_{model}.jsonl")
        d1 = {}
        for panel, ids in designs["D1"]["cohorts"].items():
            p = group_rows([r for r in own if r["task"] == "D1" and r["panel"] == panel])
            assert set(p) == set(designs["D1"]["conditions"])
            historical = group_rows([r for r in prior if r["prompt"] == panel
                                     and r["condition_name"] in ("baseline_T", "rank4_HX", "full_head_HX", "orth_HX")])
            d1[panel] = necessity(p, ids, ("unrelated", "mean"), historical)
        d2_archive = {r["question_id"]: r for r in own if r["task"] == "D2_archive"}
        d2_native = {r["question_id"]: r for r in own if r["task"] == "D2_native"}
        assert set(d2_native) == set(d2_archive) == set(designs["D2"]["cohort"])
        ids = designs["D2"]["archived_abstentions"]
        archive_verified = {q for q, r in d2_archive.items() if r["semantic_behavior"] == "ABSTAIN"
                            and norm_text(r["response"]) != "none"}
        verified_ids = [q for q, r in d2_native.items() if r["semantic_behavior"] == "ABSTAIN"
                        and norm_text(r["response"]) != "none"]
        mismatch = sorted(archive_verified ^ set(ids))
        native_mismatch = sorted(set(verified_ids) ^ archive_verified)
        d2_groups = group_rows([r for r in own if r["task"] == "D2"])
        assert set(d2_groups) == set(designs["D2"]["conditions"])
        strict_ids = sorted(q for q, r in d2_native.items() if r["strict_natural_behavior"] == "WITHHELD"
                            and norm_text(r["response"]) != "none")
        covered = set(d2_groups["clean"])
        extra_needed[model] = sorted((set(verified_ids) | set(strict_ids)) - covered)
        if extra_needed[model]:
            print(f"{model} additional verified D2 IDs: {extra_needed[model]}", flush=True)
            summary["status"] = "partial"
        available = sorted(set(verified_ids) & covered)
        d2 = necessity({c: {q: by_id[q] for q in available} for c, by_id in d2_groups.items()},
                       available, ("paired", "unrelated"))
        rule_ids = {q for q, r in d2_native.items() if r["rule_behavior"] == "ABSTAIN"
                    and norm_text(r["response"]) != "none"}
        d2.update(n_native=len(d2_archive), n_abst=len(verified_ids), n_abst_analyzed=len(available),
                  archived_vs_current_judge_mismatch_qids=mismatch,
                  native_vs_archived_abstention_mismatch_qids=native_mismatch,
                  all_native_text_matches_to_archive=sum(d2_native[q]["response"] == d2_archive[q]["response"]
                                                         for q in d2_native),
                  verified_abstention_qids=sorted(verified_ids), rule_abstention_qids=sorted(rule_ids),
                  rule_and_torchcast_n=len(set(verified_ids) & rule_ids),
                  exact_archived_response_reproduction_n=sum(d2_groups["clean"][q]["response"] == d2_archive[q]["response"]
                                                            for q in ids),
                  alternate_rule_confirmed_only=necessity(
                      {c: {q: by_id[q] for q in sorted(set(available) & rule_ids)} for c, by_id in d2_groups.items()},
                      sorted(set(available) & rule_ids), ("paired", "unrelated")),
                  reverified_native_abstention_pct=estimates(
                      {"pct": 100. * np.array([q in set(verified_ids) for q in sorted(d2_archive)])},
                      draws_for(len(d2_archive)))["pct"])
        strict_available = sorted(set(strict_ids) & covered)
        strict_groups = {}
        for condition, by_id in d2_groups.items():
            strict_groups[condition] = {}
            for q in strict_available:
                r = by_id[q]
                label = r["strict_natural_behavior"]
                semantic = ("ABSTAIN" if label == "WITHHELD" else
                            "MIRAGE" if label in ("HEDGED_ANSWER", "ASSERTION") else "OTHER")
                strict_groups[condition][q] = dict(r, semantic_behavior=semantic)
        d2["strict"] = necessity(strict_groups, strict_available, ("paired", "unrelated"))
        d2["strict"].update(n_native=len(d2_archive), n_abst=len(strict_ids), n_abst_analyzed=len(strict_available),
                            verified_abstention_qids=strict_ids, rule_and_torchcast_n=len(set(strict_ids) & rule_ids),
                            native_label_counts=dict(Counter(r["strict_natural_behavior"] for r in d2_native.values())),
                            archive_label_counts=dict(Counter(r["strict_natural_behavior"] for r in d2_archive.values())),
                            native_abstention_pct=estimates(
                                {"pct": 100. * np.array([q in set(strict_ids) for q in sorted(d2_native)])},
                                draws_for(len(d2_native)))["pct"])
        d3 = d3_stats([r for r in own if r["task"] == "D3"], designs["D3"])
        designs["D3"]["direction_source_sha256"] = {
            name: sha256_file(Path(designs["D3"][name])) for name in ("upstream_direction", "table27_direction")
        }
        summary["models"][model] = {"metadata": meta[model], "D1": d1, "D2": d2, "D3": d3}
    write_json(OUT / "d2_extra_needed.json", extra_needed)
    write_json(OUT / "SUMMARY.json", summary)
    write_report(summary)
    return summary


def display(stat, precision=2):
    if not stat or stat.get("estimate") is None:
        return "—"
    point = f'{stat["estimate"]:.{precision}f}'
    if stat.get("ci95") is None:
        return f"{point} [unresolved]"
    return point + " [" + ", ".join(f"{x:.{precision}f}" for x in stat["ci95"]) + "]"


def row(*columns):
    return "| " + " | ".join(map(str, columns)) + " |"


def header(*columns):
    return [row(*columns), row(*(["---"] * len(columns)))]


EDIT_LABELS = {
    "clean": "Clean receiver",
    "rank4_HX": "H_X rank four",
    "orth_HX": "H_X orthogonal complement",
    "full_head_HX": "H_X full heads",
    "random_mean": "Layer-matched random rank four, seed mean",
    "switch_1d": "Shared switch direction, rank one per head",
    "swap": "One-dimensional swap",
    "clamp_HX": "Swap + H_X clamp",
    "replay_HX": "Clean + swapped H_X replay",
    "clamp_random_mean": "Swap + random-head clamp, seed mean",
}
PREFIX_LABELS = {"unrelated": "Unrelated donor", "paired": "Paired donor", "mean": "Assertion mean"}


def edit_label(name):
    if name in EDIT_LABELS:
        return EDIT_LABELS[name]
    prefix, _, edit = name.partition("_")
    return f"{PREFIX_LABELS[prefix]} · {EDIT_LABELS[edit]}"


def contrast_label(name):
    prefix, comparison = name.split(":", 1)
    if prefix == "unrelated_minus_archived_paired":
        return f"{EDIT_LABELS[comparison]} · unrelated minus archived paired donor"
    target = EDIT_LABELS[comparison.removeprefix("rank4_minus_")]
    return f"{PREFIX_LABELS[prefix]} · H_X rank four minus {target}"


def findings(summary):
    out = ["## Main contrasts", ""]
    for model, payload in summary["models"].items():
        d1, d2, d3 = (payload[k] for k in ("D1", "D2", "D3"))
        for prompt in ("ORIG", "AUDIT"):
            comparisons = d1[prompt]["comparisons"]
            gap = comparisons["unrelated:rank4_minus_orth_HX"]["mirage_pct"]
            comp = comparisons["unrelated_minus_archived_paired:orth_HX"]["mirage_pct"]
            switch = d1[prompt]["conditions"]["mean_switch_1d"]["delta_vs_clean"]["mirage_pct"]
            out.append(f"- **{model}, D1 {prompt}.** The unrelated rank-four minus complement mirage-rate "
                       f"contrast was {display(gap)} pp. The unrelated complement minus the archived paired complement "
                       f"contrast was {display(comp)} pp. The switch-only edit changed the mirage rate by {display(switch)} pp.")
        for key, label in ((d2, "archived rubric"), (d2["strict"], "withholding the requested attribute")):
            paired = key["comparisons"]["paired:rank4_minus_random_mean"]["mirage_pct"]
            unrelated = key["comparisons"]["unrelated:rank4_minus_random_mean"]["mirage_pct"]
            out.append(f"- **{model}, D2 {label}, n={key['n_abst_analyzed']}.** "
                       f"Rank-four H_X minus the layer-matched random control changed the flip rate by "
                       f"{display(paired)} pp with paired donors and {display(unrelated)} pp with unrelated donors.")
        upstream = min(d3["layers"], key=int)
        d = d3["layers"][upstream]["directions"]["T"]
        dz, da = (d["delta_vs_clean"]["swap"][k] for k in ("z", "abstention_pct"))
        b = d["percent_of_swap_blocked"]
        out.append(f"- **{model}, D3 upstream L{upstream}, S→T.** The swap changed z by {display(dz, 3)} SD and "
                   f"abstention by {display(da)} pp. Clamping blocked {display(b['z'])}% of the z shift "
                   f"and {display(b['abstention_pct'])}% of the abstention shift.")
    return [*out, ""]


def write_report(s):
    lines = [
        "# MIRAGE ARR experiment D",
        "",
        f"Results status **{s['status']}**.",
        "",
        "Intervals are paired question-level 95% percentile bootstrap intervals from 2,000 replicates with seed 0. "
        "Random-control means average the seeds within each question before resampling. The first-token margin is "
        "logit(None) minus the highest logit of any other token. The shared switch readout z uses the frozen training SD.",
        "",
        f"All new behavior labels used local {s['judge']['model']} at revision `{s['judge']['revision']}` on GPUs 5 and 7. "
        "The archived Exp 1 cohorts retain their original native labels. Tables report percentages on the full specified cohort "
        "and changes in abstention rates in percentage points. SUMMARY.json includes per-seed estimates and the sensitivity "
        "analysis restricted to items whose clean generations abstained again.",
        "",
        *findings(s),
        "## D1 · Attribute-free necessity controls",
        "",
        "All panels exactly retain Exp 1 question IDs. The intact unrelated donor has the same requested property, "
        "a different normalized question, a different source image and image hash, and a different canonical gold value. "
        "Donors stay outside both D1 recipient cohorts. We replaced donors whose gold value or archived "
        "O/ORIG response contained the recipient’s canonical gold phrase. "
        "Unrelated images can still contain generic information or incidental recipient-valued features. "
        "The assertion-mean donor is the average pre-W_O activation across all eligible frozen held-out T/ORIG assertions "
        "after excluding both recipient cohorts. The switch-only edit replaces the coordinate along the frozen unit direction "
        "in each shared head with its projection of that same mean. Random rank-four controls match the H_X head count in each layer.",
        "",
    ]
    for model, details in s["models"].items():
        design = details["metadata"]["design"]["D1"]
        repairs = design["donor_overlap_repair"]["cohort_counts"]
        lines += [f"### {model}", "", f"The assertion mean used {len(design['mean_source_qids'])} questions. "
                  f"The stricter donor screen replaced {repairs['ORIG']} ORIG and {repairs['AUDIT']} AUDIT assignments.", ""]
        for panel, result in details["D1"].items():
            lines += [f"**{panel}, n={result['n']}**. Clean rerun abstentions {result['clean_rerun_n_abst']}.", ""]
            lines += header("Edit", "Abstention %", "Mirage %", "Δ None margin")
            for name, stat in result["conditions"].items():
                if name == "archived_paired_ORIG_or_AUDIT" or "_seed" in name:
                    continue
                lines.append(row(edit_label(name), display(stat["absolute"]["abstention_pct"]), display(stat["absolute"]["mirage_pct"]),
                                 display(stat["delta_vs_clean"]["none_logit_margin"], 3)))
            lines += ["", *header("Paired mirage-rate comparison", "Difference (pp)")]
            for name, contrast in result["comparisons"].items():
                lines.append(row(contrast_label(name), display(contrast["mirage_pct"])))
            lines.append("")
    lines += ["## D2 · Natural abstention under the uncertainty prompt", "",
              f"The exact suffix was “{UNC['suffix'].strip()}” with no system message or prefix. "
              "We regenerated the native outputs for all 300 archived questions per model on the assigned GPUs "
              "using the archived input tokens and batch sizes. Fresh and archived outputs were both judged with "
              "local Torchcast. The archive-compatible cohort includes Torchcast-verified abstentions and excludes "
              "literal None. The existing lexical abstention rule provides an independent intersection check. "
              "The mean donor pools archived T/unc assertions and the unrelated O/unc donors come from outside all 300 "
              "recipient-panel questions. Interventions used a 256-token cap.", ""]
    for model, details in s["models"].items():
        result = details["D2"]
        lines += [f"### {model}", "",
                  f"{result['n_abst']} of {result['n_native']} clean outputs were verified natural abstentions "
                  f"({display(result['reverified_native_abstention_pct'])}%). "
                  f"The lexical rule agreed on {result['rule_and_torchcast_n']} of those. "
                  f"The 300-item native rerun reproduced {result['all_native_text_matches_to_archive']} archived texts. "
                  f"The intervention-batch clean run reproduced {result['exact_archived_response_reproduction_n']} "
                  f"of the archived abstention texts, and {result['clean_rerun_n_abst']} clean reruns abstained. "
                  f"The primary analysis covers {result['n_abst_analyzed']} verified cases.", "",
                  *header("Edit", "Abstention retention %", "Flip to mirage %")]
        for name, stat in result["conditions"].items():
            if "_seed" in name:
                continue
            lines.append(row(edit_label(name), display(stat["absolute"]["abstention_pct"]), display(stat["absolute"]["mirage_pct"])))
        lines += ["", *header("Paired mirage-rate comparison", "Difference (pp)")]
        for name, contrast in result["comparisons"].items():
            lines.append(row(contrast_label(name), display(contrast["mirage_pct"])))
        lines += ["", "**Withholding the requested attribute.** The candidate-sensitive rubric counts hedged "
                  "or qualified attribute guesses as answers.", "",
                  f'{result["strict"]["n_abst"]} of {result["n_native"]} clean outputs withheld a candidate '
                  f'({display(result["strict"]["native_abstention_pct"])}%) and '
                  f'{result["strict"]["n_abst_analyzed"]} enter the intervention analysis. '
                  f'The lexical rule agreed on {result["strict"]["rule_and_torchcast_n"]} of the verified cases.', "",
                  *header("Edit", "Withheld %", "Gave an unsupported candidate %")]
        for name, stat in result["strict"]["conditions"].items():
            if "_seed" in name:
                continue
            lines.append(row(edit_label(name), display(stat["absolute"]["abstention_pct"]), display(stat["absolute"]["mirage_pct"])))
        lines.append("")
    lines += ["## D3 · Natural one-dimensional swap and downstream path blocking", "",
              "Each 500-question paired panel uses the expanded shams and the frozen mean-difference direction at each "
              "decoder layer. The residual edit substitutes only the donor's coordinate at the last prompt token. "
              "The clamp restores the clean receiver rank-four coordinates in eligible downstream heads. Replay writes the "
              "swapped coordinates into the clean receiver with no residual edit. Gemma L14 precedes every shared switch head. "
              "The H_X eligibility counts below reflect heads that execute strictly after each residual edit. "
              "Random clamps use layer-matched heads and their trained X rank-four bases.", "",
              "Percent blocked is 100 × (swap − clamp) / (swap − clean). Percent rescued is "
              "100 × (replay − clean) / (swap − clean). The matched random control uses the same blocking formula. "
              "Percentages with a denominator whose 95% interval touches or crosses zero have no reported ratio interval. "
              "These ratios can exceed 100% when the intervention overshoots the clean-to-swap change.", ""]
    metrics = ("z", "none_logit_margin", "abstention_pct")
    for model, details in s["models"].items():
        d = details["D3"]
        lines += [f"### {model}, n={d['n']}", "", *header("Layer / swap", "Arm versus clean", "Δ E[z]", "Δ None margin", "Δ Abstention (pp)")]
        for layer, details in d["layers"].items():
            n_heads = len(details["eligible_heads"]["rank4_HX"])
            for view, direction in details["directions"].items():
                label = f"L{layer}, {'S→T' if view == 'T' else 'T→S'} ({n_heads} heads)"
                for name in ("swap", "clamp_HX", "replay_HX", "clamp_random_mean"):
                    vals = direction["delta_vs_clean"][name]
                    lines.append(row(label, edit_label(name), *(display(vals[k], 3 if k != "abstention_pct" else 2) for k in metrics)))
        lines += ["", *header("Layer / swap", "Ratio %", "E[z]", "None margin", "Abstention")]
        for layer, details in d["layers"].items():
            for view, direction in details["directions"].items():
                label = f"L{layer} {'S→T' if view == 'T' else 'T→S'}"
                for key, label_ratio in (("percent_of_swap_blocked", "H_X blocked"),
                                         ("percent_of_swap_reproduced_by_replay", "H_X rescued"),
                                         ("percent_blocked_random_mean", "Random blocked")):
                    lines.append(row(label, label_ratio, *(display(direction[key][k]) for k in metrics)))
        lines.append("")
    lines += ["## Hardware and provenance", "", *header("Workload", "Physical GPU", "Peak whole-device MiB")]
    for model, payload in s["models"].items():
        for run in payload["metadata"]["generation"]:
            lines.append(row(model + " " + ", ".join(run["tasks"]), run["gpu"], run["sampled_peak_device_mib"]))
    for gpu, peak in s["judge"]["sampled_peak_device_mib"].items():
        lines.append(row("Local Torchcast judging", gpu, peak))
    lines += ["", "The structured results record the frozen artifact SHA-256 hashes, intervention head IDs, "
              "cohort and donor IDs, per-seed effects, and full bootstrap intervals. Per-item generation "
              "checkpoints and the exact local judge decisions are stored alongside the report."]
    target = OUT / "REPORT.md"
    pending = OUT / ".REPORT.md.tmp"
    pending.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pending.replace(target)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_torchcast_cli":
        torchcast_cli()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("judge", "summarize", "all"), default="all", nargs="?")
    args = parser.parse_args()
    cache_environment()
    if args.stage in ("judge", "all"):
        judge()
    if args.stage in ("summarize", "all"):
        summarize()


if __name__ == "__main__":
    main()
