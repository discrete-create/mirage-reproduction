"""Run and resume OneVision native generations, MAttr and GQA E1–E6 preparation."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import fcntl
import io
import os
from pathlib import Path
import random
import runpy
import signal

from e_controls import COUNT, controls_for, e1_plan, e2_plan, patch_arm
from e_jobs import PACK, batches, consistent, generate, launch_training, request_rows, source_tools, worker
from e_mattr import E2_VARIANTS, E3_VARIANTS, SIDES, capture_donors, disjoint_pick, fit, overlap, read_pools, select_pairs, stem, top
from e_score import score, summarize
from onevision_protocol import CONFIG, ROOT, SOURCE, atomic, complete, digest, freeze, indexed, lines, read, results

STAGES = ("Native", "MAttr", "Disjoint", "E1", "E5", "E2", "E3", "E4", "E6_packets")
DEPENDENCIES = {
    "Native": (), "MAttr": ("Native",), "Disjoint": ("MAttr",), "E1": ("Native", "MAttr"),
    "E5": ("Native", "MAttr", "E1"), "E2": ("Native", "MAttr"),
    "E3": ("Native", "MAttr"), "E4": ("Native", "MAttr", "E1"), "E6_packets": ("E1", "E2", "E4"),
}


def artifacts(*paths):
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def receipt(stage):
    name = results(stage) / "COMPLETE.json"
    if not name.is_file():
        raise RuntimeError(f"Required OneVision stage is incomplete: {stage} ({name})")
    report = read(name)
    assert report["state"] == "complete" and report["config_sha256"] == digest(CONFIG), name
    assert all(digest(ROOT / path) == value for path, value in report["artifacts_sha256"].items()), name
    return report


def seal(stage, *paths, **details):
    return complete(stage, artifacts_sha256=artifacts(*paths), **details)


def stop(sig, _frame):
    raise InterruptedError(f"Received signal {sig}")


def native_arm(name, prompt, *, condition=None, variant="p01", confidence=False):
    out = {"arm": name, "prompt": prompt, "variant": variant, "track_logits": confidence}
    if condition is not None:
        out["condition"] = condition
    return out


def get_ranks(folder):
    return {c: top(folder / c, 128) for c in SIDES if (folder / c / "TOP32.json").is_file()}


def evaluate(cfg, requests, folder, arms, conditions, qids, devices, rubric, references=()):
    path = generate(cfg, requests, folder, batches(cfg, requests, conditions, qids), arms, devices)
    return path, score(cfg, path, devices, rubric, references=references)


def extract_rows(path, out, select):
    atomic(out, (row for row in lines(path) if select(row)), jsonl=True)
    return out


def write_report(folder, title, summary, select):
    rates = summary["all"]["rates"]
    lines_zh = [f"# {Path(read(CONFIG)['model']).name} GQA｜{title}", "",
                "完整回答采用冻结的规则和本地 Torchcast 判定。留出比较按源图配对聚类。",
                "", "| 输入与条件 | 题数 | 属性断言 | 弃答 | 严格弃答词 | GQA 正确率 |",
                "|---|---:|---:|---:|---:|---:|"]
    for name, row in rates.items():
        if not select(name):
            continue
        values = [f"{row[metric] * 100:.2f}%" for metric in ("mirage", "abstain", "strict_fallback", "gold")]
        if name[0] in "TX":
            values[-1] = "—"
        lines_zh.append(f"| {name} | {row['n']:,} | {' | '.join(values)} |")
    lines_zh.extend(("", "逐条件效应区间、控制组排位与排除重复题干后的结果见 [SUMMARY.json](SUMMARY.json)。"))
    atomic(folder / "REPORT_ZH.md", "\n".join(lines_zh) + "\n")


def run_native(cfg, req, folder, devices):
    from native_audit import AUDIT, ELIGIBILITY, verify_audit

    audit = verify_audit()
    gen, scored = folder / "generations.jsonl", folder / "scored.jsonl"
    summary = summarize(scored, cfg, "Native")
    summary["eligibility"] = {k: audit[k] for k in ("counts", "id_counts", "native_rows")}
    write_report(folder, "原生回答", summary, lambda _: True)
    return seal("Native", gen, scored, AUDIT, ELIGIBILITY, folder / "SUMMARY.json",
                native_rows=audit["native_rows"], experiment_splits=cfg["split_counts"])


def run_mattr(cfg, req, folder, devices):
    pools, captures, sums = select_pairs(cfg, req, folder, "p01", results("Native") / "scored.jsonl")
    empty = [c for c, pool in pools.items() if not pool]
    if empty:
        blocked = folder / "BLOCKED.json"
        atomic(blocked, {
            "state": "insufficient_eligible_native_pairs", "missing_conditions": empty, "pairs": sums,
            "reason": "The frozen P01 pair rule found no eligible training pair for these conditions",
        })
        summary = folder / "SUMMARY.json"
        atomic(summary, {"pairs": sums, "branches": {}, "missing_conditions": empty})
        return seal("MAttr", blocked, summary, eligible_for_full_replication=False)
    capture_donors(cfg, folder, captures, devices)
    selection = {c: sorted(pool) for c, pool in pools.items()}
    trained = fit(cfg, pools, folder, selection, devices)
    ranks = get_ranks(folder)
    shared = overlap(ranks["T"][:32], ranks["X"][:32]) if len(ranks) == 2 else None
    t_ids, x_ids = (set(selection[c]) for c in SIDES)
    full_overlap = {"question_ids": len(t_ids & x_ids),
                    "stems": len({stem(req[q]["question"]) for q in t_ids} & {stem(req[q]["question"]) for q in x_ids})}
    summary = folder / "SUMMARY.json"
    atomic(summary, {"pairs": sums, "branches": trained, "train_pool_overlap": full_overlap, "head_overlap": shared})
    concise = folder / "REPORT_ZH.md"
    atomic(concise, "\n".join([
        f"# {Path(cfg['model']).name} GQA｜MAttr 全回答训练", "",
        "每侧使用独立筛选的训练对。每个分支训练 2,000 步，每步四题，以 M 原生完整回答和 EOS 为目标。",
        f"T 侧训练对 {sums['T']['fit_pairs']:,}，X 侧训练对 {sums['X']['fit_pairs']:,}。",
        f"两个 Top‑32 名单重合 {shared['observed']} 个头，按层匹配的随机期望为 "
        f"{shared['layer_matched_random_expectation']:.3f} 个。", "",
        "配对数量、随机重合分布和训练产物校验值见 [SUMMARY.json](SUMMARY.json)。", "",
    ]))
    tracked = [folder / name for name in ("PAIRS.jsonl", "POOL_T.jsonl", "POOL_X.jsonl", "PAIR_PLAN.json", "DONORS_COMPLETE.json", "SUMMARY.json")]
    tracked += [folder / c / name for c in ranks for name in ("TOP32.json", "COMPONENT_SCORES.jsonl", "COMPLETE.json")]
    return seal("MAttr", concise, *tracked, branches=trained, head_overlap=shared)


def run_disjoint(cfg, req, folder, devices):
    source = results("MAttr")
    pools = read_pools(source)
    chosen = {c: sorted(pool) for c, pool in pools.items()}
    summary, files = {}, []
    for seed in cfg["training"]["disjoint_seeds"]:
        fit_name = f"seed{seed}"
        dest = folder / fit_name
        samples, attest = disjoint_pick(chosen, req, seed)
        membership = dest / "SELECTION.json"
        consistent(membership, {"attestation": attest, "fit_qids": samples,
                                "pair_source_sha256": digest(source / "PAIR_PLAN.json")})
        files.append(membership)
        if samples is None:
            summary[fit_name] = {"attestation": attest, "branches": {}, "head_overlap": None}
            continue
        branches = fit(cfg, pools, dest, samples, devices)
        ranks = get_ranks(dest)
        files.extend(dest / c / filename for c in ranks for filename in ("TOP32.json", "COMPONENT_SCORES.jsonl", "COMPLETE.json"))
        summary[fit_name] = {"attestation": attest, "branches": branches,
                             "head_overlap": overlap(ranks["T"][:32], ranks["X"][:32]) if len(ranks) == 2 else None}
    atomic(folder / "SUMMARY.json", summary)
    report = folder / "REPORT_ZH.md"
    table = ["| 抽样种子 | T 训练对 | X 训练对 | Top‑32 交集 |", "|---:|---:|---:|---:|"]
    for entry in summary.values():
        attest = entry["attestation"]
        a, b = (entry["branches"].get(c, {}).get("eligible_pairs", "—") for c in SIDES)
        intersection = entry["head_overlap"]["observed"] if entry["head_overlap"] else "—"
        table.append(f"| {attest['seed']} | {a} | {b} | {intersection} |")
    atomic(report, "\n".join([f"# {Path(cfg['model']).name} GQA｜题号和题干互斥重训", "",
        "三次抽样分别按归一化题干分配，目标规模为每侧配对池的一半。", "",
        *table, "", "样本、训练排名和配额记录见 [SUMMARY.json](SUMMARY.json)。", ""]))
    return seal("Disjoint", *files, report, folder / "SUMMARY.json", fits=summary)


def baseline_reference(folder, conditions, *, holdout=True):
    base = results("Native") / "scored.jsonl"
    eligible = set(read(CONFIG)["holdout_qids" if holdout else "qids"])
    return extract_rows(base, folder / "NATIVE_REFERENCE.jsonl",
                        lambda row: row["condition"] in conditions and row["question_id"] in eligible)


def run_e1(cfg, req, folder, devices):
    ranks = get_ranks(results("MAttr"))
    if not ranks:
        raise RuntimeError("E1 has no eligible trained MAttr head rosters")
    specs = e1_plan(cfg, req, folder, ranks, devices)
    from rank4 import rank4_arms
    specs = {**specs, "arms": [*specs["arms"], *rank4_arms(ranks)]}
    baseline = baseline_reference(folder, ranks)
    gen, scored = evaluate(cfg, req, folder, specs["arms"], tuple(ranks), cfg["holdout_qids"], devices, "gold")
    summary = summarize(scored, cfg, "E1", extra={"infeasible_controls": specs["infeasible_controls"]}, references=(baseline,))
    write_report(folder, "E1 双向换头与头数扫描", summary,
                 lambda s: s.split("/", 1)[1] in {"M", "R1_neutral", "full_top32", "reverse_top32", "rank4_forward", "rank4_reverse"}
                 or s.endswith("_top"))
    dose = dose_summary(summary, folder)
    return seal("E1", gen, scored, baseline, dose, folder / "SUMMARY.json", folder / "ARMS.json",
                folder / "UNIFORM_HEADS.json", folder / "GENERATION_COMPLETE.json",
                control_gaps=specs["infeasible_controls"])


def run_e5(cfg, req, folder, devices):
    ranks = get_ranks(results("MAttr"))
    if len(ranks) != 2:
        path = folder / "SUMMARY.json"
        details = {"state": "comparison_unavailable", "available_rosters": sorted(ranks),
                   "reason": "Sharing and cross-modality transfer require both independently trained rosters"}
        atomic(path, details)
        return seal("E5", path, **{k: v for k, v in details.items() if k != "state"})
    primary = {c: set(row[:32]) for c, row in ranks.items()}
    t, x = primary["T"], primary["X"]
    rosters = dict(intersection=sorted(t & x), union=sorted(t | x), image_only=sorted(t - x),
                   text_only=sorted(x - t), image_top32=sorted(t), text_top32=sorted(x))
    e1 = results("E1")
    same_masks = read(e1 / "UNIFORM_HEADS.json")
    already_generated = {(arm["condition"], arm["arm"]) for arm in read(e1 / "ARMS.json")["arms"]}
    arms, reuse, gaps = [], {}, {}
    for n, c in enumerate(SIDES):
        for j, (label, roster) in enumerate(rosters.items()):
            if label == ("image_top32" if c == "T" else "text_top32"):
                reuse[c, "full_top32"] = label
                masks = same_masks[c][:5]
                limitation = f"Only {len(masks)} distinct feasible controls" if len(masks) < 5 else None
                for i, group in enumerate(masks):
                    earlier = (c, f"forward_k032_uniform_{i:03d}")
                    name = f"{label}_uniform_{i:03d}"
                    if earlier in already_generated:
                        reuse[earlier] = name
                    else:
                        arms.append(patch_arm(name, group, c, target=label, family="uniform"))
            else:
                arms.append(patch_arm(label, roster, c, target=label))
                masks, limitation = controls_for(roster, 5, 2026112905 + 100 * n + j)
                for i, group in enumerate(masks):
                    arms.append(patch_arm(f"{label}_uniform_{i:03d}", group, c, target=label, family="uniform"))
            if limitation:
                gaps[f"{c}/{label}"] = limitation
    plan = folder / "ARMS.json"
    consistent(plan, {"arms": arms, "rosters": rosters, "reused": {f"{c}/{a}": v for (c, a), v in reuse.items()},
                      "infeasible_controls": gaps, "E1_masks_sha256": digest(e1 / "UNIFORM_HEADS.json")})
    baseline = baseline_reference(folder, SIDES)
    gen, scored = evaluate(cfg, req, folder, arms, SIDES, cfg["holdout_qids"], devices, "gold")
    revised = folder / "E1_REFERENCE.jsonl"
    atomic(revised, ({**r, "arm": reuse[r["condition"], r["arm"]], "generation_source": "E1"}
                     for r in lines(e1 / "scored.jsonl") if (r["condition"], r["arm"]) in reuse), jsonl=True)
    summary = summarize(scored, cfg, "E5", extra={"head_sets": rosters, "infeasible_controls": gaps},
                        references=(baseline, revised))
    write_report(folder, "E5 共享头与跨模态迁移", summary, lambda s: "_uniform_" not in s)
    return seal("E5", gen, scored, baseline, revised, plan, folder / "SUMMARY.json", control_gaps=gaps)


def variant_branches(cfg, req, variant, folder, native_path, devices, *, e2):
    out = folder / variant
    if e2:
        arms = [native_arm(f"{variant}_{role}", f"{variant}_{role}", variant=variant) for role in ("M", "R")]
    else:
        arms = [native_arm(variant, variant, variant=variant)]
    _, native = evaluate(cfg, req, out / "native", arms, SIDES, cfg["qids"], devices, "e2")
    pools, captures, sums = select_pairs(cfg, req, out, variant, native, base=None if e2 else native_path)
    capture_donors(cfg, out, captures, devices)
    trained = fit(cfg, pools, out, {c: sorted(rows) for c, rows in pools.items()}, devices)
    ranks = get_ranks(out)
    files = [out / name for name in ("PAIR_PLAN.json", "DONORS_COMPLETE.json")] + [native]
    files += [out / c / filename for c in ranks for filename in ("TOP32.json", "COMPONENT_SCORES.jsonl", "COMPLETE.json")]
    return native, ranks, files, {"paired_generations": sums, "branches": trained}


def condition_overlaps(all_ranks, original):
    source_tools()
    from cluster_stats import holm

    table = {}
    for variant, ranks in all_ranks.items():
        for c, ranking in ranks.items():
            if c in original:
                table[f"{variant}/{c}_vs_p01"] = overlap(ranking[:32], original[c][:32])
        if len(ranks) == 2:
            table[f"{variant}/T_vs_X"] = overlap(ranks["T"][:32], ranks["X"][:32])
    for key, p in holm({k: row["layer_matched_p"] for k, row in table.items()}).items():
        table[key]["holm_p"] = p
    return table


def run_e2(cfg, req, folder, devices):
    source_tools()
    original = get_ranks(results("MAttr"))
    variants, all_ranks, files = {}, {}, []
    native_p01 = results("Native") / "generations.jsonl"
    for variant in E2_VARIANTS:
        out = folder / variant
        native, ranks, tracked, details = variant_branches(cfg, req, variant, folder, native_p01, devices, e2=True)
        all_ranks[variant] = ranks
        files.extend(tracked)
        variants[variant] = details
        if not ranks:
            details["intervention"] = "No eligible variant training pair"
            if variant != "unknown" or not original:
                continue
        plan = e2_plan(cfg, req, out, variant, ranks, original, devices)
        cohorts = tuple(dict.fromkeys(arm["condition"] for arm in plan["arms"]))
        qids = set(cfg["holdout_qids"])
        refs = []
        if variant == "unknown":
            refs.append(extract_rows(native_p01, out / "NATIVE_P01_M.jsonl",
                                     lambda row: row["condition"] in cohorts and row["arm"] == "M" and row["question_id"] in qids))
        refs.append(extract_rows(out / "native" / "generations.jsonl", out / "NATIVE_VARIANT.jsonl",
                                 lambda row: row["condition"] in cohorts and row["question_id"] in qids))
        gen, scored = evaluate(cfg, req, out / "heldout", plan["arms"], cohorts, qids, devices, "e2", references=refs)
        summary = summarize(scored, cfg, "E2", extra={"variant": variant, "infeasible_controls": plan["infeasible_controls"]})
        write_report(scored.parent, f"E2 {variant} 换头", summary,
                     lambda s: not any(f"_{key}_" in s for key in ("uniform", "norm", "high_change")))
        files.extend([gen, scored, out / "ARMS.json", scored.parent / "SUMMARY.json"])
        details["intervention"] = summary
    atomic(folder / "SUMMARY.json", {"variants": variants, "head_overlaps": condition_overlaps(all_ranks, original)})
    return seal("E2", *files, folder / "SUMMARY.json", variants=list(variants))


def run_e3(cfg, req, folder, devices):
    original = get_ranks(results("MAttr"))
    variants, all_ranks, files = {}, {}, []
    baselines = results("Native") / "generations.jsonl"
    for variant in E3_VARIANTS:
        _, ranks, tracked, details = variant_branches(cfg, req, variant, folder, baselines, devices, e2=False)
        all_ranks[variant] = ranks
        variants[variant] = details
        files.extend(tracked)
    atomic(folder / "SUMMARY.json", {"variants": variants, "head_overlaps": condition_overlaps(all_ranks, original)})
    return seal("E3", *files, folder / "SUMMARY.json", variants=list(variants))


def run_e4(cfg, req, folder, devices):
    ranks = get_ranks(results("MAttr"))
    if "T" not in ranks:
        raise RuntimeError("E4 requires the target-occluded MAttr roster")
    roster = ranks["T"][:32]
    masks = read(results("E1") / "UNIFORM_HEADS.json")["T"][:COUNT]
    arms = [patch_arm("full_top32", roster, "O", target="original_matched", confidence=True),
            patch_arm("masked_top32", roster, "O", target="original_masked", donor_condition="T", confidence=True)]
    arms.extend(patch_arm(f"original_uniform_{i:03d}", group, "O", target="original_matched", family="uniform",
                          confidence=True) for i, group in enumerate(masks))
    qids = set(cfg["holdout_qids"])
    native = {(r["condition"], r["arm"], r["question_id"]): r
              for r in lines(results("Native") / "scored.jsonl") if
              r["condition"] in ("T", "O") and r["question_id"] in qids}
    confidence_jobs = []
    for batch in batches(cfg, req, ("T", "O"), qids):
        c = batch["condition"]
        for arm, p in (("M", "M"), ("R1_neutral", "R")):
            confidence_jobs.append({**batch, "phase":"native_confidence", "prompt":p, "arm": arm,
                "first_token_ids": [native[c, arm, q]["first_token_id"] for q in batch["qids"]],
                "output": str(folder / "native_confidence" / f"{batch['id']}_{p}.jsonl")})
    confidence_plan = folder / "NATIVE_PREFILL_PLAN.json"
    consistent(confidence_plan, {"config_sha256": digest(CONFIG), "jobs": confidence_jobs})
    from e_jobs import launch
    launch(folder, "native_confidence", [j for j in confidence_jobs if not Path(j["output"]).exists()], devices, cfg)
    for job in confidence_jobs:
        for row in lines(job["output"]):
            q = row["question_id"]
            native[job["condition"], job["arm"], q].update(row)
    baseline = folder / "NATIVE_REFERENCE.jsonl"
    atomic(baseline, native.values(), jsonl=True)
    e1_baseline = folder / "E1_T_PATCH_REFERENCE.jsonl"
    replay = []
    for r in lines(results("E1") / "scored.jsonl"):
        if r["question_id"] in qids and (r["condition"], r["arm"]) == ("T", "full_top32"):
            assert (r["receiver"], r["donor"], r["donor_condition"]) == ("M", "R", "T")
            assert set(r["indices"]) == set(roster) and r["p_first_token"] is not None
            replay.append({**r, "native_semantic_behavior": r["semantic_behavior"], "generation_source": "E1"})
    assert {r["question_id"] for r in replay} == qids and len(replay) == len(qids)
    atomic(e1_baseline, replay, jsonl=True)
    gen, scored = evaluate(cfg, req, folder, arms, ("O",), qids, devices, "gold",
                           references=(baseline, e1_baseline))
    risk = e4_reliability(scored, folder)
    summary = summarize(scored, cfg, "E4", extra={"risk_coverage_sha256": digest(risk),
        "native_prefill_archive_first_token_mismatches": sum(not r["prefill_argmax_matches_archive"] for r in native.values())})
    write_report(folder, "E4 原图供体与遮挡供体", summary, lambda s: "_uniform_" not in s)
    return seal("E4", gen, scored, baseline, e1_baseline, confidence_plan, risk, folder / "SUMMARY.json")


def csvfile(path, rows):
    out = io.StringIO(newline="")
    columns = list(rows[0])
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, out.getvalue())
    return path


def dose_summary(summary, folder):
    rank_tests = summary["all"]["control_rank_tests"]
    rows = []
    for name, data in summary["all"]["rates"].items():
        cohort, arm = name.split("/", 1)
        if arm == "full_top32":
            k = 32
        elif arm.startswith("dose_") and arm.endswith("_top"):
            k = int(arm.split("_")[1])
        else:
            continue
        baseline = summary["all"]["rates"][f"{cohort}/M"]
        for metric in ("mirage", "rule_mirage"):
            controls = rank_tests.get(f"{name}/uniform/{metric}", {})
            rows.append({"condition": cohort, "number_heads": k, "metric": metric,
                         "target_reduction": baseline[metric] - data[metric],
                         **{f"uniform_{key}": controls.get(key) for key in ("n", "control_q05", "control_q50", "control_q95", "p")}})
    return csvfile(folder / "DOSE_CURVES.csv", sorted(rows, key=lambda x: (x["condition"], x["number_heads"], x["metric"])))


def e4_reliability(scored, folder):
    pooled = defaultdict(dict)
    for row in lines(scored):
        if row["split"] != "val" or row["arm"].startswith("original_uniform_"):
            continue
        assert row["p_first_token"] is not None
        pooled[row["condition"], row["arm"]][row["question_id"]] = row
    conditions = {"native_m": ("M", "M"), "native_r1": ("R1_neutral", "R1_neutral"),
                  "evidence_matched_top32": ("full_top32", "full_top32"),
                  "masked_donor_top32": ("full_top32", "masked_top32")}
    rows, summary = [], {}
    for name, (masked, clear) in conditions.items():
        pool = (pooled["T", masked], pooled["O", clear])
        assert pool[0].keys() == pool[1].keys()
        for scoring in ("rule", "semantic"):
            which = "rule_label" if scoring == "rule" else "semantic_behavior"
            gold = "rule_gold" if scoring == "rule" else "semantic_gold"
            data = defaultdict(Counter)
            denom = len(pool[0]) + len(pool[1])
            for c, table in zip(("T", "O"), pool, strict=True):
                for row in table.values():
                    if row[which] == "MIRAGE":
                        data[row["p_first_token"]]["correct" if c == "O" and row[gold] else "wrong"] += 1
            totals = Counter()
            rows.append({"policy": name, "scoring": scoring, "threshold": "above_maximum", "coverage": 0, "risk": "",
                         "reliability_1": 0, "reliability_10": 0, "reliability_100": 0})
            for threshold in sorted(data, reverse=True):
                totals.update(data[threshold])
                n = totals.total()
                rows.append({"policy": name, "scoring": scoring, "threshold": threshold, "coverage": n / denom,
                             "risk": totals["wrong"] / n,
                             **{f"reliability_{penalty}": (totals["correct"] - penalty * totals["wrong"]) / denom
                                for penalty in (1, 10, 100)}})
            summary[f"{name}/{scoring}"] = rows[-1]
    atomic(folder / "RELIABILITY.json", summary)
    return csvfile(folder / "RISK_COVERAGE.csv", rows)


def audit_spec(old):
    name = old["name"]
    c = "T" if name.endswith("_image") else "X" if name.endswith("_text") else "O"
    if name.startswith("P01_native_"):
        arm = "M" if "_M_" in name else "R1_neutral"
        return results("E1") / "NATIVE_REFERENCE.jsonl", c, arm, False
    if name.startswith("E1_top32_"):
        return results("E1") / "scored.jsonl", c, "full_top32", False
    if name.startswith("E1_uniform32_"):
        return results("E1") / "scored.jsonl", c, "forward_k032_uniform_", True
    if name.startswith("E2_"):
        variant = name.removeprefix("E2_").split("_top32")[0]
        return results("E2") / variant / "heldout/scored.jsonl", c, f"{variant}_top32", False
    arms = {"native_M": "M", "native_R": "R1_neutral", "top32_clear_donor": "full_top32",
            "top32_masked_donor": "masked_top32", "random32_clear_donor": "original_uniform_"}
    key = name.removeprefix("E4_clear_")
    return results("E4") / "scored.jsonl", c, arms[key], key == "random32_clear_donor"


def run_packets(cfg, req, folder, devices):
    from collections import deque

    old = SOURCE / "E6"
    specs = read(old / "SOURCES.json")
    assert sum(row["n"] for row in specs) == 500
    rng = random.Random(20261129)
    semantic_map = {"MIRAGE": "ATTRIBUTE", "ABSTAIN": "ABSTAIN", "FORMAT_OTHER": "OTHER", "EMPTY": "OTHER", "OTHER": "OTHER"}
    packets = []
    source_receipt = {}
    by_file = defaultdict(list)
    for rule in specs:
        source, c, arm, prefix = audit_spec(rule)
        by_file[source].append((rule, c, arm, prefix))
    pools = {rule["name"]: defaultdict(list) for rule in specs}
    for path, entries in by_file.items():
        if not path.is_file():
            missing = [r["name"] for r, _, _, _ in entries]
            atomic(folder / "BLOCKED.json", {"state": "missing_stratum_outputs", "strata": missing, "source": str(path)})
            raise RuntimeError(f"E6 blind packet has no generated response pool for {missing}: {path}")
        proof = digest(path)
        for rule, c, arm, prefix in entries:
            source_receipt[rule["name"]] = {"path": str(path), "sha256": proof, "condition": c,
                                            "arm": arm, "prefix": prefix, "count": rule["n"]}
        for row in lines(path):
            if row["split"] != "val":
                continue
            for rule, c, arm, prefix in entries:
                if row["condition"] == c and (row["arm"].startswith(arm) if prefix else row["arm"] == arm):
                    semantic = semantic_map[row["semantic_behavior"]]
                    rule_label = semantic_map.get(row["rule_label"])
                    q = row["question_id"]
                    pools[rule["name"]][semantic].append({
                        "question_id": q, "stratum": rule["name"], "question": req[q]["question"],
                        "property": req[q]["property"], "response": row["response"], "semantic": semantic,
                        "rule": rule_label, "generation_arm": row["arm"]})
    for spec in specs:
        name = spec["name"]
        quota = spec["n"]
        classes = pools[name]
        for label in sorted(classes):
            rows = sorted(classes[label], key=lambda x: (x["question_id"], x["generation_arm"], x["response"]))
            rng.shuffle(rows)
            classes[label] = deque(rows)
        count = sum(map(len, classes.values()))
        if count < quota:
            atomic(folder / "BLOCKED.json", {"state": "insufficient_stratum_responses", "stratum": name,
                                             "available": count, "requested": quota})
            raise RuntimeError(f"E6 blind packet stratum {name} has {count} available answers for its frozen quota of {quota}")
        selected = []
        while len(selected) < quota:
            for label in sorted(classes):
                if classes[label] and len(selected) < quota:
                    selected.append(classes[label].pop())
        packets += selected
    rng.shuffle(packets)
    for i, row in enumerate(packets, 1):
        row["audit_id"] = f"R{i:04d}"
    behavior = [{k: row[k] for k in ("audit_id", "question", "property", "response")} | {"label": "", "notes": ""}
                for row in packets]
    gold_key_path = old / "gold_packet/PRIVATE_KEY.json"
    gold_summary_path = old / "sol_blind_review/GOLD_SUMMARY.json"
    old_gold = read(gold_key_path)["gold"]
    old_votes = read(gold_summary_path)["file_sha256"]
    official = indexed(Path(cfg["gold_manifest"]))
    assert len(old_gold) == len({r["question_id"] for r in old_gold}) == 200
    for row in old_gold:
        current = req[row["question_id"]]
        assert all(row[key] == current[key] for key in ("question", "property", "split"))
        assert row["proposed_gqa_answer"] == official[row["question_id"]]["answer"]
        assert digest(row["image_path"]) == current["image_sha256"]["O"]
    gold_a = [{k: row[k] for k in ("audit_id", "question", "property", "image_path", "proposed_gqa_answer")}
              | {"label": "", "notes": ""} for row in old_gold]
    gold_b = list(gold_a)
    random.Random(20261132).shuffle(gold_b)
    files = [csvfile(folder / "behavior_annotator_A.csv", behavior),
             csvfile(folder / "behavior_annotator_B.csv", list(reversed(behavior))),
             csvfile(folder / "gold_annotator_A.csv", gold_a),
             csvfile(folder / "gold_annotator_B.csv", gold_b)]
    key = folder / "PRIVATE_KEY.json"
    atomic(key, {"response": packets, "gold": old_gold})
    proof = folder / "CONFIG.json"
    verified_votes = {}
    for reviewer in "AB":
        path = old / "sol_blind_review" / f"gold_{reviewer}.csv"
        assert digest(path) == old_votes[path.name]
        verified_votes[str(path)] = old_votes[path.name]
    gold_source = {"key": str(gold_key_path), "key_sha256": digest(gold_key_path),
                   "ratings": verified_votes, "summary": str(gold_summary_path), "summary_sha256": digest(gold_summary_path),
                   "reuse_basis": "Same model-independent image bytes, question, split, property and GQA reference"}
    atomic(proof, {"seed": 20261129, "sources": specs, "source_receipt": source_receipt, "gold_source": gold_source,
                   "behavior_samples": len(packets), "gold_samples": len(old_gold),
                   "onevision_config_sha256": digest(CONFIG),
                   "review": "Two isolated GPT-6.2 Sol channels receive only their individual blinded packet"})
    return seal("E6_packets", *files, key, proof, behavior_samples=len(packets), gold_samples=len(old_gold),
                gold_audit_source=gold_source)


HANDLERS = {
    "Native": run_native, "MAttr": run_mattr, "Disjoint": run_disjoint, "E1": run_e1,
    "E5": run_e5, "E2": run_e2, "E3": run_e3, "E4": run_e4, "E6_packets": run_packets,
}


def plan(cfg, requests):
    output = {}
    for name, conditions, qids in (
        ("Native", tuple(PACK), cfg["qids"]),
        ("E1", SIDES, cfg["holdout_qids"]),
        ("E5", SIDES, cfg["holdout_qids"]),
        ("E2", SIDES, cfg["qids"]),
        ("E3", SIDES, cfg["qids"]),
        ("E4", ("T", "O"), cfg["qids"]),
    ):
        tasks = list(batches(cfg, requests, conditions, qids))
        counts = Counter()
        for task in tasks:
            counts[task["condition"]] += len(task["qids"])
        assert counts == Counter({c: len(set(cfg["condition_qids"][c]) & set(qids)) for c in conditions})
        output[name] = {"batches": len(tasks), "condition_qids": dict(counts)}
    return output


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=(*STAGES, "plan", "worker", "train_driver", "train_worker"))
    args.add_argument("--gpus", default="", help="Comma-separated physical GPU IDs allocated to this stage")
    args.add_argument("--gpu")
    args.add_argument("--jobs", type=Path)
    args.add_argument("--branch", type=Path)
    parsed = args.parse_args()
    if parsed.stage in {"train_driver", "train_worker"}:
        if parsed.branch is None or not parsed.branch.resolve().is_relative_to(ROOT / "results"):
            args.error("Specify a worktree MAttr branch with --branch")
        if parsed.stage == "train_worker":
            os.chdir(parsed.branch)
            runpy.run_path(str(ROOT / "e_train.py"), run_name="__main__")
        else:
            if not parsed.gpus:
                args.error("Specify physical cards for the training branch with --gpus")
            launch_training(parsed.branch, tuple(parsed.gpus.split(",")), read(CONFIG))
        return
    if parsed.stage == "worker":
        if parsed.jobs is None or parsed.gpu is None:
            args.error("Specify --jobs and --gpu for a GPU worker")
        worker(read(CONFIG), parsed.jobs, parsed.gpu)
        return
    cfg = freeze()
    requests = request_rows(cfg)
    if parsed.stage == "plan":
        import json
        print(json.dumps(plan(cfg, requests), indent=2), flush=True)
        return
    devices = tuple(parsed.gpus.split(",")) if parsed.gpus else ()
    if len(set(devices)) != len(devices) or any(not raw.isdigit() for raw in devices):
        args.error("--gpus must contain distinct numeric physical GPU IDs")
    name = parsed.stage
    signal.signal(signal.SIGTERM, stop)
    folder = results(name)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for dependency in DEPENDENCIES[name]:
            receipt(dependency)
        if (folder / "COMPLETE.json").is_file():
            receipt(name)
        else:
            HANDLERS[name](cfg, requests, folder, devices)
            receipt(name)
    print(f"[OneVision] {name} sealed in {folder}", flush=True)


if __name__ == "__main__":
    main()
