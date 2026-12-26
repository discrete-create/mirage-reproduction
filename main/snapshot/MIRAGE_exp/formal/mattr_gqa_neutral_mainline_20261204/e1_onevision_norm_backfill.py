"""Search for OneVision's missing T-forward E1 norm controls on frozen train IDs."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
from itertools import zip_longest
import json
from math import isfinite, sqrt
from pathlib import Path
import signal
import sys


WORKSPACE = Path(__file__).resolve().parents[1] / "mattr_onevision_gqa_pairs_neutral_20261201_mainline_20261204"
STAGE = "E1OneVisionNormBackfill"
PANEL = ("T", "forward")
WAVES = (10, 11)
WAVE_LIMIT = 640
CONFIRM_PER_WAVE = 132
SEED_COUNT = 8
REQUIRED = 5
TOLERANCE = 0.05


def mask(indices):
    return tuple(sorted(indices))


def archived_search(folder, specs, screen, target):
    from onevision_protocol import digest, read

    seen = {mask(a["indices"]) for a in specs["arms"]}
    source_files = [folder / f"WAVE{wave}_screen_JOBS.json" for wave in range(3)]
    screened = {}
    for plan in list(source_files):
        wave = {}
        for job in read(plan)["jobs"]:
            seen.update(mask(row["indices"]) for row in job["candidates"])
            if (job["condition"], job["direction"]) != PANEL:
                continue
            path = Path(job["output"])
            result = read(path)
            source_files.append(path)
            assert result["qids"] == job["qids"] and job["target"] == target
            assert set(result["group_sq_sums"]) == {row["id"] for row in job["candidates"]}
            for row in job["candidates"]:
                m = mask(row["indices"])
                totals = wave.setdefault(m, {"qids": set(), "target": 0., "group": 0.})
                assert totals["qids"].isdisjoint(job["qids"])
                totals["qids"].update(job["qids"])
                totals["target"] += result["target_sq_sum"]
                totals["group"] += result["group_sq_sums"][row["id"]]
        assert len(wave) == WAVE_LIMIT and not screened.keys() & wave.keys()
        for m, totals in wave.items():
            assert totals["qids"] == set(screen) and totals["target"] > 0
            screened[m] = sqrt(totals["group"] / totals["target"])
    return seen, screened, {str(p): digest(p) for p in source_files}


def energy_maximum(energy, quotas, pools):
    return mask(h for layer, pool in pools.items()
                for h in sorted(pool, key=lambda h: (-energy[h], h))[:quotas[layer]])


def candidate_wave(wave, seeds, energy, head_count, pools, excluded):
    def strength(indices):
        return sum(energy[h] for h in indices)

    available = set()
    proposal = []

    def add(group):
        if group not in excluded and group not in available:
            proposal.append(group)
            available.add(group)

    neighborhoods = []
    for seed in dict.fromkeys(seeds):
        add(seed)
        members = set(seed)
        neighbors = [mask((members - {old}) | {new}) for old in seed
                     for new in pools[old // head_count] if new not in members]
        neighbors = [group for group in neighbors if group not in excluded]
        neighborhoods.append(sorted(neighbors, key=lambda group: (-strength(group), group)))
    for neighbors in zip_longest(*neighborhoods):
        for group in neighbors:
            if group is not None:
                add(group)
            if len(proposal) == WAVE_LIMIT:
                break
        if len(proposal) == WAVE_LIMIT:
            break

    return [{"id": f"backfill_w{wave:02d}_c{i:04d}", "indices": list(group),
             "native_rms": sqrt(strength(group))} for i, group in enumerate(proposal)]


def closest(screened):
    return sorted(screened, key=lambda group: (abs(screened[group] - 1), group))[:SEED_COUNT]


def verify_roster(indices, target, quotas, heads):
    assert len(indices) == len(set(indices)) == 32
    assert set(indices).isdisjoint(target)
    assert Counter(h // heads for h in indices) == quotas


def report(folder, archive, screened, confirmed, arms, raw_paths, holdout):
    from onevision_protocol import atomic, lines

    receipt_files = []
    stats = {}
    if raw_paths:
        raw, scored = raw_paths
        expected = {a["arm"]: a for a in arms}
        for path in raw_paths:
            observed = {arm: set() for arm in expected}
            outcome = {arm: Counter() for arm in expected}
            for row in lines(path):
                arm, qid = row["arm"], row["question_id"]
                assert qid not in observed[arm] and row["condition"] == "T"
                assert row["receiver"] == "M" and row["donor"] == "R" and row["donor_condition"] == "T"
                assert mask(row["indices"]) == mask(expected[arm]["indices"])
                observed[arm].add(qid)
                if path == scored:
                    response = row["response"].strip()
                    eos = row["finish_reason"] == "eos"
                    outcome[arm]["mirage"] += row["semantic_label"] == "MIRAGE"
                    outcome[arm]["strict_none"] += eos and response == "None"
                    outcome[arm]["strict_none_casefold"] += eos and response.casefold() == "none"
            assert all(ids == set(holdout) for ids in observed.values())
        stats = {arm: {"n": len(holdout), **values} for arm, values in outcome.items()}
        receipt_files = [raw, scored, folder / "judging" / "COMPLETE.json"]

    qualified = [r for r in confirmed if abs(r["rms_ratio"] - 1) <= TOLERANCE]
    status = "complete" if len(arms) == REQUIRED else "insufficient_qualified_controls"
    best = confirmed[0]["rms_ratio"] if confirmed else None
    summary = folder / "SUMMARY.json"
    atomic(summary, {"protocol_status": status, "required": REQUIRED, "fulfilled": len(arms),
                     "missing": REQUIRED - len(arms), "tolerance": TOLERANCE,
                     "historical_candidates_screened": len(archive), "supplemental_candidates_screened": len(screened),
                     "supplemental_candidates_confirmed": len(confirmed), "qualified": len(qualified),
                     "closest_confirmation_rms_ratio": best, "generated_rows": len(arms) * len(holdout),
                     "holdout_questions": len(holdout), "holdout_by_arm": stats})
    doc = ["# OneVision｜E1 T 正向扰动范数匹配补充", "",
           f"历史 1,920 个候选之外，按同层替换追加筛选 {len(screened):,} 组，确认 {len(confirmed):,} 组。"
           "沿用原训练侧筛选题和确认题，计算实际写入范数之比。确认容差为 ±5%。", "",
           f"达到确认容差的名单有 {len(qualified)} 组，其中 {len(arms)} 组进入完整留出测试。"]
    if best is not None:
        doc.append(f"最接近目标的新增确认范数比为 {best:.5f}。")
    if status != "complete":
        doc.append(f"在本次有限搜索后，距离协议所需的五组仍缺 {REQUIRED - len(arms)} 组。")
    if stats:
        doc.extend(("", "| 名单 | 题数 | MIRAGE | 严格 None | 严格 None（忽略大小写） |",
                    "|---|---:|---:|---:|---:|"))
        for arm, values in stats.items():
            doc.append(f"| {arm} | {values['n']:,} | {values['mirage']/values['n']:.2%} | "
                       f"{values['strict_none']/values['n']:.2%} | {values['strict_none_casefold']/values['n']:.2%} |")
    doc.append("")
    text = folder / "REPORT_ZH.md"
    atomic(text, "\n".join(doc))
    return status, [summary, text, *receipt_files]


def run(devices, plan_only):
    from e_controls import _measure_live, model_pool, patch_arm
    from e_jobs import consistent, source_tools
    from e_pipeline import _core as pipeline
    from onevision_protocol import CONFIG, digest, freeze, indexed, read, results

    cfg = freeze()
    assert cfg["model_key"] == "onevision2"
    archive = results("E1")
    pipeline.receipt("E1")
    specs = read(archive / "ARMS.json")
    live = read(archive / "LIVE_NORM.json")
    assert digest(archive / "LIVE_NORM.json") == specs["live_norm_sha256"]
    assert live["directions"]["T/forward"]["tolerance"] == TOLERANCE
    assert live["directions"]["T/forward"]["qualified"] == 0
    holdout = tuple(cfg["holdout_qids"])
    screen, confirm = live["screen_ids"], live["confirmation_ids"]
    energy_plan = read(archive / "ENERGY_PLAN.json")
    assert (len(set(screen)), len(set(confirm)), len(set(holdout))) == (16, 80, 2000)
    assert not set(screen) & set(confirm) and not (set(screen) | set(confirm)) & set(holdout)
    assert (set(screen) | set(confirm)) <= set(energy_plan["qids"]) <= set(cfg["train_qids"])
    target = specs["rankings"]["T"][:32]
    assert target == pipeline.get_ranks(results("MAttr"))["T"][:32]
    excluded, old_screened, proofs = archived_search(archive, specs, screen, target)
    proofs.update({str(archive / name): digest(archive / name) for name in
                   ("COMPLETE.json", "ARMS.json", "LIVE_NORM.json", "ENERGY_PLAN.json", "NATIVE_ENERGY.json")})
    energy = read(archive / "NATIVE_ENERGY.json")["T"]
    assert all(isfinite(e) and e >= 0 for e in energy)
    source_tools()
    quotas, pools = model_pool(target)
    heads = cfg["geometry"]["heads"]
    maximum = energy_maximum(energy, quotas, pools)
    if plan_only:
        draft = candidate_wave(WAVES[0], [maximum, *closest(old_screened)], energy, heads, pools, excluded)
        for row in draft:
            assert mask(row["indices"]) not in excluded
            verify_roster(row["indices"], target, quotas, heads)
        return dict(archived=len(old_screened), first_wave=len(draft), waves=len(WAVES),
                    max_confirmations=len(WAVES) * CONFIRM_PER_WAVE, output=str(results(STAGE)))

    folder = results(STAGE)
    folder.mkdir(exist_ok=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "COMPLETE.json").is_file():
            return pipeline.receipt(STAGE)
        pipeline.receipt("Native")
        pipeline.receipt("MAttr")
        req = indexed(cfg["requests"])
        plan = folder / "SEARCH_PLAN.json"
        consistent(plan, {"config_sha256": digest(CONFIG), "script_sha256": digest(__file__),
                          "historical_sha256": proofs, "target": target, "screen_ids": screen,
                          "confirm_ids": confirm, "tolerance": TOLERANCE, "required": REQUIRED,
                          "waves": list(WAVES), "candidates_per_wave": WAVE_LIMIT,
                          "confirmation_candidates_per_wave": CONFIRM_PER_WAVE,
                          "seed_count": SEED_COUNT, "static_energy_maximum": list(maximum)})
        search_files = [plan]
        screened = {}
        shortlist = []
        for wave in WAVES:
            order = {**old_screened, **screened}
            seeds = ([maximum, *closest(order)] if not screened
                     else [*closest(screened), *closest(order)])
            candidates = candidate_wave(wave, seeds, energy, heads, pools, excluded)
            if not candidates:
                break
            for row in candidates:
                group = mask(row["indices"])
                assert group not in excluded
                verify_roster(group, target, quotas, heads)
                excluded.add(group)
            rows = _measure_live(cfg, req, folder, wave, "screen", {PANEL: candidates}, screen,
                                 {"T": target}, devices)[PANEL]
            assert len(rows) == len(candidates)
            screened.update({mask(r["indices"]): r["rms_ratio"] for r in rows})
            shortlist.extend(rows[:CONFIRM_PER_WAVE])
            outcome = folder / f"WAVE{wave}_SCREEN.json"
            consistent(outcome, rows)
            search_files.extend((outcome, folder / f"WAVE{wave}_screen_JOBS.json"))

        confirmed = []
        if shortlist:
            confirm_wave = max(WAVES) + 1
            confirmed = _measure_live(cfg, req, folder, confirm_wave, "confirm", {PANEL: shortlist}, confirm,
                                      {"T": target}, devices)[PANEL]
            assert len(confirmed) == len(shortlist)
            search_files.append(folder / f"WAVE{confirm_wave}_confirm_JOBS.json")
        selected = [row for row in confirmed if abs(row["rms_ratio"] - 1) <= TOLERANCE][:REQUIRED]
        confirmation = folder / "CONFIRMATION.json"
        consistent(confirmation, {"results": confirmed, "selected_ids": [r["id"] for r in selected]})
        arms = [patch_arm(f"forward_k032_norm_{i:03d}", row["indices"], "T", family="norm", target="full_top32")
                for i, row in enumerate(selected)]
        arms_plan = folder / "ARMS.json"
        consistent(arms_plan, {"arms": arms, "confirmation_sha256": digest(confirmation)})
        paths = pipeline.evaluate(cfg, req, folder, arms, ("T",), holdout, devices, "gold") if arms else ()
        status, files = report(folder, old_screened, screened, confirmed, arms, paths, holdout)
        proof = folder / "MEASUREMENTS.json"
        consistent(proof, {job["output"]: digest(job["output"])
                           for path in search_files if path.name.endswith("_JOBS.json")
                           for job in read(path)["jobs"]})
        return pipeline.seal(STAGE, *search_files, confirmation, arms_plan, proof, *files,
                             protocol_status=status, qualified_controls=len(arms),
                             control_shortfall=REQUIRED - len(arms), new_responses=len(arms) * len(holdout))


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gpus", help="comma-separated physical GPU IDs from the mainline queue")
    group.add_argument("--plan-only", action="store_true", help="validate archives and preview the first wave without writes")
    args = parser.parse_args()
    sys.path.insert(0, str(WORKSPACE))
    from e_pipeline import _core as pipeline
    from full_workers import configured_devices, physical_devices

    picked = physical_devices(args.gpus) if args.gpus else ()
    if not set(picked) <= set(configured_devices()):
        parser.error("--gpus must be within the run's admitted list")
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, pipeline.stop)
    result = run(tuple(map(str, picked)), args.plan_only)
    print(json.dumps({k: v for k, v in result.items() if k != "artifacts_sha256"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
