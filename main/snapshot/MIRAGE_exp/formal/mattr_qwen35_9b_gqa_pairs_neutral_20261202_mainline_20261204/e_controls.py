"""Freeze replayable head controls using only the original train calibration IDs."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
import random

from e_jobs import PACK, batches, consistent, launch, source_tools
from e_mattr import SIDES
from onevision_protocol import CONFIG, RANDOM_GROUPS, SOURCE, atomic, digest, geometry, read

SEED = 107821
DOSES = (1, 2, 4, 8, 16, 32, 64, 128)
DIRECTIONS = ("forward", "reverse")
FAMILIES = ("uniform", "norm", "high_change")
COUNT = RANDOM_GROUPS
E1_COUNT = 5


def model_pool(target):
    from patch_common import layer_pools

    sizes = geometry()
    return layer_pools(target, n_heads=sizes["heads"], n_layers=len(sizes["full_attention_layers"]))


def controls_for(indices, count, seed):
    if not indices:
        return [], "An empty head set has no distinct disjoint matched control"
    source_tools()
    from patch_common import sample_layer_matched

    try:
        sizes = geometry()
        masks = sample_layer_matched(indices, count, seed, n_heads=sizes["heads"], n_layers=len(sizes["full_attention_layers"]))
    except ValueError as err:
        return [], str(err)
    unfilled = f"Only {len(masks)} distinct layer-matched head sets exist" if len(masks) < count else None
    return masks, unfilled


def highs(energy, indices, count, rng):
    import numpy as np
    from run_e1 import weighted_high_change

    quotas, pools = model_pool(indices)
    pool = {layer: sorted(candidates, key=lambda h: (-energy[h], h))[:2 * quotas[layer]]
            for layer, candidates in pools.items()}
    support = prod(comb(len(pool[layer]), quotas[layer]) for layer in quotas)
    if support >= 50:
        result, pool = weighted_high_change(energy, quotas, pools, rng)
    else:
        result = [tuple(sorted(h for group in row for h in group))
                  for row in product(*(combinations(pool[layer], quotas[layer]) for layer in sorted(pool)))]
    return [list(row) for row in result[:count]], pool


def calibration(cfg, requests, folder, prompts, devices, sides=SIDES):
    import numpy as np

    ids = sorted(cfg["train_qids"], key=lambda q: sha256(f"{SEED}:control-calibration:{q}".encode()).digest())[:512]
    assert set(ids).isdisjoint(cfg["holdout_qids"])
    tasks = [{**job, "phase": "energy", "prompts": list(prompts),
              "output": str(folder / "energy" / f"{job['id']}.json")}
             for job in batches(cfg, requests, sides, ids)]
    plan = {"config_sha256": digest(CONFIG), "qids": ids, "jobs": tasks}
    consistent(folder / "ENERGY_PLAN.json", plan)
    launch(folder, "energy", [job for job in tasks if not Path(job["output"]).is_file()], devices, cfg)
    g = cfg["geometry"]
    energy = {c: np.zeros(g["components"]) for c in sides}
    counts = Counter()
    for job in tasks:
        table = read(job["output"])
        assert table["qids"] == job["qids"]
        side = job["condition"]
        energy[side] += table["energy_sum"]
        counts[side] += len(job["qids"])
    assert all(counts[side] == len(ids) for side in sides)
    result = {c: (vector / counts[c]).tolist() for c, vector in energy.items()}
    consistent(folder / "NATIVE_ENERGY.json", result)
    return ids, energy_mean(result)


def energy_mean(data):
    import numpy as np
    return {c: np.asarray(vals, dtype=np.float64) for c, vals in data.items()}


def _measure_live(cfg, requests, folder, wave, phase, selected, qids, targets, devices):
    active_sides = sorted({c for c, _ in selected})
    tasks = []
    for batch in batches(cfg, requests, active_sides, qids):
        c = batch["condition"]
        for direction in DIRECTIONS:
            groups = selected.get((c, direction), [])
            for offset in range(0, len(groups), 32):
                portion = groups[offset:offset + 32]
                identity = f"w{wave:02d}_{phase}_{batch['id']}_{direction}_{offset // 32:03d}"
                tasks.append({**batch, "id": identity, "phase": "measure", "direction": direction,
                              "weight": batch["weight"] * len(portion), "target": targets[c], "candidates": portion,
                              "output": str(folder / "live" / f"{identity}.json")})
    consistent(folder / f"WAVE{wave}_{phase}_JOBS.json", {"config_sha256": digest(CONFIG), "jobs": tasks})
    launch(folder, f"live_{phase}", [job for job in tasks if not Path(job["output"]).is_file()], devices, cfg)
    totals = defaultdict(dict)
    for job in tasks:
        measured = read(job["output"])
        assert measured["qids"] == job["qids"]
        stats = totals[job["condition"], job["direction"]]
        for item in job["candidates"]:
            key = item["id"]
            row = stats.setdefault(key, {**item, "target_sq_sum": 0.0, "group_sq_sum": 0.0, "rows": 0})
            row["target_sq_sum"] += measured["target_sq_sum"]
            row["group_sq_sum"] += measured["group_sq_sums"][key]
            row["rows"] += len(job["qids"])
    for key, rows in totals.items():
        for row in rows.values():
            assert row["rows"] == len(qids)
            target = row["target_sq_sum"]
            row["rms_ratio"] = (row["group_sq_sum"] / target) ** 0.5 if target else None
    return {key: sorted((r for r in rows.values() if r["rms_ratio"] is not None),
                        key=lambda r: (abs(r["rms_ratio"] - 1), r["id"])) for key, rows in totals.items()}


def live_controls(cfg, requests, folder, ids, energy, ranks, avoid, devices):
    import live_norm_e1

    live_norm_e1.layer_pools = model_pool
    targets = {c: v[:32] for c, v in ranks.items()}
    ordered = sorted(ids, key=lambda q: sha256(f"{live_norm_e1.SEED}:split:{q}".encode()).digest())
    n_screen, n_confirm = live_norm_e1.SCREEN_ROWS, live_norm_e1.CONFIRM_ROWS
    screening, confirm = ordered[:n_screen], ordered[n_screen:n_screen + n_confirm]
    matched = {(c, d): [] for c in ranks for d in DIRECTIONS}
    gaps = {}
    for wave in range(live_norm_e1.WAVES):
        registered = {}
        for c, target in targets.items():
            if c in gaps:
                continue
            try:
                candidates = live_norm_e1.candidates(energy[c], target, wave, SIDES.index(c), avoid[c])
            except (AssertionError, ValueError):
                gaps[c] = "Insufficient distinct layer-matched proposals for the frozen 640-candidate search"
                continue
            for j, row in enumerate(candidates):
                row["id"] = f"w{wave:02d}_c{j:04d}"
                avoid[c].add(tuple(row["indices"]))
            for direction in DIRECTIONS:
                registered[c, direction] = candidates
        if not registered:
            break
        screened = _measure_live(cfg, requests, folder, wave, "screen", registered, screening, targets, devices)
        subset = {key: rows[:live_norm_e1.CONFIRM_MASKS] for key, rows in screened.items()}
        measured = _measure_live(cfg, requests, folder, wave, "confirm", subset, confirm, targets, devices)
        for key, rows in measured.items():
            matched[key].extend(r for r in rows if abs(r["rms_ratio"] - 1) <= live_norm_e1.TOLERANCE)
            matched[key].sort(key=lambda r: (abs(r["rms_ratio"] - 1), r["id"]))
        consistent(folder / f"WAVE{wave}_SUMMARY.json", {"/".join(key): rows for key, rows in measured.items()})
        if all(len(values) >= E1_COUNT for values in matched.values()):
            break
    result = {}
    for (c, direction), values in matched.items():
        enough = len(values) >= E1_COUNT
        result[f"{c}/{direction}"] = {
            "confirmed": values[:E1_COUNT] if enough else [], "qualified": len(values), "required": E1_COUNT,
            "tolerance": live_norm_e1.TOLERANCE, "gap": None if enough else gaps.get(
                c, "Fewer than the requested number of distinct proposals meet the train confirmation tolerance")}
    consistent(folder / "LIVE_NORM.json", {"screen_ids": screening, "confirmation_ids": confirm, "directions": result})
    return result


def patch_arm(name, indices, c, *, prompt="M", donor="R", family="target", direction="forward",
              target=None, variant="p01", donor_condition=None, confidence=False):
    data = {"arm": name, "indices": indices, "condition": c, "prompt": prompt, "donor": donor,
            "family": family, "direction": direction, "target": target, "k": len(indices), "variant": variant,
            "track_logits": confidence}
    if donor_condition is not None:
        data["donor_condition"] = donor_condition
    return data


def e1_plan(cfg, requests, folder, ranks, devices):
    import numpy as np

    source_tools()
    roster = folder / "ARMS.json"
    if roster.is_file():
        data = read(roster)
        assert data["config_sha256"] == digest(CONFIG) and data["rankings"] == ranks
        return data
    ids, energy = calibration(cfg, requests, folder, ("M", "R"), devices, tuple(ranks))
    arms, gaps, uniforms, high_by, avoid = [], {}, {}, {}, {}
    for c, ranked in ranks.items():
        specs = SIDES.index(c)
        gaps[c], uniforms[c] = {}, {}
        for k in DOSES:
            target = ranked[:k]
            masks, limitation = controls_for(target, COUNT if k == 32 else E1_COUNT, SEED + specs * 1024 + k)
            uniforms[c][str(k)] = masks
            if limitation and len(masks) < E1_COUNT:
                gaps[c][f"uniform_k{k}"] = limitation
        try:
            high_by[c], high_pool = highs(energy[c], ranked[:32], E1_COUNT,
                                            np.random.default_rng(SEED + 8192 + specs + 2048))
        except ValueError as err:
            high_by[c], high_pool = [], {}
            gaps[c]["high_change"] = str(err)
        if len(high_by[c]) < E1_COUNT:
            gaps[c].setdefault("high_change", f"Only {len(high_by[c])} distinct feasible groups")
        avoid[c] = {tuple(row) for row in (*uniforms[c]["32"], *high_by[c])}
        consistent(folder / f"HIGH_CHANGE_POOL_{c}.json", {str(k): list(v) for k, v in high_pool.items()})
    live = live_controls(cfg, requests, folder, ids, energy, ranks, avoid, devices)
    for c, ranked in ranks.items():
        target = ranked[:32]
        for direction in DIRECTIONS:
            dest, donor = ("M", "R") if direction == "forward" else ("R", "M")
            name = "full_top32" if direction == "forward" else "reverse_top32"
            arms.append(patch_arm(name, target, c, prompt=dest, donor=donor, direction=direction, target=name,
                                  confidence=c == "T" and direction == "forward"))
            norm = live[f"{c}/{direction}"]
            if norm["gap"]:
                gaps[c][f"{direction}_norm"] = norm["gap"]
            for family, groups in (("uniform", uniforms[c]["32"][:E1_COUNT]), ("high_change", high_by[c]),
                                   ("norm", [r["indices"] for r in norm["confirmed"]])):
                arms.extend(patch_arm(f"{direction}_k032_{family}_{i:03d}", mask, c, prompt=dest,
                                      donor=donor, family=family, direction=direction, target=name)
                            for i, mask in enumerate(groups))
        for k in (size for size in DOSES if size != 32):
            target_name = f"dose_{k:03d}_top"
            arms.append(patch_arm(target_name, ranked[:k], c, target=target_name))
            arms.extend(patch_arm(f"dose_{k:03d}_uniform_{i:03d}", mask, c, family="uniform", target=target_name)
                        for i, mask in enumerate(uniforms[c][str(k)]))
    consistent(folder / "UNIFORM_HEADS.json", {c: by_k["32"] for c, by_k in uniforms.items()})
    data = {"config_sha256": digest(CONFIG), "rankings": ranks, "arms": arms, "infeasible_controls": gaps,
            "uniform_by_dose": uniforms, "live_norm_sha256": digest(folder / "LIVE_NORM.json")}
    consistent(roster, data)
    return data


def e2_plan(cfg, requests, folder, variant, ranks, original, devices):
    import numpy as np
    from run_e1 import norm_controls

    plan = folder / "ARMS.json"
    if plan.is_file():
        data = read(plan)
        assert data["config_sha256"] == digest(CONFIG) and data["ranks"] == ranks and data["p01"] == original
        return data
    prompts = (f"{variant}_M", f"{variant}_R")
    _, energy = calibration(cfg, requests, folder, prompts, devices, tuple(ranks))
    arms, norms, gaps = [], {}, {}
    for c, ranking in ranks.items():
        gaps[c] = {}
        selected = ranking[:32]
        name = f"{variant}_top32"
        arms.append(patch_arm(name, selected, c, prompt=prompts[0], donor=prompts[1], target=name, variant=variant))
        seed = 20261129 + SIDES.index(c) * 4096
        uniform, limitation = controls_for(selected, 50, seed)
        if limitation:
            gaps[c]["uniform"] = limitation
        try:
            quotas, pools = model_pool(selected)
            norm, norms[c] = norm_controls(energy[c], selected, quotas, pools, np.random.default_rng(seed + 1))
            high, _ = highs(energy[c], selected, 50, np.random.default_rng(seed + 2))
        except (ValueError, AssertionError, IndexError) as err:
            norm, high = [], []
            gaps[c]["norm_high_change"] = str(err) or "Frozen same-layer candidate count is infeasible"
        for j, (family, groups) in enumerate(zip(FAMILIES, (uniform, norm, high), strict=True)):
            preview_n = (2, 2, 1)[j] if variant == "unknown" else 0
            keep = min(preview_n, len(groups))
            taken = set(range(keep))
            taken.update(random.Random(seed + j + 1_000_000).sample(range(keep, len(groups)),
                         min(COUNT - keep, len(groups) - keep)))
            arms.extend(patch_arm(f"{variant}_{family}_{i:03d}", groups[i], c, prompt=prompts[0],
                                  donor=prompts[1], family=family, target=name, variant=variant) for i in sorted(taken))
            if len(taken) < COUNT:
                gaps[c].setdefault(family, f"Only {len(taken)} distinct feasible controls")
    if variant == "unknown":
        for c, ranked in original.items():
            for receiver in ("unknown_M", "M"):
                arms.append(patch_arm(f"cross_p01_{receiver}", ranked[:32], c, prompt=receiver, donor="unknown_R",
                                      family="cross", variant=variant, target=f"cross_p01_{receiver}"))
    data = {"config_sha256": digest(CONFIG), "ranks": ranks, "p01": original, "arms": arms,
            "nominal_norm_diagnostics": norms, "infeasible_controls": gaps}
    consistent(plan, data)
    return data
