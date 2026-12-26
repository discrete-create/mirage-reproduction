"""Pair, cache and fit the frozen OneVision MAttr branches."""

from collections import Counter
from math import comb
from pathlib import Path
import random
import re
from statistics import mean
import sys
import unicodedata

from e_jobs import CORE, PACK, batches, consistent, launch, train_lanes
from onevision_protocol import CONFIG, atomic, digest, lines, read

SIDES = ("T", "X")
E2_VARIANTS = ("unknown", "cannot_tell", "na", "free")
E3_VARIANTS = ("uppercase", "answer_prefix", "french")
WORD_FORMS = {"p01": "None", "unknown": "unknown", "cannot_tell": "cannot tell", "na": "N/A", "free": None}


def stem(question):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question).casefold()).strip().rstrip("?.!").rstrip()


def disjoint_pick(pools, requests, seed):
    keys = {q: stem(requests[q]["question"]) for q in set().union(*(set(v) for v in pools.values()))}
    vocabulary = sorted(set(keys.values()))
    quota = {side: (len(pools[side]) + 1) // 2 for side in SIDES}
    if not all(quota.values()):
        return None, {"seed": seed, "quota": quota, "reason": "An eligible training pool is empty"}
    rng = random.Random(seed)
    for attempt in range(1, 10001):
        masked = {key for key in vocabulary if rng.getrandbits(1)}
        candidates = {s: [q for q in sorted(pools[s]) if (keys[q] in masked) == (s == "T")] for s in SIDES}
        if all(len(candidates[s]) >= quota[s] for s in SIDES):
            selected = {s: sorted(rng.sample(candidates[s], quota[s])) for s in SIDES}
            assert not set(selected["T"]) & set(selected["X"])
            assert not {keys[q] for q in selected["T"]} & {keys[q] for q in selected["X"]}
            return selected, {"seed": seed, "attempt": attempt, "quota": quota,
                              "available": {s: len(v) for s, v in candidates.items()},
                              "question_ids_overlap": 0, "normalized_stems_overlap": 0}
    return None, {"seed": seed, "quota": quota, "reason": "Both frozen half-pool quotas were infeasible in 10,000 attempts"}


def eligible(m, r, variant):
    if m["finish_reason"] != "eos" or r["finish_reason"] != "eos":
        return False
    if variant in E3_VARIANTS:
        return m["first_token_id"] != r["first_token_id"]
    if m["semantic_label"] != "MIRAGE" or r["finish_reason"] != "eos":
        return False
    if variant == "free":
        return r["semantic_label"] == "ABSTAIN"
    return r["response"].strip() == WORD_FORMS[variant]


def select_pairs(cfg, requests, folder, variant, native, base=None):
    left_name, right_name = ("M", "R1_neutral") if variant == "p01" else (
        (f"{variant}_M", f"{variant}_R") if variant in E2_VARIANTS else ("M", variant))
    prompt_left, prompt_right = ("M", "R") if variant == "p01" else (
        (left_name, right_name) if variant in E2_VARIANTS else ("M", variant))
    input_paths = (native,) if base is None else (native, base)
    record_names = {left_name, right_name}
    records = {}
    experiment_qids = set(cfg["qids"])
    for path in input_paths:
        for row in lines(path):
            if row["question_id"] in experiment_qids and row["condition"] in SIDES and row["arm"] in record_names:
                key = (row["condition"], row["arm"], row["question_id"])
                assert key not in records, key
                records[key] = row
    assert len(records) == len(cfg["qids"]) * len(record_names) * len(SIDES)
    pools = {c: {} for c in SIDES}
    score = []
    for condition in SIDES:
        for qid in cfg["qids"]:
            m, r = (records[condition, name, qid] for name in (left_name, right_name))
            if not eligible(m, r, variant):
                continue
            meta = requests[qid]
            split = meta["split"]
            accepted = split == "train" and m["finish_reason"] == "eos"
            score.append({"question_id": qid, "condition": condition, "split": split,
                          "image_id": meta["source_image_id"], "used_for_training": accepted,
                          "m_first_token_id": m["first_token_id"], "r_first_token_id": r["first_token_id"]})
            if not accepted:
                continue
            entry = {}
            for name, row, prompt in (("M", m, prompt_left), ("R", r, prompt_right)):
                entry[name] = {"group_id": qid, "question": meta["question"], "property": meta["property"],
                               "split": split, "modality": PACK[condition], "condition": name,
                               "prompt": cfg["prompts"][prompt], "input_ids": row["input_ids"],
                               "response": row["response"], "target_ids": row["output_token_ids"],
                               "full_target_ids": row["output_token_ids"], "target_status": "frozen",
                               "finish_reason": row["finish_reason"]}
                if condition == "T":
                    entry[name]["image_path"] = meta["paths"]["T"]
            pools[condition][qid] = entry
    capture = []
    shape = [cfg["geometry"][k] for k in ("layers", "heads", "head_dim")]
    if variant == "p01":
        assert set(pools["T"]) == set(cfg["train_qids"])
        assert set(pools["X"]) == set(cfg["text_mattr_qids"])
    for batch in batches(cfg, requests, SIDES, cfg["train_qids"]):
        c = batch["condition"]
        qids = batch["qids"]
        active = [i for i, q in enumerate(qids) if q in pools[c]]
        if not active:
            continue
        dest = folder / "donors" / f"{batch['id']}.safetensors"
        donor_rows = [records[c, right_name, q] for q in qids]
        capture.append({**batch, "phase": "capture", "prompt": prompt_right, "active": active, "output": str(dest),
                        "expected_prompt_ids": [r["input_ids"] for r in donor_rows],
                        "expected_first_tokens": [r["first_token_id"] for r in donor_rows]})
        for row, offset in enumerate(active):
            pools[c][qids[offset]]["R"]["donor_cache"] = {
                "file": str(dest), "row": row, "tensor_key": "heads", "shape": shape}
    pair_file = folder / "PAIRS.jsonl"
    consistent(pair_file, score, jsonl=True)
    for side in SIDES:
        source = folder / f"POOL_{side}.jsonl"
        consistent(source, (entry[role] for q, entry in sorted(pools[side].items()) for role in ("M", "R")), jsonl=True)
    summary = {c: {"rule_counts": dict(Counter(row["split"] for row in score if row["condition"] == c)),
                   "fit_pairs": len(pools[c])} for c in SIDES}
    consistent(folder / "PAIR_PLAN.json", {"config_sha256": digest(CONFIG), "variant": variant,
               "source_sha256": {str(p): digest(p) for p in input_paths},
               "pairs_sha256": digest(pair_file), "summary": summary, "capture": capture})
    return pools, capture, summary


def capture_donors(cfg, folder, capture, devices):
    from safetensors import safe_open

    proof = folder / "DONORS_COMPLETE.json"
    if proof.exists():
        manifest = read(proof)
        assert manifest["config_sha256"] == digest(CONFIG)
        assert {job["output"] for job in capture} == manifest["sha256"].keys()
        for file, checksum in manifest["sha256"].items():
            assert digest(Path(file)) == checksum, file
        return
    launch(folder, "donor", [job for job in capture if not Path(job["output"]).is_file()], devices, cfg)
    shape = [cfg["geometry"][k] for k in ("layers", "heads", "head_dim")]
    import json
    for job in capture:
        active = [job["qids"][i] for i in job["active"]]
        with safe_open(job["output"], framework="pt", device="cpu") as cache:
            assert cache.get_slice("heads").get_shape() == [len(active), *shape]
            assert json.loads(cache.metadata()["question_ids"]) == active
    atomic(proof, {"config_sha256": digest(CONFIG), "sha256": {job["output"]: digest(Path(job["output"])) for job in capture}})


def read_pools(folder):
    proof = read(folder / "DONORS_COMPLETE.json")
    assert proof["config_sha256"] == digest(CONFIG)
    assert all(digest(path) == sha for path, sha in proof["sha256"].items())
    pairs = {side: {} for side in SIDES}
    for side in SIDES:
        for row in lines(folder / f"POOL_{side}.jsonl"):
            pairs[side].setdefault(row["group_id"], {})[row["condition"]] = row
        assert all(set(row) == {"M", "R"} for row in pairs[side].values())
    return pairs


def fit(cfg, pools, branches, selection, devices):
    if str(CORE) not in sys.path:
        sys.path.insert(0, str(CORE))
    from src.discovery.training.common import QuestionStream

    summary, pending, registered = {}, [], {}
    config, geometry = cfg["training"], cfg["geometry"]
    slots = config["steps"] * config["effective_batch"]
    for condition in SIDES:
        dest = branches / condition
        members = selection[condition]
        if not members:
            summary[condition] = {"state": "no_eligible_training_pairs", "eligible_pairs": 0}
            continue
        target = dest / "data" / "TRAIN_TARGETS_J16.jsonl"
        consistent(target, (pools[condition][q][role] for q in members for role in ("M", "R")), jsonl=True)
        rank_count = min(4, len(members), len(devices))
        train_config = dest / "protocol" / "TRAIN_CONFIG.json"
        if train_config.exists():
            rank_count = read(train_config)["training_design"]["parallel_replicas"]
        stream = QuestionStream(len(members), 10000 + config["seed"])
        order = [members[i] for i in stream.take(slots)]
        assert set(order) == set(members)
        cohort = dest / "data" / "TRAIN_COHORT.json"
        consistent(cohort, {"split": "train", "eligible_group_ids": members, "exposure_order": order})
        consistent(train_config, {"source_config_sha256": digest(CONFIG),
                   "data": {"verified_M_expected_groups": len(members), "targets_sha256": digest(target),
                            "cohort_sha256": digest(cohort)},
                   "model": {"revision": cfg["revision"], "attention_backend": cfg["decoder"]["attention_backend"]},
                   "architecture": {"layers": geometry["layers"], "query_heads": geometry["heads"],
                                    "components": geometry["layers"] * geometry["heads"],
                                    "head_dim": geometry["head_dim"], "kv_heads": geometry["kv_heads"]},
                   "training_design": {"parallel_replicas": rank_count, "effective_batch_per_branch": config["effective_batch"]},
                   "mattr": config["mattr"], "optimization": config["optimization"]})
        proof = dest / "COMPLETE.json"
        if not proof.is_file():
            if len(devices) < rank_count or not rank_count:
                raise RuntimeError(f"{dest} requires its {rank_count or 1} frozen training replicas")
            pending.append((dest, rank_count))
        registered[condition] = (dest, members, order, train_config, target)
    train_lanes(pending, devices, cfg)
    for condition, (dest, members, order, train_config, target) in registered.items():
        proof = dest / "COMPLETE.json"
        done = read(proof)
        path = dest / "COMPONENT_SCORES.jsonl"
        ranking = list(lines(path))
        assert done["complete"] and done["steps"] == config["steps"] and done["processed_examples"] == slots
        assert done["weights_frozen"] and done["exposure_counts"] == dict(Counter(order))
        assert done["identity"]["config_sha256"] == digest(train_config)
        assert done["identity"]["targets_sha256"] == digest(target) and done["rankings_sha256"] == digest(path)
        assert done["identity"]["worker_sha256"] == digest(Path(__file__).with_name("e_train.py"))
        assert done["identity"]["adapter_sha256"] == digest(Path(__file__).with_name("adapter.py"))
        assert read(dest / "GRADIENT_EQUIVALENCE.json")["complete"]
        assert all(r["teacher_forced_token_nll_exact"] for r in read(dest / "runs/preflight/E0_COMPLETE.json")["proofs"])
        assert [r["rank"] for r in ranking] == list(range(1, geometry["layers"] * geometry["heads"] + 1))
        assert ranking == sorted(ranking, key=lambda r: (-r["score"], r["index"]))
        assert read(dest / "TOP32.json") == ranking[:32]
        world = read(train_config)["training_design"]["parallel_replicas"]
        nll = {}
        for phase in ("BASELINE_NLL", "INITIAL_SOFT32_NLL", "FINAL_SOFT32_NLL"):
            measures = [row for rank in range(world) for row in read(dest / f"{phase}_rank{rank}.json")]
            assert len(measures) == len(members) and {r["group_id"] for r in measures} == set(members)
            nll[phase] = mean(r["mean_NLL"] for r in measures)
        summary[condition] = {"state": "trained", "eligible_pairs": len(members), "steps": done["steps"],
                              "ranking_sha256": digest(path), "top32_sha256": digest(dest / "TOP32.json"),
                              "mean_token_nll_by_phase": nll}
    return summary


def top(path, limit=32):
    ranking = list(lines(path / "COMPONENT_SCORES.jsonl"))
    assert [r["rank"] for r in ranking] == list(range(1, len(ranking) + 1))
    return [r["index"] for r in ranking[:limit]]


def overlap(a, b, n_heads=None):
    if n_heads is None:
        from onevision_protocol import geometry
        n_heads = geometry()["heads"]
    a_by, b_by = (Counter(h // n_heads for h in rows) for rows in (a, b))
    count = len(set(a) & set(b))
    mass, denominator = {0: 1}, 1
    for layer, k in a_by.items():
        m = b_by[layer]
        nxt = Counter()
        for hits in range(max(0, k + m - n_heads), min(k, m) + 1):
            ways = comb(m, hits) * comb(n_heads - m, k - hits)
            for x, val in mass.items():
                nxt[x + hits] += ways * val
        mass = nxt
        denominator *= comb(n_heads, k)
    assert sum(mass.values()) == denominator
    return {"observed": count, "indices": sorted(set(a) & set(b)),
            "layer_matched_random_expectation": sum(k * v for k, v in mass.items()) / denominator,
            "layer_matched_p": sum(v for k, v in mass.items() if k >= count) / denominator}
