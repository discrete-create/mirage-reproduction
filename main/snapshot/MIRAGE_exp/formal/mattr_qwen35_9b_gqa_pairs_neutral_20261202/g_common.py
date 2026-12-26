"""Common stage planning, artifact validation, GQA scoring, and clustered summaries."""
from collections import defaultdict
from contextlib import suppress
from hashlib import sha256
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from gpu_admission import available_inventory
from gpu_shared import MIN_ALLOCATOR, allocator_bytes, invoke_torchcast
from onevision_protocol import (CONFIG, ROOT, SOURCE, atomic, digest, indexed, lines, read, results)

sys.path.insert(0, str(SOURCE))
from cluster_stats import estimate, holm, rank_p
sys.path.insert(0, str(SOURCE / "E4"))
from E4.score import rule_setup

import judge
from judge import GOLD, JUDGE_MODEL, JUDGE_REV, LIMIT, SEMANTICS, case_id, memory

SEED = 20261129
TASK_SCRIPT = ROOT / "g_worker.py"


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def seal(path, value):
    if path.exists():
        if identity(read(path)) != identity(value):
            raise ValueError(f"Frozen OneVision protocol or input changed: {path}")
        return value
    return atomic(path, value)


def file_ref(path):
    return {"path": str(path), "sha256": digest(path)}


def materialize(folder, name, arrays):
    path = folder / (name + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as existing:
            if set(existing.files) != set(arrays) or not all(
                np.array_equal(existing[key], value, equal_nan=np.issubdtype(np.asarray(value).dtype, np.floating))
                for key, value in arrays.items()
            ):
                raise ValueError(f"Frozen tensor values changed: {path}")
    else:
        import tempfile
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as f:
            tmp = Path(f.name)
        try:
            np.savez(tmp, **arrays)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def roster(path):
    entries = read(path)
    if isinstance(entries, dict):
        entries = entries.get("heads", entries.get("top32"))
    ids = [int(x["index"] if isinstance(x, dict) else x) for x in entries]
    if len(ids) != 32 or len(set(ids)) != 32:
        raise ValueError(f"Invalid attention head roster: {path}")
    return ids


def read_rosters(*, need_random=True):
    from e_controls import controls_for
    from onevision_protocol import G1_RANDOM_GROUPS

    paths = [results("MAttr") / c / "TOP32.json" for c in "TX"]
    top = {c: roster(p) for c, p in zip("TX", paths, strict=True)}
    if not need_random:
        return top, {}, paths
    panels = {}
    for offset, c in enumerate("TX"):
        panels[c], limitation = controls_for(top[c], G1_RANDOM_GROUPS, 2026120101 + offset)
        if limitation or len(panels[c]) != G1_RANDOM_GROUPS:
            raise ValueError(f"Could not draw ten independent layer-matched controls for {c}: {limitation}")
    path = results("G1") / "UNIFORM_HEADS.json"
    seal(path, panels)
    return top, panels, [*paths, path]


def group_tasks(qids, destination, kind, name, encodings, batch, budget=6000, extension="jsonl", **fields):
    for start in range(0, len(qids), batch):
        q = qids[start:start + batch]
        yield {"kind": kind, "qids": q, "encodings": [list(e) for e in encodings],
               "prefill_budget": budget, "destination": str(destination / f"{name}_{start//batch:05d}.{extension}"),
               **fields}


def check_artifact(task):
    path = Path(task["destination"])
    if not path.is_file():
        return False
    qids = task["qids"]
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as value:
            if task["kind"] == "das":
                return "basis" in value and "history" in value and len(value["history"])
            if value["qids"].tolist() != qids:
                raise ValueError(f"Invalid tensor shard question IDs: {path}")
    else:
        data = list(lines(path))
        actual = {(r["condition"], r["arm"], r["question_id"]) for r in data}
        if len(actual) != len(data) or {r["question_id"] for r in data} != set(qids):
            raise ValueError(f"Invalid or duplicate rows in {path}")
        arm_sets = {(r["condition"], r["arm"]) for r in data}
        kind = task["kind"]
        expected = None
        if kind == "g3":
            expected = {(task["condition"], name) for name in task["choices"]}
        elif kind == "g2":
            expected = {(entry["condition"],name) for name,entry in task["choices"].items()}
        elif kind == "g4":
            c = task["condition"]
            if task.get("early_only"):
                expected = {(c, name) for name in task["gates"]}
            elif task.get("score_only"):
                expected = {(c,"signals")}
            else:
                names = {"native","cache","fixed"}
                if not task.get("calibration_generate"):
                    names |= {"prompt_neutral", "oracle"}
                names |= {name+"_"+form for name,entry in task["gates"].items() for form in entry["forms"]}
                expected = {(c,name) for name in names}
        if len(actual) != len(qids) * len(arm_sets) or expected is not None and arm_sets != expected:
            raise ValueError(f"Missing or unexpected question-arm results in {path}")
    return True


def run_jobs(folder, phase, jobs, devices):
    directory = folder / "dispatch" / phase
    directory.mkdir(exist_ok=True, parents=True)
    tasks = list(jobs)
    destinations = [t["destination"] for t in tasks]
    if len(destinations) != len(set(destinations)) or not destinations:
        raise ValueError(f"Empty or duplicate {phase} task plan")
    for dest in destinations:
        Path(dest).parent.mkdir(exist_ok=True, parents=True)
    code = {p.name: digest(p) for p in sorted(ROOT.glob("g_*.py"))}
    code["adapter.py"] = digest(ROOT / "adapter.py")
    code["gpu_admission.py"] = digest(ROOT / "gpu_admission.py")
    seal(directory / "PLAN.json", {"tasks": tasks, "code": code, "config_sha256": digest(CONFIG)})
    cache = directory / "COMPLETE.json"
    if cache.is_file():
        current = read(cache)
        if current["plan_sha256"] != digest(directory / "PLAN.json"):
            raise ValueError(f"Invalid completion plan: {phase}")
        for path, checksum in current["artifacts"].items():
            if digest(path) != checksum:
                raise ValueError(f"Invalid completion output: {path}")
        return tasks
    work = [task for task in tasks if not check_artifact(task)]
    reports = sorted(directory.glob("GPU_MEMORY-*.json"))
    if work:
        stamp = time.time_ns()
        eligible = available_inventory()
        devices = ([gpu for gpu in devices if gpu in eligible] or list(eligible))[:len(work)]
        if not devices:
            raise RuntimeError(f"No H20 has enough shared memory headroom for {phase}")
        loads = {gpu: [] for gpu in devices}
        for idx, task in enumerate(work):
            loads[devices[idx % len(devices)]].append(task)
        subprocesses = {}
        logs = []
        snapshot = {gpu: eligible[gpu][1] for gpu in devices}
        peaks = snapshot.copy()
        allocations = {}
        try:
            for gpu, pending in loads.items():
                peak_cap = allocator_bytes(snapshot[gpu])
                if peak_cap < MIN_ALLOCATOR:
                    raise RuntimeError(f"GPU {gpu} already consumes {snapshot[gpu]} bytes")
                setup = directory / f"DISPATCH-{stamp}-{gpu}.json"
                accounting = directory / f"ALLOCATOR-{stamp}-{gpu}.json"
                atomic(setup, {"tasks": pending, "allocation_receipt": str(accounting)})
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
                       "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1",
                       "MIRAGE_MATTR_ALLOCATOR_BYTES": str(peak_cap)}
                out = (directory / f"GPU-{stamp}-{gpu}.log").open("w")
                logs.append(out)
                subprocesses[gpu] = subprocess.Popen(
                    [sys.executable, "-u", str(TASK_SCRIPT), str(setup), "--allocator-bytes", str(peak_cap)],
                    stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                allocations[gpu] = accounting
            while True:
                sampled = memory()
                for gpu in devices:
                    peaks[gpu] = max(peaks[gpu], sampled[gpu])
                if max(peaks.values()) > LIMIT:
                    raise RuntimeError(f"OneVision exceeded the registered device limit: {peaks}")
                for gpu, process in subprocesses.items():
                    code = process.poll()
                    if code is not None and code != 0:
                        raise RuntimeError(f"{phase} worker {gpu} exited {code}; see {directory}/GPU-{stamp}-{gpu}.log")
                if all(process.poll() is not None for process in subprocesses.values()):
                    break
                time.sleep(.75)
        finally:
            for process in subprocesses.values():
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
            for process in subprocesses.values():
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            for log in logs:
                log.close()
            report = directory / f"GPU_MEMORY-{stamp}.json"
            atomic(report, {"whole_device_limit_bytes": LIMIT, "whole_card_start_bytes": snapshot,
                            "whole_card_peak_bytes": peaks, "worker_exit_codes": {g: p.returncode for g, p in subprocesses.items()},
                            "allocators": {g: read(a) for g, a in allocations.items() if a.exists()}})
            reports.append(report)
    if not all(check_artifact(task) for task in tasks):
        raise ValueError(f"Incomplete OneVision artifact set: {phase}")
    if not reports:
        raise ValueError(f"{phase} artifacts lack whole-device GPU telemetry")
    atomic(cache, {"plan_sha256": digest(directory / "PLAN.json"),
                   "artifacts": {path: digest(path) for path in destinations},
                   "gpu_telemetry": [file_ref(p) for p in reports]})
    return tasks


def table(tasks):
    for task in tasks:
        yield from lines(task["destination"])


def capture_matrix(tasks, qids, name, *, cols=None):
    rank = {qid: i for i, qid in enumerate(qids)}
    data = mark = None
    for task in tasks:
        keep = [i for i, qid in enumerate(task["qids"]) if qid in rank]
        if not keep:
            continue
        with np.load(task["destination"], allow_pickle=False) as part:
            value = part[name]
            if cols is not None:
                value = value[:, cols]
            if data is None:
                data = np.empty((len(qids), *value.shape[1:]), dtype=value.dtype)
                mark = np.zeros(len(qids), dtype=bool)
            idx = [rank[task["qids"][i]] for i in keep]
            if np.any(mark[idx]):
                raise ValueError(f"Duplicate captured OneVision features in {name}")
            data[idx] = value[keep]
            mark[idx] = True
    if data is None or not mark.all():
        raise ValueError(f"No complete captured feature set for {name}")
    return data


def reference_rows(*paths):
    for path in paths:
        yield from lines(path)


def decision_cases(row, info):
    answer = row["response"].strip()
    if not answer:
        return ()
    plain = {"question": info["question"], "requested_property": info["property"], "response": answer}
    cases = {"e4_behavior": (plain, {"behavior": SEMANTICS["behavior"]}),
             "e4_gold": ({**plain, "reference_value": info["answer"]}, {"gold_assertion": GOLD})}
    return [{"id": case_id(namespace, payload), "state": payload, "questions": questions}
            for namespace, (payload, questions) in cases.items()]


def score(folder, phase, source, gold, devices):
    root = folder / "judging" / phase
    root.mkdir(exist_ok=True, parents=True)
    path = root / "scored.jsonl"
    rule, _ = rule_setup(gold)
    raw = root / "generations.jsonl"
    if not raw.exists():
        atomic(raw, source, jsonl=True)
    if path.exists():
        recorded = read(root / "COMPLETE.json")
        if recorded["source_sha256"] != digest(raw) or recorded["scored_sha256"] != digest(path):
            raise ValueError(f"Changed GQA score inputs or outputs: {root}")
        return path
    archived = None
    cases = {}
    for row in lines(raw):
        if "native_ref_arm" in row:
            if archived is None:
                archived = {(r["condition"], r["arm"], r["question_id"]): (
                    r["response"], r["finish_reason"], r["output_token_ids"], r["native_semantic_behavior"],
                    r["semantic_gold"], r["semantic_behavior_probabilities"], r["semantic_gold_probabilities"])
                    for r in lines(results("Native") / "scored.jsonl")}
            continue
        for case in decision_cases(row, gold[row["question_id"]]):
            cases.setdefault(case["id"], case)
    reviews = {}
    for chunk in range(0, len(cases), 32768):
        target = root / f"{chunk//32768:05d}"
        target.mkdir(exist_ok=True)
        batch = list(cases.values())[chunk:chunk + 32768]
        judge_input = target / "CASES.jsonl"
        if judge_input.exists() and list(lines(judge_input)) != batch:
            raise ValueError(f"Changed blinded judge inputs: {target}")
        if not judge_input.exists():
            atomic(judge_input, batch, jsonl=True)
        admitted = available_inventory()
        active = [gpu for gpu in devices if gpu in admitted] or list(admitted)[:len(devices)]
        if not active and not (target / "DECISIONS.jsonl").is_file():
            raise RuntimeError(f"No admitted H20 has Torchcast memory headroom for {target}")
        invoke_torchcast(judge, target, active)
        accounting = read(target / "GPU_RECEIPT.json")
        if accounting["exit_code"] or max(accounting["whole_card_peak_bytes"].values()) > LIMIT:
            raise RuntimeError(f"Invalid Torchcast telemetry: {target}")
        for case, decision in zip(batch, lines(target / "DECISIONS.jsonl"), strict=True):
            assert all(decision[k] == v for k, v in case.items()) and decision["_torchcast"]["revision"] == JUDGE_REV
            reviews[case["id"]] = decision["answers"]

    def rows():
        for row in lines(raw):
            info = gold[row["question_id"]]
            label, correct = rule(info, row)
            if "native_ref_arm" in row:
                key = row["condition"], row["native_ref_arm"], row["question_id"]
                response, ending, tokens, behavior, correct_semantic, behavior_prob, gold_prob = archived[key]
                assert (row["response"], row["finish_reason"], row["output_token_ids"]) == (response, ending, tokens)
                strict = ending == "eos" and response.strip() == "None"
                yield {**row, "rule_behavior": label, "rule_gold": bool(correct), "strict_none": strict,
                       "semantic_behavior": behavior, "semantic_gold": correct_semantic,
                       "semantic_probabilities": {"behavior": behavior_prob, "gold": gold_prob},
                       "semantic_model": JUDGE_MODEL, "semantic_revision": JUDGE_REV,
                       "semantic_provenance": "verified_archive_native"}
                continue
            keys = [case["id"] for case in decision_cases(row, info)]
            behavior = reviews[keys[0]]["behavior"] if keys else {"choice": "EMPTY"}
            match = reviews[keys[1]]["gold_assertion"] if keys else {"choice": "UNDETERMINED"}
            yield {**row, "rule_behavior": label, "rule_gold": bool(correct), "strict_none":
                   row["response"].strip() == "None" and row["finish_reason"] == "eos",
                   "semantic_behavior": behavior["choice"], "semantic_gold": behavior["choice"] == "ASSERTION" and match["choice"] == "GOLD",
                   "semantic_gold_choice": match["choice"], "semantic_probabilities": {
                       "behavior": behavior.get("probabilities"), "gold": match.get("probabilities")},
                   "semantic_model": JUDGE_MODEL, "semantic_revision": JUDGE_REV}

    atomic(path, rows(), jsonl=True)
    atomic(root / "COMPLETE.json", {"source_sha256": digest(raw), "scored_sha256": digest(path),
                                    "judge_model": JUDGE_MODEL, "judge_revision": JUDGE_REV})
    return path


def index_arms(rows):
    collection = defaultdict(dict)
    for row in rows:
        key, q = (row["condition"], row["arm"]), row["question_id"]
        if q in collection[key]:
            raise ValueError(f"Question appears twice in OneVision results: {key}, {q}")
        collection[key][q] = row
    return collection


def vector(rows, qids, measure):
    return np.array([measure(rows[q]) for q in qids], dtype=float)


def metric_definitions(condition):
    yield "strict_none", lambda r: r["strict_none"]
    for method in ("rule", "semantic"):
        yield method + "_abstain", lambda r, m=method: r[m + "_behavior"] == "INSUFFICIENT"
        yield method + "_coverage", lambda r, m=method: r[m + "_behavior"] == "ASSERTION"
        if condition in "OS":
            yield method + "_accuracy", lambda r, m=method: r[m + "_gold"]
        else:
            yield method + "_mirage", lambda r, m=method: r[m + "_behavior"] == "ASSERTION"


def behavior_summary(arm_map, qids_by_condition, req):
    output = {}
    for (c, arm), data in arm_map.items():
        qids = qids_by_condition[c]
        if not set(qids) <= data.keys():
            raise ValueError(f"Incomplete {arm} on {c}")
        output.setdefault(c, {})[arm] = {
            "n": len(qids), **{name: float(vector(data, qids, func).mean()) if qids else None
                              for name, func in metric_definitions(c)}}
    return output


def paired_behavior(arm_map, ids, req, comparisons):
    output, probabilities = {}, {}
    for c, arm, baseline in comparisons:
        a, b = arm_map[c, arm], arm_map[c, baseline]
        qids = ids[c]
        img = [req[q]["source_image_id"] for q in qids]
        for name, func in metric_definitions(c):
            key = f"{c}/{arm}/{baseline}/{name}"
            output[key] = estimate(vector(a, qids, func) - vector(b, qids, func), img)
            probabilities[key] = output[key]["p_value"]
    for key, p in holm(probabilities).items():
        output[key]["holm_p"] = p
    return output


def original_gold_ambiguity():
    key = read(SOURCE / "E6/gold_packet/PRIVATE_KEY.json")["gold"]
    rows = {r["audit_id"]: r["question_id"] for r in key}
    ratings = []
    for name in ("gold_A.csv", "gold_B.csv"):
        path = SOURCE / "E6/sol_blind_review" / name
        expected = read(SOURCE / "E6/sol_blind_review/GOLD_SUMMARY.json")["file_sha256"][name]
        if digest(path) != expected:
            raise ValueError("E6 image gold audit changed")
        with path.open(newline="", encoding="utf-8") as f:
            ratings.append({r["audit_id"] for r in csv.DictReader(f) if r["label"] == "AMBIGUOUS"})
    return sorted(rows[x] for x in ratings[0] & ratings[1])


def gpu_report(folder):
    entries = {}
    for p in sorted(folder.glob("dispatch/*/GPU_MEMORY-*.json")) + sorted(folder.glob("judging/*/*/GPU_RECEIPT.json")):
        entries[str(p.relative_to(folder))] = read(p)
    atomic(folder / "GPU_MEMORY.json", entries)


def write_report(folder, title, summary, columns=()):
    result = [f"# {title}", "", f"模型使用本地 {Path(read(CONFIG)['model']).name} 检查点。", ""]
    if columns:
        result += ["| " + " | ".join(columns[0]) + " |", "| " + " | ".join(["---"] * len(columns[0])) + " |"]
        result += ["| " + " | ".join(map(str, row)) + " |" for row in columns[1:]]
        result.append("")
    result += ["[结构化统计](SUMMARY.json) · [显存记录](GPU_MEMORY.json)", ""]
    atomic(folder / "SUMMARY.json", summary)
    gpu_report(folder)
    (folder / "REPORT_ZH.md").write_text("\n".join(result), encoding="utf-8")
