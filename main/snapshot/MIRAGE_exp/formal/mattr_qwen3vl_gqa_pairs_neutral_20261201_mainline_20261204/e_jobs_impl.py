"""Resume and seal native OneVision generation, prefill capture and patch shards."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from functools import lru_cache, partial
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import gpu_supervisor
from gpu_shared import available_inventory, invoke_torchcast
from onevision_protocol import CONFIG, ROOT, SOURCE, atomic, digest, indexed, lines, read

STAGE_SCRIPT = ROOT / "e_pipeline.py"
PAIR = SOURCE.parent
FORMAL = PAIR.parent
CORE = FORMAL / "mirage_circuits_v22_20261116"
PACK = {"T": "image", "S": "image", "O": "image", "X": "text"}


@lru_cache(maxsize=1)
def source_tools():
    # Use the registered rubrics with a local supervisor that permits shared cards.
    for path in (SOURCE, SOURCE / "E1", CORE, FORMAL,
                 PAIR / "m_short_format_full10000",
                 FORMAL / "mattr_qwen3vl_gqa_m32_patching_20261126",
                 PAIR / "mlp_separate_budget_all_templates",
                 PAIR / "screened_head_mlp_patching_all_templates",
                 FORMAL / "mirage_mechanism_acl_20261127" / "evidence"):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    import judge
    import review_short_m
    import review_e2e3
    assert Path(judge.__file__).resolve() == FORMAL / "mirage_mechanism_acl_20261127/evidence/judge.py"
    judge.invoke = partial(invoke_torchcast, judge)
    return gpu_supervisor, judge, review_short_m, review_e2e3


def consistent(path, value, *, jsonl=False):
    path = Path(path)
    if jsonl:
        value = list(value)
        if path.is_file():
            if list(lines(path)) != value:
                raise RuntimeError(f"Frozen rows changed at {path}")
            return
    elif path.is_file():
        if read(path) != value:
            raise RuntimeError(f"Frozen value changed at {path}")
        return
    atomic(path, value, jsonl=jsonl)


def request_rows(cfg):
    requests = indexed(Path(cfg["requests"]))
    assert set(requests) == set(cfg["source_qids"])
    return requests


@lru_cache(maxsize=1)
def native_lengths():
    plan = read(SOURCE / "G0/GENERATION_PLAN.json")
    deleted = plan["deleted_token_count"]
    return {(PACK[t["condition"]], q): size - deleted
            for t in plan["tasks"] if t["condition"] in ("T", "X")
            for q, size in zip(t["qids"], t["R1_full_lengths"], strict=True)}


def batches(cfg, requests, conditions, qids, *, prefix=""):
    decoder = cfg["decoder"]
    limits = decoder["batch_limits"]
    wanted = set(qids)

    lengths_by_question = native_lengths()

    for condition in conditions:
        mode = PACK[condition]
        active = [q for q in cfg["qids"] if q in wanted and
                  (condition == "X" or requests[q]["paths"].get(condition))]
        active.sort(key=lambda q: (requests[q]["split"], lengths_by_question[mode, q], q))
        for split in ("train", "val"):
            buckets = {}
            for q in active:
                row = requests[q]
                if row["split"] != split:
                    continue
                length = lengths_by_question[mode, q]
                index = next((i for i, b in enumerate(limits[mode]) if length <= b["max_input_tokens"]),
                             len(limits[mode]) - 1)
                buckets.setdefault(index, []).append((q, length))
            ordinal = 0
            for index, cohort in sorted(buckets.items()):
                limit = limits[mode][index]["batch_size"]
                for start in range(0, len(cohort), limit):
                    block = cohort[start:start + limit]
                    qids, lengths = zip(*block)
                    yield {"id": f"{prefix}{condition}_{split}_{ordinal:04d}", "condition": condition,
                           "qids": list(qids), "weight": len(qids) * max(lengths)}
                    ordinal += 1


def arms_for(condition, arms):
    result = []
    for arm in arms:
        if arm.get("condition", condition) == condition:
            result.append({**arm, "condition": condition})
    return result


def shard_path(folder, batch):
    return folder / "shards" / f"{batch['id']}.jsonl"


def jobs_for(folder, tasks, arms):
    jobs = []
    for batch in tasks:
        selected = arms_for(batch["condition"], arms)
        for offset in range(0, len(selected), 10):
            group = selected[offset:offset + 10]
            spec = {**batch, "id": f"{batch['id']}_arms{offset // 10:03d}"}
            jobs.append({**spec, "phase": "generate", "arms": group, "weight": batch["weight"] * len(group),
                         "output": str(shard_path(folder, spec))})
    return jobs


def launch(folder, tag, jobs, devices, cfg):
    if not jobs:
        return
    supervisor, _, _, _ = source_tools()
    admitted = available_inventory()
    devices = [str(g) for g in devices if int(g) in admitted]
    if not devices:
        raise ValueError("Resident generation requires at least one GPU with sufficient headroom")
    work = {g: [] for g in devices}
    weight = dict.fromkeys(devices, 0)
    for job in sorted(jobs, key=lambda row: -row["weight"]):
        gpu = min(weight, key=weight.get)
        work[gpu].append(job)
        weight[gpu] += job["weight"]
    live = [g for g in devices if work[g]]
    manifest = folder / "jobs" / f"{tag}_{time.time_ns()}.json"
    atomic(manifest, {"config_sha256": digest(CONFIG), "work": work})
    supervisor.HERE = folder
    proof = supervisor.supervise(tag, live, str(time.time_ns()),
        {g: [str(STAGE_SCRIPT), "worker", "--jobs", str(manifest), "--gpu", g] for g in live},
        lambda: {"pending_shards": sum(not Path(j["output"]).is_file() for j in jobs)},
        model_path=cfg["model"])
    result = read(proof)
    assert result["error"] is None and set(result["codes"].values()) == {0}, proof


def launch_training(branch, devices, cfg):
    supervisor, _, _, _ = source_tools()
    if not devices:
        raise ValueError("MAttr requires at least one allocated GPU")
    supervisor.HERE = branch
    proof = supervisor.supervise("MAttr_train", devices, str(time.time_ns()),
        {g: [str(STAGE_SCRIPT), "train_worker", "--branch", str(branch)] for g in devices},
        lambda: {"step": read(branch / "PROGRESS.json")["step"] if (branch / "PROGRESS.json").is_file() else 0},
        model_path=cfg["model"])
    result = read(proof)
    assert result["error"] is None and set(result["codes"].values()) == {0}, proof


def train_lanes(plans, devices, cfg):
    if not plans:
        return
    slots = sum(n for _, n in plans)
    if len(plans) == 1 or slots > len(devices):
        for branch, ranks in plans:
            launch_training(branch, devices[:ranks], cfg)
        return
    children = {}
    start = 0
    try:
        for branch, ranks in plans:
            allocated = devices[start:start + ranks]
            start += ranks
            log_path = branch / "DRIVER.log"
            with log_path.open("ab") as log:
                children[branch] = subprocess.Popen(
                    [sys.executable, "-Bu", str(STAGE_SCRIPT), "train_driver", "--branch", str(branch),
                     "--gpus", ",".join(allocated)], stdout=log, stderr=log, start_new_session=True)
        while True:
            states = {str(branch): child.poll() for branch, child in children.items()}
            if any(code not in (None, 0) for code in states.values()):
                raise RuntimeError(f"Parallel MAttr training workers failed: {states}")
            if all(code == 0 for code in states.values()):
                break
            time.sleep(3)
    finally:
        for child in children.values():
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
        for child in children.values():
            try:
                child.wait(timeout=25)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def inputs_for(requests, qids, condition):
    return [{**requests[q], "image_path": requests[q]["paths"].get(condition)} for q in qids]


def generate_batch(cfg, requests, adapter, batch):
    import torch

    try:
        return _generate_batch(cfg, requests, adapter, batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch["qids"]) == 1:
            raise

    torch.cuda.empty_cache()
    qids = batch["qids"]
    split = len(qids) // 2
    rows = {
        (row["arm"], row["question_id"]): row
        for part in (qids[:split], qids[split:])
        for row in generate_batch(cfg, requests, adapter, {**batch, "qids": part})
    }
    return [rows[arm["arm"], q] for arm in batch["arms"] for q in qids]


def _generate_batch(cfg, requests, adapter, batch):
    qids = batch["qids"]
    condition = batch["condition"]
    captures = {}
    encodings = {}
    mode = PACK[condition]

    def encode(place, prompt):
        key = (place, prompt)
        if key not in encodings:
            encodings[key] = adapter.encode(inputs_for(requests, qids, place), cfg["prompts"][prompt], PACK[place])
        return encodings[key]

    def donor_heads(place, prompt):
        key = (place, prompt)
        if key not in captures:
            _, heads, _, _ = adapter.generate(encode(place, prompt), capture=True, cap=1)
            captures[key] = heads
        return captures[key]

    out = []
    with adapter.image_cache() if mode == "image" else nullcontext():
        for arm in batch["arms"]:
            prompt = arm["prompt"]
            receiver_place = arm.get("receiver_condition", condition)
            encoded = encode(receiver_place, prompt)
            options = {}
            if "donor" in arm and arm["indices"]:
                options = {"donor": donor_heads(arm.get("donor_condition", condition), arm["donor"]),
                           "indices": arm["indices"]}
            if arm.get("rank4") or "smoke_rank" in arm:
                from rank4 import projected_generate
                gain = None
                if "gate" in arm:
                    from rank4_gate import batch_gains
                    gain = batch_gains(arm["gate"], condition, qids)
                outcomes, _, logits, norms = projected_generate(
                    adapter, encoded, options["donor"], options["indices"], cfg["decoder"]["max_new_tokens"],
                    smoke_rank=arm.get("smoke_rank"), gain=gain, basis_spec=arm.get("basis_spec"))
            else:
                outcomes, _, logits, norms = adapter.generate(
                    encoded, cap=cfg["decoder"]["max_new_tokens"], audit=arm.get("track_logits", False), **options)
            first_confidence = [None] * len(qids)
            if arm.get("track_logits"):
                first_confidence = logits.float().softmax(-1).amax(-1).tolist()
            for offset, (q, row) in enumerate(zip(qids, outcomes, strict=True)):
                if "donor" in arm:
                    del row["input_ids"]
                out.append({**row, "question_id": q, "condition": condition, "mode": mode,
                            "arm": arm["arm"], "variant": arm.get("variant", "p01"),
                             "receiver": prompt, "donor": arm.get("donor"), "family": arm.get("family"),
                            "donor_condition": arm.get("donor_condition", condition) if "donor" in arm else None,
                            "indices": arm.get("indices", []),
                            "target": arm.get("target"), "direction": arm.get("direction"), "k": arm.get("k"),
                            "p_first_token": first_confidence[offset],
                            "swap_l2": norms[offset] if norms is not None else (0.0 if "donor" in arm else None)})
    return out


def generation_rows(path, job):
    expected = ((arm["arm"], q) for arm in job["arms"] for q in job["qids"])
    for r, (arm, q) in zip(lines(path), expected, strict=True):
        assert (r["arm"], r["question_id"], r["condition"]) == (arm, q, job["condition"]), path
        toks = r["output_token_ids"]
        assert toks and r["first_token_id"] == toks[0] and len(toks) == r["generated_tokens"] <= 256
        assert r["finish_reason"] == "eos" or (r["finish_reason"] == "length" and len(toks) == 256)
        if r["donor"] is None:
            assert r["input_tokens"] == len(r["input_ids"])
        yield r


def generate(cfg, requests, folder, tasks, arms, devices):
    jobs = jobs_for(folder, list(tasks), arms)
    jobs = [job for job in jobs if job["arms"]]
    plans = folder / "GENERATION_PLAN.json"
    consistent(plans, {"config_sha256": digest(CONFIG), "jobs": jobs})
    launch(folder, "generate", [job for job in jobs if not Path(job["output"]).is_file()], devices, cfg)
    output = folder / "generations.jsonl"
    proof = folder / "GENERATION_COMPLETE.json"
    expected_rows = sum(len(job["qids"]) * len(job["arms"]) for job in jobs)
    if proof.is_file():
        seal = read(proof)
        assert seal["plan_sha256"] == digest(plans) and seal["rows"] == expected_rows
        assert seal["sha256"] == digest(output)
    else:
        def rows():
            for job in jobs:
                yield from generation_rows(Path(job["output"]), job)
        atomic(output, rows(), jsonl=True)
        atomic(proof, {"plan_sha256": digest(plans), "rows": expected_rows, "sha256": digest(output),
                       "shards": {job["output"]: digest(Path(job["output"])) for job in jobs}})
    return output


@lru_cache(maxsize=1)
def archive_r1_batches():
    archive = SOURCE / "G0"
    plan_path = archive / "GENERATION_PLAN.json"
    receipt = read(archive / "GENERATION_COMPLETE.json")
    assert digest(plan_path) == receipt["generation_plan_sha256"]
    plan = read(plan_path)
    assert digest(archive / "CONFIG.json") == plan["config_sha256"]
    jobs = {(job["condition"], qid): job for job in plan["tasks"]
            if job["condition"] in ("T", "X") for qid in job["qids"]}
    return archive, jobs, receipt["output_sha256"]


@lru_cache(maxsize=8)
def archive_r1_rows(batch_id, condition):
    archive, _, expected_files = archive_r1_batches()
    path = archive / "generation" / batch_id / "R1_neutral.jsonl"
    file_sha = digest(path)
    assert file_sha == expected_files[str(path)]
    rows = indexed(path)
    assert all((r["condition"], r["arm"]) == (condition, "R1_neutral") for r in rows.values())
    return rows, file_sha


def recover_native_donor_rows(cfg, requests, adapter, job, observed, mismatches):
    archive, jobs, _ = archive_r1_batches()
    old_config = read(archive / "CONFIG.json")
    c, qids = job["condition"], job["qids"]
    prompt = cfg["prompts"][job["prompt"]]
    assert old_config["model"] == cfg["model"] and old_config["revision"] == cfg["revision"]
    assert old_config["prompts"]["R1_neutral"] == prompt
    assert old_config["decoder"]["max_new_tokens"] == cfg["decoder"]["max_new_tokens"]
    assert old_config["decoder"]["do_sample"] == cfg["decoder"]["do_sample"] == False

    def replay(panel):
        encoded = adapter.encode(inputs_for(requests, panel, c), prompt, PACK[c])
        return adapter.generate(encoded, capture=True, cap=cfg["decoder"]["max_new_tokens"])[:2]

    def full_match(row, expected):
        return all(row[key] == expected[key] for key in ("output_token_ids", "finish_reason"))

    verified_heads, details, deferred = {}, {}, defaultdict(list)
    for i in mismatches:
        q = qids[i]
        assert requests[q]["split"] == "train"
        task = jobs[c, q]
        batch_id = task["id"]
        source_rows, checksum = archive_r1_rows(batch_id, c)
        reference = source_rows[q]
        assert reference["first_token_id"] == job["expected_first_tokens"][i]
        records, heads = replay([q])
        single, = records
        assert single["input_ids"] == job["expected_prompt_ids"][i], (job["id"], q, "singleton input")
        details[i] = {"question_id": q, "archive_batch": batch_id, "archive_sha256": checksum,
                      "initial_first_token": observed[i]["first_token_id"],
                      "archive_first_token": reference["first_token_id"],
                      "archive_output_tokens": reference["output_token_ids"],
                      "singleton_output_tokens": single["output_token_ids"],
                      "singleton_finish_reason": single["finish_reason"]}
        if full_match(single, reference):
            assert single["first_token_id"] == job["expected_first_tokens"][i]
            verified_heads[i] = heads[0].clone()
            details[i].update(accepted_replay="training_singleton", accepted_first_token=single["first_token_id"],
                              accepted_output_tokens=single["output_token_ids"])
        else:
            deferred[batch_id].append(i)

    # Replay the exact archived native forward if a training singleton changes behavior.
    # Only verified training target rows are retained in the donor tensor.
    for batch_id, offsets in deferred.items():
        panel = jobs[c, qids[offsets[0]]]["qids"]
        reference, _ = archive_r1_rows(batch_id, c)
        assert list(reference) == panel
        records, heads = replay(panel)
        assert all(row["input_tokens"] == reference[q]["input_tokens"] and full_match(row, reference[q])
                   for q, row in zip(panel, records, strict=True)), (batch_id, "full archived batch parity")
        for i in offsets:
            q = qids[i]
            j = panel.index(q)
            assert records[j]["input_ids"] == job["expected_prompt_ids"][i]
            assert records[j]["first_token_id"] == job["expected_first_tokens"][i]
            verified_heads[i] = heads[j].clone()
            details[i].update(accepted_replay="archived_batch",
                              accepted_first_token=records[j]["first_token_id"],
                              accepted_output_tokens=records[j]["output_token_ids"],
                              archived_batch_count=len(panel),
                              archived_batch_holdout_companions=sum(requests[q]["split"] == "val" for q in panel))
    assert set(verified_heads) == set(mismatches)
    return verified_heads, {i: r["accepted_first_token"] for i, r in details.items()}, list(details.values())


def save_take(output, tensor, qids, parity=None):
    from safetensors.torch import save_file

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"question_ids": json.dumps(qids)}
    if parity is not None:
        proof = path.with_suffix(".parity.json")
        atomic(proof, parity)
        metadata["parity_receipt_sha256"] = digest(proof)
        metadata["parity_replays"] = json.dumps(parity["replays"])
    temp = path.with_suffix(".tmp")
    save_file({"heads": tensor.cpu().contiguous()}, temp, metadata=metadata)
    temp.replace(path)


def capture(cfg, requests, adapter, job, recover=None):
    import torch

    qids, condition, prompt = job["qids"], job["condition"], job["prompt"]
    encoded = adapter.encode(inputs_for(requests, qids, condition), cfg["prompts"][prompt], PACK[condition])
    observed, heads, _, _ = adapter.generate(encoded, capture=True, cap=1)
    assert [row["input_ids"] for row in observed] == job["expected_prompt_ids"], job["id"]
    active = job["active"]
    first_tokens = [row["first_token_id"] for row in observed]
    expected = job["expected_first_tokens"]
    mismatches = [i for i, (live, frozen) in enumerate(zip(first_tokens, expected, strict=True)) if live != frozen]
    parity = None
    if recover is None and prompt == "R" and Path(cfg["model"]).name == "Qwen3-VL-8B-Instruct":
        recover = recover_native_donor_rows
    if mismatches and recover is not None:
        recovered, replay_tokens, replays = recover(cfg, requests, adapter, job, observed, mismatches)
        heads = torch.stack([recovered.get(i, heads[i]) for i in active])
        for i, token in replay_tokens.items():
            first_tokens[i] = token
        parity = {"config_sha256": digest(CONFIG), "job_id": job["id"], "condition": condition, "replays": replays}
        print(f"{job['id']} restored archived donor parity on {[qids[i] for i in mismatches]}", flush=True)
    else:
        heads = heads[active]
    assert first_tokens == expected, (job["id"], [qids[i] for i in mismatches])
    save_take(job["output"], heads, [qids[i] for i in active], parity=parity)


def energy_batch(cfg, requests, adapter, job):
    condition = job["condition"]
    groups = inputs_for(requests, job["qids"], condition)
    with adapter.image_cache():
        heads = [adapter.generate(adapter.encode(groups, cfg["prompts"][prompt], PACK[condition]),
                                  capture=True, cap=1)[1] for prompt in job["prompts"]]
    values = (heads[0].float() - heads[1].float()).square().sum(dim=(0, 3))
    atomic(Path(job["output"]), {"qids": job["qids"], "energy_sum": values.flatten().cpu().tolist()})


def measure_batch(cfg, requests, adapter, job):
    import torch

    condition = job["condition"]
    groups = inputs_for(requests, job["qids"], condition)
    mode = PACK[condition]
    receiver, donor = ("M", "R") if job["direction"] == "forward" else ("R", "M")
    with torch.inference_mode(), adapter.image_cache() if mode == "image" else nullcontext():
        encoded = adapter.encode(groups, cfg["prompts"][receiver], mode)
        donor_input = adapter.encode(groups, cfg["prompts"][donor], mode)
        supply, _ = adapter.collect_wo(donor_input)

        def magnitude(indices):
            with adapter.intervene_heads(encoded, indices=indices, donor=supply, measure=True) as receipt:
                adapter.prefill_logits(encoded)
            return float(torch.stack(receipt["squared_norm"]).sum())

        target = magnitude(job["target"])
        values = {row["id"]: magnitude(row["indices"]) for row in job["candidates"]}
    atomic(Path(job["output"]), {"qids": job["qids"], "target_sq_sum": target, "group_sq_sums": values})


def native_confidence(cfg, requests, adapter, job):
    encoded = adapter.encode(inputs_for(requests, job["qids"], job["condition"]),
                             cfg["prompts"][job["prompt"]], PACK[job["condition"]])
    logits = adapter.prefill_logits(encoded).float().log_softmax(-1)
    result = [{"question_id": q, "p_first_token": float(logits[i, observed].exp()),
               "prefill_argmax_matches_archive": int(logits[i].argmax()) == observed}
              for i, (q, observed) in enumerate(zip(job["qids"], job["first_token_ids"], strict=True))]
    atomic(Path(job["output"]), result, jsonl=True)


def worker(cfg, path, gpu):
    import torch
    from adapter import OneVisionAdapter

    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    limit = int(os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"])
    torch.cuda.set_per_process_memory_fraction(min(1, limit / torch.cuda.get_device_properties(0).total_memory), 0)
    manifest = read(path)
    assert manifest["config_sha256"] == digest(CONFIG)
    adapter = OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    geometry = cfg["geometry"]
    assert (adapter.n_layers, adapter.heads_per_layer, adapter.kv_heads, adapter.head_dim) == tuple(
        geometry[k] for k in ("layers", "heads", "kv_heads", "head_dim"))
    requests = request_rows(cfg)
    try:
        for job in manifest["work"][gpu]:
            output = Path(job["output"])
            if output.is_file():
                continue
            if job["phase"] == "generate":
                atomic(output, generate_batch(cfg, requests, adapter, job), jsonl=True)
            elif job["phase"] == "native_confidence":
                with torch.inference_mode():
                    native_confidence(cfg, requests, adapter, job)
            elif job["phase"] == "capture":
                capture(cfg, requests, adapter, job)
            elif job["phase"] == "energy":
                energy_batch(cfg, requests, adapter, job)
            elif job["phase"] == "measure":
                measure_batch(cfg, requests, adapter, job)
            else:
                raise ValueError(job["phase"])
            print(f"{job['phase']} {job['id']} {len(job['qids'])}", flush=True)
    finally:
        adapter.close()
