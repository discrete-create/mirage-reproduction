"""Resume and seal native OneVision generation, prefill capture and patch shards."""

from collections import Counter
from contextlib import nullcontext
from functools import lru_cache
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from onevision_protocol import CONFIG, ROOT, SOURCE, atomic, digest, indexed, lines, read

STAGE_SCRIPT = ROOT / "e_pipeline.py"
PAIR = SOURCE.parent
FORMAL = PAIR.parent
CORE = FORMAL / "mirage_circuits_v22_20261116"
PACK = {"T": "image", "S": "image", "O": "image", "X": "text"}


@lru_cache(maxsize=1)
def source_tools():
    # Import the established resident supervisor and rubric modules. Their public
    # helpers accept new destinations; no Qwen result tables are opened here.
    for path in (SOURCE, SOURCE / "E1", CORE, FORMAL,
                 PAIR / "m_short_format_full10000",
                 FORMAL / "mattr_qwen3vl_gqa_m32_patching_20261126",
                 PAIR / "mlp_separate_budget_all_templates",
                 PAIR / "screened_head_mlp_patching_all_templates",
                 FORMAL / "mirage_mechanism_acl_20261127" / "evidence"):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    from run_short_m import gpu_stage
    import judge
    import review_short_m
    import review_e2e3
    assert Path(judge.__file__).resolve() == FORMAL / "mirage_mechanism_acl_20261127/evidence/judge.py"
    return gpu_stage, judge, review_short_m, review_e2e3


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
    assert set(requests) == set(cfg["qids"])
    return requests


def batches(cfg, requests, conditions, qids, *, prefix=""):
    # The native 384x384 any-resolution grid can produce well over 729 tokens
    # per input. Keep image batches bounded independently of Qwen token counts.
    decoder = cfg["decoder"]
    limits = {"text": decoder["max_batch_size"],
              "image": min(decoder.get("image_batch_size", 8), decoder["max_batch_size"])}
    wanted = set(qids)
    for condition in conditions:
        active = [q for q in cfg["qids"] if q in wanted and (condition == "X" or requests[q]["paths"].get(condition))]
        active.sort(key=lambda q: (requests[q]["split"],
                    (tuple(requests[q]["source_dimensions"]) if condition != "X" else ()),
                    len(requests[q]["question"]), q))
        limit = limits[PACK[condition]]
        for split in ("train", "val"):
            cohort = [q for q in active if requests[q]["split"] == split]
            for i in range(0, len(cohort), limit):
                q = cohort[i:i + limit]
                yield {"id": f"{prefix}{condition}_{split}_{i // limit:04d}", "condition": condition,
                       "qids": q, "weight": len(q) * (1900 if condition != "X" else 150)}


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
    if not devices:
        raise ValueError("Resident OneVision work requires at least one allocated GPU")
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


def save_take(output, tensor, qids):
    from safetensors.torch import save_file

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    save_file({"heads": tensor.cpu().contiguous()}, temp, metadata={"question_ids": json.dumps(qids)})
    temp.replace(path)


def capture(cfg, requests, adapter, job):
    qids, condition, prompt = job["qids"], job["condition"], job["prompt"]
    encoded = adapter.encode(inputs_for(requests, qids, condition), cfg["prompts"][prompt], PACK[condition])
    observed, heads, _, _ = adapter.generate(encoded, capture=True, cap=1)
    assert [row["input_ids"] for row in observed] == job["expected_prompt_ids"], job["id"]
    assert [row["first_token_id"] for row in observed] == job["expected_first_tokens"], job["id"]
    active = job["active"]
    save_take(job["output"], heads[active], [qids[i] for i in active])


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
