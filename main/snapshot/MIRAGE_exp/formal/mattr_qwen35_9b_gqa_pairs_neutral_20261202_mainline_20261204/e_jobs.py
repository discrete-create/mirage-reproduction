from pathlib import Path
"""Reuse the common E job runner with OneVision-specific token validation."""

from functools import lru_cache, partial

import gpu_supervisor
from gpu_shared import allocator_bytes, available_inventory, invoke_torchcast
from model_qwen35_9b import NATIVE_EOS
from onevision_protocol import MODEL, load_source, lines, read, results

_core = load_source("_onevision_neutral_e_jobs", "e_jobs_impl.py", Path(__file__).resolve().parent)
CORE, PACK = _core.CORE, _core.PACK
batches, consistent, generate = _core.batches, _core.consistent, _core.generate
launch_training, request_rows = _core.launch_training, _core.request_rows
_launch = _core.launch
train_lanes, worker = _core.train_lanes, _core.worker
_source_tools = _core.source_tools
_generate_batch = _core._generate_batch
_capture = _core.capture


@lru_cache(maxsize=1)
def source_tools():
    _, judge, short, e2 = _source_tools()
    judge.invoke = partial(invoke_torchcast, judge)
    return gpu_supervisor, judge, short, e2


def launch(folder, tag, jobs, devices, cfg):
    if not jobs:
        return
    admitted = available_inventory()
    if tag == "donor" and any("native_batches" in job for job in jobs):
        admitted = {gpu: card for gpu, card in admitted.items() if allocator_bytes(card[1]) >= 40_000_000_000}
    eligible = [gpu for gpu in devices if int(gpu) in admitted] or list(map(str, admitted))
    if not eligible:
        raise RuntimeError(f"No H20 has enough shared memory headroom for {tag}")
    return _launch(folder, tag, jobs, eligible, cfg)


def generate_batch(cfg, requests, adapter, job):
    import torch
    try:
        rows = _generate_batch(cfg, requests, adapter, job)
        return [{**row, "decode_batch_qids": job["qids"]} for row in rows]
    except torch.cuda.OutOfMemoryError:
        if len(job["qids"]) == 1:
            raise
    torch.cuda.empty_cache()
    qids = job["qids"]
    middle = len(qids) // 2
    parts = [generate_batch(cfg, requests, adapter, {**job, "qids": cast})
             for cast in (qids[:middle], qids[middle:])]
    by_key = {(row["arm"], row["question_id"]): row for part in parts for row in part}
    return [by_key[arm["arm"], qid] for arm in job["arms"] for qid in qids]


def capture(cfg, requests, adapter, job):
    import torch

    if "native_batches" not in job:
        return _capture(cfg, requests, adapter, job)
    condition, prompt = job["condition"], job["prompt"]
    captures = {}
    for source in job["native_batches"]:
        qids = source["qids"]
        encoded = adapter.encode(_core.inputs_for(requests, qids, condition), cfg["prompts"][prompt], PACK[condition])
        rows, heads, _, _ = adapter.generate(encoded, capture=True, cap=1)
        for index in source["active"]:
            q = job["qids"][index]
            offset = qids.index(q)
            expected = job["expected_first_tokens"][index]
            actual = rows[offset]["first_token_id"]
            if rows[offset]["input_ids"] != job["expected_prompt_ids"][index] or actual != expected:
                raise ValueError(f"Native Qwen3.5 donor replay disagrees for {condition}/{q}: {actual} vs {expected}")
            captures[index] = heads[offset].clone()
    active = job["active"]
    _core.save_take(job["output"], torch.stack([captures[i] for i in active]), [job["qids"][i] for i in active])


@lru_cache(maxsize=1)
def native_lengths():
    values = read(results("Adapter") / "TOKEN_LENGTHS.json")
    return {(mode, q): size for mode, items in values.items() for q, size in items.items()}


@lru_cache(maxsize=1)
def eos_ids():
    return set(NATIVE_EOS)


def generation_rows(path, job):
    wanted = ((arm["arm"], q) for arm in job["arms"] for q in job["qids"])
    for row, (arm, q) in zip(lines(path), wanted, strict=True):
        if (row["arm"], row["question_id"], row["condition"]) != (arm, q, job["condition"]):
            raise ValueError(f"Wrong OneVision generation row in {path}")
        validate_generation(row)
        if row["donor"] is None:
            assert row["input_tokens"] == len(row["input_ids"])
        yield row


def validate_generation(row):
    tokens = row["output_token_ids"]
    assert tokens and row["first_token_id"] == tokens[0] and len(tokens) == row["generated_tokens"] <= 256
    assert ("eos" if tokens[-1] in eos_ids() else "length") == row["finish_reason"]
    assert not eos_ids().intersection(tokens[:-1])
    assert row["finish_reason"] == "eos" or len(tokens) == 256



_core.native_lengths = native_lengths
_core.generation_rows = generation_rows

_core.source_tools = source_tools
_core.generate_batch = generate_batch

_core.launch = launch

_core.capture = capture

from full_workers import bind_jobs
bind_jobs(_core, globals())
