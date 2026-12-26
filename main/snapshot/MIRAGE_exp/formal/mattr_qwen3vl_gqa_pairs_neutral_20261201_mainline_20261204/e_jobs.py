from pathlib import Path
"""Reuse the common E job runner with OneVision-specific token validation."""

from collections import defaultdict
from functools import lru_cache
from onevision_protocol import MODEL, NATIVE_CONFIG, digest, load_source, lines, read, results

_core = load_source("_onevision_neutral_e_jobs", "e_jobs_impl.py", Path(__file__).resolve().parent)
CORE, PACK = _core.CORE, _core.PACK
batches, consistent, generate = _core.batches, _core.consistent, _core.generate
launch, launch_training, request_rows = _core.launch, _core.launch_training, _core.request_rows
source_tools, train_lanes, worker = _core.source_tools, _core.train_lanes, _core.worker
generate_batch = _core.generate_batch


@lru_cache(maxsize=1)
def native_lengths():
    values = read(results("Adapter") / "TOKEN_LENGTHS.json")
    return {(mode, q): size for mode, items in values.items() for q, size in items.items()}


@lru_cache(maxsize=1)
def eos_ids():
    value = read(MODEL / "generation_config.json")["eos_token_id"]
    return {value} if isinstance(value, int) else set(value)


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



@lru_cache(maxsize=2)
def donor_archive(condition):
    root = results("Native") / {"T": "T_candidates", "X": "SOX_selected"}[condition]
    plan = root / "GENERATION_PLAN.json"
    receipt = read(root / "GENERATION_COMPLETE.json")
    assert digest(plan) == receipt["plan_sha256"]
    frozen = read(plan)
    assert frozen["config_sha256"] == digest(NATIVE_CONFIG)
    tasks = {q: batch for batch in frozen["jobs"] if batch["condition"] == condition
             and any(a["arm"] == "R1_neutral" for a in batch["arms"]) for q in batch["qids"]}
    return tasks, receipt["shards"]


@lru_cache(maxsize=16)
def donor_reference(output, checksum):
    assert digest(output) == checksum
    return {row["question_id"]: row for row in lines(output) if row["arm"] == "R1_neutral"}


def recover_donor(cfg, requests, adapter, job, observed, mismatches):
    condition, qids = job["condition"], job["qids"]
    frozen = read(NATIVE_CONFIG)
    assert all(frozen[k] == cfg[k] for k in ("model", "revision", "decoder"))
    prompt = cfg["prompts"]["R"]
    assert prompt == frozen["prompts"]["R"]
    tasks, checksums = donor_archive(condition)

    def replay(ids):
        enc = adapter.encode(_core.inputs_for(requests, ids, condition), prompt, PACK[condition])
        return adapter.generate(enc, capture=True, cap=cfg["decoder"]["max_new_tokens"])[:2]

    def same(row, reference):
        return all(row[k] == reference[k] for k in ("input_ids", "output_token_ids", "finish_reason"))

    tensors, receipts, deferred = {}, {}, defaultdict(list)
    for i in mismatches:
        q = qids[i]
        assert requests[q]["split"] == "train"
        output = tasks[q]["output"]
        reference = donor_reference(output, checksums[output])[q]
        assert reference["input_ids"] == job["expected_prompt_ids"][i]
        assert reference["first_token_id"] == job["expected_first_tokens"][i]
        records, heads = replay([q])
        receipts[i] = {"question_id": q, "archive_path": output, "archive_sha256": checksums[output],
                       "initial_first_token": observed[i]["first_token_id"],
                       "archive_first_token": reference["first_token_id"],
                       "archive_output_tokens": reference["output_token_ids"],
                       "singleton_output_tokens": records[0]["output_token_ids"],
                       "archive_finish_reason": reference["finish_reason"]}
        if same(records[0], reference):
            tensors[i] = heads[0].clone()
            receipts[i]["accepted_replay"] = "training_singleton"
        else:
            deferred[output].append(i)

    for output, rows in deferred.items():
        panel = tasks[qids[rows[0]]]["qids"]
        reference = donor_reference(output, checksums[output])
        records, heads = replay(panel)
        for i in rows:
            q = qids[i]
            j = panel.index(q)
            if not same(records[j], reference[q]):
                raise ValueError(f"Original OneVision batch did not replay the archived R1 answer for {q}")
            tensors[i] = heads[j].clone()
            receipts[i].update(accepted_replay="archived_batch", archived_batch_count=len(panel))

    return tensors, {i: row["archive_first_token"] for i, row in receipts.items()}, list(receipts.values())


def capture(cfg, requests, adapter, job):
    _core_capture(cfg, requests, adapter, job, recover=recover_donor if job["prompt"] == "R" else None)


_core_capture = _core.capture
_core.capture = capture
_core.native_lengths = native_lengths
_core.generation_rows = generation_rows

_core.native_lengths = load_source("_mainline_qwen_lengths", "e_jobs.py").native_lengths

from full_workers import bind_jobs
bind_jobs(_core, globals())
