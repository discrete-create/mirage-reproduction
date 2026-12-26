"""Apply the Table 27 semantic rubric to the B1 T/ORIG generations."""
import argparse
import os
import sys

from run_swaps import ALLOCATOR_LIMIT, ARCHIVE, MODELS, OUT, SHAM_REQ, TC, atomic_json, device_peaks
from common import TORCHCAST_MODEL, TORCHCAST_REVISION, read_json, read_jsonl, write_jsonl

sys.path.insert(0, str(TC))
import runtime


def capped_worker(gpu, model, jobs, results):
    if str(gpu) not in ("1", "2"):
        raise ValueError("Torchcast can only use assigned devices")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_LIMIT / total, 0)
    runtime._worker(gpu, model, jobs, results)


def run_torchcast(cases, decisions, gpus):
    from common import TORCHCAST_MODEL, TORCHCAST_REVISION

    original = runtime._worker
    runtime._worker = capped_worker
    try:
        with runtime.DecisionPool(gpus) as pool:
            result = pool.decide(read_jsonl(cases))
    finally:
        runtime._worker = original
    assert all(row["_torchcast"] == {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION,
                                    "gpu": int(gpus)} for row in result)
    write_jsonl(decisions, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("qwen3vl", "gemma3_4b"))
    args = p.parse_args()
    gpu = MODELS[args.model][0]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu:
        p.error(f"Use CUDA_VISIBLE_DEVICES={gpu}")
    cache = OUT / "cache" / f"gpu{gpu}"
    os.environ.update(TRITON_CACHE_DIR=str(cache / "triton"), XDG_CACHE_HOME=str(cache),
                      CUDA_CACHE_PATH=str(cache / "cuda"), TMPDIR=str(cache / "tmp"),
                      PYTHONDONTWRITEBYTECODE="1")
    from tc_judge_helper import score_rows_with_torchcast
    import tc_judge_helper

    setup = read_json(OUT / f"setup_{args.model}.json")
    requests = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    rows = []
    for path in sorted((OUT / f"batches_{args.model}").glob("*.json")):
        batch = read_json(path)
        for condition, result in batch["rows"].items():
            if condition == "T/ORIG" or condition.startswith("std/"):
                for q, r in zip(batch["question_ids"], result, strict=True):
                    rows.append({**r, "question_id": q, "condition_name": condition, "condition": "T",
                                 "question": requests[q]["question"], "property": requests[q]["property"]})
    n = MODELS[args.model][-1]
    assert len(rows) == n * (1 + 2 * len(setup["sigma_u_intervention"]))
    tc_judge_helper.run_torchcast = run_torchcast
    work = OUT / f"judge_{args.model}"
    with device_peaks([int(gpu)], OUT / f"memory_judge_{args.model}.json"):
        score_rows_with_torchcast(rows, work, gpus=gpu)
    write_jsonl(work / "SCORED.jsonl", rows)
    atomic_json(work / "provenance.json", {
        "model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "gpu": int(gpu),
        "batch_config": str(TC / "batch_config.json"),
    })


if __name__ == "__main__":
    main()
