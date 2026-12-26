"""Probe Qwen3.5-9B H20 batch sizes with the formal GQA generation budget."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import random
from statistics import median
from threading import Event
from time import monotonic

from gpu_shared import MIN_ALLOCATOR, allocator_bytes
from onevision_protocol import LIMIT, MODEL, REVISION, atomic, base_config, indexed, load_path, load_source, read, results
from adapter import NativeAdapter, integration

_telemetry = load_source("_onevision_neutral_gpu_telemetry", "batch_sweep.py")
card_bytes, telemetry = _telemetry.card_bytes, _telemetry.telemetry

IMAGE_CUT = 320
LENGTHS = {role: results("Adapter") / f"TOKEN_LENGTHS{'' if role == 'R' else '_M'}.json"
           for role in ("M", "R")}
TRIALS = {
    "T_short": ("T", (4, 8, 16, 32, 64, 96, 128)),
    "T_long": ("T", (2, 4, 8, 16, 24, 32, 48, 64)),
    "X": ("X", (8, 16, 32, 64, 128)),
}


def token_lengths(processor, rows, prompt, mode):
    module = integration(MODEL)
    rendered = [NativeAdapter.render(processor, row["question"], prompt, mode, module) for row in rows]
    ids = processor.tokenizer(rendered, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    if mode == "image":
        image_sizes = [(row["source_dimensions"][1], row["source_dimensions"][0]) for row in rows]
        image_tokens = processor._get_num_multimodal_tokens(image_sizes=image_sizes).num_image_tokens
        return [len(tokens) + count - 1 for tokens, count in zip(ids, image_tokens, strict=True)]
    return [len(tokens) for tokens in ids]


def panel(cfg, bucket, condition, role, max_batch):
    requests = indexed(cfg["requests"])
    mode = "text" if condition == "X" else "image"
    ref_lengths = read(LENGTHS["R"])[mode]
    lengths = read(LENGTHS[role])[mode] if role != "R" else ref_lengths
    assert set(ref_lengths) == set(lengths) == set(requests)
    ranked = sorted((ref, q, lengths[q]) for q, ref in ref_lengths.items()
                    if bucket == "X" or (ref <= IMAGE_CUT) == (bucket == "T_short"))
    if len(ranked) < max_batch + 8:
        raise ValueError(f"Insufficient GQA rows in {bucket}")
    maximum = ranked.pop()
    rng = random.Random(20261202 + ord(condition) + (1 if bucket.endswith("long") else 0))
    if bucket == "T_long":
        # Include many near-maximum visual grids, as the longest formal shards group by length.
        with_large_grids = ranked[-(max_batch // 2 + 1):]
        mixed = ranked[:-(max_batch // 2 + 1)]
        rng.shuffle(mixed)
        ranked = [maximum, *(item for pair in zip(with_large_grids[::-1], mixed) for item in pair)]
    else:
        rng.shuffle(ranked)
        ranked = [maximum, *ranked[:max_batch + 7]]
    return [(ref, length, {**requests[q], "image_path": None if condition == "X" else requests[q]["paths"]["T"]})
            for ref, q, length in ranked]


def run(gpu, bucket, role, output):
    import torch

    cfg = base_config()
    baseline = card_bytes(gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise RuntimeError(f"GPU {gpu} is incorrectly assigned")
    allocator = allocator_bytes(baseline, 40_000_000_000)
    if allocator < MIN_ALLOCATOR:
        raise RuntimeError(f"GPU {gpu} lacks memory headroom at a baseline of {baseline} bytes")
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(allocator)
    condition, candidates = TRIALS[bucket]
    mode = "text" if condition == "X" else "image"
    prompt = cfg["prompts"][role]
    cap = cfg["decoder"]["max_new_tokens"]
    peak = [baseline]
    stop = Event()
    runs = []
    start_run = monotonic()

    def trial(adapter, selected):
        enc = adapter.encode([row for _, _, row in selected], prompt, mode)
        lengths = enc["attention_mask"].sum(dim=-1).tolist()
        if lengths != [n for _, n, _ in selected]:
            raise ValueError(f"Estimated lengths disagree with native encoding: {lengths}")
        rows = adapter.generate(enc, cap=cap)[0]
        torch.cuda.synchronize()
        return rows

    with ThreadPoolExecutor(max_workers=1) as executor:
        monitor = executor.submit(telemetry, gpu, stop, peak)
        try:
            adapter = NativeAdapter.from_pretrained(MODEL)
            selected = panel(cfg, bucket, condition, role, max(candidates))
            pilot = trial(adapter, selected[:candidates[0]])
            longest = max(range(1, len(pilot)), key=lambda index: pilot[index]["generated_tokens"])
            selected.insert(1, selected.pop(longest))
            for n in candidates:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                measurements = []
                try:
                    for _ in range(3):
                        start = monotonic()
                        current = trial(adapter, selected[:n])
                        if measurements and current != records:
                            raise ValueError(f"Qwen3.5 returned different answers on repeat trials at batch {n}")
                        records = current
                        measurements.append(monotonic() - start)
                except torch.cuda.OutOfMemoryError as error:
                    atomic(output.with_stem(output.stem + "_FAILURE"), {"batch_size": n, "error": str(error)})
                    print(bucket, role, n, type(error).__name__, flush=True)
                    if not runs:
                        raise
                    break
                elapsed = median(measurements)
                runs.append({
                    "batch_size": n, "seconds": elapsed, "trial_seconds": measurements, "samples_per_second": n / elapsed,
                    "input_tokens_min": min(row["input_tokens"] for row in records),
                    "input_tokens_max": max(row["input_tokens"] for row in records),
                    "reference_input_tokens_max": selected[0][0],
                    "generated_tokens_max": max(row["generated_tokens"] for row in records),
                    "generated_tokens_min": min(row["generated_tokens"] for row in records),
                    "finish_reasons": dict(Counter(row["finish_reason"] for row in records)),
                    "strict_none": sum(row["response"].strip() == "None" and row["finish_reason"] == "eos" for row in records),
                    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "sampled_whole_card_bytes": card_bytes(gpu),
                    "sample_qids": [row["question_id"] for _, _, row in selected[:n]],
                })
                atomic(output.with_stem(output.stem + "_PROGRESS"), {"runs": runs})
                print(bucket, role, n, elapsed, runs[-1]["finish_reasons"], flush=True)
                if n == candidates[0]:
                    atomic(output.with_name(output.stem + "_EXAMPLES.jsonl"), ({
                        **record, "question_id": selected[i][-1]["question_id"], "condition": condition,
                        "arm": "M" if role == "M" else "R1_neutral", "mode": mode,
                    } for i, record in enumerate(records)), jsonl=True)
            adapter.close()
            del adapter
            torch.cuda.empty_cache()
        finally:
            stop.set()
            monitor.result()
    atomic(output, {"complete": True, "model": str(MODEL), "revision": REVISION, "gpu": gpu,
                    "loaded_checkpoint": str(load_path()),
                    "condition": condition, "bucket": bucket, "prompt": role, "runs": runs,
                    "generation_cap": cap, "elapsed_seconds": monotonic() - start_run,
                    "device_baseline_bytes": baseline, "allocator_cap_bytes": allocator,
                    "whole_card_limit_bytes": LIMIT, "whole_card_peak_bytes": peak[0]})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--bucket", choices=TRIALS, required=True)
    cli.add_argument("--role", choices=("M", "R"), required=True)
    args = cli.parse_args()
    run(args.gpu, args.bucket, args.role, results("Adapter") / f"BATCH_{args.bucket}_{args.role}.json")
