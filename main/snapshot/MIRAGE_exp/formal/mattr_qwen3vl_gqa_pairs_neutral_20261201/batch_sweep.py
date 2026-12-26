"""Benchmark greedy complete-answer batches on one admitted H20."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import subprocess
from threading import Event
from time import monotonic

from onevision_protocol import LIMIT, ROOT, SOURCE, atomic, base_config, indexed, read, results


def card_bytes(gpu):
    return int(subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    ).strip()) * 2**20


def telemetry(gpu, stop, peak):
    while not stop.is_set():
        used = card_bytes(gpu)
        peak[0] = max(peak[0], used)
        if used > LIMIT:
            # Abort the worker process immediately if the assigned whole card crosses the experiment limit.
            os._exit(88)
        stop.wait(.1)


def samples(cfg, prompt):
    requests = indexed(cfg["requests"])
    g0_plan = read(SOURCE / "G0/GENERATION_PLAN.json")
    sizes = {}
    for task in g0_plan["tasks"]:
        condition = task["condition"]
        if condition not in ("T", "X"):
            continue
        for q, size in zip(task["qids"], task["R1_full_lengths"], strict=True):
            if requests[q]["split"] == "train":
                sizes[condition, q] = size - g0_plan["deleted_token_count"]
    archived = {c: indexed(SOURCE / "G0/references" / c / "M.jsonl") for c in ("T", "X")} if prompt == "M" else {}
    for condition in ("T", "X"):
        rows = sorted((n, q) for (c, q), n in sizes.items() if c == condition)
        cuts = sorted({rows[len(rows) // 3][0], rows[len(rows) * 2 // 3][0], rows[-1][0]})
        low = 0
        for high in cuts:
            eligible = [item for item in rows if low < item[0] <= high]
            rng = random.Random(20261201 + high + ord(condition))
            # The max-length case sits in each evaluated batch, while other rows span its bin.
            fixed, others = [eligible[-1]], eligible[:-1]
            if prompt == "M":
                longest_reply = max(others, key=lambda item: archived[condition][item[1]]["generated_tokens"])
                fixed.append(longest_reply)
                others.remove(longest_reply)
            rng.shuffle(others)
            panel = (fixed + others)[:128]
            yield condition, low + 1, high, len(eligible), [
                (n if prompt == "R" else archived[condition][q]["input_tokens"],
                 {**requests[q], "image_path": requests[q]["paths"].get("T")}) for n, q in panel
            ]
            low = high


def run(gpu, output, prompt):
    baseline = card_bytes(gpu)
    if baseline > 256 * 2**20:
        raise ValueError(f"GPU {gpu} is not idle ({baseline} bytes)")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu)
    cfg = base_config()
    allocator = LIMIT - baseline - 12_000_000_000
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(allocator)
    from adapter import NativeAdapter
    import torch

    peak = [baseline]
    selected, runs = {}, []
    progress = output.with_stem(output.stem + "_PROGRESS")
    active = Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        sampling = executor.submit(telemetry, gpu, active, peak)
        try:
            adapter = NativeAdapter.from_pretrained(cfg["model"], device="cuda:0")
            for condition, low, high, population, panel in samples(cfg, prompt):
                mode = "text" if condition == "X" else "image"
                maximum = min(128, len(panel))
                if mode == "image":
                    maximum = min(maximum, cfg["decoder"]["image_max_estimated_padded_tokens"] // high)
                candidates = sorted({n for n in (8, 16, 32, 64, 96, 128, maximum) if n <= maximum})
                bucket = []
                for n in candidates:
                    rows = [row for _, row in panel[:n]]
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    try:
                        times = []
                        with torch.inference_mode():
                            # One warmup with the actual prompts, complete greedy decode and EOS.
                            encoded = adapter.encode(rows, cfg["prompts"][prompt], mode)
                            observed_lengths = encoded["attention_mask"].sum(-1).tolist()
                            assert observed_lengths == [size for size, _ in panel[:n]], (condition, low, high, observed_lengths)
                            adapter.generate(encoded, cap=cfg["decoder"]["max_new_tokens"])
                            del encoded
                            for _ in range(2):
                                torch.cuda.synchronize()
                                start = monotonic()
                                encoded = adapter.encode(rows, cfg["prompts"][prompt], mode)
                                answers, _, _, _ = adapter.generate(encoded, cap=cfg["decoder"]["max_new_tokens"])
                                torch.cuda.synchronize()
                                times.append(monotonic() - start)
                                del encoded
                        entry = {"status": "ok", "seconds": times, "samples_per_second": 2 * n / sum(times),
                                 "finish_reasons": dict(Counter(row["finish_reason"] for row in answers)),
                                 "max_generated_tokens": max(row["generated_tokens"] for row in answers)}
                    except torch.cuda.OutOfMemoryError as exc:
                        entry = {"status": "oom", "error": str(exc)}
                    entry.update(condition=condition, input_tokens_min=low, input_tokens_max=high,
                                 population=population, batch_size=n, peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                                 sampled_card_bytes=card_bytes(gpu), whole_card_peak_so_far_bytes=peak[0],
                                 sample_qids=[row["question_id"] for row in rows])
                    bucket.append(entry)
                    runs.append(entry)
                    atomic(progress, {"runs": runs, "selected": selected})
                    print({k: v for k, v in entry.items() if k != "sample_qids"}, flush=True)
                    if entry["status"] == "oom":
                        break
                tested = [row for row in bucket if row["status"] == "ok"]
                if not tested:
                    raise RuntimeError(f"No viable batch for {condition} {low}–{high}")
                best = max(tested, key=lambda row: row["samples_per_second"])
                selected.setdefault(mode, []).append({"max_input_tokens": high, "batch_size": best["batch_size"],
                                            "samples_per_second": best["samples_per_second"]})
            adapter.close()
            del adapter
            torch.cuda.empty_cache()
        finally:
            active.set()
            sampling.result()
    atomic(output, {"complete": True, "model": cfg["model"], "revision": cfg["revision"], "gpu": gpu,
                    "prompt": "R1-neutral" if prompt == "R" else "M", "device_baseline_bytes": baseline, "allocator_cap_bytes": allocator,
                    "whole_card_limit_bytes": LIMIT, "whole_card_peak_bytes": peak[0], "selected": selected, "runs": runs})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True)
    cli.add_argument("--output", type=Path, default=results("Adapter") / "BATCH_SWEEP.json")
    cli.add_argument("--prompt", choices=("R", "M"), default="R")
    args = cli.parse_args()
    run(args.gpu, args.output, args.prompt)
