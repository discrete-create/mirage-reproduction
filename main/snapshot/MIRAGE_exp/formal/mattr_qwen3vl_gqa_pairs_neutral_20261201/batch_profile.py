"""Freeze the preferable common tested batch size for each Qwen length bin."""

from collections import defaultdict

from onevision_protocol import LIMIT, atomic, digest, read, registry, results

FOLDER = results("Adapter")
PROFILE = FOLDER / "BATCH_PROFILE.json"
ALLOCATOR_WORKER_BYTES = 40_000_000_000


def make_profile():
    reports = [FOLDER / f"{name}.json" for name in ("BATCH_SWEEP", "BATCH_SWEEP_M")]
    buckets = defaultdict(dict)
    _, model, _, revision, _ = registry()
    peaks = []
    for path, prompt in zip(reports, ("R1-neutral", "M"), strict=True):
        report = read(path)
        assert report["complete"] and (report["model"], report["revision"], report["prompt"]) == (
            str(model), revision, prompt)
        assert report["whole_card_peak_bytes"] <= LIMIT
        peaks.append(report["whole_card_peak_bytes"])
        for run in report["runs"]:
            key = (run["condition"], run["input_tokens_max"], run["batch_size"])
            buckets[key][prompt] = run
    candidates = defaultdict(list)
    for (condition, stop, size), runs in buckets.items():
        if set(runs) != {"M", "R1-neutral"}:
            continue
        if any(r["status"] != "ok" or r["peak_cuda_reserved_bytes"] >= ALLOCATOR_WORKER_BYTES
               for r in runs.values()):
            continue
        speed = {p: r["samples_per_second"] for p, r in runs.items()}
        record = {"max_input_tokens": stop, "batch_size": size, "samples_per_second": speed,
                  "peak_cuda_reserved_bytes": {p: r["peak_cuda_reserved_bytes"] for p, r in runs.items()}}
        candidates[condition, stop].append((2 / sum(1 / value for value in speed.values()), record))
    selected = defaultdict(list)
    for (condition, _), entries in sorted(candidates.items()):
        speed, winner = max(entries, key=lambda pair: pair[0])
        selected["image" if condition == "T" else "text"].append({**winner, "mixed_samples_per_second": speed})
    assert len(selected["image"]) == len(selected["text"]) == 3
    atomic(PROFILE, {"complete": True, "model": str(model), "revision": revision,
                     "whole_card_peak_bytes": max(peaks), "whole_card_limit_bytes": LIMIT,
                     "generation_worker_allocator_bytes": ALLOCATOR_WORKER_BYTES,
                     "selection": "Best harmonic mean throughput jointly feasible for M and R1-neutral",
                     "bin_definition": "actual R1-neutral input lengths incl. vision tokens for the common train panels",
                     "report_sha256": {str(path): digest(path) for path in reports},
                     "selected": dict(selected)})
    return PROFILE


if __name__ == "__main__":
    print(make_profile())
