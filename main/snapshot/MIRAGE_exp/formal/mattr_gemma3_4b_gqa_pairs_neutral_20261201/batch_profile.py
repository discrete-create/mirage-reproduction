"""Combine the independently timed Gemma 3 profiles and freeze prompt lengths."""

from batch_sweep import IMAGE_CUT, TRIALS, token_lengths
from onevision_protocol import LIMIT, MODEL, REVISION, atomic, base_config, digest, indexed, read, results
from adapter import load_processor

FOLDER = results("Adapter")
PROFILE = FOLDER / "BATCH_PROFILE.json"
LENGTHS = FOLDER / "TOKEN_LENGTHS.json"
FORMAL_GENERATION_ALLOCATOR = 40_000_000_000


def combine():
    cfg = base_config()
    reports = {(bucket, role): FOLDER / f"BATCH_{bucket}_{role}.json"
               for bucket in TRIALS for role in ("M", "R")}
    data = {key: read(path) for key, path in reports.items()}
    assert all(d["complete"] and d["revision"] == REVISION and d["generation_cap"] == 256 for d in data.values())
    peak = max(d["whole_card_peak_bytes"] for d in data.values())
    assert peak <= LIMIT
    requests = list(indexed(cfg["requests"]).values())
    processor = load_processor(MODEL)
    lengths = {mode: dict(zip((r["question_id"] for r in requests),
                              token_lengths(processor, requests, cfg["prompts"]["R"], mode), strict=True))
               for mode in ("image", "text")}
    atomic(LENGTHS, lengths)
    selected = {"image": [], "text": []}
    for bucket, (condition, _) in TRIALS.items():
        mode = "text" if condition == "X" else "image"
        by_role = {role: {row["batch_size"]: row for row in data[bucket, role]["runs"]} for role in ("M", "R")}
        candidates = []
        for n in sorted(by_role["M"].keys() & by_role["R"].keys()):
            rows = {role: by_role[role][n] for role in by_role}
            speeds = {role: row["samples_per_second"] for role, row in rows.items()}
            candidates.append({"batch_size": n, "samples_per_second": speeds,
                               "mixed_samples_per_second": 2 / sum(1 / speed for speed in speeds.values()),
                               "peak_cuda_reserved_bytes": {role: row["peak_cuda_reserved_bytes"] for role, row in rows.items()},
                               "tested_reference_input_tokens_max": max(row["reference_input_tokens_max"] for row in rows.values())})
        feasible = [row for row in candidates
                    if max(row["peak_cuda_reserved_bytes"].values()) <= FORMAL_GENERATION_ALLOCATOR]
        best = max(feasible, key=lambda row: row["mixed_samples_per_second"])
        high = IMAGE_CUT if bucket == "T_short" else max(lengths[mode].values())
        if high > best["tested_reference_input_tokens_max"] and bucket != "T_short":
            raise ValueError(f"Full data extends beyond tested {bucket} length {best['tested_reference_input_tokens_max']}")
        selected[mode].append({"max_input_tokens": high, **best})
    return atomic(PROFILE, {
        "complete": True, "model": str(MODEL), "revision": REVISION,
        "decoder": cfg["decoder"], "selected": selected, "whole_card_peak_bytes": peak,
        "whole_card_limit_bytes": LIMIT, "formal_generation_allocator_cap_bytes": FORMAL_GENERATION_ALLOCATOR,
        "input_lengths_sha256": digest(LENGTHS),
        "report_sha256": {str(path): digest(path) for path in reports.values()},
        "method": "fixed GQA panels, longest native prompt in each bin and longest pilot trace forced into each batch",
    })


if __name__ == "__main__":
    print(combine()["selected"], flush=True)
