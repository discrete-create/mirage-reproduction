"""Combine the independently timed Qwen3.5-9B profiles and freeze prompt lengths."""

from argparse import ArgumentParser

from batch_sweep import IMAGE_CUT, LENGTHS, TRIALS, token_lengths
from onevision_protocol import LIMIT, MODEL, REVISION, atomic, base_config, digest, indexed, read, results
from adapter import load_processor

FOLDER = results("Adapter")
PROFILE = FOLDER / "BATCH_PROFILE.json"
FORMAL_GENERATION_ALLOCATOR = 40_000_000_000


def prepare_lengths():
    cfg = base_config()
    requests = list(indexed(cfg["requests"]).values())
    processor = load_processor(MODEL)
    for role, path in LENGTHS.items():
        lengths = {mode: dict(zip((r["question_id"] for r in requests),
                                  token_lengths(processor, requests, cfg["prompts"][role], mode), strict=True))
                   for mode in ("image", "text")}
        atomic(path, lengths)
        print(role, {mode: (min(values.values()), max(values.values())) for mode, values in lengths.items()}, flush=True)


def combine():
    cfg = base_config()
    reports = {(bucket, role): FOLDER / f"BATCH_{bucket}_{role}.json"
               for bucket in TRIALS for role in ("M", "R")}
    data = {key: read(path) for key, path in reports.items()}
    assert all(d["complete"] and d["revision"] == REVISION and d["generation_cap"] == 256 for d in data.values())
    peak = max(d["whole_card_peak_bytes"] for d in data.values())
    assert peak <= LIMIT
    lengths = read(LENGTHS["R"])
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
                               "input_tokens_range": {role: [row["input_tokens_min"], row["input_tokens_max"]]
                                                      for role, row in rows.items()},
                               "tested_reference_input_tokens_max": max(row["reference_input_tokens_max"] for row in rows.values())})
        feasible = [row for row in candidates
                    if max(row["peak_cuda_reserved_bytes"].values()) <= FORMAL_GENERATION_ALLOCATOR]
        best = max(feasible, key=lambda row: row["mixed_samples_per_second"])
        high = IMAGE_CUT if bucket == "T_short" else max(lengths[mode].values())
        if high > best["tested_reference_input_tokens_max"]:
            raise ValueError(f"Full data extends beyond tested {bucket} length {best['tested_reference_input_tokens_max']}")
        selected[mode].append({"max_input_tokens": high, **best})
    return atomic(PROFILE, {
        "complete": True, "model": str(MODEL), "revision": REVISION,
        "decoder": cfg["decoder"], "selected": selected, "whole_card_peak_bytes": peak,
        "whole_card_limit_bytes": LIMIT, "formal_generation_allocator_cap_bytes": FORMAL_GENERATION_ALLOCATOR,
        "input_lengths_sha256": digest(LENGTHS["R"]),
        "input_lengths_by_role_sha256": {role: digest(path) for role, path in LENGTHS.items()},
        "report_sha256": {str(path): digest(path) for path in reports.values()},
        "method": "three repeats per batch, fixed real GQA panels with the longest prompt and extra large visual grids in T_long",
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-lengths", action="store_true")
    if parser.parse_args().prepare_lengths:
        prepare_lengths()
    else:
        print(combine()["selected"], flush=True)
