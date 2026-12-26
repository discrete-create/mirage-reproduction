"""Judge a small set of actual Qwen3.5-9B outputs with the formal local Torchcast rubric."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from onevision_protocol import LIMIT, MODEL, REVISION, atomic, base_config, digest, indexed, lines, read, results
from e_jobs import source_tools
from native_pipeline import select_target


def run(gpu, sample_paths):
    _, judge, _, _ = source_tools()
    from g_common import score

    config = base_config()
    requests, gold = (indexed(config[key]) for key in ("requests", "gold_manifest"))
    out = results("Adapter")
    folder = out / "torchcast_smoke"
    selected = {}
    for path in sample_paths:
        for row in lines(path):
            if row["condition"] in ("T", "X") and row["arm"] in ("M", "R1_neutral"):
                selected[row["condition"], row["arm"], row["question_id"]] = row
    scored = score(folder, "native", selected.values(), gold, [gpu])
    index = {(r["condition"], r["arm"], r["question_id"]): r for r in lines(scored)}
    matched = {q for c, p, q in index if (c, p) == ("T", "M")} & {
        q for c, p, q in index if (c, p) == ("T", "R1_neutral")}
    _, picked, counts = select_target({q: requests[q] for q in matched}, index)
    reviews = sorted((scored.parent).glob("*/GPU_RECEIPT.json"))
    if not reviews:
        raise RuntimeError("The Qwen3.5-9B smoke needs at least one real final answer for local Torchcast")
    records = [read(path) for path in reviews]
    peak = max(max(rec["whole_card_peak_bytes"].values()) for rec in records)
    assert peak <= LIMIT and all(rec["model_revision"] == judge.JUDGE_REV for rec in records)
    return atomic(out / "TORCHCAST_PREFLIGHT.json", {
        "complete": True, "model": str(MODEL), "revision": REVISION, "gpu": gpu,
        "whole_card_peak_bytes": peak, "whole_card_limit_bytes": LIMIT,
        "torchcast": config["judge"], "labels": dict(Counter(v["semantic_behavior"] for v in index.values())),
        "rows": len(index), "t_matched": len(matched), "sample_eligibility_counts": counts,
        "sample_selected_qids": picked, "artifacts_sha256": {str(p): digest(p) for p in (*sample_paths, scored, *reviews)},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("sample_paths", nargs="+")
    args = parser.parse_args()
    print(run(args.gpu, [Path(path).resolve() for path in args.sample_paths]), flush=True)
