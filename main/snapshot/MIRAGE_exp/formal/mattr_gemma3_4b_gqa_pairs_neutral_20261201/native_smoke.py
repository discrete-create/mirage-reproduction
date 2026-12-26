"""Exercise T screening and selected-only SOX generation on a small GQA subset."""

from argparse import ArgumentParser
from collections import Counter

from e_jobs import batches, consistent, generate, request_rows, source_tools
from e_mattr import capture_donors, select_pairs
from native_pipeline import ARMS, convert_row, key_rows, native_config, split_rows
from onevision_protocol import CONFIG, LIMIT, MODEL, NATIVE_CONFIG, REVISION, atomic, digest, indexed, read, results
from score_smoke import run as score_candidates


def run(devices):
    assert CONFIG == NATIVE_CONFIG
    cfg = native_config(results("Adapter") / "BATCH_PROFILE.json")
    consistent(NATIVE_CONFIG, cfg)
    requests = request_rows(cfg)
    gold = indexed(cfg["gold_manifest"])
    planned = list(batches(cfg, requests, ("T",), cfg["qids"]))
    assert Counter(requests[q]["split"] for task in planned for q in task["qids"]) == {"train": 8000, "val": 2000}
    sources = {split: {r["source_image_id"] for r in requests.values() if r["split"] == split}
               for split in ("train", "val")}
    assert sources["train"].isdisjoint(sources["val"])
    lengths = read(results("Adapter") / "TOKEN_LENGTHS.json")
    for task in planned:
        assert len({requests[q]["split"] for q in task["qids"]}) == 1
        max_length = max(lengths["image"][q] for q in task["qids"])
        limit = next(item for item in cfg["decoder"]["batch_limits"]["image"] if max_length <= item["max_input_tokens"])
        assert len(task["qids"]) <= limit["batch_size"]
    candidates = set()
    for split in ("train", "val"):
        ranked = sorted((q for q, r in requests.items() if r["split"] == split and r["paths"].get("S")),
                        key=lambda q: (-lengths["image"][q], q))
        candidates.update(ranked[:16])
    arms = [{"arm": name, "prompt": role, "variant": "p01"}
            for name, role in zip(ARMS, ("M", "R"), strict=True)]
    out = results("Adapter") / "native_smoke"
    raw_t = generate(cfg, requests, out / "T_candidates", batches(cfg, requests, ("T",), candidates), arms, devices)
    review = score_candidates(int(devices[0]), [raw_t])
    t_scored = results("Adapter") / "torchcast_smoke/judging/native/scored.jsonl"
    t_index = key_rows(t_scored)
    assert set(t_index) == {("T", arm, q) for arm in ARMS for q in candidates}
    picked = review["sample_selected_qids"]
    assert all(picked.values()), review["sample_eligibility_counts"]
    selected = set(picked["train"] + picked["val"])
    assert selected < candidates
    raw = generate(cfg, requests, out / "SOX_selected", batches(cfg, requests, ("S", "O", "X"), selected), arms, devices)
    rows = key_rows(raw)
    assert set(rows) == {(c, arm, q) for c in "SOX" for arm in ARMS for q in selected}
    source_tools()
    from g_common import score
    controls = score(out / "SOX_selected", "native", rows.values(), gold, list(map(int, devices)))
    control_index = key_rows(controls)
    x_train = [q for q in picked["train"] if split_rows(control_index, q, "X")["eligible"]]
    paired_data = out / "scored.jsonl"
    eligible_records = [t_index["T", arm, q] for q in sorted(selected) for arm in ARMS]
    eligible_records.extend(control_index[key] for key in sorted(control_index))
    atomic(paired_data, (convert_row(row, requests[row["question_id"]], gold[row["question_id"]], cfg["judge"])
                         for row in eligible_records), jsonl=True)
    pair_cfg = {**cfg, "qids": sorted(selected), "train_qids": picked["train"], "text_mattr_qids": x_train}
    pools, capture, _ = select_pairs(pair_cfg, requests, out / "pair_plan", "p01", paired_data)
    assert set(pools["T"]) == set(picked["train"]) and set(pools["X"]) == set(x_train)
    assert all(requests[q]["split"] == "train" for job in capture for q in job["qids"])
    capture_donors(pair_cfg, out / "pair_plan", capture, devices)
    receipts = sorted(out.glob("*/telemetry/*/*/GPU_RECEIPT.json"))
    judge_receipts = sorted(controls.parent.glob("*/GPU_RECEIPT.json"))
    assert receipts and judge_receipts
    peak = max(review["whole_card_peak_bytes"],
               *(max(read(path)["peak_device_bytes"].values()) for path in receipts),
               *(max(read(path)["whole_card_peak_bytes"].values()) for path in judge_receipts))
    assert peak <= LIMIT
    return atomic(results("Adapter") / "NATIVE_WORKER.json", {
        "complete": True, "model": str(MODEL), "revision": REVISION, "stage": "Native",
        "whole_card_peak_bytes": peak, "candidate_t_batches": len(planned),
        "candidate_t_cases": sum(len(t["qids"]) for t in planned), "sample_qids": sorted(candidates),
        "sample_t_selected": picked, "sample_x_train_pairs": x_train, "source_image_overlap": 0,
        "rows": len(rows) + len(t_index), "sample_sox_rows": len(rows), "donor_capture_batches": len(capture),
        "artifacts_sha256": {str(p): digest(p) for p in [
            NATIVE_CONFIG, raw_t, t_scored, raw, controls, paired_data, out / "pair_plan/PAIR_PLAN.json",
            out / "pair_plan/DONORS_COMPLETE.json", *receipts, *judge_receipts,
        ]},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True)
    print(run(parser.parse_args().gpus.split(",")), flush=True)
