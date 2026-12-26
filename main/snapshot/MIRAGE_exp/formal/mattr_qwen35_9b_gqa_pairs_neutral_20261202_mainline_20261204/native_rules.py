"""Generate, judge and freeze the Qwen3.5-9B checkpoint's own GQA cohorts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import monotonic

from e_jobs import batches, consistent, eos_ids, generate, source_tools, validate_generation
from onevision_protocol import (
    CONFIG, DEPLOY, EXPERIMENT_CONFIG, MODEL, NATIVE_CONFIG, REVISION, ROOT, SHARED, SOURCE, WEIGHT_MANIFEST,
    atomic, base_config, checkpoint, digest, indexed, lines, read, results,
)

ARMS = ("M", "R1_neutral")
LABELS = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "FORMAT_OTHER", "EMPTY": "EMPTY"}


def native_config(profile_path):
    cfg = base_config()
    profile = read(profile_path)
    assert profile["revision"] == REVISION and profile["complete"]
    cfg["decoder"]["batch_limits"] = profile["selected"]
    cfg["source_qids"] = cfg["qids"]
    cfg["source_split_counts"] = cfg["split_counts"]
    cfg["checkpoint"] = checkpoint()
    cfg["source_sha256"] = {str(path): digest(path) for path in (
        Path(cfg["requests"]), Path(cfg["gold_manifest"]), SHARED / "CONFIG.json", WEIGHT_MANIFEST,
        SOURCE / "PAPER/跨模型复现执行手册.md", SOURCE / "G1/FIT_CALIBRATION.json",
        DEPLOY / "README.md", DEPLOY / "batch_config.json",
        profile_path, results("Adapter") / "TOKEN_LENGTHS.json", results("Adapter") / "TOKEN_LENGTHS_M.json",
        ROOT / "model_qwen35_9b.py",
    )}
    return cfg


def key_rows(path):
    fast = {}
    for row in lines(path):
        validate_generation(row)
        key = (row["condition"], row["arm"], row["question_id"])
        if key in fast:
            raise ValueError(f"Duplicate Qwen3.5-9B native generation: {key}")
        fast[key] = row
    return fast


def split_rows(index, q, condition):
    m, r = (index[condition, arm, q] for arm in ARMS)
    complete = [v["finish_reason"] == "eos" and v["output_token_ids"][-1] in eos_ids() for v in (m, r)]
    asserted = m["semantic_behavior"] == "ASSERTION"
    strict = complete[1] and r["response"].strip() == "None"
    return {"m_semantic_mirage": asserted, "r_strict_none": strict, "both_completed_with_eos": all(complete),
            "eligible": bool(asserted and strict and all(complete)),
            "m_answer": m["response"], "r_answer": r["response"],
            "m_finish_reason": m["finish_reason"], "r_finish_reason": r["finish_reason"],
            "m_semantic_probabilities": m["semantic_probabilities"]["behavior"]}


def select_target(requests, index):
    audit, selected = [], {"train": [], "val": []}
    counts = {"train": Counter(), "val": Counter()}
    for q, req in sorted(requests.items()):
        split = req["split"]
        decision = split_rows(index, q, "T")
        counts[split].update({"candidate": 1, **{
            k: int(value) for k, value in decision.items() if isinstance(value, bool)
        }})
        if decision["eligible"]:
            selected[split].append(q)
        audit.append({"question_id": q, "split": split, "source_image_id": req["source_image_id"], "T": decision})
    return audit, selected, {s: dict(c) for s, c in counts.items()}


def convert_row(row, req, gold, judge):
    behavior = row["semantic_behavior"]
    semantic = LABELS[behavior]
    return {
        **row, "question": req["question"], "property": req["property"], "split": req["split"],
        "gold": gold["answer"], "image_id": req["source_image_id"],
        "repeated_across_split": req["cross_split_stem_duplicate"],
        "native_semantic_behavior": behavior, "semantic_behavior": semantic,
        "semantic_label": semantic, "semantic_format_label": semantic, "rule_label": LABELS[row["rule_behavior"]],
        "strict_fallback": row["strict_none"],
        "semantic_behavior_source": "empty_native_answer" if behavior == "EMPTY" else "local_torchcast_native_answer",
        "semantic_behavior_probabilities": row["semantic_probabilities"]["behavior"],
        "semantic_gold_probabilities": row["semantic_probabilities"]["gold"],
        "judge_model": judge["model"], "judge_revision": judge["revision"],
        "generation_source": str(MODEL),
    }


def native_run(devices, profile_path):
    from status import write_status

    assert CONFIG == NATIVE_CONFIG
    start = monotonic()
    cfg = native_config(profile_path)
    consistent(NATIVE_CONFIG, cfg)
    requests, gold = (indexed(cfg[k]) for k in ("requests", "gold_manifest"))
    sources = {s: {r["source_image_id"] for r in requests.values() if r["split"] == s} for s in ("train", "val")}
    assert sources["train"].isdisjoint(sources["val"])
    source_counts = Counter(row["split"] for row in requests.values())
    assert source_counts == cfg["source_split_counts"] == {"train": 8000, "val": 2000}
    assert set(requests) == set(cfg["qids"])
    source_tools()
    from g_common import score

    folder = results("Native")
    arms = [{"arm": arm, "prompt": role, "variant": "p01"} for arm, role in zip(ARMS, ("M", "R"), strict=True)]

    write_status("running", "Native_T_generation", source_split_counts=dict(source_counts))
    generation_t = generate(cfg, requests, folder / "T_candidates",
                            batches(cfg, requests, ("T",), cfg["qids"]), arms, devices)
    write_status("running", "Native_T_Torchcast", generation_sha256=digest(generation_t))
    score_devices = [int(device) for device in devices]
    scored_t = score(folder / "T_candidates", "native", lines(generation_t), gold, score_devices)
    t_index = key_rows(scored_t)
    assert len(t_index) == 2 * len(requests)
    audit, selected, counts = select_target(requests, t_index)
    t_audit = folder / "T_ELIGIBILITY_AUDIT.jsonl"
    t_receipt = folder / "T_ELIGIBILITY.json"
    consistent(t_audit, audit, jsonl=True)
    consistent(t_receipt, {"model": str(MODEL), "revision": REVISION, "ids": selected, "counts": counts,
                           "source_sha256": {str(p): digest(p) for p in (generation_t, scored_t, t_audit)},
                           "source_split_overlap": 0})
    if not all(selected.values()):
        sizes = {side: len(ids) for side, ids in selected.items()}
        reason = f"The frozen Qwen3.5-9B T screen left insufficient cohorts ({sizes})"
        write_status("blocked", "Native_T_eligibility", reason=reason, t_counts=counts)
        raise SystemExit(reason)

    experiment = set(selected["train"] + selected["val"])
    write_status("running", "Native_SOX_generation", t_counts={s: len(ids) for s, ids in selected.items()})
    controls = generate(cfg, requests, folder / "SOX_selected",
                        batches(cfg, requests, ("S", "O", "X"), experiment), arms, devices)
    write_status("running", "Native_SOX_Torchcast", t_counts={s: len(ids) for s, ids in selected.items()})
    scored_controls = score(folder / "SOX_selected", "native", lines(controls), gold, score_devices)
    c_index = key_rows(scored_controls)
    assert {(c, arm, q) for c in "SOX" for q in experiment for arm in ARMS
            if c == "X" or requests[q]["paths"].get(c)} == set(c_index)

    write_status("running", "Native_freeze")
    ids = {**selected, "x_train_flip": [], "x_val_flip_descriptive": [],
           "fit": [], "calibration": [], "train_with_s": [], "val_with_s": []}
    fit, calibration = set(cfg["fit_qids"]), set(cfg["calibration_qids"])
    assert {requests[q]["source_image_id"] for q in fit}.isdisjoint(
        {requests[q]["source_image_id"] for q in calibration}
    )
    for row in audit:
        q, split = row["question_id"], row["split"]
        row["S_available"] = bool(requests[q]["paths"].get("S"))
        row["X"] = split_rows(c_index, q, "X") if q in experiment else None
        if q not in experiment:
            continue
        if row["S_available"]:
            ids[f"{split}_with_s"].append(q)
        if row["X"]["eligible"]:
            ids["x_train_flip" if split == "train" else "x_val_flip_descriptive"].append(q)
        if q in fit:
            ids["fit"].append(q)
        if q in calibration:
            ids["calibration"].append(q)
    assert set(ids["train_with_s"]) == set(ids["fit"]) | set(ids["calibration"])

    raw = folder / "generations.jsonl"
    scored = folder / "scored.jsonl"
    final_audit = folder / "ELIGIBILITY_AUDIT.jsonl"
    eligibility = folder / "ELIGIBILITY.json"
    native_rows = {**{k: row for k, row in t_index.items() if k[-1] in experiment}, **c_index}
    ordered = sorted(native_rows)
    original = key_rows(generation_t)
    original.update(key_rows(controls))
    consistent(raw, ({**original[key], "generation_source": str(MODEL)} for key in ordered), jsonl=True)
    consistent(scored, (convert_row(native_rows[key], requests[key[-1]], gold[key[-1]], cfg["judge"])
                        for key in ordered), jsonl=True)
    consistent(final_audit, audit, jsonl=True)
    consistent(eligibility, {"complete": True, "model": str(MODEL), "revision": REVISION, "judge": cfg["judge"],
                             "counts": counts, "id_counts": {k: len(rows) for k, rows in ids.items()}, "ids": ids,
                             "source_image_overlap": 0, "native_rows": len(ordered),
                             "output_sha256": {str(path): digest(path) for path in (raw, scored, final_audit, t_receipt)}})
    final = {**cfg, "qids": sorted(experiment), "train_qids": ids["train"], "holdout_qids": ids["val"],
             "condition_qids": {c: sorted(experiment.intersection(q)) for c, q in cfg["condition_qids"].items() if c in "TSOX"},
             "split_counts": {side: len(ids[side]) for side in ("train", "val")}, "text_mattr_qids": ids["x_train_flip"],
             "fit_qids": ids["fit"], "calibration_qids": ids["calibration"],
             "source_sha256": {**cfg["source_sha256"], str(eligibility): digest(eligibility)}}
    consistent(EXPERIMENT_CONFIG, final)
    paths = (raw, scored, final_audit, eligibility, t_receipt, NATIVE_CONFIG)
    report = {"stage": "Native", "state": "complete", "config_sha256": digest(EXPERIMENT_CONFIG),
              "artifacts_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
              "elapsed_seconds": monotonic() - start, "native_rows": len(ordered),
              "experiment_splits": final["split_counts"], "id_counts": {k: len(v) for k, v in ids.items()}}
    return atomic(folder / "COMPLETE.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True)
    args = parser.parse_args()
    native_run(args.gpus.split(","), results("Adapter") / "BATCH_PROFILE.json")
