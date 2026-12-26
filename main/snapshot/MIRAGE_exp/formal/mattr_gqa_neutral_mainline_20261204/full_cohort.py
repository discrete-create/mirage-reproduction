"""Full-source GQA selection and native-batch donor planning for downstream models."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

from e_jobs import PACK, batches, consistent, eos_ids, generate, source_tools
from expanded_sham_data import MANIFEST as SHAM_MANIFEST, RECEIPT as SHAM_RECEIPT
from onevision_protocol import (
    CONFIG, DEPLOY, EXPERIMENT_CONFIG, MODEL, NATIVE_CONFIG, REVISION, ROOT, SHARED, SOURCE,
    atomic, base_config, checkpoint, digest, indexed, lines, read, results,
)

SIDES = ("T", "X")
MODALITIES = ("T", "S", "O", "X")


def source_split(cfg, requests):
    splits = {s: sorted(q for q, row in requests.items() if row["split"] == s) for s in ("train", "val")}
    counts = {s: len(qids) for s, qids in splits.items()}
    if counts != {"train": 8000, "val": 2000} or set(requests) != set(cfg["qids"]):
        raise ValueError(f"Expected the full frozen GQA split, found {counts}")
    sources = {s: {requests[q]["source_image_id"] for q in ids} for s, ids in splits.items()}
    if not sources["train"].isdisjoint(sources["val"]):
        raise ValueError("GQA source images overlap between train and holdout")
    for c in MODALITIES:
        expected = {q for q, row in requests.items() if c == "X" or row["paths"].get(c)}
        if expected != set(cfg["condition_qids"][c]) or (c != "S" and expected != set(requests)):
            raise ValueError(f"Original GQA input coverage differs for {c}")
    return splits, sources


def prepare():
    profile_path = results("Adapter") / "BATCH_PROFILE.json"
    profile = read(profile_path)
    if not profile["complete"] or profile["revision"] != REVISION:
        raise ValueError(f"Missing measured profile for {REVISION}")
    cfg = base_config()
    use_expanded_sham = not NATIVE_CONFIG.is_file() or read(NATIVE_CONFIG)["requests"] == str(SHAM_MANIFEST)
    if use_expanded_sham:
        expanded = read(SHAM_RECEIPT)
        assert expanded["source_sha256"] == digest(cfg["requests"])
        assert expanded["manifest_sha256"] == digest(SHAM_MANIFEST)
        cfg["requests"] = str(SHAM_MANIFEST)
        cfg["condition_qids"] = {**cfg["condition_qids"],"S":cfg["qids"]}
    cfg["decoder"]["batch_limits"] = profile["selected"]
    cfg["source_qids"] = cfg["qids"]
    requests = indexed(cfg["requests"])
    splits, sources = source_split(cfg, requests)
    cfg["source_split_counts"] = {s: len(qids) for s, qids in splits.items()}
    cfg["checkpoint"] = checkpoint()
    cfg["policy"] = {**cfg["policy"], "random_groups_e": 10, "screen_modalities_independently": True}
    cfg["protocol"] = {"version": "mainline-20261204", "source_image_overlap": 0,
                       "candidate_qids": splits["train"], "holdout_qids": splits["val"],
                       "mirage_online": "M", "mirage_cached": "R", "format_online": "F",
                       "format_cached": "M", "training_only_screen": True}
    cfg["prompts"] = {**cfg["prompts"], **{
        f"{word}_M": {"system": None, "prefix": "",
                     "suffix": f'\n\nAnswer with only the requested attribute value or the literal word "{word}".'}
        for word in ("nothing", "undetermined")}}
    lengths = results("Adapter") / "TOKEN_LENGTHS.json"
    provenance = [cfg["requests"], cfg["gold_manifest"], SHARED / "CONFIG.json", profile_path,
                  lengths if lengths.exists() else SOURCE / "G0/GENERATION_PLAN.json",
                  SOURCE / "PAPER/跨模型复现执行手册.md", SOURCE / "G1/FIT_CALIBRATION.json",
                  DEPLOY / "README.md", DEPLOY / "batch_config.json"]
    if use_expanded_sham:
        cfg["protocol"]["S_input"] = "max_background_20261204"
        provenance.append(SHAM_RECEIPT)
    cfg["source_sha256"] = {str(p): digest(p) for p in provenance}
    consistent(NATIVE_CONFIG, cfg)
    by_mode = {c: Counter(requests[q]["split"] for job in batches(cfg, requests, (c,), cfg["qids"])
                           for q in job["qids"]) for c in MODALITIES}
    expected = {c: Counter(requests[q]["split"] for q in cfg["condition_qids"][c]) for c in MODALITIES}
    if by_mode != expected:
        raise ValueError("Planned generation does not cover the frozen source split")
    from full_workers import physical_devices
    return {"config_sha256": digest(NATIVE_CONFIG), "native_coverage": {c: dict(v) for c, v in by_mode.items()},
            "source_images": {s: len(ids) for s, ids in sources.items()}, "physical_gpu_ids": list(physical_devices())}


def row_index(path):
    out = {}
    for row in lines(path):
        key = (row["condition"], row["arm"], row["question_id"])
        if key in out:
            raise ValueError(f"Duplicate generation {key} in {path}")
        out[key] = row
    return out


def actual_eos(row):
    tokens = row["output_token_ids"]
    return bool(row["finish_reason"] == "eos" and tokens and tokens[-1] in eos_ids()
                and not eos_ids().intersection(tokens[:-1]))


def native_run(devices):
    from contextlib import nullcontext
    from e_jobs import validate_generation
    from mixed_g import gpu_phase, resource
    from native_rules import ARMS, convert_row, split_rows
    from status import write_status

    assert CONFIG == NATIVE_CONFIG
    folder = results("Native")
    resource(folder, "cpu", "prepare")
    prepare()
    cfg = read(CONFIG)
    requests, gold = (indexed(cfg[k]) for k in ("requests", "gold_manifest"))
    splits, _ = source_split(cfg, requests)
    source_tools()
    from g_common import score
    arms = [{"arm": arm, "prompt": role, "variant": "p01"} for arm, role in zip(ARMS, ("M", "R"), strict=True)]
    gpus = tuple(map(int, devices))
    write_status("running", "Native_generation", source_split_counts=cfg["source_split_counts"])
    generated = folder / "all/GENERATION_COMPLETE.json"
    with (nullcontext(gpus) if generated.is_file() else gpu_phase(folder, "generate", gpus)) as admitted:
        raw = generate(cfg, requests, folder / "all", batches(cfg, requests, MODALITIES, cfg["qids"]), arms,
                       tuple(map(str, admitted)))
    write_status("running", "Native_Torchcast", generation_sha256=digest(raw))
    reviewed = folder / "all/judging/native/COMPLETE.json"
    with (nullcontext(gpus) if reviewed.is_file() else gpu_phase(folder, "torchcast/native", gpus)) as admitted:
        scored = score(folder / "all", "native", lines(raw), gold, list(admitted))
    index = row_index(scored)
    expected = {(c, arm, q) for c in MODALITIES for q in cfg["condition_qids"][c] for arm in ARMS}
    if set(index) != expected:
        raise ValueError("Native score rows do not match the full planned source cohort")
    for row in index.values():
        validate_generation(row)
    write_status("running", "Native_freeze")
    chosen = {c: [] for c in SIDES}
    flips = {c: [] for c in SIDES}
    counts = {c: {s: Counter() for s in splits} for c in SIDES}
    audit = []
    for q, meta in sorted(requests.items()):
        split = meta["split"]
        record = {"question_id": q, "split": split, "source_image_id": meta["source_image_id"],
                  "S_available": bool(meta["paths"].get("S"))}
        for c in SIDES:
            result = split_rows(index, q, c)
            train = split == "train"
            counts[c][split].update({"candidates": 1, "eligible": int(result["eligible"])})
            if result["eligible"]:
                (chosen if train else flips)[c].append(q)
            record[c] = {**result, "used_for_training": bool(train and result["eligible"])}
        audit.append(record)
    available_s = set(cfg["condition_qids"]["S"])
    # The pre-existing probe partitions use the same-size S control.
    fit_s = {q for q in available_s if requests[q].get("sham_geometry", {}).get("kind", "existing_same_size")
             == "existing_same_size"}
    fit_side = sorted(set(chosen["T"]) & fit_s & set(cfg["fit_qids"]))
    cal_side = sorted(set(chosen["T"]) & fit_s & set(cfg["calibration_qids"]))
    if set(fit_side) | set(cal_side) != set(chosen["T"]) & fit_s:
        raise ValueError("Source-image train partition failed to cover eligible S controls")
    path = folder / "scored.jsonl"
    consistent(path, (convert_row(index[key], requests[key[-1]], gold[key[-1]], cfg["judge"])
                      for key in sorted(index)), jsonl=True)
    generations = folder / "generations.jsonl"
    if not generations.exists():
        # An output link points only to this run's own sealed raw output.
        generations.symlink_to(raw.relative_to(folder))
    audit_path, sample_path = folder / "ELIGIBILITY_AUDIT.jsonl", folder / "ELIGIBILITY.json"
    consistent(audit_path, audit, jsonl=True)
    ids = {"train": chosen["T"], "val": splits["val"], "x_train_flip": chosen["X"],
           "t_val_flip_descriptive": flips["T"], "x_val_flip_descriptive": flips["X"],
           "fit": fit_side, "calibration": cal_side, "train_with_s": sorted(set(chosen["T"]) & available_s),
           "val_with_s": sorted(set(splits["val"]) & available_s)}
    consistent(sample_path, {"complete": True, "ids": ids, "counts": counts, "source_image_overlap": 0,
                             "id_counts": {k: len(v) for k, v in ids.items()}, "native_rows": len(index),
                             "output_sha256": {str(p): digest(p) for p in (raw, path, audit_path)}})
    cfg = {**cfg, "train_qids": chosen["T"], "text_mattr_qids": chosen["X"], "holdout_qids": splits["val"],
           "fit_qids": fit_side, "calibration_qids": cal_side, "split_counts": cfg["source_split_counts"],
           "source_sha256": {**cfg["source_sha256"], str(sample_path): digest(sample_path)}}
    consistent(EXPERIMENT_CONFIG, cfg)
    tracked = (raw, generations, path, audit_path, sample_path, NATIVE_CONFIG)
    return atomic(folder / "COMPLETE.json", {"stage": "Native", "state": "complete",
        "config_sha256": digest(EXPERIMENT_CONFIG), "native_rows": len(index), "experiment_splits": cfg["split_counts"],
        "id_counts": {k: len(v) for k, v in ids.items()},
        "artifacts_sha256": {str(p.relative_to(ROOT)): digest(p) for p in tracked}})


def pair_target(cfg, meta, row, condition, internal_role):
    target = {"group_id": row["question_id"], "question": meta["question"], "property": meta["property"],
              "split": "train", "modality": PACK[condition], "condition": internal_role,
              "prompt": cfg["prompts"][row["receiver"]], "input_ids": row["input_ids"],
              "response": row["response"], "target_ids": row["output_token_ids"],
              "full_target_ids": row["output_token_ids"], "target_status": "frozen", "finish_reason": "eos"}
    if condition == "T":
        target["image_path"] = meta["paths"]["T"]
    return target


def pair_plan(cfg, requests, folder, variant, source_files, archive, pairs):
    """Capture donor states by replaying the exact native decode batch for each member."""
    pools = {c: {} for c in SIDES}
    grouped = defaultdict(list)
    geometry = cfg["geometry"]
    shape = [len(geometry["full_attention_layers"]) if "full_attention_layers" in geometry else geometry["layers"],
             geometry["heads"], geometry["head_dim"]]
    for c, q, live, donor in pairs:
        assert requests[q]["split"] == "train" and actual_eos(live) and actual_eos(donor)
        panel = tuple(donor["decode_batch_qids"])
        if q not in panel or any(requests[p]["split"] != "train" for p in panel):
            raise ValueError(f"Donor batch crosses train/holdout or excludes {c}/{q}")
        grouped[c, donor["arm"], donor["receiver"], panel].append(q)
        pools[c][q] = {"M": pair_target(cfg, requests[q], live, c, "M"),
                       "R": pair_target(cfg, requests[q], donor, c, "R")}
    jobs = []
    for i, ((c, arm, prompt, panel), paired) in enumerate(grouped.items()):
        active = sorted(panel.index(q) for q in paired)
        path = folder / "donors" / f"{c}_{i:05d}.safetensors"
        rows = [archive[c, arm, q] for q in panel]
        if any(tuple(row["decode_batch_qids"]) != panel or row["receiver"] != prompt for row in rows):
            raise ValueError(f"Original batch metadata changed for {c}/{i}")
        jobs.append({"id": f"{c}_{i:05d}", "phase": "capture", "qids": list(panel), "condition": c,
                     "prompt": prompt, "active": active, "weight": sum(len(r["input_ids"]) for r in rows),
                     "output": str(path), "expected_prompt_ids": [r["input_ids"] for r in rows],
                     "expected_first_tokens": [r["first_token_id"] for r in rows]})
        for j, offset in enumerate(active):
            pools[c][panel[offset]]["R"]["donor_cache"] = {"file": str(path), "row": j, "shape": shape,
                                                            "tensor_key": "heads"}
    for c in SIDES:
        consistent(folder / f"POOL_{c}.jsonl", (pools[c][q][role] for q in sorted(pools[c]) for role in ("M", "R")),
                   jsonl=True)
    summary = {c: {"rule_counts": {"train": len(pools[c])}, "fit_pairs": len(pools[c])} for c in SIDES}
    consistent(folder / "PAIR_PLAN.json", {"config_sha256": digest(CONFIG), "variant": variant,
        "source_sha256": {str(p): digest(p) for p in source_files}, "summary": summary,
        "role_map": {"M": "F", "R": "M"} if variant in ("uppercase", "answer_prefix", "french") else {"M": "M", "R": "R"},
        "capture": jobs})
    return pools, jobs, summary


def select_mirage_pairs(cfg, requests, folder, variant, native, base=None):
    from e_mattr import valid_mirage_pair

    if base:
        raise ValueError("Use the format stage to screen and train format pairs")
    arms = ("M", "R1_neutral") if variant == "p01" else (f"{variant}_M", f"{variant}_R")
    archive = row_index(native)
    train, holdout = (cfg["protocol"][field] for field in ("candidate_qids", "holdout_qids"))
    records = []
    candidates = []
    for c in SIDES:
        for q in [*train, *holdout]:
            live, donor = (archive[c, a, q] for a in arms)
            if valid_mirage_pair(live, donor, variant) and actual_eos(live) and actual_eos(donor):
                accepted = requests[q]["split"] == "train"
                records.append({"condition": c, "question_id": q, "split": requests[q]["split"],
                                "used_for_training": accepted, "image_id": requests[q]["source_image_id"],
                                "m_first_token_id": live["first_token_id"], "r_first_token_id": donor["first_token_id"]})
                if accepted:
                    candidates.append((c, q, live, donor))
    p = folder / "PAIRS.jsonl"
    consistent(p, records, jsonl=True)
    pools, jobs, summary = pair_plan(cfg, requests, folder, variant, (native, p), archive, candidates)
    if variant == "p01" and (set(pools["T"]) != set(cfg["train_qids"]) or set(pools["X"]) != set(cfg["text_mattr_qids"])):
        raise ValueError("Frozen modality-specific MIRAGE pools disagree with Native")
    return pools, jobs, summary


def stable_id(parts):
    return sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
