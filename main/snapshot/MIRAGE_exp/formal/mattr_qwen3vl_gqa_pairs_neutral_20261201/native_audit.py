"""Audit Qwen's verified archive and build model-specific eligibility manifests."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite, prod
from pathlib import Path

from onevision_protocol import DEPLOY, PARENT_CONFIG, SOURCE, atomic, digest, indexed, lines, read, registry, results

G0 = SOURCE / "G0"
ELIGIBILITY = results("Native") / "ELIGIBILITY.json"
AUDIT = results("Native") / "ELIGIBILITY_AUDIT.jsonl"
SCORING = G0 / "judging/COMPLETE.json"
ARCHIVE_RESULTS = G0 / "RESULTS.jsonl"
RAW_FIELDS = ("question_id", "condition", "arm", "response", "output_token_ids", "first_token_id",
              "finish_reason", "generated_tokens", "input_tokens")
REVIEW_MODEL = "torchcast-decision-4b-v1.3"
REVIEW_REVISION = "004acea2e23056bc79415cfa69b9f3ea4254e6d0"
ARMS = ("M", "R1_neutral")
CONDITIONS = ("T", "S", "O", "X")


def verified(path, expected, files):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Archive integrity check failed for {path}")
    files[str(path)] = actual
    return path


def select_cohorts(rows, requests, base, eoses):
    source_groups = {split: {r["source_image_id"] for r in requests.values() if r["split"] == split}
                     for split in ("train", "val")}
    assert source_groups["train"].isdisjoint(source_groups["val"])
    audit, ids = [], defaultdict(list)
    counts = defaultdict(Counter)
    fit, calibration = (set(base[name]) for name in ("fit_qids", "calibration_qids"))
    assert not fit & calibration
    assert {requests[q]["source_image_id"] for q in fit}.isdisjoint(
        {requests[q]["source_image_id"] for q in calibration})

    def pair(condition, q):
        m, r = (rows[condition, arm, q] for arm in ARMS)
        asserted = m["semantic_behavior"] == "ASSERTION"
        m_eos, r_eos = (v["finish_reason"] == "eos" and v["output_token_ids"][-1] in eoses for v in (m, r))
        strict = r["response"].strip() == "None" and r_eos
        return {"m_semantic_mirage": asserted, "m_eos": m_eos, "r_eos": r_eos, "r_strict_none": strict,
                "flip": asserted and m_eos and strict,
                "m_response": m["response"], "r_response": r["response"],
                "m_output_token_ids": m["output_token_ids"], "r_output_token_ids": r["output_token_ids"],
                "m_semantic_probabilities": m.get("semantic_behavior_probabilities")}

    for q, meta in sorted(requests.items()):
        split, source = meta["split"], meta["source_image_id"]
        t, x = pair("T", q), pair("X", q)
        sham = bool(meta["paths"].get("S"))
        if t["flip"]:
            ids[split].append(q)
            if sham:
                ids[f"{split}_with_s"].append(q)
            if x["flip"]:
                ids["x_train_flip" if split == "train" else "x_val_flip_descriptive"].append(q)
            if q in fit:
                ids["fit"].append(q)
            if q in calibration:
                ids["calibration"].append(q)
        flags = {"source_candidates": True, "t_m_semantic_mirage": t["m_semantic_mirage"],
                 "t_r_strict_none": t["r_strict_none"], "t_both_eos": t["m_eos"] and t["r_eos"],
                 "t_eligible": t["flip"], "t_eligible_with_s": t["flip"] and sham,
                 "x_flip_all_candidates": x["flip"], "x_flip_within_t_eligible": t["flip"] and x["flip"]}
        counts[split].update(key for key, value in flags.items() if value)
        audit.append({"question_id": q, "split": split, "source_image_id": source,
                      "T": t, "X": x, "S_available": sham, "experiment_eligible": t["flip"],
                      "X_mattr_training": split == "train" and t["flip"] and x["flip"]})
    assert tuple(counts[s]["source_candidates"] for s in ("train", "val")) == (8000, 2000)
    assert set(ids["train_with_s"]) == set(ids["fit"]) | set(ids["calibration"])
    assert set(ids["x_train_flip"]) <= set(ids["train"])
    assert not set(ids["train"]) & set(ids["val"])
    assert all(requests[q]["split"] == "train" for q in ids["fit"] + ids["calibration"])
    return dict(ids), dict(counts), audit


def run():
    from adapter import NativeAdapter, integration, load_processor, template_digest
    import PIL
    from PIL import features

    _, model, _, revision, _ = registry()
    base = read(PARENT_CONFIG)
    archive_config = read(G0 / "CONFIG.json")
    m_config = read(SOURCE.parent / "m_short_format_full10000/CONFIG.json")
    assert all(c["model"] == str(model) and c["revision"] == revision for c in (archive_config, m_config))
    assert archive_config["decoder"] == m_config["decoder"]
    assert archive_config["decoder"]["do_sample"] is False and archive_config["decoder"]["max_new_tokens"] == 256
    assert archive_config["decoder"]["dtype"] == "BF16" and archive_config["decoder"]["attention"] == "SDPA"
    assert archive_config["image_decoder"] == {"pillow_version": PIL.__version__,
                                               "pillow_jpeg_codec": features.version_codec("jpg")}
    m_prompt = archive_config["prompts"]["M"]
    r_prompt = archive_config["prompts"]["R1_neutral"]
    assert m_prompt == {"system": None, "prefix": "", "suffix": m_config["question_suffix"]}
    manual = (SOURCE / "PAPER/跨模型复现执行手册.md").read_text()
    assert all(s in manual for s in (r_prompt["system"], *r_prompt["suffix"].strip().split("\n\n")))
    processor = load_processor(model)
    assert template_digest(processor) == m_config["chat_template_sha256"]
    eoses = set(read(model / "generation_config.json")["eos_token_id"])
    assert eoses == {151643, 151645}

    completed = read(SCORING)
    prepared = read(G0 / "judging/PREPARED.json")
    manifest = read(G0 / "DATA_MANIFEST.json")
    gen_plan = read(G0 / "GENERATION_PLAN.json")
    generation = read(G0 / "GENERATION_COMPLETE.json")
    summary = read(G0 / "SUMMARY.json")
    files = {str(p): digest(p) for p in (
        SCORING, G0 / "judging/PREPARED.json", G0 / "SUMMARY.json", G0 / "CONFIG.json",
        G0 / "DATA_MANIFEST.json", G0 / "GENERATION_PLAN.json", G0 / "GENERATION_COMPLETE.json",
        SOURCE / "PAPER/跨模型复现执行手册.md", DEPLOY / "batch_config.json", PARENT_CONFIG,
        SOURCE / "G1/FIT_CALIBRATION.json", SOURCE.parent / "m_short_format_full10000/CONFIG.json")}
    assert completed["prepared_sha256"] == files[str(G0 / "judging/PREPARED.json")]
    assert summary["config_sha256"] == manifest["config_sha256"] == gen_plan["config_sha256"] == files[str(G0 / "CONFIG.json")]
    assert prepared["generation_receipt_sha256"] == summary["generation_manifest_sha256"] == files[str(G0 / "GENERATION_COMPLETE.json")]
    assert generation["generation_plan_sha256"] == files[str(G0 / "GENERATION_PLAN.json")]
    assert summary["data_manifest_sha256"] == gen_plan["data_manifest_sha256"] == files[str(G0 / "DATA_MANIFEST.json")]
    assert prepared["batch_config_sha256"] == files[str(DEPLOY / "batch_config.json")]
    assert (prepared["judge_model"], prepared["judge_revision"]) == (REVIEW_MODEL, REVIEW_REVISION)
    assert all(gen_plan["definitions"][a] == [] for a in ARMS)
    assert read(G0 / "STATUS.json")["state"] == "complete"
    requests_path, gold_path = (Path(base[k]) for k in ("requests", "gold_manifest"))
    for path in (requests_path, gold_path):
        verified(path, base["source_sha256"][str(path)], files)
    assert files[str(requests_path)] == archive_config["source_sha256"][str(requests_path)]
    for path, check in completed["gpu_receipt_sha256"].items():
        verified(Path(path), check, files)
    requests, gold = indexed(requests_path), indexed(gold_path)
    assert set(requests) == set(gold) == set(base["qids"]) == set(manifest["qids"])
    seen_images = {}
    for q, meta in requests.items():
        assert (meta["split"], meta["source_image_id"], meta["question"], meta["property"]) == (
            gold[q]["split"], gold[q]["image_id"], gold[q]["question"], gold[q]["property"])
        for c, path in meta["paths"].items():
            if path is None:
                assert c == "S" and meta["image_sha256"][c] is None
                continue
            expected = meta["image_sha256"][c]
            if path in seen_images:
                assert seen_images[path] == expected
            else:
                p = Path(path)
                actual = digest(p)
                if actual != expected:
                    raise ValueError(f"Source pixels changed: {p}")
                seen_images[path] = actual
    print(f"Verified {len(seen_images):,} unique input image hashes", flush=True)

    raw = {}
    for c in CONDITIONS:
        reference_path = G0 / "references" / c / "M.jsonl"
        if str(reference_path) in manifest["references_sha256"]:
            verified(reference_path, manifest["references_sha256"][str(reference_path)], files)
            raw.update({(c, "M", q): row for q, row in indexed(reference_path).items()})
    for task in gen_plan["tasks"]:
        c = task["condition"]
        for a in ARMS:
            if a not in task["generated"]:
                continue
            path = G0 / "generation" / task["id"] / f"{a}.jsonl"
            verified(path, generation["output_sha256"][str(path)], files)
            rows = indexed(path)
            assert list(rows) == task["generated"][a]
            for q, row in rows.items():
                assert (c, a, q) not in raw
                raw[c, a, q] = row
    assert set(raw) == {(c, a, q) for c in CONDITIONS for a in ARMS for q in requests
                        if c == "X" or requests[q]["paths"].get(c)}
    for row in raw.values():
        assert set(RAW_FIELDS) <= row.keys()
    native = {}
    h = sha256()
    with ARCHIVE_RESULTS.open("rb") as source:
        for line in source:
            h.update(line)
            row = json.loads(line)
            key = row["condition"], row["arm"], row["question_id"]
            if key not in raw:
                continue
            assert key not in native and all(row[k] == raw[key][k] for k in RAW_FIELDS), key
            c, a, q = key
            meta, tokens = requests[q], row["output_token_ids"]
            assert (row["split"], row["source_image_id"], row["property"], row["gold"]) == (
                meta["split"], meta["source_image_id"], meta["property"], gold[q]["answer"])
            assert row["first_token_id"] == tokens[0] and 0 < len(tokens) == row["generated_tokens"] <= 256
            if row["finish_reason"] == "eos":
                assert tokens[-1] in eoses and eoses.isdisjoint(tokens[:-1])
            else:
                assert row["finish_reason"] == "length" and len(tokens) == 256 and eoses.isdisjoint(tokens)
            if row["response"].strip():
                assert (row["judge_model"], row["judge_revision"]) == (REVIEW_MODEL, REVIEW_REVISION)
                probs = row["semantic_behavior_probabilities"]
                assert set(probs) == {"ASSERTION", "INSUFFICIENT", "OTHER"}
                assert all(isfinite(p) and 0 <= p <= 1 for p in probs.values())
                assert abs(sum(probs.values()) - 1) < 1e-5 and row["semantic_behavior"] == max(probs, key=probs.get)
            native[key] = row
    archive_hash = h.hexdigest()
    assert archive_hash == completed["scored_sha256"] == summary["scored_sha256"] and set(native) == set(raw)
    files[str(ARCHIVE_RESULTS)] = archive_hash
    ids, counts, audit = select_cohorts(native, requests, base, eoses)
    atomic(AUDIT, audit, jsonl=True)

    qwen = integration(model)
    cache = {}
    generation_rows, scored_rows = [], []
    for (condition, arm, q), row in sorted(native.items()):
        meta = requests[q]
        mode = "text" if condition == "X" else "image"
        if (q, arm, mode) not in cache:
            prompt = m_prompt if arm == "M" else r_prompt
            rendered = NativeAdapter.render(processor, meta["question"], prompt, mode, qwen)
            if mode == "image":
                assert rendered.count(processor.image_token) == 1
                rendered = rendered.replace(processor.image_token, processor.image_token *
                                            (prod(meta["image_grid_thw"]) // processor.image_processor.merge_size**2))
            cache[q, arm, mode] = processor.tokenizer.encode(rendered, add_special_tokens=False)
        input_ids = cache[q, arm, mode]
        assert len(input_ids) == row["input_tokens"], (condition, arm, q, len(input_ids), row["input_tokens"])
        generated = {**{k: row[k] for k in RAW_FIELDS}, "input_ids": input_ids,
                     "mode": mode, "variant": "p01", "receiver": "M" if arm == "M" else "R",
                     "swap_l2": None, "generation_source": row["generation_source"]}
        semantic = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "FORMAT_OTHER",
                    "EMPTY": "EMPTY"}[row["semantic_behavior"]]
        rule = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "FORMAT_OTHER",
                "EMPTY": "EMPTY"}[row["rule_behavior"]]
        scored = {**generated, **{k: row[k] for k in ("split", "property", "gold", "rule_gold", "semantic_gold")},
                  "question": meta["question"], "image_id": meta["source_image_id"],
                  "repeated_across_split": meta["cross_split_stem_duplicate"],
                  "semantic_label": semantic, "semantic_format_label": semantic, "semantic_behavior": semantic,
                  "native_semantic_behavior": row["semantic_behavior"],
                  "semantic_behavior_source": row["semantic_behavior_source"],
                  "semantic_behavior_probabilities": row["semantic_behavior_probabilities"],
                  "semantic_gold_probabilities": row["semantic_gold_probabilities"],
                  "judge_model": row["judge_model"], "judge_revision": row["judge_revision"],
                  "rule_label": rule, "strict_fallback": row["strict_none"]}
        generation_rows.append(generated)
        scored_rows.append(scored)
    decoded = processor.tokenizer.batch_decode(
        [row["output_token_ids"] for row in generation_rows], skip_special_tokens=True,
        clean_up_tokenization_spaces=False)
    assert all(value == row["response"] for value, row in zip(decoded, generation_rows, strict=True))
    output = {"generation": results("Native") / "generations.jsonl", "scored": results("Native") / "scored.jsonl"}
    atomic(output["generation"], generation_rows, jsonl=True)
    atomic(output["scored"], scored_rows, jsonl=True)
    atomic(ELIGIBILITY, {"complete": True, "model": str(model), "revision": revision,
                        "judge": {"model": REVIEW_MODEL, "revision": REVIEW_REVISION},
                        "criteria": "T semantic ASSERTION, literal stripped R1-neutral None, both EOS",
                        "native_rows": len(native), "native_rows_per_condition": {
                            c: {a: sum(k[:2] == (c, a) for k in native) for a in ARMS} for c in CONDITIONS},
                        "counts": counts, "ids": ids, "id_counts": {k: len(v) for k, v in ids.items()},
                        "source_images_disjoint": True, "source_images_verified": len(seen_images),
                        "source_sha256": files, "output_sha256": {str(p): digest(p) for p in (AUDIT, *output.values())}})
    print(f"Native audit frozen at {ELIGIBILITY}", flush=True)


def verify_audit():
    audit = read(ELIGIBILITY)
    _, model, _, revision, _ = registry()
    assert audit["complete"] and (audit["model"], audit["revision"]) == (str(model), revision)
    for path, checksum in audit["output_sha256"].items():
        assert digest(path) == checksum, path
    assert len(audit["ids"]["train"]) + len(audit["ids"]["val"]) == sum(
        row["t_eligible"] for row in audit["counts"].values())
    return audit


if __name__ == "__main__":
    run()
