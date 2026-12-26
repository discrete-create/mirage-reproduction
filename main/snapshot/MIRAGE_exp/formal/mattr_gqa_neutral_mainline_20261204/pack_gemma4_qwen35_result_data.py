"""Package the requested result data while stripping duplicate inference metadata."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
GEMMA = ROOT.parent / "mattr_gemma4_12b_gqa_pairs_neutral_20261206_mainline_20261204"
RESULTS = GEMMA / "results"
OUTPUT = Path("@ROOT@/Gemma4_steps1-7_and_Gemma4_Qwen35_appendix_data.zip")
WORK = OUTPUT.with_suffix(".partial.zip")
FIELDS = (
    "question_id", "condition", "arm", "variant", "split", "receiver", "donor",
    "donor_condition", "family", "target", "direction", "k", "response",
    "semantic_behavior", "semantic_label", "semantic_gold", "strict_fallback",
    "first_token_id", "finish_reason", "generated_tokens", "swap_l2", "soft_gain",
    "sham_geometry", "S_generation_provenance",
)
PARETO = ROOT / "appendix_pareto_qwen35_gemma4"
NATURAL = ROOT / "appendix_natural"
AUDIT = ROOT / "appendix_attribute_audit/gemma4_12b"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(encoding="utf-8") as source:
        yield from map(json.loads, source)


def copy(archive, directory, source, *files):
    for filename in files:
        archive.write(source / filename, f"{directory}/{filename}")


def save_rows(archive, filename, records):
    count = 0
    with archive.open(filename, "w") as raw:
        with io.TextIOWrapper(raw, encoding="utf-8", newline="\n") as destination:
            for record in records:
                destination.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
    return count


def saved_responses(archive, folder, source_file, records=None):
    if records is None:
        records = rows(source_file)
    head_lists = {}

    def responses():
        for record in records:
            indices = record.get("indices")
            if indices:
                key = f"{record['condition']}/{record['arm']}"
                if head_lists.setdefault(key, indices) != indices:
                    raise ValueError(f"Different head lists for {key}")
            yield {key: record[key] for key in FIELDS if record.get(key) is not None}

    count = save_rows(archive, f"{folder}/responses.jsonl", responses())
    if head_lists:
        archive.writestr(f"{folder}/head_indices_by_arm.json", json.dumps(head_lists, ensure_ascii=False))
    return count


def base():
    """Create the mainline archive first, while supplemental inference is running."""
    config = read(GEMMA / "CONFIG.json")
    metadata = {key: config[key] for key in ("model", "revision", "prompts", "judge")}
    metadata["dataset_rows"] = {}
    counts = metadata["dataset_rows"]
    source = Path(config["requests"])
    gold = {row["question_id"]: row["answer"] for row in rows(Path(config["gold_manifest"]))}
    question_fields = (
        "question_id", "question", "property", "split", "source_image_id", "source_dimensions",
        "target_box_xyxy", "sham_box_xyxy", "target_area_pixels", "target_area_fraction",
        "cross_split_stem_duplicate", "sham_hits_referent", "question_referents",
    )
    native_main = RESULTS / "Native/scored.jsonl"
    expanded_s = RESULTS / "NativeSExpanded/SCORED.jsonl"

    def native_responses():
        yield from (r for r in rows(native_main) if r["condition"] != "S")
        yield from rows(expanded_s)

    with ZipFile(WORK, "w", ZIP_DEFLATED, compresslevel=4) as archive:
        first = "gemma4/01_dataset"
        counts[f"{first}/questions.jsonl"] = save_rows(
            archive, f"{first}/questions.jsonl",
            ({**{field: row[field] for field in question_fields if field in row},
              "gold": gold[row["question_id"]]} for row in rows(source)),
        )
        counts[f"{first}/responses.jsonl"] = saved_responses(archive, first, native_main, native_responses())
        assert counts[f"{first}/questions.jsonl"] == 10000 and counts[f"{first}/responses.jsonl"] == 80000
        second = "gemma4/02_mattr"
        copy(archive, second, RESULTS / "MAttr", "PAIRS.jsonl", "SUMMARY.json")
        for condition in ("T", "X"):
            copy(archive, f"{second}/{condition}", RESULTS / "MAttr" / condition,
                 "TOP32.json", "COMPONENT_SCORES.jsonl")
        copy(archive, f"{second}/disjoint", RESULTS / "Disjoint", "SUMMARY.json")
        for seed in (1701, 1702, 1703):
            sub = f"seed{seed}"
            copy(archive, f"{second}/disjoint/{sub}", RESULTS / "Disjoint" / sub, "SELECTION.json")
            for condition in ("T", "X"):
                copy(archive, f"{second}/disjoint/{sub}/{condition}", RESULTS / "Disjoint" / sub / condition,
                     "TOP32.json", "COMPONENT_SCORES.jsonl")
        fourth = "gemma4/04_rank4"
        copy(archive, fourth, RESULTS / "Rank4Fit", "FIT.json")
        copy(archive, fourth, RESULTS / "Rank4ModalityAlignment", "HEAD_ALIGNMENT.csv", "SUMMARY.json")
        copy(archive, "gemma4/03_head_swaps/E1", RESULTS / "E1", "DOSE_CURVES.csv")
        copy(archive, "gemma4/05_crossword/E4", RESULTS / "E4", "RISK_COVERAGE.csv")
        copy(archive, "gemma4/06_residual_probe", RESULTS / "ACLResidualProbe", "LAYER_AUROC.csv",
             "QUESTION_SCORES.csv", "SELECTED_TRAIN_AUROC.json", "TRAIN_AUROC_THRESHOLD_EVAL.json")
        copy(archive, "gemma4/07_soft_gate/Rank4XSoftGate", RESULTS / "Rank4XSoftGate", "GATES.json")
        stages = {
            "03_head_swaps": ("E1", "E5CrossDonors"),
            "05_crossword": ("E5Crossword", "E4", "E4SExpanded"),
            "07_soft_gate": ("Rank4XAlwaysHarm", "Rank4XSoftGate"),
        }
        for folder, stage_names in stages.items():
            for stage in stage_names:
                source_file = "SCORED.jsonl" if stage == "E4SExpanded" else "scored.jsonl"
                directory = f"gemma4/{folder}/{stage}"
                copy(archive, directory, RESULTS / stage, "SUMMARY.json")
                counts[f"{directory}/responses.jsonl"] = saved_responses(
                    archive, directory, RESULTS / stage / source_file,
                )
        archive.writestr("gemma4/mainline_metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2))
    print(WORK, WORK.stat().st_size, flush=True)


def finish():
    """Append both completed supplements, then check and publish the single ZIP."""
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    soft_points = PARETO / "SOFT_ACTUAL_POINTS.csv"
    with soft_points.open(newline="") as source:
        points = list(csv.DictReader(source))
    models = {"gemma4_12b": "gemma4", "qwen35_9b": "qwen3.5"}
    for key in models:
        matched = {(float(row["calibration_T_recall_target"]), row["view"])
                   for row in points if row["model"] == key}
        assert matched == {(recall, view) for recall in (0.6, 0.8, 0.9) for view in "TOS"}
        stage = PARETO / "soft_sweep" / key
        assert read(stage / "SWEEP_COMPLETE.json")["new_responses"] == 12000
        assert read(stage / "NATIVE_ENTROPY_COMPLETE.json")["rows"] == 10407
    natural_run = NATURAL / "gemma4_12b"
    assert read(natural_run / "COMPLETE.json")["new_response_rows"] == 2400
    assert read(AUDIT / "luna_vs_torchcast_scores.json")["n"] == 200
    endpoints = read(PARETO / "NATIVE_ENDPOINTS_AND_FLOORS.json")
    matched_budgets = {row["model"]: row for row in read(PARETO / "HOLDOUT_ENVELOPE_MATCH.json")}

    with ZipFile(WORK, "a", ZIP_DEFLATED, compresslevel=4) as archive:
        for key, model in models.items():
            folder = f"{model}/appendix/pareto"
            stage = PARETO / "soft_sweep" / key
            count = saved_responses(archive, folder, stage / "scored.jsonl")
            assert count == 12000
            copy(archive, folder, stage, "native_entropy.jsonl", "NATIVE_ENTROPY_COMPLETE.json")
            archive.writestr(f"{folder}/NATIVE_ENDPOINTS_AND_FLOORS.json", json.dumps(endpoints[key], indent=2))
            archive.writestr(f"{folder}/HOLDOUT_ENVELOPE_MATCH.json", json.dumps(matched_budgets[key], indent=2))
            for filename in ("SOFT_ACTUAL_POINTS.csv", "HARD_RESIDUAL_REPLAY.csv",
                             "HARD_FULL_HOLDOUT_REPLAY.csv", "HARD_CONFIDENCE_REPLAY.csv"):
                source = PARETO / filename
                content = io.StringIO(newline="")
                with source.open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    writer = csv.DictWriter(content, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    filtered = [row for row in reader if row["model"] == key]
                    if not filtered:
                        raise ValueError(f"No {key} data in {source}")
                    writer.writerows(filtered)
                archive.writestr(f"{folder}/{filename}", content.getvalue())
        folder = "gemma4/appendix/attributes_and_blind_labels"
        copy(archive, folder, AUDIT, "attribute_metrics_long.csv", "luna_torchcast_paired_labels.csv",
             "luna_vs_torchcast_scores.json", "PROVENANCE.json")
        folder = "gemma4/appendix/natural_degradation"
        copy(archive, folder, natural_run, "SAMPLE.json", "GATES.json", "SUMMARY.json")
        assert saved_responses(archive, folder, natural_run / "scored.jsonl") == 3600
        with (NATURAL / "FROZEN_PROBE_TRANSFER.csv").open(newline="") as source:
            reader = csv.DictReader(source)
            selected = [row for row in reader if row["model"] == "Gemma-4-12B"]
        assert {row["view"] for row in selected} == {"T", "O", "S", "B", "BD"}
        content = io.StringIO(newline="")
        writer = csv.DictWriter(content, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(selected)
        archive.writestr(f"{folder}/frozen_probe_transfer.csv", content.getvalue())

    with ZipFile(WORK) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert all(Path(name).suffix in {".csv", ".json", ".jsonl"} for name in names)
        invalid = archive.testzip()
        if invalid:
            raise ValueError(f"Corrupt archive member: {invalid}")
    WORK.replace(OUTPUT)
    print(OUTPUT, OUTPUT.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("base", "finish"), default="base", nargs="?")
    (base if parser.parse_args().phase == "base" else finish)()
