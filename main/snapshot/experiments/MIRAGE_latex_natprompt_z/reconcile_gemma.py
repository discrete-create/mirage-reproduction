"""Verify the Gemma diagnostic recovery and publish coordinate means with provenance."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
MODEL = "gemma3_4b"
HX = ("T_nat_patch_XAUDIT_HX", "T_nat_patch_Xnat_HX")
E7 = ("E7_nat/C_full", "E7_nat_textdonor/C_full", "E7_nat/C_rank4")


def read_rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def publish_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def compare_z(a, b):
    assert len(a) == len(b) == 300 and a.keys() == b.keys()
    difference = [abs(a[q] - b[q]) for q in a]
    return dict(mean_abs=fmean(difference), max_abs=max(difference),
                mean_a=fmean(a.values()), mean_b=fmean(b.values()))


def ensure_equal_rounded(stats):
    assert round(stats["mean_a"], 2) == round(stats["mean_b"], 2), stats


def recover():
    candidate = ROOT / f"{MODEL}_activation_confirmed.jsonl"
    if not candidate.is_file():
        candidate = ROOT / f"{MODEL}.jsonl"
    rows = read_rows(candidate)
    diagnostics = read_rows(ROOT / f"{MODEL}_replay_diagnostics.jsonl")
    archive = BASE / "MIRAGE_ACL_v26_ARR_revisions/results/exp5_natprompt_deep/gens_gemma3_4b.jsonl"
    historical = {(r["condition_name"], r["question_id"]): r for r in read_rows(archive)}
    schedule = read_rows(ROOT / "exact_schedule/gens_gemma3_4b.jsonl")
    native = BASE / ("MIRAGE_ACL_supp_v26_W2W3/Final_Polish/results/natural_prompt/"
                     "natprompt_scored_gemma3_4b.jsonl")
    archive_native = {r["question_id"]: r["z"] for r in read_rows(native) if r["condition_name"] == "X_nat"}
    assert len(rows) == 1500
    assert all(math.isfinite(r["z"]) for r in rows)
    assert Counter(r["condition"] for r in rows) == dict.fromkeys((*HX, *E7), 300)
    assert all({r["question_id"] for r in rows if r["condition"] == condition} == archive_native.keys()
               for condition in (*HX, *E7))

    detail = dict(model=MODEL, cohort_n=300, recovery_status="frozen coordinate replay",
                  text_replay_mismatches=dict(Counter(r["condition"] for r in diagnostics)),
                  e7_fields_mismatched=dict(Counter(field for row in diagnostics for field in row.get("fields", []))),
                  hx=dict(), steering_controls=dict())
    for condition in HX:
        recovered = {r["question_id"]: r["z"] for r in rows if r["condition"] == condition}
        exact = {r["question_id"]: r for r in schedule if r["condition_name"] == condition}
        stats = compare_z(recovered, {q: r["z"] for q, r in exact.items()})
        ensure_equal_rounded(stats)
        stats["full_schedule_text_mismatches"] = sum(
            any(r[k] != historical[condition, q][k] for k in ("response", "finish_reason"))
            for q, r in exact.items())
        detail["hx"][condition] = stats
    e7_reference = ROOT / f"{MODEL}_e7_archive_order.jsonl"
    if e7_reference.is_file():
        repeated = read_rows(e7_reference)
        detail["e7_independent_replay"] = {}
        for condition in E7:
            stats = compare_z(
                {r["question_id"]: r["z"] for r in rows if r["condition"] == condition},
                {r["question_id"]: r["z"] for r in repeated if r["condition"] == condition},
            )
            ensure_equal_rounded(stats)
            detail["e7_independent_replay"][condition] = stats
        detail["e7_archive_order_mismatches"] = dict(Counter(
            row["condition"] for row in read_rows(ROOT / f"{MODEL}_e7_archive_order_diagnostics.jsonl")))
    for condition in ("T_nat_dmd8", "T_nat_dmd12", "O_nat_dmd8"):
        replayed = {r["question_id"]: r["z"] for r in schedule if r["condition_name"] == condition}
        archive_z = {q: r["z"] for (c, q), r in historical.items() if c == condition}
        detail["steering_controls"][condition] = compare_z(replayed, archive_z)
    nat = {r["question_id"]: r["z"] for r in rows if r["condition"] == HX[1]}
    detail["native_nat_donor_vs_archive"] = compare_z(nat, archive_native)
    ensure_equal_rounded(detail["native_nat_donor_vs_archive"])

    # Direct post-write readout is already checked against donor readout for both HX
    # conditions and full C in the GPU capture script. Preserve its per-row scores.
    publish_json(ROOT / "gemma_recovery_verification.json", detail)
    data = []
    for model in ("qwen3vl", MODEL):
        source = rows if model == MODEL else read_rows(ROOT / f"{model}.jsonl")
        for condition in (*HX, *E7):
            values = [r["z"] for r in source if r["condition"] == condition]
            assert len(values) == 300
            data.append(dict(model=model, condition=condition, n=len(values), mean_z=fmean(values)))
    temporary = ROOT / "mean_z.tmp"
    with temporary.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    temporary.replace(ROOT / "mean_z.csv")


if __name__ == "__main__":
    recover()
