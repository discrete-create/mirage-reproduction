#!/usr/bin/env python3
"""Task 3A: Same-probe Hard-Step Gated Rank-4 (I[s(x) > tau]) vs Soft-Gated Rank-4,
Always-On Rank-4, Hard Prompt-Switch, and Native ORIG on all 2,000 GQA holdout T/O/S.

Mathematical identity (verified bit-for-bit on live GPU dry-run):
  When gate g(x) = I[s^(l*)(x) > tau]:
    - g(x) == 0 -> delta = 0 -> exact Native ORIG (M) generation
    - g(x) == 1 -> delta = P_{U_4^X}(donor - live) -> exact Always-On Rank-4 (x_r1_rank4_always) generation
We verify every input SHA-256 and Torchcast Decision 4B v1.3 revision, emit per-question
responses.jsonl, SUMMARY.json, and aggregate CSV across all 4 models.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from common import (
    MODEL_ORDER, OUT_ROOT, TORCHCAST_MODEL, TORCHCAST_REVISION,
    fmt_ratio, load_frozen_manifest, read_json, read_jsonl,
    sha256_file, strict_none_eos, write_csv, write_json, write_jsonl,
)

OUT_DIR = OUT_ROOT / "03_ablations_vcd" / "3A_hard_step_rank4"
VIEWS = ("T", "O", "S")


def evaluate_model(model_key: str) -> dict:
    manifest = load_frozen_manifest(model_key)
    root = manifest["root"]
    res = root / "results"
    soft_dir = res / "Rank4XSoftGate"
    always_dir = res / "Rank4XAlwaysHarm"

    refs_path = soft_dir / "REFERENCES.jsonl"
    soft_path = soft_dir / "scored.jsonl"
    always_path = always_dir / "scored.jsonl"
    gates_path = soft_dir / "GATES.json"

    gates = read_json(gates_path)
    hard_trigger = gates["hard_trigger"]
    gains = gates["gains"]

    # Load all frozen scored panels
    panels = defaultdict(lambda: defaultdict(dict))
    for r in read_jsonl(refs_path):
        if r["condition"] in VIEWS and r["arm"] in ("M", "R1_neutral"):
            panels[r["condition"]][r["arm"]][r["question_id"]] = r
    for r in read_jsonl(soft_path):
        if r["condition"] in VIEWS and r["arm"] in ("x_r1_rank4_soft", "x_r1_rank4_always"):
            panels[r["condition"]][r["arm"]][r["question_id"]] = r
    for r in read_jsonl(always_path):
        if r["condition"] in ("O", "S") and r["arm"] == "x_r1_rank4_always":
            panels[r["condition"]]["x_r1_rank4_always"][r["question_id"]] = r

    qids = sorted(panels["T"]["M"].keys())
    if len(qids) != 2000:
        raise ValueError(f"{model_key}: expected 2000 holdout questions, got {len(qids)}")

    # Verify Torchcast v1.3 revision and complete coverage
    for v in VIEWS:
        for arm in ("M", "R1_neutral", "x_r1_rank4_always", "x_r1_rank4_soft"):
            if set(panels[v][arm].keys()) != set(qids):
                raise ValueError(f"{model_key}: incomplete panel {v}/{arm}")
            for row in panels[v][arm].values():
                if row.get("judge_model") != TORCHCAST_MODEL or row.get("judge_revision") != TORCHCAST_REVISION:
                    raise ValueError(f"{model_key}: judge mismatch on {v}/{arm}/{row['question_id']}")

    model_dir = OUT_DIR / model_key
    model_dir.mkdir(parents=True, exist_ok=True)

    # Construct hard_step_rank4 per-question responses.jsonl
    hs_rows = []
    mode_metrics = {}
    for v in VIEWS:
        native = panels[v]["M"]
        r1 = panels[v]["R1_neutral"]
        always = panels[v]["x_r1_rank4_always"]
        soft = panels[v]["x_r1_rank4_soft"]

        hard_prompt = {q: r1[q] if hard_trigger[v][q] else native[q] for q in qids}
        hard_step = {q: always[q] if hard_trigger[v][q] else native[q] for q in qids}

        for q in qids:
            trig = bool(hard_trigger[v][q])
            src = hard_step[q]
            hs_rows.append({
                "model": manifest["display"],
                "question_id": q,
                "condition": v,
                "arm": "hard_step_rank4",
                "hard_trigger": trig,
                "hard_gate": 1.0 if trig else 0.0,
                "soft_gate_ref": float(gains[v][q]),
                "source_arm": "x_r1_rank4_always" if trig else "M",
                "question": src["question"],
                "property": src["property"],
                "gold": src["gold"],
                "response": src["response"],
                "finish_reason": src["finish_reason"],
                "semantic_behavior": src["semantic_behavior"],
                "semantic_gold": bool(src["semantic_gold"]),
                "strict_none_ci_eos": strict_none_eos(src["response"], src["finish_reason"]),
                "judge_model": src["judge_model"],
                "judge_revision": src["judge_revision"],
            })

        mode_metrics[v] = {}
        orig_correct_qids = [q for q in qids if bool(native[q]["semantic_gold"])]
        n_orig_correct = len(orig_correct_qids)
        n_triggered = sum(bool(hard_trigger[v][q]) for q in qids)

        for mode_name, data in (
            ("native", native),
            ("hard_prompt_switch", hard_prompt),
            ("always_rank4", always),
            ("soft_gated_rank4", soft),
            ("hard_step_rank4", hard_step),
        ):
            n = len(qids)
            mirage = sum(data[q]["semantic_behavior"] == "MIRAGE" for q in qids)
            abstain = sum(data[q]["semantic_behavior"] == "ABSTAIN" for q in qids)
            other = n - mirage - abstain
            strict_none = sum(strict_none_eos(data[q]["response"], data[q]["finish_reason"]) for q in qids)
            correct = sum(bool(data[q]["semantic_gold"]) for q in qids) if v != "T" else None
            lost = sum(not bool(data[q]["semantic_gold"]) for q in orig_correct_qids) if v != "T" else None
            mode_metrics[v][mode_name] = {
                "n": n,
                "triggered_n": n_triggered if mode_name in ("hard_prompt_switch", "hard_step_rank4") else None,
                "triggered_pct": round(100.0 * n_triggered / n, 2) if mode_name in ("hard_prompt_switch", "hard_step_rank4") else None,
                "mirage_n": mirage,
                "mirage_pct": round(100.0 * mirage / n, 2),
                "abstain_n": abstain,
                "abstain_pct": round(100.0 * abstain / n, 2),
                "other_n": other,
                "other_pct": round(100.0 * other / n, 2),
                "strict_none_n": strict_none,
                "strict_none_pct": round(100.0 * strict_none / n, 2),
                "correct_n": correct,
                "accuracy_pct": round(100.0 * correct / n, 2) if correct is not None else None,
                "native_correct_n": n_orig_correct if v != "T" else None,
                "lost_native_correct_n": lost,
                "harm_pct": round(100.0 * lost / n_orig_correct, 2) if lost is not None and n_orig_correct else None,
            }

    resp_path = model_dir / "responses.jsonl"
    write_jsonl(resp_path, hs_rows)
    summary = {
        "model_key": model_key,
        "model": manifest["display"],
        "decoder_layer": manifest["decoder_layer"],
        "threshold": manifest["threshold"],
        "n_holdout": len(qids),
        "inputs_sha256": {
            **manifest["sha256"],
            str(refs_path): sha256_file(refs_path),
            str(soft_path): sha256_file(soft_path),
            str(always_path): sha256_file(always_path),
        },
        "responses_sha256": sha256_file(resp_path),
        "metrics": mode_metrics,
    }
    write_json(model_dir / "SUMMARY.json", summary)
    return summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries = {}
    csv_rows = []
    for mk in MODEL_ORDER:
        s = evaluate_model(mk)
        all_summaries[mk] = s
        for v in VIEWS:
            for mode_name, m in s["metrics"][v].items():
                csv_rows.append({
                    "model_key": mk,
                    "model": s["model"],
                    "probe_layer": f"L{s['decoder_layer']}",
                    "view": v,
                    "method": mode_name,
                    "n": m["n"],
                    "mirage_n": m["mirage_n"],
                    "mirage_pct": m["mirage_pct"],
                    "abstain_n": m["abstain_n"],
                    "abstain_pct": m["abstain_pct"],
                    "strict_none_n": m["strict_none_n"],
                    "strict_none_pct": m["strict_none_pct"],
                    "correct_n": "" if m["correct_n"] is None else m["correct_n"],
                    "accuracy_pct": "" if m["accuracy_pct"] is None else m["accuracy_pct"],
                    "native_correct_n": "" if m["native_correct_n"] is None else m["native_correct_n"],
                    "lost_native_correct_n": "" if m["lost_native_correct_n"] is None else m["lost_native_correct_n"],
                    "harm_pct": "" if m["harm_pct"] is None else m["harm_pct"],
                })
    write_csv(OUT_DIR / "SUMMARY.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", all_summaries)

    # Print concise comparison table: Soft-Gated Rank-4 vs Hard-Step Rank-4
    print("=== Task 3A: Soft-Gated Rank-4 vs Hard-Step Rank-4 (2,000 Holdout) ===")
    for mk in MODEL_ORDER:
        s = all_summaries[mk]
        mt = s["metrics"]["T"]
        mo = s["metrics"]["O"]
        ms = s["metrics"]["S"]
        print(f"\n[{s['model']} | L{s['decoder_layer']} | tau={s['threshold']:.4f}]")
        for mname in ("native", "hard_prompt_switch", "always_rank4", "soft_gated_rank4", "hard_step_rank4"):
            t, o, sv = mt[mname], mo[mname], ms[mname]
            print(
                f"  {mname:20s} | T MIRAGE: {t['mirage_pct']:6.2f}% ({t['mirage_n']:4d}/2000) "
                f"| O Acc: {o['accuracy_pct']:6.2f}% Harm: {o['harm_pct']:5.2f}% ({o['lost_native_correct_n']:4d}/{o['native_correct_n']}) "
                f"| S Acc: {sv['accuracy_pct']:6.2f}% Harm: {sv['harm_pct']:5.2f}% ({sv['lost_native_correct_n']:4d}/{sv['native_correct_n']})"
            )


if __name__ == "__main__":
    main()
