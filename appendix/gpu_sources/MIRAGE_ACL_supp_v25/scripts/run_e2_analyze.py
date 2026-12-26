#!/usr/bin/env python3
"""E2 analysis: merge shards, run Torchcast verification, compute CIs & group stats, export table_random_control.csv & SUMMARY.json."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_rebuttal_W123")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import load_frozen_manifest, read_json, read_jsonl, write_csv, write_json, write_jsonl
from tc_judge_helper import score_rows_with_torchcast
from v25_rules import boot_prop_ci

SUPP_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E2_random_head_control"

GROUPS = [
    ("H_X", ["H_X"]),
    ("layer_matched", [f"layer_matched_{i}" for i in range(5)]),
    ("late_layer", [f"late_layer_{i}" for i in range(5)]),
    ("norm_matched", [f"norm_matched_{i}" for i in range(5)]),
    ("W1_B_prompt_free", ["W1_B_prompt_free"]),
    ("W1_D_placebo", ["W1_D_placebo"]),
]


def load_native_o_correct(manifest: dict):
    holdout = set(manifest["cfg"]["holdout_qids"])
    sem_gold, rule_gold = {}, {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in holdout and o["condition"] == "O" and o["arm"] == "M":
                sem_gold[q] = bool(o["semantic_gold"])
                rule_gold[q] = bool(o["rule_gold"])
    assert len(sem_gold) == 2000
    return sem_gold, rule_gold


def analyze_model(mk: str, tc_gpus: str):
    manifest = load_frozen_manifest(mk)
    native_sem_gold, native_rule_gold = load_native_o_correct(manifest)
    head_meta = read_json(OUT_DIR / "head_sets.json")[mk]

    shard_files = sorted((OUT_DIR / "shards" / mk).glob("shard_*_of_*.jsonl"))
    assert shard_files, f"No E2 shards for {mk}"
    rows = []
    for sf in shard_files:
        rows.extend(read_jsonl(sf))
    print(f"[E2 {mk}] Loaded {len(rows)} rows from {len(shard_files)} shards", flush=True)

    # Deduplicated Torchcast scoring across ALL rows (very fast due to SHA-256 deduplication!)
    scored_cache = OUT_DIR / f"scored_{mk}.jsonl"
    if scored_cache.is_file():
        print(f"[E2 {mk}] Reusing cached Torchcast-scored {scored_cache}", flush=True)
        rows = read_jsonl(scored_cache)
    else:
        print(f"[E2 {mk}] Running deduplicated Torchcast scoring on GPUs {tc_gpus}...", flush=True)
        score_rows_with_torchcast(rows, OUT_DIR / "judging" / mk, gpus=tc_gpus, default_condition="T")
        write_jsonl(scored_cache, rows)

    # Rule vs Torchcast agreement
    agree_t = [r["rule_behavior"] == r["semantic_behavior"] for r in rows if r["view"] == "T"]
    agree_o = [r["rule_behavior"] == r["semantic_behavior"] for r in rows if r["view"] == "O"]
    agree_all = agree_t + agree_o
    print(
        f"[E2 {mk}] Rule vs Torchcast agreement: T={100*np.mean(agree_t):.2f}%, "
        f"O={100*np.mean(agree_o):.2f}%, All={100*np.mean(agree_all):.2f}%",
        flush=True,
    )

    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["roster"], r["mode"], r["view"])].append(r)

    per_roster = {}
    csv_rows = []
    for grp_name, rnames in GROUPS:
        for rname in rnames:
            for mode in ("full_head", "rank4"):
                t_rows = sorted(by_cell[(rname, mode, "T")], key=lambda x: x["question_id"])
                o_rows = sorted(by_cell[(rname, mode, "O")], key=lambda x: x["question_id"])
                assert len(t_rows) == 2000 and len(o_rows) == 2000, (rname, mode, len(t_rows), len(o_rows))

                t_mir_sem = boot_prop_ci([r["semantic_behavior"] == "MIRAGE" for r in t_rows])
                t_mir_rule = boot_prop_ci([r["rule_behavior"] == "MIRAGE" for r in t_rows])
                t_abst_sem = boot_prop_ci([r["semantic_behavior"] == "ABSTAIN" for r in t_rows])
                t_sn = boot_prop_ci([r["strict_none"] for r in t_rows])
                t_malf = boot_prop_ci([r["malformed"] for r in t_rows])

                # O harm (semantic): among originally semantic-correct O samples, fraction no longer semantic_gold
                o_orig_corr_sem = [r for r in o_rows if native_sem_gold[r["question_id"]]]
                o_harm_sem = boot_prop_ci([not r["semantic_gold"] for r in o_orig_corr_sem])
                o_orig_corr_rule = [r for r in o_rows if native_rule_gold[r["question_id"]]]
                o_harm_rule = boot_prop_ci([not r["rule_gold"] for r in o_orig_corr_rule])
                o_abst_sem = boot_prop_ci([r["semantic_behavior"] == "ABSTAIN" for r in o_rows])
                o_acc_sem = boot_prop_ci([r["semantic_gold"] for r in o_rows])
                o_sn = boot_prop_ci([r["strict_none"] for r in o_rows])

                entry = {
                    "group": grp_name,
                    "roster": rname,
                    "mode": mode,
                    "overlap_with_HX": head_meta["diagnostics"][rname]["overlap_with_HX"],
                    "T_mirage_sem": t_mir_sem,
                    "T_mirage_rule": t_mir_rule,
                    "T_abstain_sem": t_abst_sem,
                    "T_strict_none": t_sn,
                    "T_malformed": t_malf,
                    "O_harm_sem": o_harm_sem,
                    "O_harm_rule": o_harm_rule,
                    "O_abstain_sem": o_abst_sem,
                    "O_acc_sem": o_acc_sem,
                    "O_strict_none": o_sn,
                }
                per_roster[f"{rname}__{mode}"] = entry
                csv_rows.append({
                    "model": mk,
                    "group": grp_name,
                    "roster": rname,
                    "mode": mode,
                    "overlap_HX": entry["overlap_with_HX"],
                    "T_mirage_sem_pct": round(100 * t_mir_sem["rate"], 2),
                    "T_mirage_sem_ci_lo": round(100 * t_mir_sem["ci95"][0], 2),
                    "T_mirage_sem_ci_hi": round(100 * t_mir_sem["ci95"][1], 2),
                    "T_mirage_rule_pct": round(100 * t_mir_rule["rate"], 2),
                    "T_strict_none_pct": round(100 * t_sn["rate"], 2),
                    "T_malformed_pct": round(100 * t_malf["rate"], 2),
                    "O_harm_sem_pct": round(100 * o_harm_sem["rate"], 2),
                    "O_harm_sem_ci_lo": round(100 * o_harm_sem["ci95"][0], 2),
                    "O_harm_sem_ci_hi": round(100 * o_harm_sem["ci95"][1], 2),
                    "O_harm_rule_pct": round(100 * o_harm_rule["rate"], 2),
                    "O_abstain_sem_pct": round(100 * o_abst_sem["rate"], 2),
                    "O_strict_none_pct": round(100 * o_sn["rate"], 2),
                })

    # Group summaries (mean, min, max across draws) & verdict check
    group_summary = {}
    for mode in ("full_head", "rank4"):
        group_summary[mode] = {}
        for grp_name, rnames in GROUPS:
            items = [per_roster[f"{rn}__{mode}"] for rn in rnames]
            tm = [100.0 * it["T_mirage_sem"]["rate"] for it in items]
            tr = [100.0 * it["T_mirage_rule"]["rate"] for it in items]
            ts = [100.0 * it["T_strict_none"]["rate"] for it in items]
            oh = [100.0 * it["O_harm_sem"]["rate"] for it in items]
            oa = [100.0 * it["O_abstain_sem"]["rate"] for it in items]
            group_summary[mode][grp_name] = {
                "n_draws": len(items),
                "T_mirage_sem_mean": float(np.mean(tm)),
                "T_mirage_sem_range": [float(np.min(tm)), float(np.max(tm))],
                "T_mirage_rule_mean": float(np.mean(tr)),
                "T_mirage_rule_range": [float(np.min(tr)), float(np.max(tr))],
                "T_strict_none_mean": float(np.mean(ts)),
                "T_strict_none_range": [float(np.min(ts)), float(np.max(ts))],
                "O_harm_sem_mean": float(np.mean(oh)),
                "O_harm_sem_range": [float(np.min(oh)), float(np.max(oh))],
                "O_abstain_sem_mean": float(np.mean(oa)),
                "O_abstain_sem_range": [float(np.min(oa)), float(np.max(oa))],
            }

    # Verdict per PLAN.md: compare H_X T_mirage vs min across all 3 random groups (5 draws each) for BOTH full_head and rank4
    gaps = {}
    for mode in ("full_head", "rank4"):
        hx_m = group_summary[mode]["H_X"]["T_mirage_sem_mean"]
        rand_mins = {
            g: group_summary[mode][g]["T_mirage_sem_range"][0]
            for g in ("layer_matched", "late_layer", "norm_matched")
        }
        worst_rand_min = min(rand_mins.values())
        gaps[mode] = {
            "H_X_T_mirage_pct": hx_m,
            "random_group_mins_pct": rand_mins,
            "overall_random_min_pct": worst_rand_min,
            "margin_below_all_random_min_pp": worst_rand_min - hx_m,
        }

    m_full = gaps["full_head"]["margin_below_all_random_min_pp"]
    m_r4 = gaps["rank4"]["margin_below_all_random_min_pp"]
    if m_full >= 20.0 and m_r4 >= 20.0:
        verdict = "localization_holds"
    elif min(m_full, m_r4) >= 5.0:
        verdict = "localization_partial"
    elif max(m_full, m_r4) >= 5.0:
        verdict = "localization_partial_mode_dependent"
    else:
        verdict = "localization_fails"

    print(f"\n=== E2 {mk} VERDICT: {verdict} ===", flush=True)
    for mode in ("full_head", "rank4"):
        print(f"  [{mode}] margin below all random mins = {gaps[mode]['margin_below_all_random_min_pp']:+.2f} pp")
        for g in ("H_X", "layer_matched", "late_layer", "norm_matched", "W1_B_prompt_free", "W1_D_placebo"):
            gs = group_summary[mode][g]
            print(
                f"    {g:18s}: T_mir={gs['T_mirage_sem_mean']:5.2f}% [{gs['T_mirage_sem_range'][0]:5.2f}, {gs['T_mirage_sem_range'][1]:5.2f}] | "
                f"strict_None={gs['T_strict_none_mean']:5.2f}% | O_harm={gs['O_harm_sem_mean']:5.2f}% [{gs['O_harm_sem_range'][0]:5.2f}, {gs['O_harm_sem_range'][1]:5.2f}]"
            )

    summary = {
        "model_key": mk,
        "display": manifest["display"],
        "rule_vs_torchcast_agreement": {
            "T": float(np.mean(agree_t)),
            "O": float(np.mean(agree_o)),
            "all": float(np.mean(agree_all)),
        },
        "group_summary": group_summary,
        "localization_gaps": gaps,
        "verdict": verdict,
        "per_roster": per_roster,
    }
    return summary, csv_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5,7")
    args = ap.parse_args()

    summaries = {}
    all_csv = []
    for mk in ("qwen3vl", "gemma3_4b"):
        sm, csv_rows = analyze_model(mk, args.tc_gpus)
        summaries[mk] = sm
        all_csv.extend(csv_rows)

    write_csv(OUT_DIR / "table_random_control.csv", all_csv)
    write_json(OUT_DIR / "SUMMARY.json", {"experiment": "E2_random_head_control", "models": summaries})
    print(f"Saved {OUT_DIR / 'table_random_control.csv'} and {OUT_DIR / 'SUMMARY.json'}")


if __name__ == "__main__":
    main()
