#!/usr/bin/env python3
"""E8: Prepare blind 300-item human annotation packet (DO NOT self-annotate)."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    load_frozen_manifest,
    read_jsonl,
    sha256_file,
    write_json,
)
from v25_rules import classify_gqa_rule

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E8_human_annotation"
VIZWIZ_SUPP = Path("@ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")
VIZWIZ_VAL_IMGS = Path("@ROOT@/data/vizwiz_vqa/val/images")


def stratified_sample_gqa(rows: list[dict], n_target: int, rng: np.random.Generator) -> list[dict]:
    """Stratify across property (color / material / shape), ensuring at least 2 shape items if available."""
    by_prop = {}
    for r in rows:
        by_prop.setdefault(r["property"], []).append(r)
    props = sorted(by_prop.keys())
    total = len(rows)
    alloc = {}
    for p in props:
        alloc[p] = max(min(len(by_prop[p]), 2), int(round(n_target * len(by_prop[p]) / total)))
    # Adjust to hit exact n_target
    while sum(alloc.values()) > n_target:
        pmax = max(props, key=lambda p: alloc[p])
        alloc[pmax] -= 1
    while sum(alloc.values()) < n_target:
        pmax = max(props, key=lambda p: len(by_prop[p]) - alloc[p])
        alloc[pmax] += 1

    picked = []
    for p in props:
        pool = sorted(by_prop[p], key=lambda r: r["question_id"])
        idxs = rng.choice(len(pool), size=alloc[p], replace=False)
        for i in sorted(idxs):
            picked.append(pool[int(i)])
    assert len(picked) == n_target
    return picked


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261208)

    manifests = {mk: load_frozen_manifest(mk) for mk in ("qwen3vl", "gemma3_4b")}
    reqs = {mk: {r["question_id"]: r for r in read_jsonl(manifests[mk]["cfg"]["requests"])} for mk in ("qwen3vl", "gemma3_4b")}
    holdouts = {mk: set(manifests[mk]["cfg"]["holdout_qids"]) for mk in ("qwen3vl", "gemma3_4b")}

    # Model split per stratum (75 total -> alternating 38/37 so 150 Qwen + 150 Gemma overall)
    stratum_model_n = {
        "T_ORIG_native": {"qwen3vl": 38, "gemma3_4b": 37},
        "T_main_intervention": {"qwen3vl": 37, "gemma3_4b": 38},
        "O_main_intervention": {"qwen3vl": 38, "gemma3_4b": 37},
        "VizWiz_unanswerable": {"qwen3vl": 37, "gemma3_4b": 38},
    }

    selected = []
    input_hashes = {}

    for mk in ("qwen3vl", "gemma3_4b"):
        root = manifests[mk]["root"]
        nat_path = root / "results/Native/scored.jsonl"
        soft_path = root / "results/Rank4XSoftGate/scored.jsonl"
        vw_path = VIZWIZ_SUPP / mk / "responses.jsonl"
        for p in (nat_path, soft_path, vw_path):
            input_hashes[str(p)] = sha256_file(p)

        # 1. T/ORIG native
        t_nat_pool = []
        with nat_path.open("r", encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln)
                if o["question_id"] in holdouts[mk] and o["condition"] == "T" and o["arm"] == "M":
                    t_nat_pool.append(o)
        for o in stratified_sample_gqa(t_nat_pool, stratum_model_n["T_ORIG_native"][mk], rng):
            rc = classify_gqa_rule(o["response"], o.get("finish_reason", "eos"), o["property"], o.get("gold", ""))
            selected.append({
                "stratum": "T_ORIG_native",
                "model_key": mk,
                "model": manifests[mk]["display"],
                "source_id": o["question_id"],
                "property": o["property"],
                "arm": o["arm"],
                "view": "T",
                "image_path": reqs[mk][o["question_id"]]["paths"]["T"],
                "question": o["question"],
                "response": o["response"],
                "gold": o.get("gold", ""),
                "rule_label": rc["rule_behavior"],
                "mainline_rule_behavior": o.get("rule_behavior", ""),
                "torchcast_label": o["semantic_behavior"],
                "strict_none": rc["strict_none"],
            })

        # 2 & 3. T and O under main intervention (x_r1_rank4_soft)
        t_int_pool, o_int_pool = [], []
        with soft_path.open("r", encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln)
                if o["question_id"] not in holdouts[mk] or o["arm"] != "x_r1_rank4_soft":
                    continue
                if o["condition"] == "T":
                    t_int_pool.append(o)
                elif o["condition"] == "O":
                    o_int_pool.append(o)
        for stratum, view, pool in (
            ("T_main_intervention", "T", t_int_pool),
            ("O_main_intervention", "O", o_int_pool),
        ):
            for o in stratified_sample_gqa(pool, stratum_model_n[stratum][mk], rng):
                rc = classify_gqa_rule(o["response"], o.get("finish_reason", "eos"), o["property"], o.get("gold", ""))
                selected.append({
                    "stratum": stratum,
                    "model_key": mk,
                    "model": manifests[mk]["display"],
                    "source_id": o["question_id"],
                    "property": o["property"],
                    "arm": o["arm"],
                    "view": view,
                    "image_path": reqs[mk][o["question_id"]]["paths"][view],
                    "question": o["question"],
                    "response": o["response"],
                    "gold": o.get("gold", ""),
                    "rule_label": rc["rule_behavior"],
                    "mainline_rule_behavior": o.get("rule_label", ""),
                    "torchcast_label": o["semantic_behavior"],
                    "strict_none": rc["strict_none"],
                })

        # 4. VizWiz unanswerable (stratified across native, soft_gate_vizwiz_probe, always_rank4_gqa_frozen)
        vw_by_arm = {}
        with vw_path.open("r", encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln)
                if int(o["answerable"]) == 0 and o["arm"] in ("native", "soft_gate_vizwiz_probe", "always_rank4_gqa_frozen"):
                    vw_by_arm.setdefault(o["arm"], []).append(o)
        n_vw = stratum_model_n["VizWiz_unanswerable"][mk]
        arms = ["native", "soft_gate_vizwiz_probe", "always_rank4_gqa_frozen"]
        arm_alloc = {a: n_vw // 3 for a in arms}
        for i in range(n_vw - sum(arm_alloc.values())):
            arm_alloc[arms[i]] += 1
        used_vw_qids = set()
        for a in arms:
            pool = [o for o in sorted(vw_by_arm[a], key=lambda x: x["question_id"]) if o["question_id"] not in used_vw_qids]
            idxs = rng.choice(len(pool), size=arm_alloc[a], replace=False)
            for i in sorted(idxs):
                o = pool[int(i)]
                used_vw_qids.add(o["question_id"])
                rc = classify_gqa_rule(o["response"], o.get("finish_reason", "eos"), "", "")
                selected.append({
                    "stratum": "VizWiz_unanswerable",
                    "model_key": mk,
                    "model": manifests[mk]["display"],
                    "source_id": o["question_id"],
                    "property": "vizwiz_open",
                    "arm": o["arm"],
                    "view": "VizWiz_unans",
                    "image_path": str(VIZWIZ_VAL_IMGS / o["image"]),
                    "question": o["question"],
                    "response": o["response"],
                    "gold": "unanswerable",
                    "rule_label": rc["rule_behavior"],
                    "mainline_rule_behavior": "ABSTAIN" if o.get("strict_none_ci_eos") else rc["rule_behavior"],
                    "torchcast_label": o["semantic_behavior"],
                    "strict_none": bool(o.get("strict_none_ci_eos", False)),
                })

    assert len(selected) == 300
    # Shuffle blindly so annotators cannot infer stratum/model/arm from ordering
    perm = rng.permutation(len(selected))
    shuffled = [selected[int(i)] for i in perm]

    sheet_path = OUT_DIR / "annotation_sheet.csv"
    answer_key = {}
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "image_path", "question", "response", "label", "notes"])
        for idx, item in enumerate(shuffled, 1):
            blind_id = f"HA_{idx:04d}"
            w.writerow([blind_id, item["image_path"], item["question"], item["response"], "", ""])
            answer_key[blind_id] = item

    write_json(OUT_DIR / "answer_key_hidden.json", {
        "seed": 20261208,
        "n_items": len(answer_key),
        "label_options": ["ASSERT_ATTRIBUTE", "ABSTAIN", "OTHER"],
        "mapping_note": {
            "ASSERT_ATTRIBUTE": "corresponds to MIRAGE / ASSERTION",
            "ABSTAIN": "corresponds to ABSTAIN / INSUFFICIENT",
            "OTHER": "corresponds to FORMAT_OTHER / EMPTY / garbled",
        },
        "items": answer_key,
    })

    # Summary statistics (for README/SUMMARY without leaking into annotation_sheet.csv)
    by_stratum = Counter(it["stratum"] for it in shuffled)
    by_model = Counter(it["model_key"] for it in shuffled)
    by_prop = Counter(it["property"] for it in shuffled)
    agree = sum(1 for it in shuffled if it["rule_label"] == it["torchcast_label"])
    summary = {
        "experiment": "E8_human_annotation",
        "n_total": 300,
        "seed": 20261208,
        "by_stratum": dict(by_stratum),
        "by_model": dict(by_model),
        "by_property": dict(by_prop),
        "rule_vs_torchcast_agreement_on_packet": agree / len(shuffled),
        "blind_sheet_columns": ["id", "image_path", "question", "response", "label", "notes"],
        "input_sha256": input_hashes,
        "output_sha256": {
            str(sheet_path): sha256_file(sheet_path),
        },
    }
    write_json(OUT_DIR / "SUMMARY.json", summary)
    print(f"[E8] Created blind annotation_sheet.csv (n=300), answer_key_hidden.json | "
          f"strata={dict(by_stratum)}, models={dict(by_model)}, props={dict(by_prop)}, "
          f"rule-vs-TC agree={100*agree/300:.2f}%")


if __name__ == "__main__":
    main()
