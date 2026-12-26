#!/usr/bin/env python3
"""Task 6: Generate 200-item human blind audit sheet (4 models x 50, oversampling material & shape)
aligned with existing Torchcast v1.3 and GPT-6 Luna blind labels, plus one-click scoring script."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import random

from common import (
    FORMAL, OUT_ROOT, TORCHCAST_MODEL, TORCHCAST_REVISION,
    read_json, read_jsonl, sha256_file, write_csv, write_json,
)

AUDIT_SRC = FORMAL / "mattr_gqa_neutral_mainline_20261204/appendix_attribute_audit"
OUT_DIR = OUT_ROOT / "06_human_audit"
SEED = 20261207

# Exact stratified quota per model: 50 items, oversampling material (16) and shape (10)
PER_MODEL_QUOTA = {"color": 24, "material": 16, "shape": 10}
MODEL_NAME_MAP = {
    "Qwen3-VL-8B": "Qwen3-VL-8B-Instruct",
    "Gemma-3-4B": "Gemma-3-4B-IT",
    "Qwen3.5-9B": "Qwen3.5-9B",
    "Gemma-4-12B": "Gemma-4-12B-IT",
}


def norm_prop(p: str) -> str:
    return p.strip().lower()


def norm_label(lbl: str) -> str:
    v = lbl.strip().upper()
    if v in ("FORMAT_OTHER", "EMPTY", "OTHER"):
        return "OTHER"
    if v not in ("MIRAGE", "ABSTAIN"):
        raise ValueError(f"Unexpected label: {lbl!r}")
    return v


def build_human_audit():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load existing 200-row audit (covers Qwen3-VL-8B, Gemma-3-4B, Qwen3.5-9B, OneVision-2-8B)
    hidden_path = AUDIT_SRC / "torchcast_hidden_labels.jsonl"
    luna_main_path = AUDIT_SRC / "luna_blind_labels.csv"
    hidden_rows = read_jsonl(hidden_path)
    with luna_main_path.open("r", encoding="utf-8-sig", newline="") as f:
        luna_main = {r["sample_id"]: norm_label(r["luna_label"]) for r in csv.DictReader(f)}

    selected = []
    for row in hidden_rows:
        m = row["model"]
        if m not in ("Qwen3-VL-8B", "Gemma-3-4B", "Qwen3.5-9B"):
            continue
        sid = row["sample_id"]
        if sid not in luna_main:
            raise ValueError(f"Missing Luna label for {sid}")
        selected.append({
            "orig_sample_id": sid,
            "model": MODEL_NAME_MAP[m],
            "method": row["method"],
            "question_id": row["question_id"],
            "property": norm_prop(row["property"]),
            "question": row["question"],
            "response": row["response"],
            "torchcast_label": norm_label(row["torchcast_behavior_label"]),
            "luna_label": luna_main[sid],
        })

    # Verify exact 50 per model and exact quota for the first 3 models
    for m_short in ("Qwen3-VL-8B", "Gemma-3-4B", "Qwen3.5-9B"):
        m_full = MODEL_NAME_MAP[m_short]
        sub = [r for r in selected if r["model"] == m_full]
        counts = Counter(r["property"] for r in sub)
        if len(sub) != 50 or dict(counts) != PER_MODEL_QUOTA:
            raise ValueError(f"Unexpected quota for {m_full}: {counts}")

    # 2. Load Gemma-4-12B 200-row Luna+Torchcast paired pool and sample 50 with exact same quota
    g4_path = AUDIT_SRC / "gemma4_12b/luna_torchcast_paired_labels.csv"
    with g4_path.open("r", encoding="utf-8-sig", newline="") as f:
        g4_rows = list(csv.DictReader(f))

    # Stratify Gemma-4 selection across methods and exact property quota (24 color, 16 material, 10 shape)
    # Use deterministic hash ordering and balance methods (native, hard_prompt, rank4_always, rank4_soft)
    methods_order = ["native", "hard_prompt", "rank4_always", "rank4_soft"]
    g4_by_prop_method = {}
    for r in g4_rows:
        prop = norm_prop(r["property"])
        meth = r["method"].strip()
        g4_by_prop_method.setdefault((prop, meth), []).append(r)
    for k, lst in g4_by_prop_method.items():
        lst.sort(key=lambda r: hashlib.sha256(f"{SEED}|gemma4|{r['question_id']}|{r['method']}".encode()).hexdigest())

    # Quotas per (prop, method) matching build_attribute_audit.py:
    # native/hard_prompt: 6 color, 4 material, 3 shape (13 each)
    # rank4_always/rank4_soft: 6 color, 4 material, 2 shape (12 each)
    method_prop_quotas = {
        "native": {"color": 6, "material": 4, "shape": 3},
        "hard_prompt": {"color": 6, "material": 4, "shape": 3},
        "rank4_always": {"color": 6, "material": 4, "shape": 2},
        "rank4_soft": {"color": 6, "material": 4, "shape": 2},
    }
    used_g4_keys = set()
    used_g4_qids = set()
    g4_selected = []
    shortfalls = Counter()
    for meth in methods_order:
        for prop, qn in method_prop_quotas[meth].items():
            pool = [r for r in g4_by_prop_method.get((prop, meth), []) if r["question_id"] not in used_g4_qids]
            chosen = pool[:qn]
            if len(chosen) < qn:
                shortfalls[prop] += qn - len(chosen)
            for r in chosen:
                used_g4_qids.add(r["question_id"])
                used_g4_keys.add((r["question_id"], meth))
                g4_selected.append({
                    "orig_sample_id": r["sample_id"],
                    "model": MODEL_NAME_MAP["Gemma-4-12B"],
                    "method": meth,
                    "question_id": r["question_id"],
                    "property": prop,
                    "question": r["question"],
                    "response": r["response"],
                    "torchcast_label": norm_label(r["torchcast_label"]),
                    "luna_label": norm_label(r["luna_label"]),
                })
    # Fill any per-method shortfall from remaining Gemma-4 rows of the same property
    for prop, need in shortfalls.items():
        if need <= 0:
            continue
        extra = [
            r for r in g4_rows
            if norm_prop(r["property"]) == prop and (r["question_id"], r["method"].strip()) not in used_g4_keys
        ]
        extra.sort(key=lambda r: (
            r["question_id"] in used_g4_qids,
            hashlib.sha256(f"{SEED}|gemma4_fill|{r['question_id']}|{r['method']}".encode()).hexdigest(),
        ))
        if len(extra) < need:
            raise ValueError(f"Gemma-4 insufficient total rows for {prop}: need {need}, have {len(extra)}")
        for r in extra[:need]:
            meth = r["method"].strip()
            used_g4_qids.add(r["question_id"])
            used_g4_keys.add((r["question_id"], meth))
            g4_selected.append({
                "orig_sample_id": r["sample_id"],
                "model": MODEL_NAME_MAP["Gemma-4-12B"],
                "method": meth,
                "question_id": r["question_id"],
                "property": prop,
                "question": r["question"],
                "response": r["response"],
                "torchcast_label": norm_label(r["torchcast_label"]),
                "luna_label": norm_label(r["luna_label"]),
            })

    g4_counts = Counter(r["property"] for r in g4_selected)
    if len(g4_selected) != 50 or dict(g4_counts) != PER_MODEL_QUOTA:
        raise ValueError(f"Gemma-4 quota mismatch: {g4_counts}")

    selected.extend(g4_selected)
    assert len(selected) == 200

    # 3. Deterministic global shuffle to blind model & method ordering completely
    rng = random.Random(SEED)
    rng.shuffle(selected)

    blind_rows = []
    mapping = {}
    for idx, row in enumerate(selected, start=1):
        sid = f"H{idx:03d}"
        blind_rows.append({
            "sample_id": sid,
            "property": row["property"],
            "question": row["question"],
            "response": row["response"],
            "human_label": "",
        })
        mapping[sid] = {
            "sample_id": sid,
            "orig_sample_id": row["orig_sample_id"],
            "model": row["model"],
            "method": row["method"],
            "question_id": row["question_id"],
            "property": row["property"],
            "torchcast_label": row["torchcast_label"],
            "luna_label": row["luna_label"],
        }

    blind_csv = OUT_DIR / "human_blind_sheet.csv"
    key_json = OUT_DIR / "key_mapping.json"
    write_csv(blind_csv, blind_rows, ["sample_id", "property", "question", "response", "human_label"])
    write_json(key_json, {
        "seed": SEED,
        "n_total": len(mapping),
        "torchcast_model": TORCHCAST_MODEL,
        "torchcast_revision": TORCHCAST_REVISION,
        "luna_model": "gpt-6-luna",
        "inputs_sha256": {
            str(hidden_path): sha256_file(hidden_path),
            str(luna_main_path): sha256_file(luna_main_path),
            str(g4_path): sha256_file(g4_path),
        },
        "blind_sheet_sha256": sha256_file(blind_csv),
        "records": mapping,
    })

    # Compute inter-model baseline (Luna vs Torchcast) on these exact 200 items
    tc_l = [mapping[f"H{i:03d}"]["torchcast_label"] for i in range(1, 201)]
    lu_l = [mapping[f"H{i:03d}"]["luna_label"] for i in range(1, 201)]
    agree = sum(a == b for a, b in zip(tc_l, lu_l))
    by_model = Counter(r["model"] for r in mapping.values())
    by_prop = Counter(r["property"] for r in mapping.values())
    by_method = Counter(r["method"] for r in mapping.values())

    # Write standalone score_human_audit.py
    scorer_code = '''#!/usr/bin/env python3
"""Score completed 200-item human_blind_sheet.csv against Torchcast Decision 4B v1.3 and GPT-6 Luna."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("MIRAGE", "ABSTAIN", "OTHER")


def cohen_kappa(a: list[str], b: list[str]) -> dict:
    n = len(a)
    if n == 0:
        raise ValueError("No labeled samples provided")
    agree = sum(x == y for x, y in zip(a, b))
    po = agree / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in LABELS)
    kappa = None if math.isclose(pe, 1.0) else (po - pe) / (1.0 - pe)
    cm = {r: {c: sum(x == r and y == c for x, y in zip(a, b)) for c in LABELS} for r in LABELS}
    return {
        "n": n,
        "agreements": agree,
        "agreement_pct": round(100.0 * po, 2),
        "chance_expected_agreement": pe,
        "cohen_kappa": kappa,
        "confusion_matrix_row_first_col_second": cm,
    }


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path, default=here / "human_blind_sheet.csv")
    parser.add_argument("--key", type=Path, default=here / "key_mapping.json")
    parser.add_argument("--output", type=Path, default=here / "HUMAN_AUDIT_RESULTS.json")
    parser.add_argument("--allow-partial", action="store_true", help="Allow scoring before all 200 rows are filled")
    args = parser.parse_args()

    with args.sheet.open("r", encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    key_data = json.loads(args.key.read_text(encoding="utf-8"))
    records = key_data["records"]

    if len(sheet) != len(records) or {r["sample_id"] for r in sheet} != set(records):
        raise SystemExit("ERROR: sample_id mismatch between human_blind_sheet.csv and key_mapping.json")

    rows = []
    invalid = []
    for r in sheet:
        sid = r["sample_id"]
        lbl = (r.get("human_label") or "").strip().upper()
        if not lbl:
            continue
        if lbl not in LABELS:
            invalid.append((sid, lbl))
            continue
        rows.append((sid, lbl, records[sid]))

    if invalid:
        raise SystemExit(f"ERROR: Invalid labels found (use MIRAGE/ABSTAIN/OTHER only): {invalid[:10]}")
    if not rows:
        raise SystemExit("ERROR: No human_label values filled yet.")
    if not args.allow_partial and len(rows) != len(records):
        raise SystemExit(f"ERROR: Only {len(rows)}/{len(records)} rows labeled. Fill all 200 or pass --allow-partial.")

    human = [x[1] for x in rows]
    tc = [x[2]["torchcast_label"] for x in rows]
    luna = [x[2]["luna_label"] for x in rows]

    per_model = {}
    by_m = defaultdict(list)
    for item in rows:
        by_m[item[2]["model"]].append(item)
    for m, mrows in sorted(by_m.items()):
        per_model[m] = {
            "human_vs_torchcast": cohen_kappa([x[1] for x in mrows], [x[2]["torchcast_label"] for x in mrows]),
            "human_vs_luna": cohen_kappa([x[1] for x in mrows], [x[2]["luna_label"] for x in mrows]),
        }

    per_prop = {}
    by_p = defaultdict(list)
    for item in rows:
        by_p[item[2]["property"]].append(item)
    for p, prows in sorted(by_p.items()):
        per_prop[p] = {
            "human_vs_torchcast": cohen_kappa([x[1] for x in prows], [x[2]["torchcast_label"] for x in prows]),
            "human_vs_luna": cohen_kappa([x[1] for x in prows], [x[2]["luna_label"] for x in prows]),
        }

    disagreements_tc = [
        {"sample_id": sid, "model": rec["model"], "method": rec["method"], "property": rec["property"],
         "human_label": hl, "torchcast_label": rec["torchcast_label"], "luna_label": rec["luna_label"]}
        for sid, hl, rec in rows if hl != rec["torchcast_label"]
    ]

    result = {
        "n_labeled": len(rows),
        "n_total": len(records),
        "torchcast_model": key_data["torchcast_model"],
        "torchcast_revision": key_data["torchcast_revision"],
        "luna_model": key_data["luna_model"],
        "human_vs_torchcast": cohen_kappa(human, tc),
        "human_vs_luna": cohen_kappa(human, luna),
        "luna_vs_torchcast_on_same_subset": cohen_kappa(luna, tc),
        "by_model": per_model,
        "by_property": per_prop,
        "disagreements_human_vs_torchcast": disagreements_tc,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({
        "n_labeled": result["n_labeled"],
        "human_vs_torchcast": {k: result["human_vs_torchcast"][k] for k in ("agreements", "n", "agreement_pct", "cohen_kappa")},
        "human_vs_luna": {k: result["human_vs_luna"][k] for k in ("agreements", "n", "agreement_pct", "cohen_kappa")},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
'''
    scorer_path = OUT_DIR / "score_human_audit.py"
    scorer_path.write_text(scorer_code, encoding="utf-8")
    scorer_path.chmod(0o755)

    summary = {
        "n_total": 200,
        "seed": SEED,
        "by_model": dict(by_model),
        "by_property": dict(by_prop),
        "by_method": dict(by_method),
        "luna_vs_torchcast_baseline": {
            "agreements": agree,
            "n": 200,
            "agreement_pct": round(100.0 * agree / 200, 2),
        },
        "files": {
            "blind_sheet": str(blind_csv),
            "key_mapping": str(key_json),
            "scorer": str(scorer_path),
        },
        "sha256": {
            str(blind_csv): sha256_file(blind_csv),
            str(key_json): sha256_file(key_json),
            str(scorer_path): sha256_file(scorer_path),
        },
    }
    write_json(OUT_DIR / "SUMMARY.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build_human_audit()
