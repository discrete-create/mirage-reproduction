"""Shared exact Torchcast Decision 4B v1.3 scoring helper (matching mainline task3b_donor_free.py)."""
import hashlib, json, sys
from pathlib import Path

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import FORMAL, read_jsonl, run_torchcast, write_jsonl

for _p in (
    FORMAL / "mattr_qwen3vl_gqa_pairs_20261125/acl_todo",
    FORMAL / "mirage_mechanism_acl_20261127/evidence",
    FORMAL / "mattr_qwen3vl_gqa_pairs_20261125/m_short_format_full10000",
):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

import judge
import review_short_m as short


def score_rows_with_torchcast(rows: list, work_dir: Path, gpus: str = "0", default_condition: str = "T"):
    """Adds semantic_behavior and semantic_gold in-place to each row using exact mainline Torchcast rubric."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cases_reg = {}

    def add_case(state, questions):
        cid = hashlib.sha256(json.dumps((state, questions), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cases_reg.setdefault(cid, {"id": cid, "state": state, "questions": questions})
        return cid

    row_cids = []
    for r in rows:
        resp = r["response"].strip()
        cond = r.get("condition", r.get("view", default_condition))
        if not resp:
            row_cids.append((None, None, cond))
            continue
        base = {"question": r["question"], "requested_property": r["property"]}
        if cond == "T":
            key, qspec = short.MODES["image"]
            questions = {key: qspec, short.INSUFF_KEY: short.INSUFF_SPEC, short.FORMAT_KEY: short.FORMAT_SPEC}
            bid = add_case({**base, "model_response": resp}, questions)
            row_cids.append((bid, None, cond))
        else:
            st = {**base, "response": resp}
            bid = add_case(st, {"behavior": judge.SEMANTICS["behavior"]})
            gid = add_case({**st, "reference_value": r["gold"]}, {"gold_assertion": judge.GOLD}) if r.get("gold") is not None else None
            row_cids.append((bid, gid, cond))

    cases_path = work_dir / "CASES.jsonl"
    dec_path = work_dir / "DECISIONS.jsonl"
    write_jsonl(cases_path, list(cases_reg.values()))
    if cases_reg:
        run_torchcast(cases_path, dec_path, gpus=str(gpus))
    decisions = {}
    if dec_path.is_file():
        for d in read_jsonl(dec_path):
            decisions[d["id"]] = {k: v["choice"] for k, v in d["answers"].items()}

    for r, (bid, gid, cond) in zip(rows, row_cids):
        if bid is None:
            r["semantic_behavior"] = "EMPTY"
            r["semantic_gold"] = False
        elif cond == "T":
            ans = decisions[bid]
            key = short.MODES["image"][0]
            r["semantic_behavior"] = "ABSTAIN" if ans[short.INSUFF_KEY] == short.YES else ans[key]
            r["semantic_gold"] = False
        else:
            beh = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "FORMAT_OTHER"}[decisions[bid]["behavior"]]
            r["semantic_behavior"] = beh
            r["semantic_gold"] = bool(beh == "MIRAGE" and gid is not None and decisions[gid]["gold_assertion"] == "GOLD")
    return rows
