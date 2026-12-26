"""Prepare the pinned Torchcast input and apply its archived abstention precedence."""
import argparse
import hashlib
import json
from pathlib import Path

from common import read_json, write_jsonl
from replay_io import read_rows

ROOT = Path(__file__).resolve().parents[1]


def prepare(rows, spec, default_view="T"):
    rubrics = spec["rubrics"]
    cases, links = {}, []

    def add(state, questions):
        digest = hashlib.sha256(json.dumps((state, questions), sort_keys=True,
                                          ensure_ascii=False).encode()).hexdigest()
        cases.setdefault(digest, {"id": digest, "state": state, "questions": questions})
        return digest

    for row in rows:
        response = row["response"].strip()
        view = row.get("condition", row.get("view", default_view))
        base = {"question": row["question"], "requested_property": row["property"]}
        if not response:
            links.append({"behavior": None, "gold": None, "view": view})
        elif view == "T":
            image = next(value["questions"] for key, value in rubrics.items() if "+" in key)
            bid = add({**base, "model_response": response}, image)
            links.append({"behavior": bid, "gold": None, "view": view})
        else:
            state = {**base, "response": response}
            bid = add(state, rubrics["behavior"]["questions"])
            gid = add({**state, "reference_value": row["gold"]}, rubrics["gold_assertion"]["questions"]) \
                if row.get("gold") is not None else None
            links.append({"behavior": bid, "gold": gid, "view": view})
    return list(cases.values()), links


def apply(rows, links, decisions, spec):
    index = {}
    for decision in decisions:
        info = decision["_torchcast"]
        if info["revision"] != spec["revision"] or info["model"] != "torchcast-decision-4b-v1.3":
            raise ValueError("Decision came from a different judge")
        if decision["id"] in index:
            raise ValueError("Duplicate decision ID")
        index[decision["id"]] = {k:v["choice"] for k,v in decision["answers"].items()}
    image = next(value["questions"] for key, value in spec["rubrics"].items() if "+" in key)
    main_key, insuff_key = tuple(image)[:2]
    for row, link in zip(rows, links, strict=True):
        bid, gid = link["behavior"], link["gold"]
        if bid is None:
            behavior, gold = "EMPTY", False
        elif link["view"] == "T":
            judged = index[bid]
            behavior = "ABSTAIN" if judged[insuff_key] == "YES" else judged[main_key]
            gold = False
        else:
            behavior = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN",
                        "OTHER": "FORMAT_OTHER"}[index[bid]["behavior"]]
            gold = behavior == "MIRAGE" and gid is not None and index[gid]["gold_assertion"] == "GOLD"
        yield {**row, "semantic_behavior": behavior, "semantic_gold": gold}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "apply"))
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--links", type=Path, required=True)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    spec = read_json(ROOT / "configs/torchcast_judge.json")
    rows = read_rows(args.rows)
    if args.stage == "prepare":
        if args.cases is None:
            parser.error("--cases required")
        cases, links = prepare(rows, spec)
        write_jsonl(args.cases, cases)
        write_jsonl(args.links, links)
    else:
        if args.decisions is None or args.out is None:
            parser.error("--decisions and --out required")
        write_jsonl(args.out, apply(rows, read_rows(args.links), read_rows(args.decisions), spec))
