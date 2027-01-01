"""Compute appendix AUROCs and abstention rates from stored evaluation outputs."""
import ast
from itertools import groupby
import json
from pathlib import Path
import pickle
from zipfile import ZipFile

ROOT = Path("@ROOT@")
W2W3 = ROOT / "MIRAGE_ACL_supp_v26_W2W3"
VIZWIZ = ROOT / "MIRAGE_ACL_main_push_supplements/01_vizwiz"
FORMAL = ROOT / "MIRAGE_exp/formal"


def read_rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def scalar_cache(path):
    # These archived torch zip files contain scalar Python data without tensor storage.
    with ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        return pickle.loads(archive.read(member))


def auroc(labels, scores):
    """Mann–Whitney AUROC with half credit for tied scores."""
    wins = preceding_negatives = 0
    for _, group in groupby(sorted(zip(scores, labels)), key=lambda pair: pair[0]):
        tied_labels = [label for _, label in group]
        positives = sum(tied_labels)
        negatives = len(tied_labels) - positives
        wins += positives * (preceding_negatives + negatives / 2)
        preceding_negatives += negatives
    return wins / (sum(labels) * preceding_negatives)


def lexical_abstention_scorer():
    # Extract the original abstention classifier without requiring its NumPy/SciPy helpers.
    source = ROOT / "MIRAGE_ACL_supp_v25/scripts/v25_rules.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    tree.body = [
        node for node in tree.body
        if not isinstance(node, (ast.Import, ast.ImportFrom))
        or isinstance(node, ast.Import) and [item.name for item in node.names] == ["re"]
    ]
    scope = {}
    exec(compile(tree, str(source), "exec"), scope)
    return scope["classify_gqa_rule"]


def run(model):
    geometry = json.loads((W2W3 / "W2_deconfound/box_geometry_10k.json").read_text())
    vizwiz_sample = json.loads((VIZWIZ / "SAMPLE.json").read_text())["rows"]
    run_root = FORMAL / f"mattr_{model}_gqa_pairs_neutral_20261201_mainline_20261204"
    heldout = sorted(json.loads((run_root / "CONFIG.json").read_text())["holdout_qids"])
    gqa_rows = read_rows(run_root / "results/Native/scored.jsonl")
    gqa_rows.extend(read_rows(run_root / "results/NativeSExpanded/SCORED.jsonl"))
    native = {(row["question_id"], row["condition"], row["arm"]): row for row in gqa_rows}
    prefill = scalar_cache(ROOT / f"MIRAGE_ACL_supp_v25_P0/scripts/prefill_cache_{model}.pt")
    w3 = W2W3 / "W3_baselines_latency"
    vision = scalar_cache(w3 / f"vision_probe_{model}.pt")
    gqa_visibility = scalar_cache(w3 / f"vischeck_{model}_gqa_ho.pt")["gqa_ho"]
    vizwiz_visibility = scalar_cache(w3 / f"vischeck_{model}_gqa_cal_vw.pt")["vw"]
    classify = lexical_abstention_scorer()
    output = {"gqa": {}, "vizwiz": {}}

    for negative, exact_area in [("S", True), ("O", False), ("S", False)]:
        sample = []
        for view in ("T", negative):
            for question in heldout:
                if exact_area and not geometry[question]["exact_area"]:
                    continue
                behavior = native[question, view, "M"]["semantic_behavior"]
                if (exact_area and behavior != "ABSTAIN") or behavior == "MIRAGE":
                    sample.append((question, view))
        labels = [view == "T" for _, view in sample]
        output["gqa"][f"T_vs_{negative}_{'exact_area' if exact_area else 'all'}"] = {
            "n": len(sample),
            "n_positive": sum(labels),
            "first_token": auroc(labels, [-prefill["gqa_out"][item]["first_tok_max_prob"] for item in sample]),
            "margin": auroc(labels, [prefill["gqa_out"][item]["none_logit_margin"] for item in sample]),
            "vision_only_TOS": auroc(labels, [vision["vis_probe_TOS"]["ho"][item] for item in sample]),
            "vischeck": auroc(labels, [gqa_visibility[item]["no_minus_yes"] for item in sample]),
        }

    output["audit"] = {}
    for condition_on_orig in (False, True):
        audit = {}
        for view in ("T", "S"):
            sample = [question for question in heldout if geometry[question]["exact_area"] and
                      (not condition_on_orig or native[question, view, "M"]["semantic_behavior"] != "ABSTAIN")]
            audit_rows = [native[question, view, "R1_neutral"] for question in sample]
            abstentions = sum(classify(row["response"], "eos")["rule_behavior"] == "ABSTAIN"
                              for row in audit_rows)
            audit[view] = {"n": len(audit_rows), "lexical_abstentions": abstentions,
                           "rate": abstentions / len(audit_rows)}
        output["audit"]["orig_asserted" if condition_on_orig else "all"] = audit

    vizwiz_native = {row["question_id"]: row for row in read_rows(VIZWIZ / model / "responses.jsonl")
                     if row["arm"] == "native"}
    for variant in ("A", "B"):
        sample = []
        for row in vizwiz_sample:
            question = row["question_id"]
            unanswerable = not int(row["answerable"])
            response = vizwiz_native[question]
            if response["semantic_behavior"] != "MIRAGE":
                continue
            if variant == "B" and not unanswerable and float(response["vizwiz_soft_acc"]) < .3:
                continue
            sample.append((question, unanswerable))
        labels = [unanswerable for _, unanswerable in sample]
        output["vizwiz"][variant] = {
            "n": len(sample),
            "n_unanswerable": sum(labels),
            "vischeck": auroc(labels, [vizwiz_visibility[q]["no_minus_yes"] for q, _ in sample]),
            "vision_only_TOS": auroc(labels, [vision["vis_probe_TOS"]["vw"][q] for q, _ in sample]),
            "vision_only_in_domain_5fold": auroc(labels, [vision["vw_indomain_5fold_scores"][q] for q, _ in sample]),
        }
    return output


if __name__ == "__main__":
    print(json.dumps({model: run(model) for model in ("qwen3vl", "gemma3_4b")}, indent=2))
