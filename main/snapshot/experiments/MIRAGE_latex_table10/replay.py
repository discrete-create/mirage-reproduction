import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

root = Path(__file__).resolve().parents[2]
early = root / "experiments/MIRAGE_v13_appendix_reproduction/early/inputs"
release = root / "experiments/MIRAGE_v13_reproduction"
sys.path.insert(0, str(root / "MIRAGE_ACL_supp_v25/scripts"))
from v25_rules import classify_gqa_rule

def read(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)

hold = sorted(r["question_id"] for r in rows(release / "dataset/data/questions.jsonl") if r["split"] == "val")
geom = read(root / "MIRAGE_ACL_supp_v26_W2W3/W2_deconfound/box_geometry_10k.json")
results = {}
for model in ("qwen3vl", "gemma3_4b"):
    models = read(release / "code/model_dirs.json")
    native_dir = root / models[model] / "results"
    audit = {}
    for f in ("Native/scored.jsonl", "NativeSExpanded/SCORED.jsonl"):
        for row in rows(native_dir / f):
            if row["split"] == "val" and row["arm"] == "R1_neutral" and row["condition"] in ("S", "T"):
                audit[row["question_id"], row["condition"]] = classify_gqa_rule(row["response"], "eos")["rule_behavior"] == "ABSTAIN"
    archived = read(early / f"{model}_7.json")["geom_test"]
    gqa = read(early / f"{model}_8_9.json")["gqa"]
    gqa = {(q, v): r for v in "OTS" for q, r in zip(hold, [x for x in gqa if x["view"] == v], strict=True)}
    cohort = [(q,v) for q in hold if geom[q]["S_feats"] is not None for v in "TS" if gqa[q,v]["non_abstention"]]
    y = np.array([v=="T" for q,v in cohort])
    x = np.array([geom[q][f"{v}_feats"] for q,v in cohort])
    np.testing.assert_array_equal(x, [r["x"] for r in archived])
    np.testing.assert_array_equal(y, [r["y"] for r in archived])
    scores = {s: np.array([gqa[k][s] for k in cohort]) for s in ("margin","confidence","vision")}
    np.testing.assert_allclose(scores["margin"], [r["margin"] for r in archived])
    scores.update({s: np.array([r[s] for r in archived]) for s in ("sLR", "sMD")})
    audit_rates = {}
    for v in "TS":
        av = [audit[q,v] for q in hold if geom[q]["S_feats"] is not None]
        audit_rates[v] = {"count":sum(av), "total":len(av), "rate":float(np.mean(av))}
    results[model] = {
        "original_cohort_sizes": {"T":int(y.sum()), "S":int((~y).sum())},
        "raw_auroc": {s:float(roc_auc_score(y,z)) for s,z in scores.items()},
        "residualized_auroc": {s:float(roc_auc_score(y,z-LinearRegression().fit(x,z).predict(x))) for s,z in scores.items()},
        "audit_abstention_unfiltered_geometry_cohort":audit_rates,
    }
    print(model, results[model], flush=True)
Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=2)+"\n")
