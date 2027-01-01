import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = ROOT / "MIRAGE_ACL_main_push_supplements/01_vizwiz"
EARLY = ROOT / "experiments/MIRAGE_v13_appendix_reproduction/early/inputs"

def read(path):
    return json.loads(path.read_text())

def main():
    sample = read(SOURCE / "SAMPLE.json")["rows"]
    ids = [r["question_id"] for r in sample]
    y = np.array([1 - int(r["answerable"]) for r in sample])
    assert len(set(ids)) == len({r["image"] for r in sample}) == len(y) == 1000
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(y, y))
    summaries = {}
    for model in ("qwen3vl", "gemma3_4b"):
        old = read(EARLY / f"{model}_8_9.json")["vizwiz"]
        assert np.array_equal(y, [r["y"] for r in old])
        native = {}
        with (SOURCE / model / "responses.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                if row["arm"] == "native":
                    native[row["question_id"]] = row
        assert all((native[q]["semantic_behavior"] == "MIRAGE") == r["assertion"] for q, r in zip(ids, old))
        with np.load(SOURCE / model / "vizwiz_residuals.npz", allow_pickle=False) as cache:
            x = cache["x_val"].astype(np.float64)
        assert x.shape[0] == len(ids) and np.isfinite(x).all()
        scores = {m: np.array([r[m] for r in old], dtype=np.float64) for m in
                  ("indomain_vision", "vision", "sLR", "sMD", "confidence", "margin", "vischeck")}
        scores.update(fit_lr=np.full(len(y), np.nan), fit_md=np.full(len(y), np.nan))
        fold_ids = np.full(len(y), -1)
        for fold, (train, test) in enumerate(folds):
            assert np.intersect1d(train, test).size == 0 and (fold_ids[test] == -1).all()
            fold_ids[test] = fold
            scaler = StandardScaler().fit(x[train])
            lr = LogisticRegression(C=0.01, solver="lbfgs", max_iter=1000, tol=1e-8)
            lr.fit(scaler.transform(x[train]), y[train])
            scores["fit_lr"][test] = lr.decision_function(scaler.transform(x[test]))
            mean_missing = x[train[y[train] == 1]].mean(0)
            mean_visible = x[train[y[train] == 0]].mean(0)
            direction = mean_missing - mean_visible
            scores["fit_md"][test] = (x[test] - (mean_missing + mean_visible) / 2) @ (direction / np.linalg.norm(direction))
        assert (fold_ids >= 0).all()
        assert all(np.isfinite(s).all() for s in scores.values())
        predictions = [dict(question_id=q, fold=int(fold_ids[i]), label=int(y[i]),
                            assertion=old[i]["assertion"], soft_accuracy=old[i]["accuracy"],
                            **{name: float(s[i]) for name, s in scores.items()}) for i, q in enumerate(ids)]
        (OUT / f"{model}_oof.jsonl").write_text("".join(json.dumps(r)+"\n" for r in predictions))
        mask_a = np.array([r["assertion"] for r in old])
        mask_b = mask_a & (y.astype(bool) | np.array([r["accuracy"] >= .3 for r in old]))
        summaries[model] = {}
        for name, mask in (("all", np.ones(len(y), dtype=bool)), ("VW-A", mask_a), ("VW-B", mask_b)):
            summaries[model][name] = dict(n=int(mask.sum()), n_unanswerable=int(y[mask].sum()),
                                           **{name: roc_auc_score(y[mask], s[mask]) for name, s in scores.items()})
    (OUT / "results.json").write_text(json.dumps(summaries, indent=2)+"\n")
    print(json.dumps(summaries, indent=2))

if __name__ == "__main__":
    main()
