"""Recompute the primary-model prediction, gating and timing summaries on CPU."""
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from reproduce import read


def predict(data):
    y, z = data["y"], data["z"]
    outputs = {name: np.zeros_like(z) for name in
               ("MD_separate", "MD_shared", "bias", "LR_separate", "measured_z")}
    for train, test in GroupKFold(5).split(y, groups=data["images"]):
        for name, output in outputs.items():
            if name == "measured_z":
                fitted = z
            else:
                scores = data["lr" if name.startswith("LR") else "md"]
                standard = (scores - scores[train].mean()) / (scores[train].std() + 1e-12)
                both = np.tile(standard, (1, 2))
                audit = np.tile([0, 0, 0, 1, 1, 1], (len(y), 1))
                columns = [audit]
                if name != "bias":
                    columns.append(both)
                if name.endswith("separate"):
                    columns.append(audit * both)
                design = np.stack(columns, axis=-1).reshape(len(y), 6, -1)
                fit = LinearRegression().fit(design[train].reshape(-1, len(columns)), z[train].ravel())
                fitted = fit.predict(design.reshape(-1, len(columns))).reshape(z.shape)
            link = LogisticRegression(C=1000).fit(fitted[train].reshape(-1, 1), y[train].ravel())
            output[test] = link.predict_proba(fitted[test].reshape(-1, 1))[:, 1].reshape(-1, 6)
    for name, pred in outputs.items():
        pooled = roc_auc_score(y.ravel(), pred.ravel())
        target = roc_auc_score(y[:, 2], pred[:, 2])
        mae = 100 * np.abs(y.mean(0) - pred.mean(0)).mean()
        print(f"19A {name} pooled {pooled:.3f} T/ORIG {target:.3f} MAE {mae:.2f}")
    lr = data["lr"][:, [0, 2]]
    lr = (lr - lr.mean()) / lr.std()
    for name, values in zip(data["conditions"], data["direct_z"], strict=True):
        print(f"19B {name} a {values.mean():.3f} b {(values * lr).mean():.3f}",
              "O/T", *(f"{x:.3f}" for x in values.mean(0)))


def threshold(scores, correct, budget):
    candidates = np.r_[np.inf, np.unique(scores)[::-1]]
    losses = []
    for j in range(2):
        chosen = np.sort(scores[correct[:, j], j])
        losses.append(1 - np.searchsorted(chosen, candidates, side="left") / len(chosen))
    return candidates[np.maximum(*losses) <= budget][-1]


def gates(data):
    correct, mirage = data["test_correct"], data["test_mirage"]
    groups, index = np.unique(data["images"], return_inverse=True)
    n = len(groups)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)
    totals = weights @ np.bincount(index)
    for name, cal, test in zip(data["methods"], data["cal"], data["test"], strict=True):
        for budget in (.05, .10):
            tau = threshold(cal, data["cal_correct"], budget)
            reject = test >= tau
            harm = 100 * (reject[:, :2] & correct).sum(0) / correct.sum(0)
            remaining = mirage & ~reject[:, 2]
            draws = 100 * (weights @ np.bincount(index, weights=remaining)) / totals
            low, high = np.quantile(draws, [.025, .975])
            print(f"25 {name} {budget:.0%} tau {tau:.8g} harm {harm.max():.2f}",
                  f"MIRAGE {100*remaining.mean():.2f} [{low:.2f}, {high:.2f}]")


def timing(model):
    for method in ("native_orig", "s_LR", "s_MD", "logit_margin"):
        data = read(model, "latency_" + method)
        view, time = data["view"], data["time_ms"]
        means = [time[view == v].mean() for v in "OST"]
        print("27", method, "O/S/T/pooled ms", *(f"{x:.1f}" for x in [*means, time.mean()]),
              "T early", data["early"][view == "T"].sum())


if __name__ == "__main__":
    for model in ("qwen3vl", "gemma3_4b"):
        print(model)
        data = read(model, "supp")
        predict(data)
        gates(data)
        timing(model)
