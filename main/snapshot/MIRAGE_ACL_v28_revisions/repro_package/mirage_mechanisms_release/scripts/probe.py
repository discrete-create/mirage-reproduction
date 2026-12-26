"""Frozen residual-probe fitting and calibration primitives."""
import math
VIEWS = ("T", "O", "S")

def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def auc(scores, views=VIEWS):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    selected = scores[:, [VIEWS.index(view) for view in views]]
    labels = np.broadcast_to([view == "T" for view in views], selected.shape)
    return float(roc_auc_score(labels.ravel(), selected.ravel()))


def feature_indices(qix):
    import numpy as np

    return (np.asarray(qix)[:, None] * len(VIEWS) + np.arange(len(VIEWS))).ravel()


def standardized(x, train_q, eval_q):
    train = x[feature_indices(train_q)]
    ev = x[feature_indices(eval_q)]
    mean = train.mean(0)
    scale = train.std(0, unbiased=False).clamp_min(1e-6)
    return (train - mean) / scale, (ev - mean) / scale, mean, scale


def solve(train, ev, l2, negative, settings):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    y = train.new_tensor([1., 0., 0.]).repeat(len(train) // len(VIEWS))
    frac_o = negative[0] / sum(negative)
    weights = train.new_tensor([1.5, 1.5 * frac_o, 1.5 * (1 - frac_o)]).repeat(len(y) // len(VIEWS))
    params = train.new_zeros(train.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([params], line_search_fn="strong_wolfe", history_size=20, **settings)

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = (weights * binary_cross_entropy_with_logits(
            train @ params[:-1] + params[-1], y, reduction="none")).mean()
        loss = loss + l2 / 2 * params[:-1].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    objective = float(closure().detach())
    gradient = float(params.grad.abs().max())
    with torch.no_grad():
        score_train = (train @ params[:-1] + params[-1]).cpu().numpy().reshape(-1, len(VIEWS))
        score_eval = (ev @ params[:-1] + params[-1]).cpu().numpy().reshape(-1, len(VIEWS))
    status = {"objective": objective, "max_gradient": gradient, "iterations": opt.state[params]["n_iter"]}
    return score_train, score_eval, params.detach().cpu().numpy(), status


def select_threshold(calibration, recall):
    import numpy as np

    t = np.sort(np.asarray(calibration[:, 0], dtype=np.float32))
    check(len(t) and np.isfinite(t).all(), "Invalid calibration T scores")
    boundary = t[len(t) - math.ceil(recall * len(t))]
    # Freeze a float32 threshold below the boundary to preserve strict > in inference.
    return float(np.nextafter(boundary, np.float32(-np.inf)))


def gate_metrics(scores, threshold):
    from numpy import sum as count

    triggered = scores > threshold
    return {
        "questions": len(scores), "triggered": {v: int(count(triggered[:, i])) for i, v in enumerate(VIEWS)},
        "T_recall": float(triggered[:, 0].mean()), "O_false_trigger_rate": float(triggered[:, 1].mean()),
        "S_false_trigger_rate": float(triggered[:, 2].mean()), "AUROC": auc(scores),
        "T_vs_O_AUROC": auc(scores, ("T", "O")), "T_vs_S_AUROC": auc(scores, ("T", "S")),
    }
