"""Original AUROC bootstraps and matched-harm interpolation."""
import numpy as np
from sklearn.metrics import roc_auc_score
N_BOOT = 2000
BOOT_SEED = 0

def boot_auroc_unpaired(s_pos, s_neg, n_boot=N_BOOT, seed=BOOT_SEED):
    s_pos = np.asarray(s_pos, dtype=np.float64)
    s_neg = np.asarray(s_neg, dtype=np.float64)
    y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    obs = float(roc_auc_score(y, np.concatenate([s_pos, s_neg])))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        ip = rng.integers(0, len(s_pos), size=len(s_pos))
        ineg = rng.integers(0, len(s_neg), size=len(s_neg))
        vals.append(float(roc_auc_score(y, np.concatenate([s_pos[ip], s_neg[ineg]]))))
    return {
        "auroc": obs,
        "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        "n_pos": int(len(s_pos)),
        "n_neg": int(len(s_neg)),
    }


def boot_auroc_paired(s_pos, s_neg, n_boot=N_BOOT, seed=BOOT_SEED):
    s_pos = np.asarray(s_pos, dtype=np.float64)
    s_neg = np.asarray(s_neg, dtype=np.float64)
    assert len(s_pos) == len(s_neg)
    n = len(s_pos)
    y = np.concatenate([np.ones(n), np.zeros(n)])
    obs = float(roc_auc_score(y, np.concatenate([s_pos, s_neg])))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(roc_auc_score(y, np.concatenate([s_pos[idx], s_neg[idx]]))))
    return {
        "auroc": obs,
        "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
        "n": int(n),
    }


def interp_curve_metrics(harms, mirages, targets=(0.05, 0.10), max_harm=0.20):
    pairs = sorted(zip(harms, mirages), key=lambda x: (x[0], x[1]))
    xs, ys = [], []
    for h, m in pairs:
        if xs and abs(h - xs[-1]) < 1e-9:
            ys[-1] = min(ys[-1], m)
        else:
            xs.append(h)
            ys.append(m)
    xs = np.array(xs, dtype=np.float64)
    ys = np.array(ys, dtype=np.float64)
    at_t = {th: float(np.interp(th, xs, ys, left=ys[0], right=ys[-1])) for th in targets}
    grid = np.linspace(0.0, max_harm, 201)
    ygrid = np.interp(grid, xs, ys, left=ys[0], right=ys[-1])
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    auc20 = float(trapz_fn(ygrid, grid) / max_harm)
    return at_t, auc20
