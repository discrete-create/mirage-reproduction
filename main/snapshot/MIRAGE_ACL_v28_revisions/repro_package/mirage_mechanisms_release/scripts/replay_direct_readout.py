"""Recompute matched-harm direct-readout tables and paired margin-minus-probe intervals."""
import argparse
from pathlib import Path

import numpy as np

from bootstrap_math import interp_curve_metrics
from common import write_json

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("s_LR", "s_MD", "s_MD_f5", "logit_margin", "twostep_vischeck", "vis_probe_TO", "vis_probe_TOS")
METRICS = ("mirage_at_5pct", "mirage_at_10pct", "auc20")
HARMS = ("O", "S", "worst", "mean")
MODELS = ("qwen3vl", "gemma3_4b")


def replay(path, grouped):
    with np.load(path, allow_pickle=False) as data:
        base_t, base_o, base_s = (data[f"native_{k}"] for k in ("T_mirage","O_correct","S_correct"))
        ids = np.arange(len(base_t))
        gates = {m: data[f"{m}_scores"][None,:,:] >= data[f"{m}_thresholds"][:,None,None] for m in METHODS}
        image_ids = data["image_ids"].tolist()
    group_map = {}
    for row, image in enumerate(image_ids):
        group_map.setdefault(image, []).append(row)
    groups = list(group_map.values()) if grouped else None
    n = len(groups) if grouped else len(ids)
    events = {m: np.stack([base_t & ~gate[:,0], base_o & gate[:,1], base_s & gate[:,2]]) for m,gate in gates.items()}
    rng = np.random.default_rng(0)

    def evaluate(idx):
        out = {}
        for m, event in events.items():
            t, o, s = event[:,:,idx].sum(axis=2)
            harms = (o / max(1,base_o[idx].sum()), s / max(1,base_s[idx].sum()))
            all_harms = (*harms, np.maximum(*harms), np.mean(harms,axis=0))
            m_rate = np.r_[base_t[idx].mean(), t / len(idx)]
            out[m] = []
            for harm in all_harms:
                at, auc = interp_curve_metrics(np.r_[0,harm],m_rate)
                out[m].append((at[.05], at[.10], auc))
        return np.array([out[m] for m in METHODS])

    observed = evaluate(ids)
    replicated = np.empty((2000, *observed.shape))
    for i in range(len(replicated)):
        selected = rng.integers(0,n,n)
        replicated[i] = evaluate(np.concatenate([groups[k] for k in selected]) if grouped else selected)

    def stats(point, draws):
        cis = np.quantile(draws,[.025,.975],axis=0)
        return {h: {m: {"estimate": float(point[i,j]), "ci95": cis[:,i,j].tolist()}
                    for j,m in enumerate(METRICS)} for i,h in enumerate(HARMS)}
    out = {m: stats(observed[i], replicated[:,i]) for i,m in enumerate(METHODS)}
    for comparator in ("logit_margin", "twostep_vischeck", "vis_probe_TO", "vis_probe_TOS"):
        index = METHODS.index(comparator)
        label = "margin" if comparator == "logit_margin" else comparator
        out[f"{label}_minus_s_LR"] = stats(observed[index] - observed[0], replicated[:,index] - replicated[:,0])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "reference/pareto")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    output = {m: {unit: replay(args.reference / f"direct_readout_{m}.npz", grouped)
                  for unit,grouped in (("question",False),("image",True))} for m in MODELS}
    write_json(args.out, output)
