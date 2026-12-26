"""Recompute the main tables from frozen per-question observations."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "model_dirs.json").read_text())


def read(model, stage):
    with np.load(ROOT / "replay" / f"{model}_{stage}.npz", allow_pickle=False) as data:
        return dict(data)


def interval(values):
    low, high = np.quantile(values, [.025, .975])
    return f"[{low:.2f}, {high:.2f}]"


class ClusterBootstrap:
    def __init__(self, images):
        groups, self.index = np.unique(images, return_inverse=True)
        n = len(groups)
        draws = np.random.default_rng(0).multinomial(n, np.full(n, 1/n), size=10000)
        self.weights = draws.astype(float)
        self.total = self.weights @ np.bincount(self.index)

    def mean(self, values):
        return self.weights @ np.bincount(self.index, weights=values) / self.total


def auc(positive, negative):
    n, m = len(positive), len(negative)
    ranks = rankdata(np.r_[positive, negative])
    return (ranks[:n].sum() - n*(n+1)/2) / (n*m)


def core(model, images):
    transfer = read(model, "E1")
    assert list(transfer["ids"]) == sorted(images)
    print("Table 1B native, full, rank-4 (%)", *(f"{100*transfer[k].mean():.2f}"
          for k in ("native", "C_full", "C_rank4")))
    native = read(model, "native")
    print("Table 2A X, T (%)", *(f"{100*native[v].mean():.2f}" for v in "XT"))
    for prompt in (("ORIG", "AUDIT") if "T_probe" in native else ()):
        data = read(model, f"E2_{prompt}")
        boot = ClusterBootstrap([images[q] for q in data["ids"]])
        random = [100*v.mean() for k, v in data.items() if k.startswith("random_rank4_")]
        diff = 100*(data["C_rank4"].astype(float) - data["C_orth"])
        print(f"Table 1A {prompt} n={len(diff)} random {min(random):.2f}–{max(random):.2f}",
              f"orth {100*data['C_orth'].mean():.2f} rank-4 {100*data['C_rank4'].mean():.2f}",
              f"excess {diff.mean():.2f}", interval(boot.mean(diff)))
    if "T_probe" in native or model == "qwen35_9b":
        probe = native
        masks = native
        if model == "qwen35_9b":
            probe = read(model, "probe")
            masks = {v: probe[v+"_keep"] for v in "TS"}
        scores = []
        for field in ("conf", "margin", "probe"):
            t, s = (probe[v+"_"+field][masks[v]] for v in "TS")
            scores.append(auc(-t, -s) if field == "conf" else auc(t, s))
        print("Table 2A GQA-B n", len(t)+len(s), "confidence, margin, probe", *[f"{x:.4f}" for x in scores])
    if model == "gemma4_12b":
        diagnostic = read(model, "diagnostic")
        for layer in (28, 37):
            t, s = (diagnostic[f"{v}_L{layer}"][diagnostic[v+"_keep"]] for v in "TS")
            print(f"Gemma-4 cached probe check L{layer} n={len(t)+len(s)} AUROC {auc(t,s):.4f}")
    swap = read(model, "swap")
    t = swap["T/ORIG"]
    print("Table 2B pairs",len(t))
    gap = swap["S/ORIG"] - t
    draws = np.random.default_rng(0).integers(0, len(t), (2000, len(t)))
    for direction in ("d_probe_raw", "d_md", "d_cov_probe"):
        change = swap["T<-S/"+direction] - t
        ratio = 100*change.mean()/gap.mean()
        ci = interval(100*change[draws].mean(1)/gap[draws].mean(1))
        print(f"Table 2B {direction} {ratio:.2f} {ci}")


def scenes(model, boot):
    scene = read(model, "scene")
    draws = np.random.default_rng(0).integers(2000, size=(2000, 2000))
    for arm in ("A_orig_bg_meanfill", "B_unrelated_real_bg", "E_clean_blur64_meanfill",
                "D_shuffled_bg_32px", "F_100_graybg_meanfill"):
        idx = list(scene["arms"]).index(arm)
        values = 100*scene["mirage"][idx]
        print(f"Table 3A {arm} z {scene['z'][idx].mean():.3f} MIRAGE {values.mean():.2f}",
              interval(values[draws].mean(axis=1)))
    for exp in ("E3", "E4", "E5", "E5_clean", "E6"):
        primary = read(model, exp+"_p0")
        controls = read(model, exp+"_secondary")
        for metric in ("margin", "abstain"):
            factor = 100 if metric == "abstain" else 1
            def panel(data):
                return dict(zip(data["arms"], data[metric].astype(float).T*factor, strict=True))
            p, c = panel(primary), panel(controls)
            free = p["B"] - p["A"]
            random = np.mean([c["B"]-v for a, v in c.items()
                              if a.startswith("random_") and a.endswith("_block")], axis=0)
            print(f"Path {exp} {metric} free {free.mean():.2f}", end=" ")
            for effect, denominator in ((p["B"]-p["C_r4_block"], free),
                                        (random, c["B"]-c["A"]),
                                        (p["C_r4_rescue"]-p["A"], free)):
                ratio = 100*effect.mean()/denominator.mean()
                numerator = 100*boot.mean(effect)
                divisor = boot.mean(denominator)
                valid = np.abs(divisor) > 1e-12
                ci = interval(numerator[valid]/divisor[valid])
                print(f"{ratio:.2f} {ci}", end=" ")
            print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path, help="dataset/data/questions.jsonl")
    rows = [json.loads(line) for line in parser.parse_args().questions.open()]
    images = {r["question_id"]: r["source_image_id"] for r in rows if r["split"] == "val"}
    assert len(images) == 2000 and len(set(images.values())) == 1768
    boot = ClusterBootstrap([images[q] for q in sorted(images)])
    for model in MODELS:
        print(model)
        core(model, images)
        if (ROOT / "replay" / f"{model}_scene.npz").exists():
            scenes(model, boot)


if __name__ == "__main__":
    main()
