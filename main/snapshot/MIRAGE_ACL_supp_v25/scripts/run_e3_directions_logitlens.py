#!/usr/bin/env python3
"""E3 Stage 1 & Stage 3: Build steering directions (d_md, d_probe, d_rand[1..5], d_md_audit) and run zero-cost logit-lens alignment."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    FORMAL,
    load_frozen_manifest,
    read_jsonl,
    setup_matplotlib,
    write_json,
)

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E3_residual_steering"
BOXES_PATH = FORMAL / "gqa_grounded_attribute_boxes_20261125/gqa_10000_boxes.jsonl"


def build_subset_500():
    """Stratified 500-question held-out subset (seed=0) matching property distribution of 2,000 held-out."""
    out_path = OUT_DIR / "subset_ids_seed0.json"
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding="utf-8"))
    manifest = load_frozen_manifest("qwen3vl")
    holdout = set(manifest["cfg"]["holdout_qids"])
    by_prop = {}
    for r in read_jsonl(BOXES_PATH):
        q = r["question_id"]
        if q in holdout:
            by_prop.setdefault(r["property"], []).append(q)
    rng = np.random.default_rng(0)
    chosen = []
    counts = {}
    props = sorted(by_prop.keys())
    # Exact proportional allocation summing to 500
    raw = {p: 500.0 * len(by_prop[p]) / 2000.0 for p in props}
    alloc = {p: int(np.floor(raw[p])) for p in props}
    rem = 500 - sum(alloc.values())
    for p in sorted(props, key=lambda x: raw[x] - alloc[x], reverse=True)[:rem]:
        alloc[p] += 1
    for p in props:
        pool = sorted(by_prop[p])
        picks = rng.choice(pool, size=alloc[p], replace=False).tolist()
        chosen.extend(picks)
        counts[p] = len(picks)
    chosen = sorted(chosen)
    assert len(chosen) == 500
    payload = {
        "seed": 0,
        "n": 500,
        "property_counts": counts,
        "question_ids": chosen,
    }
    write_json(out_path, payload)
    return payload


def rms_norm(x: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    # x: [N, D] fp32, g: [D] fp32 (already includes +1 if Gemma)
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * g[None, :]


def load_merged_train(mk: str, num_shards: int):
    cdir = OUT_DIR / "train_cache" / mk
    t_qids, o_qids = [], []
    ll_layers = None
    t_data, o_data = {}, {}
    for si in range(num_shards):
        zt = np.load(cdir / f"T_shard_{si}_of_{num_shards}.npz", allow_pickle=False)
        zo = np.load(cdir / f"O_shard_{si}_of_{num_shards}.npz", allow_pickle=False)
        if ll_layers is None:
            ll_layers = zt["ll_layers"].tolist()
            for p in ("ORIG", "AUDIT"):
                for l in ll_layers:
                    t_data[(p, l)] = []
                    o_data[(p, l)] = []
        t_qids.extend(zt["my_train"].tolist())
        o_qids.extend(zo["my_train"].tolist())
        for p in ("ORIG", "AUDIT"):
            for l in ll_layers:
                t_data[(p, l)].append(zt[f"T_{p}_L{l}"])
                o_data[(p, l)].append(zo[f"O_{p}_L{l}"])
    t_ord = np.argsort(t_qids)
    o_ord = np.argsort(o_qids)
    assert [t_qids[i] for i in t_ord] == [o_qids[i] for i in o_ord]
    for k in list(t_data.keys()):
        t_data[k] = np.concatenate(t_data[k], axis=0)[t_ord]
        o_data[k] = np.concatenate(o_data[k], axis=0)[o_ord]
    return ll_layers, t_data, o_data


def get_attr_token_ids(mk: str, unembed: dict):
    """Collect single-token / first-token IDs for 'None' and clean GQA attribute words."""
    from transformers import AutoTokenizer
    manifest = load_frozen_manifest(mk)
    tok = AutoTokenizer.from_pretrained(manifest["cfg"]["model"])
    none_ids = sorted(set(
        tok.encode(s, add_special_tokens=False)[0]
        for s in ("None", "none")
        if len(tok.encode(s, add_special_tokens=False)) == 1
    ))
    # GQA single-word attribute answers (exclude multi-word action anomalies)
    attr_words = [
        "white", "black", "blue", "brown", "gray", "green", "red", "yellow",
        "orange", "pink", "purple", "tan", "beige", "silver", "gold", "blond",
        "maroon", "khaki", "teal", "dark", "brunette",
        "wood", "metal", "plastic", "glass", "brick", "concrete", "leather", "porcelain",
        "round", "square", "rectangular", "triangular", "octagonal",
    ]
    attr_ids = []
    for w in attr_words:
        for form in (w, w.capitalize()):
            ids = tok.encode(form, add_special_tokens=False)
            if len(ids) == 1:
                attr_ids.append(ids[0])
    attr_ids = sorted(set(attr_ids) - set(none_ids))
    return none_ids, attr_ids


def process_model(mk: str, num_shards: int):
    manifest = load_frozen_manifest(mk)
    probe_layer = int(manifest["decoder_layer"])
    ll_layers, t_data, o_data = load_merged_train(mk, num_shards)
    assert probe_layer in ll_layers

    # --- Stage 1: Directions at probe_layer ---
    hT_o = t_data[("ORIG", probe_layer)].astype(np.float32)
    hO_o = o_data[("ORIG", probe_layer)].astype(np.float32)
    hT_a = t_data[("AUDIT", probe_layer)].astype(np.float32)
    hO_a = o_data[("AUDIT", probe_layer)].astype(np.float32)

    raw_md = hT_o.mean(axis=0, dtype=np.float64) - hO_o.mean(axis=0, dtype=np.float64)
    d_md = (raw_md / np.linalg.norm(raw_md)).astype(np.float32)

    raw_md_a = hT_a.mean(axis=0, dtype=np.float64) - hO_a.mean(axis=0, dtype=np.float64)
    d_md_audit = (raw_md_a / np.linalg.norm(raw_md_a)).astype(np.float32)

    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        p_w = pm["weights"].astype(np.float64)
        p_s = pm["scale"].astype(np.float64)
        p_raw = p_w / p_s
    d_probe = (p_raw / np.linalg.norm(p_raw)).astype(np.float32)

    # Ensure positive dot with (mean(hT) - mean(hO))
    if float(np.dot(d_probe, raw_md)) < 0:
        d_probe = -d_probe

    delta_md = float((hT_o @ d_md).mean() - (hO_o @ d_md).mean())
    delta_probe = float((hT_o @ d_probe).mean() - (hO_o @ d_probe).mean())
    sigma_md_T = float((hT_o @ d_md).std())
    sigma_md_O = float((hO_o @ d_md).std())

    d_rands = {}
    for seed in range(1, 6):
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(d_md.shape[0]).astype(np.float64)
        v /= np.linalg.norm(v)
        d_rands[f"d_rand_{seed}"] = v.astype(np.float32)

    h_norms = np.linalg.norm(np.concatenate([hT_o, hO_o], axis=0), axis=-1)
    cos_md_probe = float(np.dot(d_md, d_probe))
    cos_md_audit = float(np.dot(d_md, d_md_audit))

    dir_payload = {
        "model_key": mk,
        "decoder_layer": probe_layer,
        "d_md": torch.from_numpy(d_md),
        "d_md_audit": torch.from_numpy(d_md_audit),
        "d_probe": torch.from_numpy(d_probe),
        "d_rands": {k: torch.from_numpy(v) for k, v in d_rands.items()},
        "delta_md": delta_md,
        "delta_probe": delta_probe,
        "sigma_md_T": sigma_md_T,
        "sigma_md_O": sigma_md_O,
        "h_norm_mean": float(h_norms.mean()),
        "h_norm_std": float(h_norms.std()),
        "cos_d_md_d_probe": cos_md_probe,
        "cos_d_md_d_md_audit": cos_md_audit,
    }
    torch.save(dir_payload, OUT_DIR / f"directions_{mk}.pt")
    print(
        f"[E3-S1 {mk}] Δ_md={delta_md:.3f}, Δ_probe={delta_probe:.3f}, "
        f"cos(d_md, d_probe)={cos_md_probe:.4f}, cos(d_md, d_md_audit)={cos_md_audit:.4f}, "
        f"||h||={h_norms.mean():.2f}±{h_norms.std():.2f}",
        flush=True,
    )

    # --- Stage 3: Zero-cost logit-lens alignment across ll_layers ---
    cdir = OUT_DIR / "train_cache" / mk
    unembed = torch.load(cdir / f"unembed_{mk}.pt", map_location="cpu", weights_only=False)
    norm_w = unembed["norm_weight"].float()
    norm_cls = unembed["norm_class"]
    eps = float(unembed["norm_eps"])
    # Gemma3RMSNorm uses (1 + weight); Qwen3RMSNorm uses weight directly
    g = (1.0 + norm_w) if "Gemma" in norm_cls else norm_w
    W_U = unembed["lm_head_weight"].float()  # [V, D]
    none_ids, attr_ids = get_attr_token_ids(mk, unembed)
    W_none = W_U[none_ids]       # [N_none, D]
    W_attr = W_U[attr_ids]       # [N_attr, D]
    # Primary "None" token is capitalized "None" (first match)
    w_diff = W_none.mean(dim=0) - W_attr.mean(dim=0)
    w_diff_unit = w_diff / (w_diff.norm() + 1e-12)

    # 1,000 random unit vectors null cosine distribution with g ⊙ d_rand
    rng = np.random.default_rng(20261208)
    rvecs = torch.from_numpy(rng.standard_normal((1000, W_U.shape[1])).astype(np.float32))
    rvecs = rvecs / rvecs.norm(dim=-1, keepdim=True)
    gr = rvecs * g[None, :]
    gr = gr / (gr.norm(dim=-1, keepdim=True) + 1e-12)
    null_cos = (gr @ w_diff_unit).numpy()

    layer_results = {}
    final_layer = ll_layers[-1]
    final_dists = {}

    for l in ll_layers:
        layer_results[str(l)] = {}
        for pname in ("ORIG", "AUDIT"):
            hT = torch.from_numpy(np.nan_to_num(t_data[(pname, l)].astype(np.float32), posinf=65504.0, neginf=-65504.0))
            hO = torch.from_numpy(np.nan_to_num(o_data[(pname, l)].astype(np.float32), posinf=65504.0, neginf=-65504.0))
            d_l = (hT.mean(dim=0) - hO.mean(dim=0))
            d_l = d_l / (d_l.norm() + 1e-12)
            gd = g * d_l
            cos_val = float((gd @ w_diff_unit) / (gd.norm() + 1e-12))
            z_vs_null = float((cos_val - null_cos.mean()) / (null_cos.std() + 1e-12))

            # Direct final_norm + W_U projection: logit(None) - max_attr logit
            nT = rms_norm(hT, g, eps)
            nO = rms_norm(hO, g, eps)
            gap_T = (nT @ W_none.T).max(dim=-1).values - (nT @ W_attr.T).max(dim=-1).values
            gap_O = (nO @ W_none.T).max(dim=-1).values - (nO @ W_attr.T).max(dim=-1).values
            gap_T_np = gap_T.numpy()
            gap_O_np = gap_O.numpy()
            y = np.concatenate([np.ones(len(gap_T_np)), np.zeros(len(gap_O_np))])
            s = np.concatenate([gap_T_np, gap_O_np])
            auroc = float(roc_auc_score(y, s))
            layer_results[str(l)][pname] = {
                "cos_g_dL_vs_Wdiff": cos_val,
                "z_vs_null": z_vs_null,
                "logit_gap_T_mean": float(gap_T_np.mean()),
                "logit_gap_T_std": float(gap_T_np.std()),
                "logit_gap_O_mean": float(gap_O_np.mean()),
                "logit_gap_O_std": float(gap_O_np.std()),
                "logit_gap_diff_T_minus_O": float(gap_T_np.mean() - gap_O_np.mean()),
                "logit_gap_auroc_T_vs_O": auroc,
            }
            if l == final_layer:
                final_dists[pname] = (gap_T_np, gap_O_np)

    print(f"\n[E3-S3 {mk}] Logit-lens summary (norm={norm_cls}, null cos std={null_cos.std():.4f}):")
    for l in ll_layers:
        ro = layer_results[str(l)]["ORIG"]
        ra = layer_results[str(l)]["AUDIT"]
        print(
            f"  L{l:02d}: ORIG cos={ro['cos_g_dL_vs_Wdiff']:+.4f} AUROC={ro['logit_gap_auroc_T_vs_O']:.4f} | "
            f"AUDIT cos={ra['cos_g_dL_vs_Wdiff']:+.4f} AUROC={ra['logit_gap_auroc_T_vs_O']:.4f}"
        )

    ll_summary = {
        "model_key": mk,
        "display": manifest["display"],
        "decoder_layer": probe_layer,
        "final_layer": final_layer,
        "ll_layers": ll_layers,
        "norm_class": norm_cls,
        "none_token_ids": none_ids,
        "n_attr_token_ids": len(attr_ids),
        "direction_stats": {
            "delta_md": delta_md,
            "delta_probe": delta_probe,
            "cos_d_md_d_probe": cos_md_probe,
            "cos_d_md_d_md_audit": cos_md_audit,
            "h_norm_mean": float(h_norms.mean()),
            "h_norm_std": float(h_norms.std()),
        },
        "null_cos": {
            "mean": float(null_cos.mean()),
            "std": float(null_cos.std()),
            "p025": float(np.percentile(null_cos, 2.5)),
            "p975": float(np.percentile(null_cos, 97.5)),
        },
        "by_layer": layer_results,
    }
    return ll_summary, final_dists


def make_logitlens_fig(all_ll: dict, all_dists: dict, out_pdf: Path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.8), constrained_layout=True)

    for ri, mk in enumerate(("qwen3vl", "gemma3_4b")):
        ll = all_ll[mk]
        layers = ll["ll_layers"]
        null = ll["null_cos"]

        # Col 0: Layerwise cosine alignment
        ax = axes[ri, 0]
        c_o = [ll["by_layer"][str(l)]["ORIG"]["cos_g_dL_vs_Wdiff"] for l in layers]
        c_a = [ll["by_layer"][str(l)]["AUDIT"]["cos_g_dL_vs_Wdiff"] for l in layers]
        ax.axhspan(null["p025"], null["p975"], color="#9ca3af", alpha=0.25, label="Null 95% band")
        ax.plot(layers, c_o, marker="o", color="#3b82f6", linewidth=2, label="ORIG")
        ax.plot(layers, c_a, marker="s", color="#ef4444", linewidth=2, label="AUDIT")
        ax.set_title(f"{ll['display']}\nCos(g⊙d_l, W_None − W_attr)")
        ax.set_xlabel("Decoder layer l")
        ax.set_ylabel("Cosine alignment")
        ax.legend(frameon=False, fontsize=8)

        # Col 1: Layerwise AUROC of logit(None) - max_attr logit (T vs O)
        ax = axes[ri, 1]
        a_o = [ll["by_layer"][str(l)]["ORIG"]["logit_gap_auroc_T_vs_O"] for l in layers]
        a_a = [ll["by_layer"][str(l)]["AUDIT"]["logit_gap_auroc_T_vs_O"] for l in layers]
        ax.axhline(0.5, color="#6b7280", linestyle="--", linewidth=1)
        ax.plot(layers, a_o, marker="o", color="#3b82f6", linewidth=2, label="ORIG")
        ax.plot(layers, a_a, marker="s", color="#ef4444", linewidth=2, label="AUDIT")
        ax.set_ylim(0.35, 1.02)
        ax.set_title("Logit-lens AUROC (T vs O)\nlogit(None) − max_attr logit")
        ax.set_xlabel("Decoder layer l")
        ax.set_ylabel("AUROC (T vs O)")
        ax.legend(frameon=False, fontsize=8)

        # Col 2: Final-layer histogram of logit(None) - max_attr logit (ORIG vs AUDIT)
        ax = axes[ri, 2]
        gT_o, gO_o = all_dists[mk]["ORIG"]
        gT_a, gO_a = all_dists[mk]["AUDIT"]
        lo = float(np.percentile(np.concatenate([gT_o, gO_o, gT_a, gO_a]), 1))
        hi = float(np.percentile(np.concatenate([gT_o, gO_o, gT_a, gO_a]), 99))
        bins = np.linspace(lo, hi, 36)
        ax.hist(gO_o, bins=bins, density=True, histtype="step", linewidth=1.6, linestyle="--", color="#3b82f6", label="O / ORIG")
        ax.hist(gT_o, bins=bins, density=True, histtype="step", linewidth=1.6, linestyle="-", color="#3b82f6", label="T / ORIG")
        ax.hist(gO_a, bins=bins, density=True, histtype="step", linewidth=1.6, linestyle="--", color="#ef4444", label="O / AUDIT")
        ax.hist(gT_a, bins=bins, density=True, histtype="step", linewidth=1.6, linestyle="-", color="#ef4444", label="T / AUDIT")
        fl = str(ll["final_layer"])
        ax.set_title(
            f"Final Layer L{fl} Logit Gap\n"
            f"AUROC: ORIG={ll['by_layer'][fl]['ORIG']['logit_gap_auroc_T_vs_O']:.3f}, "
            f"AUDIT={ll['by_layer'][fl]['AUDIT']['logit_gap_auroc_T_vs_O']:.3f}"
        )
        ax.set_xlabel("logit(None) − max_attr logit")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=7.5)

    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sub = build_subset_500()
    print(f"500-qid subset ready: {sub['property_counts']}", flush=True)

    all_ll = {}
    all_dists = {}
    for mk, ns in (("qwen3vl", 4), ("gemma3_4b", 3)):
        ll, dists = process_model(mk, ns)
        all_ll[mk] = ll
        all_dists[mk] = dists

    write_json(OUT_DIR / "results_logitlens.json", all_ll)
    make_logitlens_fig(all_ll, all_dists, OUT_DIR / "fig_logitlens.pdf")
    print(f"Saved {OUT_DIR / 'results_logitlens.json'} and {OUT_DIR / 'fig_logitlens.pdf'}")


if __name__ == "__main__":
    main()
