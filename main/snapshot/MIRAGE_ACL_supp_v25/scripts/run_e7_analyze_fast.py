#!/usr/bin/env python3
"""Fast parallel multi-GPU analyzer for E7 (identical math & schema to run_e7_probe_generalization.py --mode analyze)."""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import load_frozen_manifest, read_json, setup_matplotlib, write_csv, write_json

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E7_probe_generalization"

VARIANTS = [
    "a_orig_T_vs_OS_lr",
    "b_orig_T_vs_S_lr",
    "c_orig_T_minus_O_md",
    "d_orig_T_minus_S_md",
    "e1_unif_T_vs_OS_lr",
    "e2_unif_T_vs_S_lr",
    "e3_unif_T_minus_O_md",
    "e4_unif_T_minus_S_md",
]


def fit_l2_logreg_gpu(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 100.0, device: str = "cuda:0"):
    xt = torch.from_numpy(np.ascontiguousarray(X_tr)).to(device, dtype=torch.float32)
    mu_t = xt.mean(dim=0, dtype=torch.float64)
    var_t = ((xt.to(torch.float64) - mu_t) ** 2).mean(dim=0)
    sd_t = torch.sqrt(var_t)
    sd_t = torch.where(sd_t < 1e-6, torch.ones_like(sd_t), sd_t)
    mu_f = mu_t.to(torch.float32)
    sd_f = sd_t.to(torch.float32)
    xt.sub_(mu_f).div_(sd_f)

    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    w = torch.zeros(xt.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=100, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-8
    )
    n = float(xt.shape[0])

    def closure():
        opt.zero_grad()
        logits = xt @ w + b
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="sum")
            + 0.5 * l2 * torch.sum(w * w)
        ) / n
        loss.backward()
        return loss

    opt.step(closure)
    return mu_f.cpu().numpy(), sd_f.cpu().numpy(), w.detach().cpu().numpy(), float(b.detach().cpu().item())


def score_logreg(X: np.ndarray, mu, sd, w, b) -> np.ndarray:
    return (((X.astype(np.float32) - mu) / sd) @ w + b).astype(np.float64)


def boot_auroc_ci(y_true, y_score, n_boot=1000, seed=20261208):
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    obs = float(roc_auc_score(yt, ys))
    vals = []
    n = len(yt)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if yt[idx].min() == yt[idx].max():
            continue
        vals.append(roc_auc_score(yt[idx], ys[idx]))
    return {"auroc": obs, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def process_layer_chunk(args):
    mk, ns, layer_ids, gpu_id, y_vva, paper_l, probe_npz, mid_lo, mid_hi = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cdir = OUT_DIR / "shards" / mk

    with np.load(probe_npz, allow_pickle=False) as pm:
        fp_mu = pm["mean"].astype(np.float32)
        fp_sd = pm["scale"].astype(np.float32)
        fp_w = pm["weights"].astype(np.float32)
        fp_b = float(np.asarray(pm["bias"]).reshape(()))

    out_layers = {}
    frozen_repro = None
    # Running float64 sum for mid-late layers in this chunk (eliminates giant list + axis=0 cache thrashing!)
    msum_tr = {}
    msum_ho = {}
    msum_vva = None
    mcount = 0

    t0 = time.perf_counter()
    for idx_i, li in enumerate(layer_ids):
        parts = [np.load(cdir / f"s{si}" / f"L{li:02d}.npz", allow_pickle=False) for si in range(ns)]

        def cat(k):
            return np.nan_to_num(
                np.concatenate([p[k] for p in parts], axis=0).astype(np.float32),
                posinf=65504.0,
                neginf=-65504.0,
            )

        tr_To, tr_Oo, tr_So = cat("tr_T_ORIG"), cat("tr_O_ORIG"), cat("tr_S_ORIG")
        tr_Tu, tr_Ou, tr_Su = cat("tr_T_UNIF"), cat("tr_O_UNIF"), cat("tr_S_UNIF")
        ho_To, ho_Oo, ho_So = cat("ho_T_ORIG"), cat("ho_O_ORIG"), cat("ho_S_ORIG")
        ho_Tu, ho_Ou, ho_Su = cat("ho_T_UNIF"), cat("ho_O_UNIF"), cat("ho_S_UNIF")
        vva = cat("vva")
        for p in parts:
            p.close()

        y_gqa_ho = np.concatenate([np.ones(len(ho_To)), np.zeros(len(ho_Oo)), np.zeros(len(ho_So))])
        X_ho_o = np.concatenate([ho_To, ho_Oo, ho_So], axis=0)
        X_ho_u = np.concatenate([ho_Tu, ho_Ou, ho_Su], axis=0)

        if li == paper_l:
            g_sc = score_logreg(X_ho_o, fp_mu, fp_sd, fp_w, fp_b)
            v_sc = score_logreg(vva, fp_mu, fp_sd, fp_w, fp_b)
            frozen_repro = {
                "paper_layer": paper_l,
                "gqa_holdout_auroc": float(roc_auc_score(y_gqa_ho, g_sc)),
                "vizwiz_val_auroc": float(roc_auc_score(y_vva, v_sc)),
            }
            print(
                f"[E7-fast {mk} GPU{gpu_id}] Frozen repro L{paper_l}: GQA={frozen_repro['gqa_holdout_auroc']:.4f}, VW={frozen_repro['vizwiz_val_auroc']:.4f}",
                flush=True,
            )

        if mid_lo <= li <= mid_hi:
            mcount += 1
            for name, arr in (
                ("tr_T_ORIG", tr_To), ("tr_O_ORIG", tr_Oo), ("tr_S_ORIG", tr_So),
                ("tr_T_UNIF", tr_Tu), ("tr_O_UNIF", tr_Ou), ("tr_S_UNIF", tr_Su),
            ):
                if name not in msum_tr:
                    msum_tr[name] = arr.astype(np.float64)
                else:
                    msum_tr[name] += arr
            for name, arr in (
                ("ho_T_ORIG", ho_To), ("ho_O_ORIG", ho_Oo), ("ho_S_ORIG", ho_So),
                ("ho_T_UNIF", ho_Tu), ("ho_O_UNIF", ho_Ou), ("ho_S_UNIF", ho_Su),
            ):
                if name not in msum_ho:
                    msum_ho[name] = arr.astype(np.float64)
                else:
                    msum_ho[name] += arr
            if msum_vva is None:
                msum_vva = vva.astype(np.float64)
            else:
                msum_vva += vva

        res_l = {}

        def eval_lr(Xtr, ytr, Xho, Xvw, vname):
            mu, sd, w, b = fit_l2_logreg_gpu(Xtr, ytr, l2=100.0, device=device)
            sg = score_logreg(Xho, mu, sd, w, b)
            sv = score_logreg(Xvw, mu, sd, w, b)
            res_l[vname] = (float(roc_auc_score(y_gqa_ho, sg)), float(roc_auc_score(y_vva, sv)), sg.astype(np.float32), sv.astype(np.float32))

        def eval_md(Xpos, Xneg, Xho, Xvw, vname):
            d = Xpos.mean(axis=0, dtype=np.float64) - Xneg.mean(axis=0, dtype=np.float64)
            d = (d / (np.linalg.norm(d) + 1e-12)).astype(np.float32)
            sg = (Xho @ d).astype(np.float64)
            sv = (Xvw @ d).astype(np.float64)
            res_l[vname] = (float(roc_auc_score(y_gqa_ho, sg)), float(roc_auc_score(y_vva, sv)), sg.astype(np.float32), sv.astype(np.float32))

        y_tos = np.concatenate([np.ones(len(tr_To)), np.zeros(len(tr_Oo)), np.zeros(len(tr_So))])
        y_ts = np.concatenate([np.ones(len(tr_To)), np.zeros(len(tr_So))])

        eval_lr(np.concatenate([tr_To, tr_Oo, tr_So]), y_tos, X_ho_o, vva, "a_orig_T_vs_OS_lr")
        eval_lr(np.concatenate([tr_To, tr_So]), y_ts, X_ho_o, vva, "b_orig_T_vs_S_lr")
        eval_md(tr_To, tr_Oo, X_ho_o, vva, "c_orig_T_minus_O_md")
        eval_md(tr_To, tr_So, X_ho_o, vva, "d_orig_T_minus_S_md")

        eval_lr(np.concatenate([tr_Tu, tr_Ou, tr_Su]), y_tos, X_ho_u, vva, "e1_unif_T_vs_OS_lr")
        eval_lr(np.concatenate([tr_Tu, tr_Su]), y_ts, X_ho_u, vva, "e2_unif_T_vs_S_lr")
        eval_md(tr_Tu, tr_Ou, X_ho_u, vva, "e3_unif_T_minus_O_md")
        eval_md(tr_Tu, tr_Su, X_ho_u, vva, "e4_unif_T_minus_S_md")

        out_layers[li] = res_l
        if (idx_i + 1) % 3 == 0 or idx_i == len(layer_ids) - 1:
            print(
                f"[E7-fast {mk} GPU{gpu_id}] {idx_i+1}/{len(layer_ids)} layers ({time.perf_counter()-t0:.1f}s) L{li}: GQA_a={res_l['a_orig_T_vs_OS_lr'][0]:.4f} VW_a={res_l['a_orig_T_vs_OS_lr'][1]:.4f} VW_e2={res_l['e2_unif_T_vs_S_lr'][1]:.4f}",
                flush=True,
            )

    # Save chunk running sums to disk tmp file to avoid giant pickle pipes
    tmp_p = OUT_DIR / "logs" / f"tmp_msum_{mk}_gpu{gpu_id}.npz"
    if mcount > 0:
        save_dict = {f"tr_{k}": v.astype(np.float32) for k, v in msum_tr.items()}
        save_dict.update({f"ho_{k}": v.astype(np.float32) for k, v in msum_ho.items()})
        save_dict["vva"] = msum_vva.astype(np.float32)
        np.savez(tmp_p, **save_dict)
    return mk, out_layers, frozen_repro, mcount, (str(tmp_p) if mcount > 0 else None)


def main():
    t_start = time.perf_counter()
    # Dispatch Qwen across GPUs 0,1,2,3 and Gemma across GPUs 4,5,7 concurrently!
    model_cfg = {
        "qwen3vl": (4, [0, 1, 2, 3]),
        "gemma3_4b": (3, [4, 5, 7]),
    }
    tasks = []
    meta_by_model = {}
    for mk, (ns, gpus) in model_cfg.items():
        manifest = load_frozen_manifest(mk)
        n_layers = int(manifest["cfg"]["geometry"]["layers"])
        cdir = OUT_DIR / "shards" / mk
        metas = [read_json(cdir / f"shard_{si}_of_{ns}.done.json") for si in range(ns)]
        y_vva = np.concatenate([np.array(m["my_vva_y"], dtype=int) for m in metas])
        assert len(y_vva) == 1000
        mid_lo, mid_hi = n_layers // 3, (5 * n_layers) // 6
        meta_by_model[mk] = (manifest, n_layers, y_vva, mid_lo, mid_hi)
        for gi, gpu_id in enumerate(gpus):
            lids = list(range(gi, n_layers, len(gpus)))
            tasks.append((mk, ns, lids, gpu_id, y_vva, int(manifest["decoder_layer"]), str(manifest["probe_npz"]), mid_lo, mid_hi))

    all_layers = {"qwen3vl": {}, "gemma3_4b": {}}
    frozen_by_model = {}
    msum_parts = {"qwen3vl": [], "gemma3_4b": []}

    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for mk, out_l, frepro, mc, tmp_p in ex.map(process_layer_chunk, tasks):
            all_layers[mk].update(out_l)
            if frepro is not None:
                frozen_by_model[mk] = frepro
            if mc > 0 and tmp_p is not None:
                msum_parts[mk].append((mc, tmp_p))

    print(f"[E7-fast] All 70 single layers done in {time.perf_counter()-t_start:.1f}s! Computing multilayer + CIs...", flush=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    csv_rows = []
    summaries = {}
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest, n_layers, y_vva, mid_lo, mid_hi = meta_by_model[mk]
        y_gqa_ho = np.concatenate([np.ones(2000), np.zeros(2000), np.zeros(2000)])

        layer_gqa_auc = {v: [] for v in VARIANTS}
        layer_vw_auc = {v: [] for v in VARIANTS}
        layer_gqa_scores = {v: {} for v in VARIANTS}
        layer_vw_scores = {v: {} for v in VARIANTS}

        for li in range(n_layers):
            res_l = all_layers[mk][li]
            row_c = {"model": mk, "layer": li}
            for vn in VARIANTS:
                ag, av, sg, sv = res_l[vn]
                layer_gqa_auc[vn].append(ag)
                layer_vw_auc[vn].append(av)
                layer_gqa_scores[vn][li] = sg.astype(np.float64)
                layer_vw_scores[vn][li] = sv.astype(np.float64)
                row_c[f"{vn}_gqa"] = round(ag, 5)
                row_c[f"{vn}_vw"] = round(av, 5)
            csv_rows.append(row_c)

        variant_summary = {}
        for vn in VARIANTS:
            best_l = int(np.argmax(layer_gqa_auc[vn]))
            best_vw_l = int(np.argmax(layer_vw_auc[vn]))
            variant_summary[vn] = {
                "selected_layer_by_gqa": best_l,
                "gqa_holdout_at_selected": boot_auroc_ci(y_gqa_ho, layer_gqa_scores[vn][best_l]),
                "vizwiz_val_at_selected": boot_auroc_ci(y_vva, layer_vw_scores[vn][best_l]),
                "best_vizwiz_layer_descriptive": best_vw_l,
                "best_vizwiz_auroc_descriptive": float(layer_vw_auc[vn][best_vw_l]),
            }

        # Combine running sums across chunks (takes ~0.5s!)
        total_mc = sum(mc for mc, _ in msum_parts[mk])
        comb = {}
        for _, tmp_p in msum_parts[mk]:
            with np.load(tmp_p, allow_pickle=False) as d:
                for k in d.files:
                    arr = d[k].astype(np.float64)
                    comb[k] = arr if k not in comb else (comb[k] + arr)
            os.remove(tmp_p)
        for k in comb:
            comb[k] = (comb[k] / float(total_mc)).astype(np.float32)

        y_tos = np.concatenate([np.ones(8000), np.zeros(8000), np.zeros(8000)])
        y_ts = np.concatenate([np.ones(8000), np.zeros(8000)])
        vva_avg = comb["vva"]
        for tag, suf, mode in (
            ("f1_multilayer_orig_T_vs_OS_lr", "ORIG", "tos"),
            ("f2_multilayer_orig_T_vs_S_lr", "ORIG", "ts"),
            ("f3_multilayer_unif_T_vs_OS_lr", "UNIF", "tos"),
            ("f4_multilayer_unif_T_vs_S_lr", "UNIF", "ts"),
            ("f5_multilayer_unif_T_minus_S_md", "UNIF", "md_ts"),
        ):
            t_m = comb[f"tr_tr_T_{suf}"]
            o_m = comb[f"tr_tr_O_{suf}"]
            s_m = comb[f"tr_tr_S_{suf}"]
            ho_m = np.concatenate([comb[f"ho_ho_T_{suf}"], comb[f"ho_ho_O_{suf}"], comb[f"ho_ho_S_{suf}"]], axis=0)
            if mode == "tos":
                mu, sd, w, b = fit_l2_logreg_gpu(np.concatenate([t_m, o_m, s_m]), y_tos, l2=100.0, device=device)
                sg, sv = score_logreg(ho_m, mu, sd, w, b), score_logreg(vva_avg, mu, sd, w, b)
            elif mode == "ts":
                mu, sd, w, b = fit_l2_logreg_gpu(np.concatenate([t_m, s_m]), y_ts, l2=100.0, device=device)
                sg, sv = score_logreg(ho_m, mu, sd, w, b), score_logreg(vva_avg, mu, sd, w, b)
            else:
                dvec = t_m.mean(axis=0, dtype=np.float64) - s_m.mean(axis=0, dtype=np.float64)
                dvec = (dvec / (np.linalg.norm(dvec) + 1e-12)).astype(np.float32)
                sg, sv = (ho_m @ dvec).astype(np.float64), (vva_avg @ dvec).astype(np.float64)
            variant_summary[tag] = {
                "layers": [mid_lo, mid_hi],
                "gqa_holdout_at_selected": boot_auroc_ci(y_gqa_ho, sg),
                "vizwiz_val_at_selected": boot_auroc_ci(y_vva, sv),
            }

        summaries[mk] = {
            "model_key": mk,
            "display": manifest["display"],
            "n_layers": n_layers,
            "frozen_probe_repro": frozen_by_model[mk],
            "variants": variant_summary,
            "layerwise_vw": layer_vw_auc,
            "layerwise_gqa": layer_gqa_auc,
        }
        print(f"\n=== E7 {mk} SUMMARY ===", flush=True)
        for vn, vd in variant_summary.items():
            linfo = f"L{vd['selected_layer_by_gqa']:02d}" if "selected_layer_by_gqa" in vd else f"L{vd['layers'][0]}-{vd['layers'][1]}"
            print(
                f"  {vn:32s} ({linfo}): GQA={vd['gqa_holdout_at_selected']['auroc']:.4f} | VW_zs={vd['vizwiz_val_at_selected']['auroc']:.4f} {vd['vizwiz_val_at_selected']['ci95']}",
                flush=True,
            )

    g_base = summaries["gemma3_4b"]["frozen_probe_repro"]["gqa_holdout_auroc"]
    g_pass = []
    for vn, vd in summaries["gemma3_4b"]["variants"].items():
        if vd["vizwiz_val_at_selected"]["auroc"] >= 0.70 and (g_base - vd["gqa_holdout_at_selected"]["auroc"]) <= 0.03:
            g_pass.append(vn)
    verdict = "improved_generalization_blackbox_reliance" if g_pass else "no_variant_reaches_070_gemma"

    write_csv(OUT_DIR / "layerwise_vizwiz_auroc.csv", csv_rows)
    write_json(
        OUT_DIR / "SUMMARY.json",
        {
            "experiment": "E7_probe_generalization",
            "verdict": verdict,
            "gemma_passing_variants": g_pass,
            "models": summaries,
        },
    )

    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    plot_specs = [
        ("a_orig_T_vs_OS_lr", "(a) ORIG T vs O+S (LR)", "#1f77b4", "-"),
        ("b_orig_T_vs_S_lr", "(b) ORIG T vs S (LR)", "#ff7f0e", "-"),
        ("c_orig_T_minus_O_md", "(c) ORIG T-O (MD)", "#2ca02c", "--"),
        ("d_orig_T_minus_S_md", "(d) ORIG T-S (MD)", "#d62728", "--"),
        ("e1_unif_T_vs_OS_lr", "(e1) UNIF T vs O+S (LR)", "#9467bd", "-"),
        ("e2_unif_T_vs_S_lr", "(e2) UNIF T vs S (LR)", "#8c564b", "-"),
        ("e4_unif_T_minus_S_md", "(e4) UNIF T-S (MD)", "#e377c2", ":"),
    ]
    for ax, mk in zip(axes, ("qwen3vl", "gemma3_4b")):
        md = summaries[mk]
        xs = np.arange(md["n_layers"])
        for vn, lbl, col, ls in plot_specs:
            ys = md["layerwise_vw"][vn]
            ax.plot(xs, ys, color=col, linestyle=ls, linewidth=1.6, label=lbl)
            sel = md["variants"][vn]["selected_layer_by_gqa"]
            ax.scatter([sel], [ys[sel]], color=col, s=34, zorder=5, edgecolor="white", linewidth=0.5)
        ax.axhline(0.70, color="#333333", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.axhline(0.50, color="#999999", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(f"{md['display']} (markers = GQA-selected layer)")
        ax.set_xlabel("Decoder Layer")
        ax.set_ylabel("VizWiz Val Zero-Shot AUROC")
        ax.set_ylim(0.35, 0.90)
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=7.3, loc="lower right", frameon=True)
    fig.suptitle(f"E7: Layerwise Zero-Shot VizWiz AUROC Across Probe Variants (verdict={verdict})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "fig_layerwise.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\n[E7-fast] ALL DONE in {time.perf_counter()-t_start:.1f}s! Verdict={verdict}, gemma_passing={g_pass}", flush=True)


if __name__ == "__main__":
    main()
