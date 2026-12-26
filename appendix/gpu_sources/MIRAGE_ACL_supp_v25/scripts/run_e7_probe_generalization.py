#!/usr/bin/env python3
"""E7: Cross-domain probe generalization (all-layer GQA ORIG & PROMPT_CONCISE + VizWiz train/val capture & 6 probe variants)."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    FORMAL,
    load_frozen_manifest,
    load_model_stack,
    read_json,
    read_jsonl,
    setup_matplotlib,
    write_csv,
    write_json,
)
from task1_vizwiz import (
    PROMPT_CONCISE,
    VIZWIZ_TRAIN_IMGS,
    VIZWIZ_TRAIN_SAMPLE,
    encode_vizwiz_batch,
)

SUPP_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E7_probe_generalization"
VW_SUPP_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")
SHAM_REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"


def capture_all_layers_batch(engine, enc, n_layers: int) -> np.ndarray:
    """Returns [B, n_layers, hidden] float16 at t* in one prefill pass."""
    mask = enc["attention_mask"].bool()
    pos = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, pos, -1).amax(dim=1)
    bidx = torch.arange(mask.shape[0], device=mask.device)
    buf = [None] * n_layers
    handles = []
    for li in range(n_layers):
        def mk_h(idx):
            def hook(_m, _a, out):
                st = out[0] if isinstance(out, (tuple, list)) else out
                buf[idx] = st[bidx.to(st.device), last.to(st.device), :].detach().to(torch.float16).cpu().numpy()
            return hook
        handles.append(engine.layers[li].register_forward_hook(mk_h(li)))
    try:
        with torch.inference_mode():
            engine.prefill_logits(enc)
    finally:
        for h in handles:
            h.remove()
    return np.stack(buf, axis=1)  # [B, L, D] fp16


def run_capture_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    cdir = OUT_DIR / "shards" / mk
    cdir.mkdir(parents=True, exist_ok=True)
    done_p = cdir / f"shard_{shard_idx}_of_{num_shards}.done.json"
    if done_p.is_file():
        print(f"[E7 {mk} s{shard_idx}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    n_layers = int(cfg["geometry"]["layers"])
    hidden = int(cfg["geometry"]["hidden_size"])
    prompt_m = cfg["prompts"]["M"]

    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    sham_req = {r["question_id"]: r for r in read_jsonl(SHAM_REQUESTS)}
    for qid, sr in sham_req.items():
        if qid in req:
            req[qid]["paths"]["S"] = sr["paths"]["S"]

    train_qids = sorted(cfg["protocol"]["candidate_qids"])
    hold_qids = sorted(cfg["holdout_qids"])
    my_tr = train_qids[shard_idx::num_shards]
    my_ho = hold_qids[shard_idx::num_shards]

    vw_train_raw = read_json(VIZWIZ_TRAIN_SAMPLE)["rows"]
    vw_train = [{**r, "image_path": str(VIZWIZ_TRAIN_IMGS / r["image"])} for r in vw_train_raw]
    vw_val = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    my_vtr = vw_train[shard_idx::num_shards]
    my_vva = vw_val[shard_idx::num_shards]

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    bs_gqa = 32 if mk == "qwen3vl" else 64
    bs_vw = 16 if mk == "qwen3vl" else 32
    t0 = time.perf_counter()

    def cap_gqa(qids, tag):
        out = {(v, p): np.empty((len(qids), n_layers, hidden), dtype=np.float16) for v in ("T", "O", "S") for p in ("ORIG", "UNIFIED")}
        for v in ("T", "O", "S"):
            for start in range(0, len(qids), bs_gqa):
                bq = qids[start : start + bs_gqa]
                in_rows = [{**req[q], "image_path": req[q]["paths"][v]} for q in bq]
                with engine.image_cache():
                    for pn, pr in (("ORIG", prompt_m), ("UNIFIED", PROMPT_CONCISE)):
                        enc = engine.encode(in_rows, pr, "image")
                        out[(v, pn)][start : start + len(bq)] = capture_all_layers_batch(engine, enc, n_layers)
            print(f"[E7 {mk} s{shard_idx}] {tag} view={v} done ({time.perf_counter()-t0:.1f}s)", flush=True)
        return out

    def cap_vw(rows, tag):
        arr = np.empty((len(rows), n_layers, hidden), dtype=np.float16)
        for start in range(0, len(rows), bs_vw):
            sub = rows[start : start + bs_vw]
            try:
                enc = encode_vizwiz_batch(engine, sub, PROMPT_CONCISE, "image")
                arr[start : start + len(sub)] = capture_all_layers_batch(engine, enc, n_layers)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for j, one in enumerate(sub):
                    enc = encode_vizwiz_batch(engine, [one], PROMPT_CONCISE, "image")
                    arr[start + j : start + j + 1] = capture_all_layers_batch(engine, enc, n_layers)
        print(f"[E7 {mk} s{shard_idx}] {tag} (n={len(rows)}) done ({time.perf_counter()-t0:.1f}s)", flush=True)
        return arr

    try:
        tr_d = cap_gqa(my_tr, "GQA_train")
        ho_d = cap_gqa(my_ho, "GQA_hold")
        vtr_a = cap_vw(my_vtr, "VW_train")
        vva_a = cap_vw(my_vva, "VW_val")
    finally:
        engine.close()
        torch.cuda.empty_cache()

    # Save per-layer files for this shard so analysis loads 1 layer at a time (tiny RAM!)
    ldir = cdir / f"s{shard_idx}"
    ldir.mkdir(parents=True, exist_ok=True)
    for li in range(n_layers):
        np.savez(
            ldir / f"L{li:02d}.npz",
            tr_T_ORIG=tr_d[("T", "ORIG")][:, li, :],
            tr_O_ORIG=tr_d[("O", "ORIG")][:, li, :],
            tr_S_ORIG=tr_d[("S", "ORIG")][:, li, :],
            tr_T_UNIF=tr_d[("T", "UNIFIED")][:, li, :],
            tr_O_UNIF=tr_d[("O", "UNIFIED")][:, li, :],
            tr_S_UNIF=tr_d[("S", "UNIFIED")][:, li, :],
            ho_T_ORIG=ho_d[("T", "ORIG")][:, li, :],
            ho_O_ORIG=ho_d[("O", "ORIG")][:, li, :],
            ho_S_ORIG=ho_d[("S", "ORIG")][:, li, :],
            ho_T_UNIF=ho_d[("T", "UNIFIED")][:, li, :],
            ho_O_UNIF=ho_d[("O", "UNIFIED")][:, li, :],
            ho_S_UNIF=ho_d[("S", "UNIFIED")][:, li, :],
            vtr=vtr_a[:, li, :],
            vva=vva_a[:, li, :],
        )
    write_json(done_p, {
        "model": mk,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "my_tr": my_tr,
        "my_ho": my_ho,
        "my_vtr_y": [1 - int(r["answerable"]) for r in my_vtr],
        "my_vva_y": [1 - int(r["answerable"]) for r in my_vva],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    print(f"[E7 {mk} s{shard_idx}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def fit_l2_logreg_gpu(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 100.0, device: str = "cuda:0"):
    """Fast exact convex L2 logistic regression on standardized features via PyTorch L-BFGS (GPU standardization)."""
    xt = torch.from_numpy(np.ascontiguousarray(X_tr)).to(device, dtype=torch.float32)
    mu_t = xt.mean(dim=0, dtype=torch.float64)
    # Compute population std in float64 on GPU (exact match to numpy float64 std, 1000x faster)
    var_t = ((xt.to(torch.float64) - mu_t) ** 2).mean(dim=0)
    sd_t = torch.sqrt(var_t)
    sd_t = torch.where(sd_t < 1e-6, torch.ones_like(sd_t), sd_t)
    mu_f = mu_t.to(torch.float32)
    sd_f = sd_t.to(torch.float32)
    xt.sub_(mu_f).div_(sd_f)

    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    w = torch.zeros(xt.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=100, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-8)
    n = float(xt.shape[0])

    def closure():
        opt.zero_grad()
        logits = xt @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="sum") + 0.5 * l2 * torch.sum(w * w)
        loss = loss / n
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


def analyze_all(gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    csv_rows = []
    summaries = {}
    for mk, ns in (("qwen3vl", 4), ("gemma3_4b", 3)):
        manifest = load_frozen_manifest(mk)
        n_layers = int(manifest["cfg"]["geometry"]["layers"])
        cdir = OUT_DIR / "shards" / mk
        metas = [read_json(cdir / f"shard_{si}_of_{ns}.done.json") for si in range(ns)]
        y_vva = np.concatenate([np.array(m["my_vva_y"], dtype=int) for m in metas])
        assert len(y_vva) == 1000

        # Evaluate all single-layer variants across ALL layers 0..n_layers-1
        variants = [
            "a_orig_T_vs_OS_lr",
            "b_orig_T_vs_S_lr",
            "c_orig_T_minus_O_md",
            "d_orig_T_minus_S_md",
            "e1_unif_T_vs_OS_lr",
            "e2_unif_T_vs_S_lr",
            "e3_unif_T_minus_O_md",
            "e4_unif_T_minus_S_md",
        ]
        layer_gqa_auc = {v: [] for v in variants}
        layer_vw_auc = {v: [] for v in variants}
        layer_vw_scores = {v: {} for v in variants}
        layer_gqa_scores = {v: {} for v in variants}

        mid_lo, mid_hi = n_layers // 3, (5 * n_layers) // 6
        multi_acc_tr = {k: [] for k in ("tr_T_ORIG", "tr_O_ORIG", "tr_S_ORIG", "tr_T_UNIF", "tr_O_UNIF", "tr_S_UNIF")}
        multi_acc_ho = {k: [] for k in ("ho_T_ORIG", "ho_O_ORIG", "ho_S_ORIG", "ho_T_UNIF", "ho_O_UNIF", "ho_S_UNIF")}
        multi_acc_vva = []

        # Also verify frozen paper probe AUROC at paper layer!
        paper_l = int(manifest["decoder_layer"])
        with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
            fp_mu, fp_sd, fp_w, fp_b = pm["mean"].astype(np.float32), pm["scale"].astype(np.float32), pm["weights"].astype(np.float32), float(np.asarray(pm["bias"]).reshape(()))
        frozen_repro = {}

        for li in range(n_layers):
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
                print(f"[E7 {mk}] Frozen probe repro at L{paper_l}: GQA={frozen_repro['gqa_holdout_auroc']:.4f}, VW={frozen_repro['vizwiz_val_auroc']:.4f}", flush=True)

            # Accumulate standardized mid-late layer averages for variant (f)
            if mid_lo <= li <= mid_hi:
                for name, arr in (("tr_T_ORIG", tr_To), ("tr_O_ORIG", tr_Oo), ("tr_S_ORIG", tr_So), ("tr_T_UNIF", tr_Tu), ("tr_O_UNIF", tr_Ou), ("tr_S_UNIF", tr_Su)):
                    multi_acc_tr[name].append(arr)
                for name, arr in (("ho_T_ORIG", ho_To), ("ho_O_ORIG", ho_Oo), ("ho_S_ORIG", ho_So), ("ho_T_UNIF", ho_Tu), ("ho_O_UNIF", ho_Ou), ("ho_S_UNIF", ho_Su)):
                    multi_acc_ho[name].append(arr)
                multi_acc_vva.append(vva)

            def eval_lr(Xtr, ytr, Xho, Xvw, vname):
                mu, sd, w, b = fit_l2_logreg_gpu(Xtr, ytr, l2=100.0, device=device)
                sg = score_logreg(Xho, mu, sd, w, b)
                sv = score_logreg(Xvw, mu, sd, w, b)
                ag = float(roc_auc_score(y_gqa_ho, sg))
                av = float(roc_auc_score(y_vva, sv))
                layer_gqa_auc[vname].append(ag)
                layer_vw_auc[vname].append(av)
                layer_gqa_scores[vname][li] = sg
                layer_vw_scores[vname][li] = sv

            def eval_md(Xpos, Xneg, Xho, Xvw, vname):
                d = Xpos.mean(axis=0, dtype=np.float64) - Xneg.mean(axis=0, dtype=np.float64)
                d = (d / (np.linalg.norm(d) + 1e-12)).astype(np.float32)
                sg = (Xho @ d).astype(np.float64)
                sv = (Xvw @ d).astype(np.float64)
                ag = float(roc_auc_score(y_gqa_ho, sg))
                av = float(roc_auc_score(y_vva, sv))
                layer_gqa_auc[vname].append(ag)
                layer_vw_auc[vname].append(av)
                layer_gqa_scores[vname][li] = sg
                layer_vw_scores[vname][li] = sv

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

            for p in parts:
                p.close()
            if (li + 1) % 6 == 0 or li == n_layers - 1:
                print(f"[E7 {mk}] layer {li+1}/{n_layers} done (GQA a={layer_gqa_auc['a_orig_T_vs_OS_lr'][-1]:.4f}, VW a={layer_vw_auc['a_orig_T_vs_OS_lr'][-1]:.4f}, VW e2={layer_vw_auc['e2_unif_T_vs_S_lr'][-1]:.4f})", flush=True)
            row_c = {"model": mk, "layer": li}
            for vn in variants:
                row_c[f"{vn}_gqa"] = round(layer_gqa_auc[vn][-1], 5)
                row_c[f"{vn}_vw"] = round(layer_vw_auc[vn][-1], 5)
            csv_rows.append(row_c)

        # Select layer ONLY by GQA held-out AUROC (NEVER by VizWiz!)
        variant_summary = {}
        for vn in variants:
            best_l = int(np.argmax(layer_gqa_auc[vn]))
            best_vw_l = int(np.argmax(layer_vw_auc[vn]))
            gqa_ci = boot_auroc_ci(y_gqa_ho, layer_gqa_scores[vn][best_l])
            vw_ci = boot_auroc_ci(y_vva, layer_vw_scores[vn][best_l])
            variant_summary[vn] = {
                "selected_layer_by_gqa": best_l,
                "gqa_holdout_at_selected": gqa_ci,
                "vizwiz_val_at_selected": vw_ci,
                "best_vizwiz_layer_descriptive": best_vw_l,
                "best_vizwiz_auroc_descriptive": float(layer_vw_auc[vn][best_vw_l]),
            }

        # Variant (f): Multi-layer mean over mid-late layers [mid_lo .. mid_hi] (both ORIG & UNIF, T vs O+S and T vs S)
        y_tos = np.concatenate([np.ones(8000), np.zeros(8000), np.zeros(8000)])
        y_ts = np.concatenate([np.ones(8000), np.zeros(8000)])
        vva_avg = np.mean(multi_acc_vva, axis=0)
        for tag, suf, mode in (
            ("f1_multilayer_orig_T_vs_OS_lr", "ORIG", "tos"),
            ("f2_multilayer_orig_T_vs_S_lr", "ORIG", "ts"),
            ("f3_multilayer_unif_T_vs_OS_lr", "UNIF", "tos"),
            ("f4_multilayer_unif_T_vs_S_lr", "UNIF", "ts"),
            ("f5_multilayer_unif_T_minus_S_md", "UNIF", "md_ts"),
        ):
            t_m = np.mean(multi_acc_tr[f"tr_T_{suf}"], axis=0)
            o_m = np.mean(multi_acc_tr[f"tr_O_{suf}"], axis=0)
            s_m = np.mean(multi_acc_tr[f"tr_S_{suf}"], axis=0)
            ho_m = np.concatenate([
                np.mean(multi_acc_ho[f"ho_T_{suf}"], axis=0),
                np.mean(multi_acc_ho[f"ho_O_{suf}"], axis=0),
                np.mean(multi_acc_ho[f"ho_S_{suf}"], axis=0),
            ], axis=0)
            if mode == "tos":
                mu, sd, w, b = fit_l2_logreg_gpu(np.concatenate([t_m, o_m, s_m]), y_tos, l2=100.0, device=device)
                sg, sv = score_logreg(ho_m, mu, sd, w, b), score_logreg(vva_avg, mu, sd, w, b)
            elif mode == "ts":
                mu, sd, w, b = fit_l2_logreg_gpu(np.concatenate([t_m, s_m]), y_ts, l2=100.0, device=device)
                sg, sv = score_logreg(ho_m, mu, sd, w, b), score_logreg(vva_avg, mu, sd, w, b)
            else:
                d = t_m.mean(axis=0, dtype=np.float64) - s_m.mean(axis=0, dtype=np.float64)
                d = (d / (np.linalg.norm(d) + 1e-12)).astype(np.float32)
                sg, sv = (ho_m @ d).astype(np.float64), (vva_avg @ d).astype(np.float64)
            variant_summary[tag] = {
                "layers": [mid_lo, mid_hi],
                "gqa_holdout_at_selected": boot_auroc_ci(y_gqa_ho, sg),
                "vizwiz_val_at_selected": boot_auroc_ci(y_vva, sv),
            }

        summaries[mk] = {
            "model_key": mk,
            "display": manifest["display"],
            "n_layers": n_layers,
            "frozen_probe_repro": frozen_repro,
            "variants": variant_summary,
            "layerwise_vw": layer_vw_auc,
            "layerwise_gqa": layer_gqa_auc,
        }
        print(f"\n=== E7 {mk} SUMMARY ===")
        for vn, vd in variant_summary.items():
            linfo = f"L{vd['selected_layer_by_gqa']:02d}" if "selected_layer_by_gqa" in vd else f"L{vd['layers'][0]}-{vd['layers'][1]}"
            print(f"  {vn:32s} ({linfo}): GQA={vd['gqa_holdout_at_selected']['auroc']:.4f} | VW_zs={vd['vizwiz_val_at_selected']['auroc']:.4f} {vd['vizwiz_val_at_selected']['ci95']}")

    # Verdict per PLAN.md: does any variant raise Gemma VW zero-shot >= 0.70 with GQA drop <= 0.03?
    g_base = summaries["gemma3_4b"]["frozen_probe_repro"]["gqa_holdout_auroc"]
    g_pass = []
    for vn, vd in summaries["gemma3_4b"]["variants"].items():
        if vd["vizwiz_val_at_selected"]["auroc"] >= 0.70 and (g_base - vd["gqa_holdout_at_selected"]["auroc"]) <= 0.03:
            g_pass.append(vn)
    verdict = "improved_generalization_blackbox_reliance" if g_pass else "no_variant_reaches_070_gemma"

    write_csv(OUT_DIR / "layerwise_vizwiz_auroc.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", {
        "experiment": "E7_probe_generalization",
        "verdict": verdict,
        "gemma_passing_variants": g_pass,
        "models": summaries,
    })

    # Plot fig_layerwise.pdf
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), constrained_layout=True)
    plot_specs = [
        ("a_orig_T_vs_OS_lr", "#2563eb", "-", "(a) ORIG T vs O+S (LR)"),
        ("b_orig_T_vs_S_lr", "#ef4444", "-", "(b) ORIG T vs S (LR)"),
        ("c_orig_T_minus_O_md", "#f59e0b", "--", "(c) ORIG T−O (MD)"),
        ("d_orig_T_minus_S_md", "#10b981", "--", "(d) ORIG T−S (MD)"),
        ("e1_unif_T_vs_OS_lr", "#6366f1", ":", "(e1) UNIF T vs O+S (LR)"),
        ("e2_unif_T_vs_S_lr", "#ec4899", ":", "(e2) UNIF T vs S (LR)"),
        ("e4_unif_T_minus_S_md", "#14b8a6", "-.", "(e4) UNIF T−S (MD)"),
    ]
    for ri, mk in enumerate(("qwen3vl", "gemma3_4b")):
        sm = summaries[mk]
        xs = np.arange(sm["n_layers"])
        for ci, (key, title_s) in enumerate((("layerwise_vw", "VizWiz Val Zero-Shot AUROC"), ("layerwise_gqa", "GQA Held-Out AUROC"))):
            ax = axes[ri, ci]
            for vn, col, ls, lbl in plot_specs:
                ax.plot(xs, sm[key][vn], color=col, linestyle=ls, linewidth=1.8, label=lbl)
            ax.axhline(0.5, color="#9ca3af", linestyle=":", linewidth=1)
            if ci == 0:
                ax.axhline(0.70, color="#111827", linestyle="--", linewidth=1, alpha=0.6)
            ax.set_xlabel("Decoder layer")
            ax.set_ylabel("AUROC")
            ax.set_ylim(0.35, 1.02)
            ax.set_title(f"{sm['display']} — {title_s}")
            if ri == 0 and ci == 0:
                ax.legend(frameon=False, fontsize=7.5)
    fig.savefig(OUT_DIR / "fig_layerwise.pdf")
    plt.close(fig)
    print(f"Saved E7 outputs (verdict={verdict}) to {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["capture", "analyze"])
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "capture":
        assert args.model
        run_capture_shard(args.model, args.gpu, args.shard_idx, args.num_shards)
    else:
        analyze_all(args.gpu)


if __name__ == "__main__":
    main()
