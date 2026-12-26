#!/usr/bin/env python3
"""W3-2: Vision-Only Occlusion Detector Probe baseline.
Extracts pure projected vision-token embeddings at the input of LLM layer 0
(strictly before any LLM layer or cross-modal attention with the question),
pools [mean, std, max] across image tokens, and trains L2-regularized logistic regression
on the exact same train \\ cal_qids split as the mid-layer probe s_LR.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json
from task1_vizwiz import encode_vizwiz_batch

P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
VW_SUPP_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")
SHAM_REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3")
W2_DIR = OUT_ROOT / "W2_deconfound"
OUT_DIR = OUT_ROOT / "W3_baselines_latency"

DUMMY_PROMPT = {"system": None, "prefix": "", "suffix": ""}


class StopAfterVision(Exception):
    pass


def get_image_token_id(engine):
    cfg = engine.model.config
    for attr in ("image_token_id", "image_token_index"):
        v = getattr(cfg, attr, None)
        if v is not None:
            return int(v)
    for tok in ("<|image_pad|>", "<image_soft_token>", "<image>"):
        tid = engine.tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != engine.tokenizer.unk_token_id and int(tid) >= 0:
            return int(tid)
    raise RuntimeError("Could not determine image_token_id for model.")


def extract_vision_features(engine, unique_paths: list[str], img_tok_id: int, bs: int, is_vizwiz: bool = False) -> dict[str, np.ndarray]:
    """Extract [mean, std, max] pooled projected vision-token embeddings before LLM layer 0."""
    feats = {}
    captured = {}

    def pre_hook(_module, args):
        captured["h0"] = args[0].detach().float()
        raise StopAfterVision()

    handle = engine.layers[0].register_forward_pre_hook(pre_hook)
    try:
        for st in range(0, len(unique_paths), bs):
            bp = unique_paths[st : st + bs]
            rows_in = [{"question": ".", "image_path": p} for p in bp]
            if is_vizwiz:
                enc = encode_vizwiz_batch(engine, rows_in, DUMMY_PROMPT, "image")
            else:
                enc = engine.encode(rows_in, DUMMY_PROMPT, "image")
            captured.clear()
            try:
                with torch.inference_mode():
                    engine.prefill_logits(enc)
            except StopAfterVision:
                pass
            h0 = torch.nan_to_num(captured["h0"], posinf=65504.0, neginf=-65504.0)  # [B, S, D]
            ids = enc["input_ids"].to(h0.device)
            vis_mask = (ids == img_tok_id)
            for i, path_str in enumerate(bp):
                m = vis_mask[i]
                n_vis = int(m.sum().item())
                assert n_vis > 0, f"No vision tokens found for {path_str} (img_tok_id={img_tok_id})"
                v = h0[i, m, :]  # [N_vis, D]
                f_mean = v.mean(dim=0)
                f_std = v.std(dim=0, unbiased=False)
                f_max = v.max(dim=0).values
                vec = torch.cat([f_mean, f_std, f_max], dim=0).cpu().numpy().astype(np.float16)
                feats[path_str] = vec
            if (st // bs) % 20 == 0:
                print(f"    vision_feat ({'VW' if is_vizwiz else 'GQA'}) {min(st + bs, len(unique_paths))}/{len(unique_paths)}", flush=True)
    finally:
        handle.remove()
    return feats


def fit_l2_logreg_gpu(X_tr: np.ndarray, y_tr: np.ndarray, l2: float = 100.0, device: str = "cuda:0"):
    xt = torch.from_numpy(np.ascontiguousarray(X_tr)).to(device, dtype=torch.float32)
    mu_t = xt.mean(dim=0, dtype=torch.float64)
    sd_t = torch.sqrt(((xt.to(torch.float64) - mu_t) ** 2).mean(dim=0))
    sd_t = torch.where(sd_t < 1e-6, torch.ones_like(sd_t), sd_t)
    mu_f, sd_f = mu_t.to(torch.float32), sd_t.to(torch.float32)
    xt.sub_(mu_f).div_(sd_f)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    w = torch.zeros(xt.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=120, line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-8
    )
    n = float(xt.shape[0])

    def closure():
        opt.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt, reduction="sum")
            + 0.5 * l2 * torch.sum(w * w)
        ) / n
        loss.backward()
        return loss

    opt.step(closure)
    return mu_f.cpu().numpy(), sd_f.cpu().numpy(), w.detach().cpu().numpy(), float(b.detach().cpu().item())


def score_lr(X: np.ndarray, params) -> np.ndarray:
    mu, sd, w, b = params
    return (((X.astype(np.float32) - mu) / sd) @ w + b).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--shard-idx", type=int, default=-1)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", action="store_true")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mk = args.model
    out_pt = OUT_DIR / f"vision_probe_{mk}.pt"
    if out_pt.exists():
        print(f"[VisProbe {mk}] Already exists at {out_pt}, skipping.", flush=True)
        return

    t0 = time.perf_counter()
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    train_qids = sorted(cfg["protocol"]["candidate_qids"])
    hold_qids = sorted(cfg["holdout_qids"])
    cal_qids = torch.load(P0_ROOT / f"P0_5_logit_margin_gate/cal_prefill_{mk}.pt", map_location="cpu", weights_only=False)["cal_qids"]
    cal_set = set(cal_qids)
    fit_qids = [q for q in train_qids if q not in cal_set]

    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQUESTS)}
    w2_items = read_json(W2_DIR / "w2_manifest.json")["w2_items"]
    vw_rows = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]

    # Deduplicate GQA and VizWiz image paths separately (VizWiz uses encode_vizwiz_batch for high-res safety)
    gqa_paths = set()
    for q in train_qids + hold_qids:
        for v in ("T", "O", "S"):
            gqa_paths.add(req_all[q]["paths"][v])
    for x in w2_items:
        gqa_paths.add(x["path_S_salient"])
    gqa_paths = sorted(gqa_paths)
    vw_paths = sorted({r["image_path"] for r in vw_rows})

    if args.merge_shards:
        feats = {}
        for si in range(args.num_shards):
            sp = OUT_DIR / f"vision_feats_{mk}_s{si}.pt"
            d = torch.load(sp, map_location="cpu", weights_only=False)
            feats.update(d)
        print(f"[VisProbe {mk}] Merged {len(feats)} image features from {args.num_shards} shards.", flush=True)
    else:
        if args.shard_idx >= 0 and args.num_shards > 1:
            gqa_sub = gqa_paths[args.shard_idx :: args.num_shards]
            vw_sub = vw_paths[args.shard_idx :: args.num_shards]
        else:
            gqa_sub = gqa_paths
            vw_sub = vw_paths
        print(f"[VisProbe {mk}] Shard {args.shard_idx}/{args.num_shards}: GQA={len(gqa_sub)}, VizWiz={len(vw_sub)}", flush=True)

        _, _, adapter_mod, _ = load_model_stack(mk)
        engine = adapter_mod.OneVisionAdapter.from_pretrained(
            cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
        )
        img_tok_id = get_image_token_id(engine)
        print(f"[VisProbe {mk}] img_tok_id={img_tok_id}", flush=True)
        bs = 64 if mk == "qwen3vl" else 96
        bs_vw = 24 if mk == "qwen3vl" else 40

        feats = extract_vision_features(engine, gqa_sub, img_tok_id, bs=bs, is_vizwiz=False)
        feats.update(extract_vision_features(engine, vw_sub, img_tok_id, bs=bs_vw, is_vizwiz=True))
        del engine
        torch.cuda.empty_cache()

        if args.shard_idx >= 0 and args.num_shards > 1:
            sp = OUT_DIR / f"vision_feats_{mk}_s{args.shard_idx}.pt"
            torch.save(feats, sp)
            print(f"[VisProbe {mk}] Saved shard {args.shard_idx} ({len(feats)} imgs) in {time.perf_counter()-t0:.1f}s -> {sp}", flush=True)
            return

    def stack_gqa(qids, view):
        return np.stack([feats[req_all[q]["paths"][view]] for q in qids], axis=0).astype(np.float32)

    X_fit_T, X_fit_O, X_fit_S = stack_gqa(fit_qids, "T"), stack_gqa(fit_qids, "O"), stack_gqa(fit_qids, "S")
    X_cal_T, X_cal_O, X_cal_S = stack_gqa(cal_qids, "T"), stack_gqa(cal_qids, "O"), stack_gqa(cal_qids, "S")
    X_ho_T, X_ho_O, X_ho_S = stack_gqa(hold_qids, "T"), stack_gqa(hold_qids, "O"), stack_gqa(hold_qids, "S")
    X_w2_sal = np.stack([feats[x["path_S_salient"]] for x in w2_items], axis=0).astype(np.float32)
    X_vw = np.stack([feats[r["image_path"]] for r in vw_rows], axis=0).astype(np.float32)
    y_vw = np.array([1 - int(r["answerable"]) for r in vw_rows], dtype=int)  # 1 = unanswerable

    print(f"[VisProbe {mk}] Feature dim = {X_fit_T.shape[1]}, fitting vision-only probes...", flush=True)
    p_TO = fit_l2_logreg_gpu(
        np.concatenate([X_fit_T, X_fit_O], axis=0),
        np.concatenate([np.ones(len(fit_qids)), np.zeros(len(fit_qids))]),
        l2=100.0, device="cuda:0",
    )
    p_TOS = fit_l2_logreg_gpu(
        np.concatenate([X_fit_T, X_fit_O, X_fit_S], axis=0),
        np.concatenate([np.ones(len(fit_qids)), np.zeros(2 * len(fit_qids))]),
        l2=100.0, device="cuda:0",
    )

    # Also 5-fold CV in-domain VizWiz vision-only probe
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    vw_oof = np.zeros(len(vw_rows), dtype=np.float64)
    for tr_i, te_i in skf.split(X_vw, y_vw):
        pv = fit_l2_logreg_gpu(X_vw[tr_i], y_vw[tr_i], l2=100.0, device="cuda:0")
        vw_oof[te_i] = score_lr(X_vw[te_i], pv)
    vw_in_auroc = float(roc_auc_score(y_vw, vw_oof))

    def pack_scores(params):
        cal_d = {}
        for v, arr in (("T", X_cal_T), ("O", X_cal_O), ("S", X_cal_S)):
            sc = score_lr(arr, params)
            for q, s in zip(cal_qids, sc):
                cal_d[(q, v)] = float(s)
        ho_d = {}
        for v, arr in (("T", X_ho_T), ("O", X_ho_O), ("S", X_ho_S)):
            sc = score_lr(arr, params)
            for q, s in zip(hold_qids, sc):
                ho_d[(q, v)] = float(s)
        sal_sc = score_lr(X_w2_sal, params)
        sal_d = {x["question_id"]: float(s) for x, s in zip(w2_items, sal_sc)}
        vw_sc = score_lr(X_vw, params)
        vw_d = {r["question_id"]: float(s) for r, s in zip(vw_rows, vw_sc)}
        return {"cal": cal_d, "ho": ho_d, "w2_salient": sal_d, "vw": vw_d, "vw_zs_auroc": float(roc_auc_score(y_vw, vw_sc))}

    res_TO = pack_scores(p_TO)
    res_TOS = pack_scores(p_TOS)

    # Quick diagnostic print
    for tag, res in (("vis_probe_TO", res_TO), ("vis_probe_TOS", res_TOS)):
        t_s = np.array([res["ho"][(q, "T")] for q in hold_qids])
        o_s = np.array([res["ho"][(q, "O")] for q in hold_qids])
        s_s = np.array([res["ho"][(q, "S")] for q in hold_qids])
        au_to = roc_auc_score(np.concatenate([np.ones(len(t_s)), np.zeros(len(o_s))]), np.concatenate([t_s, o_s]))
        au_ts = roc_auc_score(np.concatenate([np.ones(len(t_s)), np.zeros(len(s_s))]), np.concatenate([t_s, s_s]))
        print(f"  [{mk} {tag}] uncond T vs O={au_to:.4f}, T vs S={au_ts:.4f}, VW zs={res['vw_zs_auroc']:.4f}", flush=True)
    print(f"  [{mk} vis_probe_VW_5fold] in-domain VW AUROC={vw_in_auroc:.4f}", flush=True)

    payload = {
        "model": mk,
        "feat_dim": int(X_fit_T.shape[1]),
        "vis_probe_TO": res_TO,
        "vis_probe_TOS": res_TOS,
        "vw_indomain_5fold_scores": {r["question_id"]: float(s) for r, s in zip(vw_rows, vw_oof)},
        "vw_indomain_5fold_auroc": vw_in_auroc,
        "elapsed_s": time.perf_counter() - t0,
    }
    torch.save(payload, out_pt)
    print(f"[VisProbe {mk}] DONE in {payload['elapsed_s']:.1f}s -> {out_pt}", flush=True)


if __name__ == "__main__":
    main()
