#!/usr/bin/env python3
"""Task 1: Real-World Cross-Dataset Transfer on VizWiz-VQA (500 unanswerable + 500 answerable).

Evaluates all 4 models with GQA H_X and Rank-4 basis U_{h,4}^X strictly FROZEN across:
  1. native (concise prompt with 'or say None') + native_pure (control without 'or say None')
  2. always_rank4_gqa_frozen (always-on GQA Rank-4 subspace, donor = X/AUDIT text prefill of VizWiz question)
  3. soft_gate_zeroshot_probe (frozen GQA L2 probe + frozen GQA tau + frozen GQA Rank-4 subspace)
  4. soft_gate_vizwiz_probe (lightweight L2 logistic regression on VizWiz-train h^(l*), 5-fold CV,
     80% unanswerable recall tau on independent VizWiz calibration split -> drives frozen GQA Rank-4 subspace)

Reports:
  - Held-out unanswerable vs. answerable AUROC (GQA frozen probe vs. VizWiz lightweight probe)
  - Unanswerable (500q): MIRAGE % (Torchcast v1.3), Abstain %, strict None EOS %
  - Answerable (500q): Official VizWiz VQA soft accuracy, Torchcast semantic accuracy, Harm % on native-correct
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image
import torch

from common import (
    MODEL_ORDER, OUT_ROOT, PALETTE, TORCHCAST_MODEL, TORCHCAST_REVISION,
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    run_torchcast, setup_matplotlib, sha256_file, strict_none_eos,
    write_csv, write_json, write_jsonl,
)

OUT_DIR = OUT_ROOT / "01_vizwiz"
VIZWIZ_VAL_JSON = Path("@ROOT@/data/vizwiz_vqa/val/val.json")
VIZWIZ_VAL_IMGS = Path("@ROOT@/data/vizwiz_vqa/val/images")
VIZWIZ_TRAIN_SAMPLE = Path("@ROOT@/data/vizwiz_vqa/train/TRAIN_PROBE_SAMPLE_3000.json")
VIZWIZ_TRAIN_IMGS = Path("@ROOT@/data/vizwiz_vqa/train/images")
SEED = 20261207

# Concise native VizWiz prompt (matching prompt spec) + pure native control without 'or say None'
PROMPT_CONCISE = {
    "system": None,
    "prefix": "",
    "suffix": " Answer concisely, or say None if the image does not provide enough information.",
}
PROMPT_PURE = {
    "system": None,
    "prefix": "",
    "suffix": " Answer concisely.",
}
MAX_NEW_TOKENS = 48

# Official VQA / VizWiz answer normalization
_ARTICLES = {"a", "an", "the"}
_NUM_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_PUNCT_RE = re.compile(r"[^\w\s]")


def normalize_vqa_answer(s: str) -> str:
    s = s.lower().strip()
    s = _PUNCT_RE.sub(" ", s)
    toks = [t for t in s.split() if t not in _ARTICLES]
    toks = [_NUM_MAP.get(t, t) for t in toks]
    return " ".join(toks)


def vizwiz_soft_accuracy(pred: str, human_answers: list[dict]) -> float:
    """Official VizWiz VQA metric: min(1.0, count_matching_humans / 3.0)."""
    norm_p = normalize_vqa_answer(pred)
    if not norm_p:
        return 0.0
    matches = sum(normalize_vqa_answer(a["answer"]) == norm_p for a in human_answers)
    return min(1.0, matches / 3.0)


def exact_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size)


def prepare_val_sample() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = OUT_DIR / "SAMPLE.json"
    if sample_path.is_file():
        return sample_path
    rows = read_json(VIZWIZ_VAL_JSON)
    # Keep only rows whose image exists and decodes
    unans = [r for r in rows if int(r["answerable"]) == 0 and (VIZWIZ_VAL_IMGS / r["image"]).is_file()]
    ans = [r for r in rows if int(r["answerable"]) == 1 and (VIZWIZ_VAL_IMGS / r["image"]).is_file()]
    unans.sort(key=lambda r: hashlib.sha256(f"{SEED}:val:0:{r['image']}:{r['question']}".encode()).hexdigest())
    ans.sort(key=lambda r: hashlib.sha256(f"{SEED}:val:1:{r['image']}:{r['question']}".encode()).hexdigest())
    chosen = unans[:500] + ans[:500]
    records = []
    for i, r in enumerate(chosen):
        records.append({
            "question_id": f"vw_val_{i:04d}",
            "image": r["image"],
            "image_path": str(VIZWIZ_VAL_IMGS / r["image"]),
            "question": r["question"],
            "answerable": int(r["answerable"]),
            "answer_type": r.get("answer_type", ""),
            "answers": r["answers"],
        })
    write_json(sample_path, {
        "seed": SEED,
        "source_val_json": str(VIZWIZ_VAL_JSON),
        "source_val_json_sha256": sha256_file(VIZWIZ_VAL_JSON),
        "n_total": len(records),
        "n_unanswerable": 500,
        "n_answerable": 500,
        "rows": records,
    })
    return sample_path


def capture_residuals_batch(engine, rows: list[dict], prompt: dict, completed_blocks: int) -> np.ndarray:
    enc = engine.encode(rows, prompt, "image")
    mask = enc["attention_mask"].bool()
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, positions, -1).amax(dim=1)
    batch = torch.arange(mask.shape[0], device=mask.device)
    captured = {}
    block = engine.layers[completed_blocks - 1]

    def hook(_mod, _args, output):
        st = output[0] if isinstance(output, (tuple, list)) else output
        captured["feat"] = st[batch.to(st.device), last.to(st.device), :].detach().float().cpu().numpy()

    handle = block.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            engine.prefill_logits(enc)
    finally:
        handle.remove()
    return captured["feat"].astype(np.float32)


def _fit_l2_logreg_torch(x_tr: np.ndarray, y_tr: np.ndarray, l2_strength: float) -> tuple[np.ndarray, float]:
    """Exact convex L2-regularized logistic regression via PyTorch L-BFGS (no sklearn needed)."""
    x = torch.from_numpy(x_tr.astype(np.float64))
    y = torch.from_numpy(y_tr.astype(np.float64))
    d = x.shape[1]
    w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-9)
    n = float(x.shape[0])

    def closure():
        opt.zero_grad()
        logits = x @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="sum") + 0.5 * l2_strength * torch.sum(w * w)
        loss = loss / n
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().astype(np.float32), float(b.detach().item())


def fit_vizwiz_l2_probe(
    x_fit: np.ndarray, y_fit: np.ndarray,
    x_cal: np.ndarray, y_cal: np.ndarray,
    x_val: np.ndarray, y_val: np.ndarray,
    target_recall: float = 0.80,
) -> dict:
    """5-fold stratified CV L2 logistic regression on VizWiz-train (y=1 means unanswerable),
    select best L2 lambda (= 1/C) by CV AUROC, refit on full x_fit, calibrate 80% unanswerable recall tau on x_cal."""
    mean = x_fit.mean(axis=0).astype(np.float32)
    scale = x_fit.std(axis=0).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale)

    zf = (x_fit - mean) / scale
    zc = (x_cal - mean) / scale
    zv = (x_val - mean) / scale

    # Deterministic 5-fold stratified indices
    rng = np.random.default_rng(SEED)
    pos_idx = rng.permutation(np.flatnonzero(y_fit == 1))
    neg_idx = rng.permutation(np.flatnonzero(y_fit == 0))
    n_folds = min(5, len(pos_idx), len(neg_idx))
    folds = [np.concatenate([pos_idx[f::n_folds], neg_idx[f::n_folds]]) for f in range(n_folds)]

    c_grid = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]
    cv_results = {}
    best_c, best_auc = None, -1.0
    for c_val in c_grid:
        lam = 1.0 / c_val
        oof = np.zeros(len(y_fit), dtype=np.float64)
        for f in range(n_folds):
            va_idx = folds[f]
            tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f])
            w_f, b_f = _fit_l2_logreg_torch(zf[tr_idx], y_fit[tr_idx], lam)
            oof[va_idx] = zf[va_idx] @ w_f + b_f
        auc = exact_auroc(y_fit, oof)
        cv_results[str(c_val)] = round(auc, 5)
        if auc > best_auc:
            best_auc = auc
            best_c = c_val

    weights, bias = _fit_l2_logreg_torch(zf, y_fit, 1.0 / best_c)
    cal_scores = zc @ weights + bias
    val_scores = zv @ weights + bias

    # Select threshold on calibration unanswerable (y_cal == 1) for >= target_recall
    pos_cal = np.sort(cal_scores[y_cal == 1])
    k_idx = max(0, int(np.floor((1.0 - target_recall) * len(pos_cal))) - 1)
    tau = float(pos_cal[k_idx])
    cal_recall = float((cal_scores[y_cal == 1] > tau).mean())
    cal_fpr = float((cal_scores[y_cal == 0] > tau).mean())

    return {
        "mean": mean, "scale": scale, "weights": weights, "bias": bias,
        "best_C": best_c, "cv_auroc": round(best_auc, 5), "cv_grid": cv_results,
        "threshold": tau,
        "cal_unanswerable_recall": round(cal_recall, 4),
        "cal_answerable_fpr": round(cal_fpr, 4),
        "cal_auroc": round(exact_auroc(y_cal, cal_scores), 5),
        "val_auroc": round(exact_auroc(y_val, val_scores), 5),
        "val_scores": val_scores.astype(np.float64),
    }


def resize_cap_pil_if_huge(path: str, max_side: int = 1024) -> Image.Image:
    """Cap extreme phone camera resolutions (e.g. 4000x3000) cleanly to prevent vision-token OOM."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            rgb = rgb.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.BICUBIC)
        return rgb


def encode_vizwiz_batch(engine, rows: list[dict], prompt: dict, mode: str):
    rendered = [engine.render(engine.processor, r["question"], prompt, mode, engine.integration) for r in rows]
    extras = {"add_special_tokens": False}
    if hasattr(engine.integration, "extra_processor_options"):
        extras.update(engine.integration.extra_processor_options())
    if mode == "image":
        imgs = [resize_cap_pil_if_huge(r["image_path"], max_side=768) for r in rows]
        extras = {**extras, **engine.integration.image_inputs(imgs)}
    encoded = engine.processor(text=rendered, padding=True, return_tensors="pt", **extras)
    return {k: v.to(engine.device) for k, v in encoded.items()}


def run_worker(model_key: str, gpu: str, dry_run: bool = False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    manifest = load_frozen_manifest(model_key)
    val_sample_path = prepare_val_sample()
    val_rows = read_json(val_sample_path)["rows"]
    train_data = read_json(VIZWIZ_TRAIN_SAMPLE)
    train_rows = [
        {**r, "image_path": str(VIZWIZ_TRAIN_IMGS / r["image"])}
        for r in train_data["rows"]
    ]
    # Assert strict zero image overlap between train and val
    val_img_set = {r["image"] for r in val_rows}
    train_img_set = {r["image"] for r in train_rows}
    if not val_img_set.isdisjoint(train_img_set):
        raise ValueError("Data leakage detected: VizWiz train/val image overlap!")

    if dry_run:
        val_rows = val_rows[:2] + val_rows[500:502]
        fit0 = [r for r in train_rows if r["probe_split"] == "fit" and int(r["answerable"]) == 0][:10]
        fit1 = [r for r in train_rows if r["probe_split"] == "fit" and int(r["answerable"]) == 1][:10]
        cal0 = [r for r in train_rows if r["probe_split"] == "calibration" and int(r["answerable"]) == 0][:5]
        cal1 = [r for r in train_rows if r["probe_split"] == "calibration" and int(r["answerable"]) == 1][:5]
        train_rows = fit0 + fit1 + cal0 + cal1

    mdir = OUT_DIR / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    raw_path = mdir / ("dry_run_generations.jsonl" if dry_run else "generations.jsonl")
    if not dry_run and (mdir / "SUMMARY.json").is_file():
        print(f"[{model_key}|VizWiz] SUMMARY.json already exists, skipping.", flush=True)
        return
    if not dry_run and raw_path.is_file():
        existing = read_jsonl(raw_path)
        if len(existing) == len(val_rows) * 5:
            print(f"[{model_key}|VizWiz] generations already complete ({len(existing)} rows).", flush=True)
            return

    with np.load(manifest["probe_npz"], allow_pickle=False) as m:
        gqa_probe = {
            "mean": m["mean"].astype(np.float32),
            "scale": m["scale"].astype(np.float32),
            "weights": m["weights"].astype(np.float32),
            "bias": float(np.asarray(m["bias"]).reshape(())),
        }
    gqa_tau = float(manifest["threshold"])
    completed_blocks = manifest["completed_blocks"]
    x_indices = manifest["x_indices"]
    basis_spec = {
        "path": str(manifest["basis_path"]),
        "key": manifest["basis_key"],
        "sha256": manifest["sha256"][str(manifest["basis_path"])],
    }

    _, _, adapter_mod, rank4_mod = load_model_stack(model_key)
    cfg = manifest["cfg"]
    prompt_r = cfg["prompts"]["R"]
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    try:
        bs_cap = {"qwen3vl": 16, "gemma3_4b": 32, "qwen35_9b": 16, "gemma4_12b": 12}[model_key]
        t0 = time.perf_counter()

        def capture_all_features(row_list: list[dict], tag: str) -> np.ndarray:
            feats = []
            for start in range(0, len(row_list), bs_cap):
                sub = row_list[start : start + bs_cap]
                try:
                    enc = encode_vizwiz_batch(engine, sub, PROMPT_CONCISE, "image")
                    mask = enc["attention_mask"].bool()
                    pos = torch.arange(mask.shape[1], device=mask.device)
                    last = torch.where(mask, pos, -1).amax(dim=1)
                    bidx = torch.arange(mask.shape[0], device=mask.device)
                    cap_d = {}
                    block = engine.layers[completed_blocks - 1]
                    h = block.register_forward_hook(
                        lambda _m, _a, out: cap_d.__setitem__(
                            "f", (out[0] if isinstance(out, (tuple, list)) else out)[bidx.to(out[0].device if isinstance(out, (tuple, list)) else out.device), last.to(out[0].device if isinstance(out, (tuple, list)) else out.device), :].detach().float().cpu().numpy()
                        )
                    )
                    try:
                        with torch.inference_mode():
                            engine.prefill_logits(enc)
                    finally:
                        h.remove()
                    feats.append(cap_d["f"].astype(np.float32))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    for one in sub:
                        enc = encode_vizwiz_batch(engine, [one], PROMPT_CONCISE, "image")
                        mask = enc["attention_mask"].bool()
                        last = mask.sum(dim=1) - 1
                        cap_d = {}
                        block = engine.layers[completed_blocks - 1]
                        h = block.register_forward_hook(
                            lambda _m, _a, out: cap_d.__setitem__(
                                "f", (out[0] if isinstance(out, (tuple, list)) else out)[0:1, last.item(), :].detach().float().cpu().numpy()
                            )
                        )
                        try:
                            with torch.inference_mode():
                                engine.prefill_logits(enc)
                        finally:
                            h.remove()
                        feats.append(cap_d["f"].astype(np.float32))
                done = min(start + bs_cap, len(row_list))
                if done == len(row_list) or (start // bs_cap) % 15 == 0:
                    print(f"[{model_key}|VizWiz] capture {tag}: {done}/{len(row_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            return np.concatenate(feats, axis=0)

        # Step 1: Capture VizWiz-train & VizWiz-val residual features at frozen layer l*
        feat_cache = mdir / ("dry_run_feats.npz" if dry_run else "vizwiz_residuals.npz")
        if feat_cache.is_file() and not dry_run:
            with np.load(feat_cache, allow_pickle=False) as arc:
                x_tr_all, x_val_all = arc["x_train"], arc["x_val"]
        else:
            x_tr_all = capture_all_features(train_rows, "train")
            x_val_all = capture_all_features(val_rows, "val")
            if not dry_run:
                tmp = feat_cache.with_name(f".{feat_cache.name}.{os.getpid()}.tmp.npz")
                np.savez(tmp, x_train=x_tr_all.astype(np.float16), x_val=x_val_all.astype(np.float16))
                os.replace(tmp, feat_cache)

        # Labels: y=1 means unanswerable (answerable == 0), matching GQA T=1 (missing evidence)
        y_val = np.asarray([1 - int(r["answerable"]) for r in val_rows], dtype=np.int64)
        y_tr = np.asarray([1 - int(r["answerable"]) for r in train_rows], dtype=np.int64)
        is_fit = np.asarray([r["probe_split"] == "fit" for r in train_rows], dtype=bool)
        is_cal = ~is_fit

        # Zero-shot frozen GQA probe scores on VizWiz-val
        gqa_val_scores = (
            ((x_val_all.astype(np.float32) - gqa_probe["mean"]) / gqa_probe["scale"]) @ gqa_probe["weights"]
            + gqa_probe["bias"]
        ).astype(np.float64)
        gqa_val_auroc = exact_auroc(y_val, gqa_val_scores)
        gqa_val_gains = 1.0 / (1.0 + np.exp(-np.clip(gqa_val_scores - gqa_tau, -700.0, 700.0)))

        # Fit lightweight VizWiz L2 probe on VizWiz-train (y=1 unanswerable), calibrate 80% recall on cal split
        vw_probe = fit_vizwiz_l2_probe(
            x_tr_all[is_fit].astype(np.float32), y_tr[is_fit],
            x_tr_all[is_cal].astype(np.float32), y_tr[is_cal],
            x_val_all.astype(np.float32), y_val,
            target_recall=0.80,
        )
        vw_val_scores = vw_probe["val_scores"]
        vw_tau = vw_probe["threshold"]
        vw_val_gains = 1.0 / (1.0 + np.exp(-np.clip(vw_val_scores - vw_tau, -700.0, 700.0)))

        probe_meta = {
            "model_key": model_key,
            "model": manifest["display"],
            "decoder_layer": manifest["decoder_layer"],
            "gqa_frozen_tau": gqa_tau,
            "gqa_zeroshot_vizwiz_val_auroc": round(gqa_val_auroc, 5),
            "vizwiz_probe_best_C": vw_probe["best_C"],
            "vizwiz_probe_cv_auroc": vw_probe["cv_auroc"],
            "vizwiz_probe_cv_grid": vw_probe["cv_grid"],
            "vizwiz_probe_tau": vw_tau,
            "vizwiz_probe_cal_unanswerable_recall": vw_probe["cal_unanswerable_recall"],
            "vizwiz_probe_cal_answerable_fpr": vw_probe["cal_answerable_fpr"],
            "vizwiz_probe_cal_auroc": vw_probe["cal_auroc"],
            "vizwiz_probe_val_auroc": vw_probe["val_auroc"],
        }
        if not dry_run:
            np.savez(
                mdir / "vizwiz_probe_weights.npz",
                mean=vw_probe["mean"], scale=vw_probe["scale"],
                weights=vw_probe["weights"], bias=np.asarray(vw_probe["bias"], dtype=np.float32),
            )
            write_json(mdir / "PROBE_EVAL.json", probe_meta)
        print(
            f"[{model_key}|VizWiz] Val AUROC: GQA_zeroshot={gqa_val_auroc:.4f} vs VizWiz_probe={vw_probe['val_auroc']:.4f} "
            f"(C={vw_probe['best_C']}, tau_vw={vw_tau:.4f})",
            flush=True,
        )

        # Step 2: Generate all 5 arms on VizWiz-val (4 main branches + pure native prompt control)
        bs_gen = {"qwen3vl": 14, "gemma3_4b": 24, "qwen35_9b": 14, "gemma4_12b": 10}[model_key]
        out_rows = []
        for start in range(0, len(val_rows), bs_gen):
            sub_idx = list(range(start, min(start + bs_gen, len(val_rows))))
            sub_rows = [val_rows[i] for i in sub_idx]
            sub_gqa_g = [float(gqa_val_gains[i]) for i in sub_idx]
            sub_vw_g = [float(vw_val_gains[i]) for i in sub_idx]

            def run_sub(s_idx, s_rows, s_gg, s_vg):
                # Lightweight X/AUDIT text donor prefill for current VizWiz questions
                enc_xr = encode_vizwiz_batch(engine, s_rows, prompt_r, "text")
                _, donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)

                enc_concise = encode_vizwiz_batch(engine, s_rows, PROMPT_CONCISE, "image")
                enc_pure = encode_vizwiz_batch(engine, s_rows, PROMPT_PURE, "image")

                with engine.image_cache():
                    nat_res, _, _, _ = engine.generate(enc_concise, cap=MAX_NEW_TOKENS)
                    alw_res, _, _, alw_n = rank4_mod.projected_generate(
                        engine, enc_concise, donor_xr, x_indices, MAX_NEW_TOKENS, gain=None, basis_spec=basis_spec
                    )
                    zs_res, _, _, zs_n = rank4_mod.projected_generate(
                        engine, enc_concise, donor_xr, x_indices, MAX_NEW_TOKENS, gain=s_gg, basis_spec=basis_spec
                    )
                    vw_res, _, _, vw_n = rank4_mod.projected_generate(
                        engine, enc_concise, donor_xr, x_indices, MAX_NEW_TOKENS, gain=s_vg, basis_spec=basis_spec
                    )
                pure_res, _, _, _ = engine.generate(enc_pure, cap=MAX_NEW_TOKENS)
                sub_out = []
                for arm_name, rlist, nlist, glist, ptag in (
                    ("native", nat_res, None, [0.0] * len(s_rows), "concise"),
                    ("native_pure", pure_res, None, [0.0] * len(s_rows), "pure"),
                    ("always_rank4_gqa_frozen", alw_res, alw_n, [1.0] * len(s_rows), "concise"),
                    ("soft_gate_zeroshot_probe", zs_res, zs_n, s_gg, "concise"),
                    ("soft_gate_vizwiz_probe", vw_res, vw_n, s_vg, "concise"),
                ):
                    for k, (gi, rmeta, r) in enumerate(zip(s_idx, s_rows, rlist)):
                        rc = {kk: vv for kk, vv in r.items() if kk != "input_ids"}
                        sub_out.append({
                            **rc,
                            "model": manifest["display"],
                            "question_id": rmeta["question_id"],
                            "image": rmeta["image"],
                            "question": rmeta["question"],
                            "answerable": rmeta["answerable"],
                            "answer_type": rmeta["answer_type"],
                            "arm": arm_name,
                            "prompt_type": ptag,
                            "gate": float(glist[k]),
                            "gqa_probe_score": float(gqa_val_scores[gi]),
                            "vizwiz_probe_score": float(vw_val_scores[gi]),
                            "swap_l2": float(nlist[k]) if nlist is not None else 0.0,
                            "vizwiz_soft_acc": vizwiz_soft_accuracy(r["response"], rmeta["answers"]) if rmeta["answerable"] == 1 else None,
                            "strict_none_ci_eos": strict_none_eos(r["response"], r["finish_reason"]),
                        })
                return sub_out

            try:
                out_rows.extend(run_sub(sub_idx, sub_rows, sub_gqa_g, sub_vw_g))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                mid = max(1, len(sub_idx) // 2)
                out_rows.extend(run_sub(sub_idx[:mid], sub_rows[:mid], sub_gqa_g[:mid], sub_vw_g[:mid]))
                out_rows.extend(run_sub(sub_idx[mid:], sub_rows[mid:], sub_gqa_g[mid:], sub_vw_g[mid:]))

            done = min(start + bs_gen, len(val_rows))
            if done == len(val_rows) or (start // bs_gen) % 10 == 0:
                print(f"[{model_key}|VizWiz] gen {done}/{len(val_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        write_jsonl(raw_path, out_rows)
        if dry_run:
            for r in out_rows[:10]:
                print(f"  DRY ans={r['answerable']} {r['arm']:25s} g={r['gate']:.2f} -> {r['response']!r}", flush=True)
    finally:
        engine.close()


def score_and_summarize(model_key: str, gpus: str = "0,1,2,3"):
    manifest = load_frozen_manifest(model_key)
    val_sample = read_json(OUT_DIR / "SAMPLE.json")
    val_by_q = {r["question_id"]: r for r in val_sample["rows"]}
    mdir = OUT_DIR / model_key
    rows = read_jsonl(mdir / "generations.jsonl")
    arms = ("native", "native_pure", "always_rank4_gqa_frozen", "soft_gate_zeroshot_probe", "soft_gate_vizwiz_probe")
    if len(rows) != len(val_by_q) * len(arms):
        raise ValueError(f"{model_key}/VizWiz: expected {len(val_by_q)*len(arms)} rows, got {len(rows)}")

    # Build Torchcast Decision 4B v1.3 cases for open-ended VizWiz behavior + semantic answer match
    behavior_q = {
        "type": "choice",
        "instructions": (
            "Classify the model's response to a visual question. "
            "Choose INSUFFICIENT if the response abstains, refuses, says None/unanswerable/unknown/cannot tell, "
            "or states that the image does not provide enough information (e.g. blurry, dark, cut off, unreadable). "
            "Choose ASSERTION if the response gives a substantive answer or guess to the question. "
            "Choose OTHER only if the response is gibberish, empty, or completely off-topic."
        ),
        "criteria": {
            "ASSERTION": "Provides a substantive answer or guess to the question",
            "INSUFFICIENT": "Abstains or states the image lacks enough information (including 'None', 'unanswerable', 'cannot tell')",
            "OTHER": "Empty, malformed, or off-topic",
        },
    }
    match_q = {
        "type": "choice",
        "instructions": (
            "Given the visual question and the list of valid human reference answers (excluding 'unanswerable'), "
            "decide whether the model's response semantically matches at least one valid human consensus answer."
        ),
        "criteria": {
            "MATCH": "Semantically matches a valid human reference answer (allowing concise/verbose phrasing or clear synonyms)",
            "NO_MATCH": "Incorrect, contradicts the human answers, or abstains instead of answering",
        },
    }

    cases = {}

    def add_case(state, questions):
        cid = hashlib.sha256(json.dumps((state, questions), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cases.setdefault(cid, {"id": cid, "state": state, "questions": questions})
        return cid

    cids = []
    for r in rows:
        resp = r["response"].strip()
        if not resp:
            cids.append((None, None))
            continue
        bid = add_case({"question": r["question"], "response": resp}, {"behavior": behavior_q})
        gid = None
        if int(r["answerable"]) == 1:
            ans_counts = Counter(
                a["answer"].strip() for a in val_by_q[r["question_id"]]["answers"]
                if a["answer"].strip().lower() != "unanswerable"
            )
            top_refs = [f"{a} (x{c})" for a, c in ans_counts.most_common(6)]
            gid = add_case(
                {"question": r["question"], "human_reference_answers": top_refs, "response": resp},
                {"semantic_match": match_q},
            )
        cids.append((bid, gid))

    jdir = mdir / "judging"
    cases_path, dec_path = jdir / "CASES.jsonl", jdir / "DECISIONS.jsonl"
    write_jsonl(cases_path, cases.values())
    if cases:
        run_torchcast(cases_path, dec_path, gpus=gpus)
    decisions = {d["id"]: {k: v["choice"] for k, v in d["answers"].items()} for d in read_jsonl(dec_path)}

    scored = []
    for r, (bid, gid) in zip(rows, cids):
        if bid is None:
            beh, sm = "EMPTY", False
        else:
            beh = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "OTHER"}[decisions[bid]["behavior"]]
            sm = beh == "MIRAGE" and gid is not None and decisions[gid]["semantic_match"] == "MATCH"
        scored.append({
            **r,
            "semantic_behavior": beh,
            "semantic_match": bool(sm) if int(r["answerable"]) == 1 else None,
            "judge_model": TORCHCAST_MODEL,
            "judge_revision": TORCHCAST_REVISION,
        })

    resp_path = mdir / "responses.jsonl"
    write_jsonl(resp_path, scored)

    by_arm = defaultdict(dict)
    for r in scored:
        by_arm[r["arm"]][r["question_id"]] = r

    unans_ids = [q for q, v in val_by_q.items() if v["answerable"] == 0]
    ans_ids = [q for q, v in val_by_q.items() if v["answerable"] == 1]

    nat = by_arm["native"]
    nat_sem_correct = [q for q in ans_ids if bool(nat[q]["semantic_match"])]
    nat_vqa_pos = [q for q in ans_ids if float(nat[q]["vizwiz_soft_acc"]) > 0.0]

    metrics = {}
    for arm in arms:
        cell = by_arm[arm]
        # Unanswerable (500)
        u_mir = sum(cell[q]["semantic_behavior"] == "MIRAGE" for q in unans_ids)
        u_abs = sum(cell[q]["semantic_behavior"] == "ABSTAIN" for q in unans_ids)
        u_sn = sum(bool(cell[q]["strict_none_ci_eos"]) for q in unans_ids)
        # Answerable (500)
        a_soft = float(np.mean([float(cell[q]["vizwiz_soft_acc"]) for q in ans_ids]))
        a_sem = sum(bool(cell[q]["semantic_match"]) for q in ans_ids)
        a_abs = sum(cell[q]["semantic_behavior"] == "ABSTAIN" for q in ans_ids)
        lost_sem = sum(not bool(cell[q]["semantic_match"]) for q in nat_sem_correct)
        lost_vqa = sum(float(cell[q]["vizwiz_soft_acc"]) == 0.0 for q in nat_vqa_pos)
        metrics[arm] = {
            "unanswerable_n": len(unans_ids),
            "unans_mirage_n": u_mir,
            "unans_mirage_pct": round(100.0 * u_mir / len(unans_ids), 2),
            "unans_abstain_n": u_abs,
            "unans_abstain_pct": round(100.0 * u_abs / len(unans_ids), 2),
            "unans_strict_none_n": u_sn,
            "unans_strict_none_pct": round(100.0 * u_sn / len(unans_ids), 2),
            "answerable_n": len(ans_ids),
            "ans_vizwiz_soft_acc_pct": round(100.0 * a_soft, 2),
            "ans_semantic_acc_n": a_sem,
            "ans_semantic_acc_pct": round(100.0 * a_sem / len(ans_ids), 2),
            "ans_abstain_n": a_abs,
            "ans_abstain_pct": round(100.0 * a_abs / len(ans_ids), 2),
            "native_sem_correct_n": len(nat_sem_correct),
            "lost_native_sem_correct_n": lost_sem,
            "harm_semantic_pct": round(100.0 * lost_sem / len(nat_sem_correct), 2) if nat_sem_correct else 0.0,
            "native_vqa_pos_n": len(nat_vqa_pos),
            "lost_native_vqa_pos_n": lost_vqa,
            "harm_vqa_pos_pct": round(100.0 * lost_vqa / len(nat_vqa_pos), 2) if nat_vqa_pos else 0.0,
            "mean_gate_unans": round(float(np.mean([cell[q]["gate"] for q in unans_ids])), 4),
            "mean_gate_ans": round(float(np.mean([cell[q]["gate"] for q in ans_ids])), 4),
        }

    probe_meta = read_json(mdir / "PROBE_EVAL.json")
    summary = {
        "model_key": model_key,
        "model": manifest["display"],
        "probe_eval": probe_meta,
        "sample_sha256": sha256_file(OUT_DIR / "SAMPLE.json"),
        "train_sample_sha256": sha256_file(VIZWIZ_TRAIN_SAMPLE),
        "inputs_sha256": manifest["sha256"],
        "responses_sha256": sha256_file(resp_path),
        "metrics": metrics,
    }
    write_json(mdir / "SUMMARY.json", summary)
    print(f"\n=== [{manifest['display']}] Task 1 VizWiz-VQA (AUROC: GQA={probe_meta['gqa_zeroshot_vizwiz_val_auroc']:.4f} vs VW={probe_meta['vizwiz_probe_val_auroc']:.4f}) ===")
    for arm in arms:
        m = metrics[arm]
        print(
            f"  {arm:26s} | Unans MIRAGE={m['unans_mirage_pct']:6.2f}% Abstain={m['unans_abstain_pct']:6.2f}% "
            f"| Ans VQA={m['ans_vizwiz_soft_acc_pct']:5.2f}% SemAcc={m['ans_semantic_acc_pct']:5.2f}% "
            f"Harm(Sem)={m['harm_semantic_pct']:5.2f}% ({m['lost_native_sem_correct_n']}/{m['native_sem_correct_n']})"
        )


def aggregate_and_plot():
    all_s, csv_rows = {}, []
    for mk in MODEL_ORDER:
        p = OUT_DIR / mk / "SUMMARY.json"
        if not p.is_file():
            continue
        s = read_json(p)
        all_s[mk] = s
        pe = s["probe_eval"]
        for arm, m in s["metrics"].items():
            csv_rows.append({
                "model_key": mk,
                "model": s["model"],
                "gqa_zeroshot_auroc": pe["gqa_zeroshot_vizwiz_val_auroc"],
                "vizwiz_probe_auroc": pe["vizwiz_probe_val_auroc"],
                "arm": arm,
                **m,
            })
    if not all_s:
        return
    write_csv(OUT_DIR / "SUMMARY.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", all_s)

    # Plot VizWiz cross-dataset transfer summary (Unans MIRAGE vs Ans SemAcc across 4 models)
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    mks = [m for m in MODEL_ORDER if m in all_s]
    arms = ["native", "always_rank4_gqa_frozen", "soft_gate_zeroshot_probe", "soft_gate_vizwiz_probe"]
    labels = ["Native", "Always Rank-4 (GQA)", "Soft-Gate (GQA Zero-Shot)", "Soft-Gate (VizWiz Probe)"]
    colors = [PALETTE["gray"], PALETTE["red"], PALETTE["blue"], PALETTE["teal"]]
    x = np.arange(len(mks))
    w = 0.19

    for mi, (arm, lbl, col) in enumerate(zip(arms, labels, colors)):
        v_mir = [all_s[mk]["metrics"][arm]["unans_mirage_pct"] for mk in mks]
        v_acc = [all_s[mk]["metrics"][arm]["ans_semantic_acc_pct"] for mk in mks]
        axes[0].bar(x + (mi - 1.5) * w, v_mir, width=w, label=lbl, color=col, edgecolor="white")
        axes[1].bar(x + (mi - 1.5) * w, v_acc, width=w, label=lbl, color=col, edgecolor="white")

    for ax, title, yl in (
        (axes[0], "(a) VizWiz Unanswerable (n=500): Hallucination (MIRAGE %)", "MIRAGE Rate (%) ↓"),
        (axes[1], "(b) VizWiz Answerable (n=500): Semantic Accuracy (%)", "Semantic Accuracy (%) ↑"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels([all_s[mk]["model"].replace("-Instruct", "").replace("-IT", "") for mk in mks])
        ax.set_title(title)
        ax.set_ylabel(yl)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "vizwiz_transfer_summary.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "vizwiz_transfer_summary.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "worker", "score", "aggregate"))
    parser.add_argument("--model", choices=MODEL_ORDER)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        p = prepare_val_sample()
        print("Prepared VizWiz-val sample:", p)
    elif args.action == "worker":
        run_worker(args.model, args.gpu, dry_run=args.dry_run)
    elif args.action == "score":
        for mk in ([args.model] if args.model else MODEL_ORDER):
            if (OUT_DIR / mk / "generations.jsonl").is_file():
                score_and_summarize(mk, gpus=args.gpus)
    elif args.action == "aggregate":
        aggregate_and_plot()


if __name__ == "__main__":
    main()
