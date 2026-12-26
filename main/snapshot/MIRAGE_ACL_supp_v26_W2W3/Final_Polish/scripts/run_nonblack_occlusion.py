#!/usr/bin/env python3
"""Non-Black Occlusion Control Experiment (n=500, Qwen3-VL-8B & Gemma-3-4B).
Replaces the pure-black occlusion box with two non-black alternatives on BOTH target (T) and area-matched sham (S):
  1. meanfill: background mean RGB solid patch (zero black-box pixel artifact)
  2. graynoise: deterministic neutral-gray Gaussian noise patch (mean=128, std=35, clipped [0,255])
Captures mid-layer s_LR / s_MD, switch coordinate z(x) in H_T cap H_X, output none_logit_margin, and greedy answers
(scored by Torchcast Decision 4B). Proves H1 & H5 are NOT driven by black-box -> 'black' artifact.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25_P0/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from v25_rules import classify_gqa_rule
from run_h5_scene_counterfactual import (
    load_mid_readouts,
    patch_qwen_conv3d_to_linear,
    reconstruct_exact_switch_params,
)

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Final_Polish/results/nonblack_occlusion")
IMG_CACHE = OUT_DIR / "imgs"


def build_nonblack_images(qids: list, req_all: dict):
    IMG_CACHE.mkdir(parents=True, exist_ok=True)
    conds = ["T_meanfill", "S_meanfill", "T_graynoise", "S_graynoise"]
    for c in conds:
        (IMG_CACHE / c).mkdir(exist_ok=True)

    paths = {c: {} for c in conds}
    built = 0
    for q in qids:
        r = req_all[q]
        for c in conds:
            paths[c][q] = str(IMG_CACHE / c / f"{q}.png")
        if all(Path(paths[c][q]).is_file() for c in conds):
            continue

        with Image.open(r["paths"]["O"]) as im_o:
            im_o = im_o.convert("RGB")
            W, H = im_o.size
            arr_o = np.array(im_o, dtype=np.uint8)

        # Target mask
        x1, y1, x2, y2 = [int(v) for v in r["target_box_xyxy"]]
        tmask = np.zeros((H, W), dtype=bool)
        tmask[max(0, min(H, y1)):max(0, min(H, y2)), max(0, min(W, x1)):max(0, min(W, x2))] = True

        # Sham mask: prefer sham_geometry rectangles if valid, else exact pixel diff between S and O
        smask = np.zeros((H, W), dtype=bool)
        s_rects = (r.get("sham_geometry") or {}).get("rectangles_xyxy")
        if s_rects:
            for rx1, ry1, rx2, ry2 in s_rects:
                smask[max(0, min(H, int(ry1))):max(0, min(H, int(ry2))), max(0, min(W, int(rx1))):max(0, min(W, int(rx2)))] = True
        elif r.get("sham_box_xyxy") is not None:
            rx1, ry1, rx2, ry2 = [int(v) for v in r["sham_box_xyxy"]]
            smask[max(0, min(H, ry1)):max(0, min(H, ry2)), max(0, min(W, rx1)):max(0, min(W, rx2))] = True
        else:
            with Image.open(r["paths"]["S"]) as im_s:
                arr_s = np.array(im_s.convert("RGB"), dtype=np.uint8)
            smask = np.all(arr_s == 0, axis=-1) & (np.abs(arr_s.astype(int) - arr_o.astype(int)).sum(axis=-1) > 10)
            if smask.sum() == 0:
                smask = np.all(arr_s == 0, axis=-1)

        # Compute image background mean RGB (excluding target box)
        bg_pixels = arr_o[~tmask]
        mean_rgb = np.round(bg_pixels.mean(axis=0)).astype(np.uint8) if len(bg_pixels) else np.array([128, 128, 128], dtype=np.uint8)

        # Deterministic neutral-gray Gaussian noise field (mean=128, std=35)
        seed = int(hashlib.md5(f"nb_{q}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        noise_img = np.clip(np.round(rng.normal(128.0, 35.0, size=(H, W, 3))), 0, 255).astype(np.uint8)

        # 1. T_meanfill & S_meanfill
        arr = arr_o.copy(); arr[tmask] = mean_rgb
        Image.fromarray(arr).save(paths["T_meanfill"][q])
        arr = arr_o.copy(); arr[smask] = mean_rgb
        Image.fromarray(arr).save(paths["S_meanfill"][q])

        # 2. T_graynoise & S_graynoise
        arr = arr_o.copy(); arr[tmask] = noise_img[tmask]
        Image.fromarray(arr).save(paths["T_graynoise"][q])
        arr = arr_o.copy(); arr[smask] = noise_img[smask]
        Image.fromarray(arr).save(paths["S_graynoise"][q])
        built += 1

    print(f"[NonBlack] Image cache ready ({len(qids)} qids, built={built})", flush=True)
    return paths


def eval_nonblack_cond(engine, rows_in, prompt_dict, shared, hpl, V, M, sd, paper_l, d_md, probe_params, none_ids, bs=48, cap=16):
    V_t = torch.from_numpy(V)
    M_t = torch.from_numpy(M)
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]
    p_mu, p_sd, p_w, p_b = probe_params

    zs, smds, slrs, lms, gens = [], [], [], [], []
    for st in range(0, len(rows_in), bs):
        sub = rows_in[st : st + bs]
        enc = engine.encode(sub, prompt_dict, "image")
        mask = enc["attention_mask"].bool()
        pos = torch.arange(mask.shape[1], device=mask.device)
        last = torch.where(mask, pos, -1).amax(dim=1)
        bidx = torch.arange(mask.shape[0], device=mask.device)

        h_box = {}
        def cap_hook(_m, _a, out_t):
            if "h" in h_box:
                return
            t = out_t[0] if isinstance(out_t, tuple) else out_t
            if t.shape[1] == mask.shape[1]:
                h_box["h"] = t[bidx.to(t.device), last.to(t.device), :].detach().float().cpu().numpy()

        handle = engine.layers[paper_l].register_forward_hook(cap_hook)
        try:
            with torch.inference_mode():
                res_list, wo_states, first_logits, _ = engine.generate(enc, capture=True, cap=cap, audit=True, measure=False)
        finally:
            handle.remove()

        sh = wo_states[:, layers_sh, cols_sh, :].detach().float().cpu()
        z = (torch.einsum("bkd,kd->b", sh - M_t[None], V_t) / (sd + 1e-12)).numpy()
        h_np = h_box["h"]
        smd = h_np @ d_md
        slr = ((h_np - p_mu) / p_sd) @ p_w + p_b

        # Compute exact none_logit_margin from first-token logits (3rd return value when audit=True)
        logits = first_logits.detach().float().cpu()
        none_max = logits[:, none_ids].max(dim=-1).values
        logits_masked = logits.clone()
        logits_masked[:, none_ids] = -1e9
        other_max = logits_masked.max(dim=-1).values
        lm = (none_max - other_max).numpy()

        zs.append(z); smds.append(smd); slrs.append(slr); lms.append(lm); gens.extend(res_list)

    return np.concatenate(zs), np.concatenate(smds), np.concatenate(slrs), np.concatenate(lms), gens


def run_model(mk: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("MIRAGE_MATTR_ALLOCATOR_BYTES", str(85 * 1024**3))
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    shared, hpl, V, M, sd = reconstruct_exact_switch_params(mk, manifest)
    paper_l, d_md, probe_params = load_mid_readouts(mk, manifest)

    p01_qids = read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk].get("sample_qids")
    qids = sorted(p01_qids if p01_qids else sorted(cfg["holdout_qids"])[:500])[:500]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}

    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["question_id"] in req_all and o["condition"] == "O" and o["arm"] == "M":
                gold_map[o["question_id"]] = o.get("gold", "")

    img_paths = build_nonblack_images(qids, req_all)

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    patch_qwen_conv3d_to_linear(engine.model)

    # None token IDs for none_logit_margin
    tok = engine.processor.tokenizer if hasattr(engine, "processor") and hasattr(engine.processor, "tokenizer") else engine.tokenizer
    none_ids = sorted(set(
        tok.encode(s, add_special_tokens=False)[0]
        for s in ("None", "none", " None", " none")
        if len(tok.encode(s, add_special_tokens=False)) == 1
    ))

    bs = 48 if mk == "qwen3vl" else 64
    p_orig = cfg["prompts"]["M"]
    if mk == "qwen3vl":
        qids = sorted(qids, key=lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))))

    cond_specs = [
        ("T_meanfill", "T"),
        ("S_meanfill", "S"),
        ("T_graynoise", "T"),
        ("S_graynoise", "S"),
    ]

    raw_rows = []
    for cname, bview in cond_specs:
        rows_in = [{"question": req_all[q]["question"], "image_path": img_paths[cname][q]} for q in qids]
        z, smd, slr, lm, gens = eval_nonblack_cond(
            engine, rows_in, p_orig, shared, hpl, V, M, sd, paper_l, d_md, probe_params, none_ids, bs=bs, cap=16
        )
        for i, (q, item) in enumerate(zip(qids, gens)):
            prop = req_all[q]["property"]
            gold = gold_map.get(q, "")
            rc = classify_gqa_rule(item["response"], item["finish_reason"], prop, gold)
            raw_rows.append({
                "model_key": mk,
                "question_id": q,
                "condition_name": cname,
                "condition": bview,
                "view": bview,
                "property": prop,
                "question": req_all[q]["question"],
                "gold": gold,
                "response": item["response"],
                "finish_reason": item["finish_reason"],
                "rule_behavior": rc["rule_behavior"],
                "rule_correct": bool(rc.get("exact_or_synonym_correct", False)),
                "z": float(z[i]),
                "s_MD": float(smd[i]),
                "s_LR": float(slr[i]),
                "none_logit_margin": float(lm[i]),
            })
        mir = float(np.mean([r["rule_behavior"] == "MIRAGE" for r in raw_rows[-len(qids):]]))
        blk = float(np.mean(["black" in r["response"].lower() for r in raw_rows[-len(qids):]]))
        print(
            f"[NonBlack {mk}] {cname:12s}: E[z]={z.mean():+.3f}σ, rule_MIR/ASRT={100*mir:5.1f}%, "
            f"says_black={100*blk:4.1f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    write_jsonl(OUT_DIR / f"nonblack_gens_{mk}.jsonl", raw_rows)
    print(f"[NonBlack {mk}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def boot_auroc(s_pos, s_neg, n_boot=2000, seed=0):
    s_pos = np.asarray(s_pos, dtype=np.float64)
    s_neg = np.asarray(s_neg, dtype=np.float64)
    valid_p = np.isfinite(s_pos); valid_n = np.isfinite(s_neg)
    s_pos, s_neg = s_pos[valid_p], s_neg[valid_n]
    y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    obs = float(roc_auc_score(y, np.concatenate([s_pos, s_neg])))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        ip = rng.integers(0, len(s_pos), size=len(s_pos))
        ineg = rng.integers(0, len(s_neg), size=len(s_neg))
        vals.append(float(roc_auc_score(y, np.concatenate([s_pos[ip], s_neg[ineg]]))))
    return {"auroc": obs, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n_pos": int(len(s_pos)), "n_neg": int(len(s_neg))}


def boot_mean(x, n_boot=2000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    ms = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]}


def analyze(tc_gpus: str):
    sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
    from tc_judge_helper import score_rows_with_torchcast

    summary = {"experiment": "nonblack_occlusion_control", "models": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        gen_path = OUT_DIR / f"nonblack_gens_{mk}.jsonl"
        scored_path = OUT_DIR / f"nonblack_scored_{mk}.jsonl"
        if scored_path.is_file():
            rows = read_jsonl(scored_path)
        else:
            rows = read_jsonl(gen_path)
            score_rows_with_torchcast(rows, OUT_DIR / "judging" / mk, gpus=tc_gpus, default_condition="T")
            write_jsonl(scored_path, rows)

        # Load H5 X_ORIG and T_bg0 reference on exact same 500 qids
        h5_rows = read_jsonl(Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why") / f"h5_counterfactual_scored_{mk}.jsonl")
        h5_x = [r for r in h5_rows if r["condition_name"] == "X_ORIG"]
        h5_t0 = [r for r in h5_rows if r["condition_name"] == "T_bg0"]
        ez_x = float(np.mean([r["z"] for r in h5_x]))
        ez_t0 = float(np.mean([r["z"] for r in h5_t0]))
        blk_t0 = 100.0 * float(np.mean(["black" in r["response"].lower() for r in h5_t0]))

        by_c = {}
        for r in rows:
            by_c.setdefault(r["condition_name"], []).append(r)

        mres = {"ref_X_ORIG_Ez": ez_x, "ref_T_blackbox_Ez": ez_t0, "ref_T_blackbox_says_black_pct": blk_t0, "fill_types": {}}
        print(f"\n=== [NonBlack Summary {mk}] (ref X={ez_x:+.3f}, T_black={ez_t0:+.3f}, black_ans={blk_t0:.1f}%) ===")
        for ftype in ("meanfill", "graynoise"):
            t_rows = by_c[f"T_{ftype}"]
            s_rows = by_c[f"S_{ftype}"]
            t_asrt = [r for r in t_rows if r["semantic_behavior"] == "MIRAGE"]
            s_asrt = [r for r in s_rows if r["semantic_behavior"] != "ABSTAIN"]

            ft_res = {
                "n": len(t_rows),
                "T_E_z": boot_mean([r["z"] for r in t_rows]),
                "S_E_z": boot_mean([r["z"] for r in s_rows]),
                "T_minus_X_drop": float(np.mean([r["z"] for r in t_rows]) - ez_x),
                "T_sem_mirage_pct": 100.0 * float(np.mean([r["semantic_behavior"] == "MIRAGE" for r in t_rows])),
                "T_sem_abstain_pct": 100.0 * float(np.mean([r["semantic_behavior"] == "ABSTAIN" for r in t_rows])),
                "T_says_black_pct": 100.0 * float(np.mean(["black" in r["response"].lower() for r in t_rows])),
                "S_sem_assert_pct": 100.0 * float(np.mean([r["semantic_behavior"] != "ABSTAIN" for r in s_rows])),
                "asserted_T_vs_S_sLR": boot_auroc([r["s_LR"] for r in t_asrt], [r["s_LR"] for r in s_asrt]),
                "asserted_T_vs_S_sMD": boot_auroc([r["s_MD"] for r in t_asrt], [r["s_MD"] for r in s_asrt]),
                "asserted_T_vs_S_lm": boot_auroc([r["none_logit_margin"] for r in t_asrt], [r["none_logit_margin"] for r in s_asrt]),
                "full_T_vs_S_sLR": boot_auroc([r["s_LR"] for r in t_rows], [r["s_LR"] for r in s_rows]),
                "full_T_vs_S_sMD": boot_auroc([r["s_MD"] for r in t_rows], [r["s_MD"] for r in s_rows]),
            }
            mres["fill_types"][ftype] = ft_res
            print(
                f"  {ftype:10s}: E[z]_T={ft_res['T_E_z']['mean']:+.3f} (drop vs X={ft_res['T_minus_X_drop']:+.3f}), "
                f"E[z]_S={ft_res['S_E_z']['mean']:+.3f}, MIRAGE={ft_res['T_sem_mirage_pct']:.1f}%, "
                f"says_black={ft_res['T_says_black_pct']:.1f}% | "
                f"Asrt AUROC: sLR={ft_res['asserted_T_vs_S_sLR']['auroc']:.3f}, "
                f"sMD={ft_res['asserted_T_vs_S_sMD']['auroc']:.3f}, "
                f"LM={ft_res['asserted_T_vs_S_lm']['auroc']:.3f}"
            )
        summary["models"][mk] = mres

    write_json(OUT_DIR / "NONBLACK_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "NONBLACK_SUMMARY.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="0,1")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.tc_gpus)
    else:
        run_model(args.model, args.gpu)


if __name__ == "__main__":
    main()
