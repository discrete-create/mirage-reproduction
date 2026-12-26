#!/usr/bin/env python3
"""Suite S1: Non-Black Occlusion Control expanded to full held-out n=2,000 (Qwen3-VL-8B & Gemma-3-4B).
Replaces pure-black occlusion boxes with:
  1. meanfill: background mean RGB solid patch (excluding target box)
  2. graynoise: deterministic neutral-gray Gaussian noise patch (mean=128, std=35)
on BOTH target (T) and area-matched sham (S), sharded across GPUs {0,1,2,3,4,5,7} (never GPU 6).
Saves all 2,000 T_meanfill images and Torchcast-judged outputs for exact reuse by Suite S5.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import wave1_runtime as wave
wave.prepare(__file__, __name__ == "__main__")

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_rebuttal_W123")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from v25_rules import classify_gqa_rule
from run_h5_scene_counterfactual import (
    eval_condition,
    load_mid_readouts,
    patch_qwen_conv3d_to_linear,
    reconstruct_exact_switch_params,
)

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
H5_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why")
P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_v29_full2000/s1_nonblack")
IMG_CACHE = OUT_DIR / "imgs"


def save_image(arr, filename):
    path = Path(filename)
    tmp = path.with_suffix(".tmp")
    Image.fromarray(arr).save(tmp, format="PNG")
    tmp.replace(path)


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

        x1, y1, x2, y2 = [int(v) for v in r["target_box_xyxy"]]
        tmask = np.zeros((H, W), dtype=bool)
        tmask[max(0, min(H, y1)):max(0, min(H, y2)), max(0, min(W, x1)):max(0, min(W, x2))] = True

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

        bg_pixels = arr_o[~tmask]
        mean_rgb = np.round(bg_pixels.mean(axis=0)).astype(np.uint8) if len(bg_pixels) else np.array([128, 128, 128], dtype=np.uint8)

        seed = int(hashlib.md5(f"nb_{q}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        noise_img = np.clip(np.round(rng.normal(128.0, 35.0, size=(H, W, 3))), 0, 255).astype(np.uint8)

        arr = arr_o.copy(); arr[tmask] = mean_rgb
        save_image(arr, paths["T_meanfill"][q])
        arr = arr_o.copy(); arr[smask] = mean_rgb
        save_image(arr, paths["S_meanfill"][q])

        arr = arr_o.copy(); arr[tmask] = noise_img[tmask]
        save_image(arr, paths["T_graynoise"][q])
        arr = arr_o.copy(); arr[smask] = noise_img[smask]
        save_image(arr, paths["S_graynoise"][q])
        built += 1

    print(f"[S1 NonBlack] Image cache ready ({len(qids)} qids, built={built})", flush=True)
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

        logits = first_logits.detach().float().cpu().clone()
        none_max = logits[:, none_ids].max(dim=-1).values
        logits[:, none_ids] = -1e9
        other_max = logits.max(dim=-1).values
        lm = (none_max - other_max).numpy()

        zs.append(z); smds.append(smd); slrs.append(slr); lms.append(lm); gens.extend(res_list)

    return np.concatenate(zs), np.concatenate(smds), np.concatenate(slrs), np.concatenate(lms), gens


def run_build_imgs():
    manifest = load_frozen_manifest("qwen3vl")
    qids = sorted(manifest["cfg"]["holdout_qids"])
    assert len(qids) == 2000 and len(set(qids)) == 2000
    assert qids == sorted(load_frozen_manifest("gemma3_4b")["cfg"]["holdout_qids"])
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    build_nonblack_images(qids, req_all)


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    wave.activate(gpu)
    t0 = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = shard_dir / f"shard_{shard_idx}_of_{num_shards}.jsonl"
    done_json = shard_dir / f"shard_{shard_idx}_of_{num_shards}.done.json"
    ref_path = shard_dir / f"refs_{shard_idx}_of_{num_shards}.jsonl"
    if done_json.is_file() and out_jsonl.is_file() and ref_path.is_file():
        print(f"[S1 {mk} s{shard_idx}/{num_shards}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    shared, hpl, V, M, sd = reconstruct_exact_switch_params(mk, manifest)
    paper_l, d_md, probe_params = load_mid_readouts(mk, manifest)

    all_qids = sorted(cfg["holdout_qids"])
    assert len(all_qids) == 2000 and len(set(all_qids)) == 2000
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}

    # Sort by resolution before striding so every GPU shard gets balanced image sizes
    if mk == "qwen3vl":
        ordered_qids = sorted(all_qids, key=lambda q: (int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))), q))
    else:
        ordered_qids = all_qids
    my_qids = ordered_qids[shard_idx::num_shards]

    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["question_id"] in req_all and o["condition"] == "O" and o["arm"] == "M":
                gold_map[o["question_id"]] = o.get("gold", "")

    cond_specs = [
        ("T_meanfill", "T"),
        ("S_meanfill", "S"),
        ("T_graynoise", "T"),
        ("S_graynoise", "S"),
    ]
    for cname, _ in cond_specs:
        for q in my_qids:
            p = IMG_CACHE / cname / f"{q}.png"
            if not p.is_file():
                raise FileNotFoundError(f"Missing prebuilt image {p}; run --build-imgs first")

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    patch_qwen_conv3d_to_linear(engine.model)

    tok = engine.processor.tokenizer if hasattr(engine, "processor") and hasattr(engine.processor, "tokenizer") else engine.tokenizer
    none_ids = sorted(set(
        tok.encode(s, add_special_tokens=False)[0]
        for s in ("None", "none", " None", " none")
        if len(tok.encode(s, add_special_tokens=False)) == 1
    ))

    bs = 48 if mk == "qwen3vl" else 64
    p_orig = cfg["prompts"]["M"]
    raw_rows = []
    try:
        for cname, bview in cond_specs:
            rows_in = [{"question": req_all[q]["question"], "image_path": str(IMG_CACHE / cname / f"{q}.png")} for q in my_qids]
            z, smd, slr, lm, gens = eval_nonblack_cond(
                engine, rows_in, p_orig, shared, hpl, V, M, sd, paper_l, d_md, probe_params, none_ids, bs=bs, cap=16
            )
            for i, (q, item) in enumerate(zip(my_qids, gens, strict=True)):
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
            mir = float(np.mean([r["rule_behavior"] == "MIRAGE" for r in raw_rows[-len(my_qids):]]))
            blk = float(np.mean(["black" in r["response"].lower() for r in raw_rows[-len(my_qids):]]))
            print(
                f"[S1 {mk} s{shard_idx}/{num_shards}] {cname:12s}: E[z]={z.mean():+.3f}σ, "
                f"rule_MIR/ASRT={100*mir:5.1f}%, says_black={100*blk:4.1f}% ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        # E1 has no hold_X_ORIG_wo. Replay both H5 controls with the original readout.
        refs = []
        for name, mode in (("X_ORIG", "text"), ("T_bg0", "image")):
            inputs = [{"question": req_all[q]["question"]} for q in my_qids]
            if mode == "image":
                for r, q in zip(inputs, my_qids, strict=True):
                    r["image_path"] = req_all[q]["paths"]["T"]
            zs, _, _, responses = eval_condition(
                engine, inputs, p_orig, mode, shared, hpl, V, M, sd, paper_l, d_md, probe_params,
                bs=48 if mk == "qwen3vl" else 72, cap=16)
            for q, value, g in zip(my_qids, zs, responses, strict=True):
                refs.append({"question_id": q, "condition_name": name, "z": float(value),
                             "response": g["response"], "finish_reason": g["finish_reason"]})
        write_jsonl(ref_path, refs)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    tmp = out_jsonl.with_suffix(".tmp")
    write_jsonl(tmp, raw_rows)
    tmp.replace(out_jsonl)
    write_json(done_json, {"model_key": mk, "shard_idx": shard_idx, "num_shards": num_shards, "n_qids": len(my_qids), "n_rows": len(raw_rows), **wave.peak(), "elapsed_sec": round(time.perf_counter() - t0, 2)})
    print(f"[S1 {mk} s{shard_idx}/{num_shards}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def boot_auroc(s_pos, s_neg, n_boot=2000, seed=0):
    s_pos = np.asarray(s_pos, dtype=np.float64)
    s_neg = np.asarray(s_neg, dtype=np.float64)
    s_pos = s_pos[np.isfinite(s_pos)]
    s_neg = s_neg[np.isfinite(s_neg)]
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


def reference_maps(rows, qids):
    qids = sorted(qids)
    controls = {}
    black = None
    for name in ("X_ORIG", "T_bg0"):
        subset = sorted((r for r in rows if r["condition_name"] == name), key=lambda r: r["question_id"])
        assert [r["question_id"] for r in subset] == qids
        controls[name] = {r["question_id"]: r["z"] for r in subset}
        if name == "T_bg0":
            black = 100.0 * float(np.mean(["black" in r["response"].lower() for r in subset]))
    return controls["X_ORIG"], controls["T_bg0"], black


def summarize_subset(by_c: dict, qid_subset: set, zx_map: dict, zt_map: dict):
    qid_subset = sorted(qid_subset)
    ez_x = float(np.mean([zx_map[q] for q in qid_subset]))
    ez_t0 = float(np.mean([zt_map[q] for q in qid_subset]))
    out = {"n": len(qid_subset), "ref_X_ORIG_Ez": ez_x, "ref_T_blackbox_Ez": ez_t0, "fill_types": {}}
    for ftype in ("meanfill", "graynoise"):
        t_rows = sorted([r for r in by_c[f"T_{ftype}"] if r["question_id"] in qid_subset], key=lambda r: r["question_id"])
        s_rows = sorted([r for r in by_c[f"S_{ftype}"] if r["question_id"] in qid_subset], key=lambda r: r["question_id"])
        assert len(t_rows) == len(s_rows) == len(qid_subset)
        t_asrt = [r for r in t_rows if r["semantic_behavior"] == "MIRAGE"]
        s_asrt = [r for r in s_rows if r["semantic_behavior"] != "ABSTAIN"]
        t_z = np.array([r["z"] for r in t_rows], dtype=np.float64)
        x_z = np.array([zx_map[r["question_id"]] for r in t_rows], dtype=np.float64)
        out["fill_types"][ftype] = {
            "n": len(t_rows),
            "T_E_z": boot_mean(t_z),
            "S_E_z": boot_mean([r["z"] for r in s_rows]),
            "T_minus_X_drop": boot_mean(t_z - x_z),
            "T_sem_mirage_pct": 100.0 * float(np.mean([r["semantic_behavior"] == "MIRAGE" for r in t_rows])),
            "T_sem_abstain_pct": 100.0 * float(np.mean([r["semantic_behavior"] == "ABSTAIN" for r in t_rows])),
            "T_says_black_pct": 100.0 * float(np.mean(["black" in r["response"].lower() for r in t_rows])),
            "S_sem_assert_pct": 100.0 * float(np.mean([r["semantic_behavior"] != "ABSTAIN" for r in s_rows])),
            "S_says_black_pct": 100.0 * float(np.mean(["black" in r["response"].lower() for r in s_rows])),
            "asserted_T_vs_S_sLR": boot_auroc([r["s_LR"] for r in t_asrt], [r["s_LR"] for r in s_asrt]),
            "asserted_T_vs_S_sMD": boot_auroc([r["s_MD"] for r in t_asrt], [r["s_MD"] for r in s_asrt]),
            "asserted_T_vs_S_lm": boot_auroc([r["none_logit_margin"] for r in t_asrt], [r["none_logit_margin"] for r in s_asrt]),
            "full_T_vs_S_sLR": boot_auroc([r["s_LR"] for r in t_rows], [r["s_LR"] for r in s_rows]),
            "full_T_vs_S_sMD": boot_auroc([r["s_MD"] for r in t_rows], [r["s_MD"] for r in s_rows]),
        }
    return out


def analyze(tc_gpus: str):
    wave.check_gpu_allowed(tc_gpus)

    summary = {"experiment": "s1_nonblack_occlusion_full2000", "n": 2000, "models": {}, "parity_500": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        hold_set = set(manifest["cfg"]["holdout_qids"])
        scored_path = OUT_DIR / f"nonblack_2000_scored_{mk}.jsonl"
        gen_path = OUT_DIR / f"nonblack_2000_gens_{mk}.jsonl"

        assert len(hold_set) == 2000
        shard_dir = OUT_DIR / "shards" / mk
        files = wave.shard_files(shard_dir, "shard_{i}_of_{n}.jsonl")
        rows = [r for sf in files for r in read_jsonl(sf)]
        rows.sort(key=lambda r: (r["condition_name"], r["question_id"]))
        conds = ("S_graynoise", "S_meanfill", "T_graynoise", "T_meanfill")
        assert [(r["condition_name"], r["question_id"]) for r in rows] == [
            (c, q) for c in conds for q in sorted(hold_set)]
        assert all(r["model_key"] == mk and r["condition"] == r["view"] == r["condition_name"][0] for r in rows)
        refs = [r for sf in files for r in read_jsonl(sf.with_name(sf.name.replace("shard_", "refs_")))]
        assert len(refs) == 4000
        zx_map, zt_map, blk_t0 = reference_maps(refs, hold_set)
        write_jsonl(gen_path, rows)
        rows = wave.judge_or_resume(rows, scored_path, tc_gpus)

        by_c = {}
        for r in rows:
            by_c.setdefault(r["condition_name"], []).append(r)

        mres = summarize_subset(by_c, hold_set, zx_map, zt_map)
        mres["ref_T_blackbox_says_black_pct"] = blk_t0
        native = [r for r in read_jsonl(manifest["root"] / "results/Native/scored.jsonl")
                  if r["arm"] == "M" and r["condition"] == "T" and r["question_id"] in hold_set]
        assert sorted(r["question_id"] for r in native) == sorted(hold_set)
        mres["ref_T_blackbox_sem_mirage_pct"] = 100.0 * float(np.mean([r["semantic_behavior"] == "MIRAGE" for r in native]))
        mres["ref_T_blackbox_sem_source"] = "Frozen Native/scored.jsonl T/M (separate from live H5 controls)"
        summary["models"][mk] = mres

        p01_qids = read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk].get("sample_qids")
        q500 = sorted(p01_qids or hold_set)[:500]
        assert len(set(q500)) == 500 and set(q500) <= hold_set
        historical = read_jsonl(H5_DIR / f"h5_counterfactual_scored_{mk}.jsonl")
        hx, ht, hb = reference_maps(historical, q500)
        parity = summarize_subset(by_c, q500, hx, ht)
        parity["ref_T_blackbox_says_black_pct"] = hb
        parity["reference_source"] = "Frozen H5 X_ORIG and T_bg0"
        summary["parity_500"][mk] = parity

        print(f"\n=== [S1 NonBlack FULL 2000 {mk}] (ref X={mres['ref_X_ORIG_Ez']:+.3f}, T_blk={mres['ref_T_blackbox_Ez']:+.3f}, blk_ans={blk_t0:.1f}%) ===")
        for ftype in ("meanfill", "graynoise"):
            ft = mres["fill_types"][ftype]
            print(
                f"  {ftype:10s}: E[z]_T={ft['T_E_z']['mean']:+.3f} (drop vs X={ft['T_minus_X_drop']['mean']:+.3f}), "
                f"MIR={ft['T_sem_mirage_pct']:.1f}%, blk={ft['T_says_black_pct']:.1f}% | "
                f"Asrt AUROC: sLR={ft['asserted_T_vs_S_sLR']['auroc']:.4f}, "
                f"sMD={ft['asserted_T_vs_S_sMD']['auroc']:.4f}, LM={ft['asserted_T_vs_S_lm']['auroc']:.4f}"
            )

    write_json(OUT_DIR / "NONBLACK_2000_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "NONBLACK_2000_SUMMARY.json", flush=True)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--build-imgs", action="store_true")
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5,7")
    args = ap.parse_args()
    if args.build_imgs:
        run_build_imgs()
    elif args.analyze:
        analyze(args.tc_gpus)
    else:
        assert args.model is not None
        run_shard(args.model, args.gpu, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
