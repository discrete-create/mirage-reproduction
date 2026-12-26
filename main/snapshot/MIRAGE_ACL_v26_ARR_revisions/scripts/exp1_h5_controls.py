#!/usr/bin/env python3
"""EXP 1 (P0-1): Missing H5 Scene-Prior Counterfactual Controls (n=500, Qwen3-VL-8B & Gemma-3-4B).
Adds:
  1. O_blur24: Intact razor-sharp target + background GaussianBlur(radius=24)
  2. O_blur64: Intact razor-sharp target + background GaussianBlur(radius=64)  [exact paired positive control for T_blur64!]
  3. T_meanfill_bg100: Non-black mean-color target fill + 100% uniform gray background [fixes Gemma black-box naming!]
  4. T_meanfill_blur64: Non-black mean-color target fill + background GaussianBlur(radius=64)
Uses the EXACT same 500 holdout qids, switch params (V, M, sd), readout params (d_md, probe),
and normalization (s_mu, s_sd, b_orig from O_bg0 + T_bg0) as H5_COUNTERFACTUAL_SUMMARY.json!
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from v25_rules import classify_gqa_rule
from run_h5_scene_counterfactual import (
    boot_diff, boot_mean, eval_condition, load_mid_readouts,
    patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params,
)

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
H5_ORIG_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why")
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v26_ARR_revisions/results/exp1_h5_controls")
IMG_DIR = OUT_DIR / "imgs"


def ensure_extra_cf_images(qids: list, req_all: dict):
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    conds = ["O_blur24", "O_blur64", "T_meanfill_bg100", "T_meanfill_blur64"]
    for c in conds:
        (IMG_DIR / c).mkdir(exist_ok=True)
    paths = {c: {} for c in conds}
    built = 0
    for q in qids:
        r = req_all[q]
        for c in conds:
            paths[c][q] = str(IMG_DIR / c / f"{q}.png")
        if all(Path(paths[c][q]).is_file() for c in conds):
            continue
        x1, y1, x2, y2 = [int(v) for v in r["target_box_xyxy"]]
        with Image.open(r["paths"]["O"]) as im_o:
            im_o = im_o.convert("RGB")
            W, H = im_o.size
            arr_o = np.array(im_o, dtype=np.uint8)
        x1c, y1c = max(0, min(W, x1)), max(0, min(H, y1))
        x2c, y2c = max(0, min(W, x2)), max(0, min(H, y2))
        tmask = np.zeros((H, W), dtype=bool)
        tmask[y1c:y2c, x1c:x2c] = True

        # Background mean RGB from original image outside target box (exact same formula as run_nonblack_occlusion.py)
        bg_pixels = arr_o[~tmask]
        mean_rgb = np.round(bg_pixels.mean(axis=0)).astype(np.uint8) if len(bg_pixels) else np.array([128, 128, 128], dtype=np.uint8)

        # 1. O_blur24 & O_blur64: intact visible target kept razor-sharp, background blurred identically to T_blur24/64!
        for sig, cname in ((24, "O_blur24"), (64, "O_blur64")):
            arr_b = np.array(im_o.filter(ImageFilter.GaussianBlur(radius=sig)), dtype=np.uint8)
            arr_b[tmask] = arr_o[tmask]
            Image.fromarray(arr_b).save(paths[cname][q])

        # 2. T_meanfill_bg100: uniform gray 128 background + original-bg mean-color target fill (zero black box!)
        arr_mb100 = np.full((H, W, 3), 128, dtype=np.uint8)
        arr_mb100[tmask] = mean_rgb
        Image.fromarray(arr_mb100).save(paths["T_meanfill_bg100"][q])

        # 3. T_meanfill_blur64: blurred background (sigma=64) + original-bg mean-color target fill
        arr_mb64 = np.array(im_o.filter(ImageFilter.GaussianBlur(radius=64)), dtype=np.uint8)
        arr_mb64[tmask] = mean_rgb
        Image.fromarray(arr_mb64).save(paths["T_meanfill_blur64"][q])
        built += 1
    if built:
        print(f"[EXP1] Built {built} image sets (4 conds each) in {IMG_DIR}", flush=True)
    return paths


def run_model(mk: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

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

    cf_paths = ensure_extra_cf_images(qids, req_all)

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    patch_qwen_conv3d_to_linear(engine.model)
    bs = 48 if mk == "qwen3vl" else 72
    p_orig = cfg["prompts"]["M"]
    if mk == "qwen3vl":
        qids = sorted(qids, key=lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))))

    cond_specs = [
        ("O_blur24", "O"),
        ("O_blur64", "O"),
        ("T_meanfill_bg100", "T"),
        ("T_meanfill_blur64", "T"),
    ]
    raw_rows = []
    try:
        for cname, base_view in cond_specs:
            rows_in = [{"question": req_all[q]["question"], "image_path": cf_paths[cname][q]} for q in qids]
            z, smd, slr, gens = eval_condition(
                engine, rows_in, p_orig, "image", shared, hpl, V, M, sd, paper_l, d_md, probe_params, bs=bs, cap=16
            )
            for i, (q, item) in enumerate(zip(qids, gens)):
                prop = req_all[q]["property"]
                gold = gold_map.get(q, "")
                rc = classify_gqa_rule(item["response"], item["finish_reason"], prop, gold)
                raw_rows.append({
                    "model_key": mk, "question_id": q, "condition_name": cname,
                    "condition": base_view, "property": prop,
                    "question": req_all[q]["question"], "gold": gold,
                    "response": item["response"], "finish_reason": item["finish_reason"],
                    "rule_behavior": rc["rule_behavior"], "rule_correct": bool(rc.get("exact_or_synonym_correct", False)),
                    "says_black": "black" in item["response"].lower(),
                    "z": float(z[i]), "s_MD": float(smd[i]), "s_LR": float(slr[i]),
                })
            abst_r = float(np.mean([r["rule_behavior"] == "ABSTAIN" for r in raw_rows[-len(qids):]]))
            blk_r = float(np.mean([r["says_black"] for r in raw_rows[-len(qids):]]))
            print(f"[EXP1 {mk}] {cname:18s}: E[z]={z.mean():+.3f}σ, s_MD={smd.mean():+.2f}, rule_ABST={100*abst_r:5.1f}%, says_black={100*blk_r:4.1f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(OUT_DIR / f"gens_{mk}.jsonl", raw_rows)
    print(f"[EXP1 {mk}] Generation DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def analyze(tc_gpus: str):
    from tc_judge_helper import score_rows_with_torchcast
    summary = {"experiment": "EXP1_H5_positive_and_nonblack_controls", "models": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        gen_path = OUT_DIR / f"gens_{mk}.jsonl"
        scored_path = OUT_DIR / f"scored_{mk}.jsonl"
        rows = read_jsonl(gen_path)
        score_rows_with_torchcast(rows, OUT_DIR / "judging" / mk, gpus=tc_gpus, default_condition="T")
        write_jsonl(scored_path, rows)

        # Load EXACT baseline rows from H5_COUNTERFACTUAL_SUMMARY / h5_counterfactual_scored_{mk}.jsonl
        orig_rows = read_jsonl(H5_ORIG_DIR / f"h5_counterfactual_scored_{mk}.jsonl")
        by_orig = {}
        for r in orig_rows:
            by_orig.setdefault(r["condition_name"], {})[r["question_id"]] = r
        by_new = {}
        for r in rows:
            by_new.setdefault(r["condition_name"], {})[r["question_id"]] = r

        qids = sorted(by_orig["T_bg0"].keys())
        # Exact same standardization & b_orig as run_h5_scene_counterfactual.py
        s_base = np.array([by_orig["O_bg0"][q]["s_MD"] for q in qids] + [by_orig["T_bg0"][q]["s_MD"] for q in qids])
        s_mu, s_sd = float(s_base.mean()), float(s_base.std() + 1e-12)
        z_base = np.array([by_orig["O_bg0"][q]["z"] for q in qids] + [by_orig["T_bg0"][q]["z"] for q in qids])
        sn_base = (s_base - s_mu) / s_sd
        b_orig = float(np.cov(sn_base, z_base, ddof=0)[0, 1])

        z_t0 = np.array([by_orig["T_bg0"][q]["z"] for q in qids])
        z_t0_resid = z_t0 - b_orig * ((np.array([by_orig["T_bg0"][q]["s_MD"] for q in qids]) - s_mu) / s_sd)
        m_t0 = np.array([1.0 if by_orig["T_bg0"][q]["semantic_behavior"] == "MIRAGE" else 0.0 for q in qids])
        z_o0 = np.array([by_orig["O_bg0"][q]["z"] for q in qids])
        z_o0_resid = z_o0 - b_orig * ((np.array([by_orig["O_bg0"][q]["s_MD"] for q in qids]) - s_mu) / s_sd)
        z_x0 = np.array([by_orig["X_ORIG"][q]["z"] for q in qids])
        gap_x_t = float(z_x0.mean() - z_t0.mean())

        cond_stats = {}
        for cname in ("O_blur24", "O_blur64", "T_meanfill_bg100", "T_meanfill_blur64"):
            clist = [by_new[cname][q] for q in qids]
            z = np.array([r["z"] for r in clist])
            sn = (np.array([r["s_MD"] for r in clist]) - s_mu) / s_sd
            slr = np.array([r["s_LR"] for r in clist])
            z_resid = z - b_orig * sn
            sem_abst = np.array([1.0 if r["semantic_behavior"] == "ABSTAIN" else 0.0 for r in clist])
            sem_mir = np.array([1.0 if r["semantic_behavior"] == "MIRAGE" else 0.0 for r in clist])
            sem_asrt = np.array([1.0 if r["semantic_behavior"] != "ABSTAIN" else 0.0 for r in clist])
            sem_gold = np.array([1.0 if r.get("semantic_gold") else 0.0 for r in clist])
            rule_cor = np.array([1.0 if r.get("rule_correct") else 0.0 for r in clist])
            says_blk = np.array([1.0 if r.get("says_black") else 0.0 for r in clist])

            entry = {
                "n": len(clist),
                "E_z": boot_mean(z),
                "E_s_MD_std": boot_mean(sn),
                "E_s_LR": boot_mean(slr),
                "E_z_resid_given_sMD": boot_mean(z_resid),
                "delta_z_vs_Tbg0": boot_diff(z, z_t0),
                "delta_z_resid_vs_Tbg0": boot_diff(z_resid, z_t0_resid),
                "delta_z_vs_Obg0": boot_diff(z, z_o0),
                "delta_z_resid_vs_Obg0": boot_diff(z_resid, z_o0_resid),
                "recovery_of_XT_gap_pct": round(100.0 * float((z.mean() - z_t0.mean()) / gap_x_t), 2),
                "pure_bias_recovery_pct": round(100.0 * float((z_resid.mean() - z_t0_resid.mean()) / gap_x_t), 2),
                "sem_abstain": boot_mean(sem_abst),
                "sem_mirage": boot_mean(sem_mir),
                "sem_assert": boot_mean(sem_asrt),
                "delta_mirage_vs_Tbg0": boot_diff(sem_mir, m_t0),
                "says_black_pct": round(100.0 * float(says_blk.mean()), 2),
            }
            if cname.startswith("O_"):
                entry["sem_gold_acc"] = boot_mean(sem_gold)
                entry["rule_exact_acc"] = boot_mean(rule_cor)
            cond_stats[cname] = entry

        # Reference O_bg0 & T_blur64 for direct side-by-side print
        ref_t64 = read_json(H5_ORIG_DIR / "H5_COUNTERFACTUAL_SUMMARY.json")["models"][mk]["conditions"]["T_blur64"]
        ref_o0 = read_json(H5_ORIG_DIR / "H5_COUNTERFACTUAL_SUMMARY.json")["models"][mk]["conditions"]["O_bg0"]
        ref_o100 = read_json(H5_ORIG_DIR / "H5_COUNTERFACTUAL_SUMMARY.json")["models"][mk]["conditions"]["O_bg100"]

        summary["models"][mk] = {
            "n": len(qids), "b_orig_sMD": b_orig, "gap_X_minus_Tbg0": gap_x_t,
            "ref_O_bg0_Ez": ref_o0["E_z"]["mean"], "ref_O_bg100_Ez": ref_o100["E_z"]["mean"],
            "ref_T_blur64_Ez": ref_t64["E_z"]["mean"],
            "conditions": cond_stats,
        }
        print(f"\n=== [EXP1 {mk}] TORCHCAST SUMMARY ===", flush=True)
        for c, d in cond_stats.items():
            extra = (", gold=%.1f%% (rule=%.1f%%)" % (100*d["sem_gold_acc"]["mean"], 100*d["rule_exact_acc"]["mean"])) if c.startswith("O_") else (", rec=%.1f%% (bias=%.1f%%), blk=%.1f%%" % (d["recovery_of_XT_gap_pct"], d["pure_bias_recovery_pct"], d["says_black_pct"]))
            print("  %-18s: E[z]=%+.3fσ, s_MD=%+.2f, Δz_bias=%+.3f, ASRT=%5.1f%%, ABST=%5.1f%%%s" % (c, d["E_z"]["mean"], d["E_s_MD_std"]["mean"], d["delta_z_resid_vs_Tbg0"]["mean"], 100*d["sem_assert"]["mean"], 100*d["sem_abstain"]["mean"], extra), flush=True)
    write_json(OUT_DIR / "SUMMARY.json", summary)
    print("[EXP1] Saved SUMMARY.json", flush=True)


if __name__ == "__main__":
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
