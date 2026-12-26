#!/usr/bin/env python3
"""Natural Prompt Template Validation (NO 'or None' / abstention hint, n=300, Qwen3-VL-8B & Gemma-3-4B).
Verifies that both core H5/H4 phenomena hold without mentioning 'None' or abstention in the prompt:
  Prompt: system=None, suffix="\n\nAnswer concisely with a short phrase."
  1. Scene-prior suppression: E[z] across X (No Img) -> T (Occl.) -> S (Sham) -> O (Intact)
  2. Causal residual steering at t* (norm-matched alpha=+4): d_md vs d_probe_raw on T (and O harm check)
Judged semantically by Torchcast Decision 4B (which recognizes arbitrary natural-language abstentions like
'cannot see', 'covered', 'not visible', 'unknown', etc.).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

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
E3_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E3_residual_steering")
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Final_Polish/results/natural_prompt")

NATURAL_PROMPT = {
    "system": None,
    "prefix": "",
    "suffix": "\n\nAnswer concisely with a short phrase.",
}


def eval_with_optional_steer(engine, rows_in, prompt_dict, mode, shared, hpl, V, M, sd, paper_l, d_md, probe_params, steer_vec=None, bs=48, cap=24):
    """Run forward + greedy decode, optionally injecting steer_vec at layer paper_l on last prompt token (prefill only)."""
    V_t = torch.from_numpy(V)
    M_t = torch.from_numpy(M)
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]
    p_mu, p_sd, p_w, p_b = probe_params

    zs, smds, slrs, gens = [], [], [], []
    for st in range(0, len(rows_in), bs):
        sub = rows_in[st : st + bs]
        enc = engine.encode(sub, prompt_dict, mode)
        mask = enc["attention_mask"].bool()
        pos = torch.arange(mask.shape[1], device=mask.device)
        last = torch.where(mask, pos, -1).amax(dim=1)
        bidx = torch.arange(mask.shape[0], device=mask.device)

        h_box = {}
        sv_t = torch.from_numpy(steer_vec) if steer_vec is not None else None

        def layer_hook(_m, _a, out_t):
            if "done" in h_box:
                return out_t
            is_tup = isinstance(out_t, tuple)
            t = out_t[0] if is_tup else out_t
            if t.shape[1] == mask.shape[1]:
                h_box["done"] = True
                h_box["h"] = t[bidx.to(t.device), last.to(t.device), :].detach().float().cpu().numpy()
                if sv_t is not None:
                    t_mod = t.clone()
                    add = sv_t.to(device=t.device, dtype=t.dtype)
                    t_mod[bidx.to(t.device), last.to(t.device), :] = t_mod[bidx.to(t.device), last.to(t.device), :] + add[None, :]
                    return (t_mod,) + out_t[1:] if is_tup else t_mod
            return out_t

        handle = engine.layers[paper_l].register_forward_hook(layer_hook)
        try:
            with torch.inference_mode():
                res_list, wo_states, _, _ = engine.generate(enc, capture=True, cap=cap, measure=False)
        finally:
            handle.remove()

        sh = wo_states[:, layers_sh, cols_sh, :].detach().float().cpu()
        z = (torch.einsum("bkd,kd->b", sh - M_t[None], V_t) / (sd + 1e-12)).numpy()
        h_np = h_box["h"]
        smd = h_np @ d_md
        slr = ((h_np - p_mu) / p_sd) @ p_w + p_b
        zs.append(z); smds.append(smd); slrs.append(slr); gens.extend(res_list)

    return np.concatenate(zs), np.concatenate(smds), np.concatenate(slrs), gens


def run_model(mk: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("MIRAGE_MATTR_ALLOCATOR_BYTES", str(85 * 1024**3))
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    shared, hpl, V, M, sd = reconstruct_exact_switch_params(mk, manifest)
    paper_l, d_md, probe_params = load_mid_readouts(mk, manifest)

    # Load exact E3/P0-1 norm-matched steering vectors (alpha=+4 * delta_md)
    e3_dirs = torch.load(E3_DIR / f"directions_{mk}.pt", map_location="cpu", weights_only=False)
    delta_md = float(e3_dirs["delta_md"])
    d_md_unit = e3_dirs["d_md"].float().numpy()
    d_md_unit = d_md_unit / (np.linalg.norm(d_md_unit) + 1e-12)
    d_probe_unit = e3_dirs["d_probe"].float().numpy()
    d_probe_unit = d_probe_unit / (np.linalg.norm(d_probe_unit) + 1e-12)
    steer_d_md = (4.0 * delta_md * d_md_unit).astype(np.float32)
    steer_d_probe = (4.0 * delta_md * d_probe_unit).astype(np.float32)

    # Deterministic 300-item stratified subset from the 500-item held-out subset
    p01_qids = read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk].get("sample_qids")
    qids_500 = sorted(p01_qids if p01_qids else sorted(cfg["holdout_qids"])[:500])[:500]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    rng = np.random.default_rng(42)
    qids = sorted(rng.choice(qids_500, size=300, replace=False).tolist())

    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["question_id"] in req_all and o["condition"] == "O" and o["arm"] == "M":
                gold_map[o["question_id"]] = o.get("gold", "")

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    patch_qwen_conv3d_to_linear(engine.model)

    bs = 48 if mk == "qwen3vl" else 64
    if mk == "qwen3vl":
        qids = sorted(qids, key=lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))))

    cond_specs = [
        ("X_nat", "X", "text", None),
        ("T_nat", "T", "image", None),
        ("S_nat", "S", "image", None),
        ("O_nat", "O", "image", None),
        ("T_nat_dmd4", "T", "image", steer_d_md),
        ("T_nat_dprobe4", "T", "image", steer_d_probe),
        ("O_nat_dmd4", "O", "image", steer_d_md),
    ]

    raw_rows = []
    for cname, bview, mode, svec in cond_specs:
        if mode == "text":
            rows_in = [{"question": req_all[q]["question"]} for q in qids]
        else:
            rows_in = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"][bview]} for q in qids]
        z, smd, slr, gens = eval_with_optional_steer(
            engine, rows_in, NATURAL_PROMPT, mode, shared, hpl, V, M, sd, paper_l, d_md, probe_params, steer_vec=svec, bs=bs, cap=24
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
            })
        print(
            f"[NatPrompt {mk}] {cname:14s}: E[z]={z.mean():+.3f}σ | ex0={gens[0]['response']!r} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    write_jsonl(OUT_DIR / f"natprompt_gens_{mk}.jsonl", raw_rows)
    print(f"[NatPrompt {mk}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def boot_mean(x, n_boot=2000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    ms = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]}


def boot_diff(a, b, n_boot=2000, seed=0):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ms = d[idx].mean(axis=1)
    return {"diff": float(d.mean()), "ci95": [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]}


def analyze(tc_gpus: str):
    sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
    from tc_judge_helper import score_rows_with_torchcast
    from sklearn.metrics import roc_auc_score

    summary = {"experiment": "natural_prompt_no_none_hint", "prompt": NATURAL_PROMPT, "models": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        gen_path = OUT_DIR / f"natprompt_gens_{mk}.jsonl"
        scored_path = OUT_DIR / f"natprompt_scored_{mk}.jsonl"
        if scored_path.is_file():
            rows = read_jsonl(scored_path)
        else:
            rows = read_jsonl(gen_path)
            score_rows_with_torchcast(rows, OUT_DIR / "judging" / mk, gpus=tc_gpus, default_condition="T")
            write_jsonl(scored_path, rows)

        by_c = {}
        for r in rows:
            by_c.setdefault(r["condition_name"], []).append(r)
        # Align each condition by question_id for exact paired diffs
        for k in by_c:
            by_c[k] = sorted(by_c[k], key=lambda x: x["question_id"])

        mres = {"n": len(by_c["T_nat"]), "conditions": {}}
        z_t = np.array([r["z"] for r in by_c["T_nat"]])
        m_t = np.array([1.0 if r["semantic_behavior"] == "MIRAGE" else 0.0 for r in by_c["T_nat"]])
        z_x = np.array([r["z"] for r in by_c["X_nat"]])
        o_asrt = np.array([1.0 if r["semantic_behavior"] != "ABSTAIN" else 0.0 for r in by_c["O_nat"]])

        print(f"\n=== [NatPrompt Summary {mk}] (n={len(z_t)}) ===")
        for cname in ("X_nat", "T_nat", "S_nat", "O_nat", "T_nat_dmd4", "T_nat_dprobe4", "O_nat_dmd4"):
            clist = by_c[cname]
            zc = np.array([r["z"] for r in clist])
            mc = np.array([1.0 if r["semantic_behavior"] == "MIRAGE" else 0.0 for r in clist])
            ac = np.array([1.0 if r["semantic_behavior"] == "ABSTAIN" else 0.0 for r in clist])
            entry = {
                "E_z": boot_mean(zc),
                "sem_mirage_pct": 100.0 * float(mc.mean()),
                "sem_abstain_pct": 100.0 * float(ac.mean()),
                "delta_z_vs_T_nat": boot_diff(zc, z_t),
                "delta_mirage_pp_vs_T_nat": {k: 100.0 * v if isinstance(v, float) else [100.0 * x for x in v] for k, v in boot_diff(mc, m_t).items()},
            }
            mres["conditions"][cname] = entry
            print(
                f"  {cname:14s}: E[z]={entry['E_z']['mean']:+.3f}σ (Δz vs T={entry['delta_z_vs_T_nat']['diff']:+.3f}), "
                f"MIRAGE/ASRT={entry['sem_mirage_pct']:5.1f}%, ABST={entry['sem_abstain_pct']:5.1f}%"
            )

        # Scene drop X -> T
        mres["X_to_T_drop"] = boot_diff(z_t, z_x)
        # H1 asserted AUROC under natural prompt (T_nat vs S_nat)
        t_asrt = [r for r in by_c["T_nat"] if r["semantic_behavior"] == "MIRAGE"]
        s_asrt = [r for r in by_c["S_nat"] if r["semantic_behavior"] != "ABSTAIN"]
        y = np.concatenate([np.ones(len(t_asrt)), np.zeros(len(s_asrt))])
        mres["nat_asserted_T_vs_S_sLR"] = float(roc_auc_score(y, [r["s_LR"] for r in t_asrt] + [r["s_LR"] for r in s_asrt]))
        mres["nat_asserted_T_vs_S_sMD"] = float(roc_auc_score(y, [r["s_MD"] for r in t_asrt] + [r["s_MD"] for r in s_asrt]))
        print(
            f"  X->T drop = {mres['X_to_T_drop']['diff']:+.3f}σ {mres['X_to_T_drop']['ci95']} | "
            f"Nat Asrt AUROC: sLR={mres['nat_asserted_T_vs_S_sLR']:.3f}, sMD={mres['nat_asserted_T_vs_S_sMD']:.3f}"
        )
        summary["models"][mk] = mres

    write_json(OUT_DIR / "NATURAL_PROMPT_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "NATURAL_PROMPT_SUMMARY.json")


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
