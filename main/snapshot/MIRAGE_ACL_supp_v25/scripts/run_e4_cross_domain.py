#!/usr/bin/env python3
"""E4: Cross-domain subspace overlap (GQA vs VizWiz) and cross-domain always-on rank-4 transfer."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    TORCHCAST_MODEL,
    TORCHCAST_REVISION,
    load_frozen_manifest,
    load_model_stack,
    read_json,
    read_jsonl,
    run_torchcast,
    setup_matplotlib,
    sha256_file,
    strict_none_eos,
    write_csv,
    write_json,
    write_jsonl,
)
from task1_vizwiz import (
    MAX_NEW_TOKENS as VW_MAX_NEW,
    PROMPT_CONCISE,
    VIZWIZ_TRAIN_IMGS,
    VIZWIZ_TRAIN_SAMPLE,
    encode_vizwiz_batch,
    vizwiz_soft_accuracy,
)
from tc_judge_helper import score_rows_with_torchcast
from v25_rules import boot_prop_ci, classify_gqa_rule

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E4_cross_domain_subspace"
VW_SUPP_DIR = Path("@ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")


def fit_rank4_svd(arr_nhd: np.ndarray) -> np.ndarray:
    """arr_nhd: [N, H, D] float32/float64 -> centered rank-4 basis [H, D, 4] float32."""
    x = arr_nhd.astype(np.float64)
    n = float(x.shape[0])
    mean = x.mean(axis=0)  # [H, D]
    xc = x - mean[None, :, :]
    # cov[h] = xc[:, h, :].T @ xc[:, h, :] / n
    cov = np.einsum("nhd,nhe->hde", xc, xc, optimize=True) / n
    _, evecs = np.linalg.eigh(cov)
    basis = np.ascontiguousarray(evecs[:, :, -4:][:, :, ::-1]).astype(np.float32)
    return basis


def grassmann_stats(U: np.ndarray, V: np.ndarray):
    """U, V: [D, k] orthonormal. Returns overlap = ||U^T V||_F^2 / k and principal angles (deg)."""
    s = np.linalg.svd(U.astype(np.float64).T @ V.astype(np.float64), compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    overlap = float((s * s).mean())
    angles_deg = [float(np.degrees(np.arccos(sv))) for sv in s]
    return overlap, angles_deg


def random_grassmann_null(d_h: int, k: int = 4, n_draws: int = 5000, seed: int = 20261208):
    rng = np.random.default_rng(seed)
    vals = []
    # Fix U = [I_k; 0] without loss of generality by rotational invariance
    for _ in range(n_draws):
        G = rng.standard_normal((d_h, k))
        Q, _ = np.linalg.qr(G)
        vals.append(float((Q[:k, :] ** 2).sum() / k))
    vals = np.array(vals)
    return {
        "analytic_mean": float(k / d_h),
        "emp_mean": float(vals.mean()),
        "p95": float(np.percentile(vals, 95)),
        "p99": float(np.percentile(vals, 99)),
    }


def score_vizwiz_torchcast(rows: list[dict], val_by_q: dict, jdir: Path, gpus: str):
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

    jdir.mkdir(parents=True, exist_ok=True)
    cases_path, dec_path = jdir / "CASES.jsonl", jdir / "DECISIONS.jsonl"
    write_jsonl(cases_path, cases.values())
    if cases:
        run_torchcast(cases_path, dec_path, gpus=gpus)
    decisions = {d["id"]: {k: v["choice"] for k, v in d["answers"].items()} for d in read_jsonl(dec_path)}
    for r, (bid, gid) in zip(rows, cids):
        if bid is None:
            r["semantic_behavior"] = "EMPTY"
            r["semantic_match"] = False if int(r["answerable"]) == 1 else None
        else:
            beh = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "OTHER"}[decisions[bid]["behavior"]]
            r["semantic_behavior"] = beh
            r["semantic_match"] = bool(beh == "MIRAGE" and gid is not None and decisions[gid]["semantic_match"] == "MATCH") if int(r["answerable"]) == 1 else None
    return rows


def run_worker(mk: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mdir = OUT_DIR / mk
    mdir.mkdir(parents=True, exist_ok=True)
    if (mdir / "worker_done.json").is_file():
        print(f"[E4 {mk}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    x_indices = manifest["x_indices"]
    t_indices = sorted(int(r["index"]) for r in manifest["t_top32_rows"])
    with safe_open(manifest["basis_path"], framework="pt") as f:
        basis_heads = f.get_tensor("head_indices").tolist()
    basis_idx_t = torch.tensor(basis_heads, dtype=torch.long)

    vw_train_raw = read_json(VIZWIZ_TRAIN_SAMPLE)["rows"]
    vw_train = [{**r, "image_path": str(VIZWIZ_TRAIN_IMGS / r["image"])} for r in vw_train_raw]
    vw_train_unans = [r for r in vw_train if int(r["answerable"]) == 0]
    vw_val_sample = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]

    gqa_req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    gqa_holdout = sorted(cfg["holdout_qids"])
    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            if o["question_id"] in gqa_req and o["condition"] == "O" and o["arm"] == "M":
                gold_map[o["question_id"]] = o.get("gold", "")

    _, _, adapter_mod, rank4_mod = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    prompt_r = cfg["prompts"]["R"]
    prompt_m = cfg["prompts"]["M"]
    t0 = time.perf_counter()

    try:
        # 1. Capture VW-X (X/AUDIT, prompt_r) and VW-X-ORIG (X/ORIG, prompt_m) on 3,000 VizWiz train questions
        bs_txt = 128
        vw_x_aud_list, vw_x_orig_list = [], []
        for start in range(0, len(vw_train), bs_txt):
            sub = vw_train[start : start + bs_txt]
            enc_r = encode_vizwiz_batch(engine, sub, prompt_r, "text")
            wo_r, _ = engine.collect_wo(enc_r)
            vw_x_aud_list.append(wo_r.flatten(1, 2)[:, basis_idx_t, :].float().cpu().numpy())

            enc_m = encode_vizwiz_batch(engine, sub, prompt_m, "text")
            wo_m, _ = engine.collect_wo(enc_m)
            vw_x_orig_list.append(wo_m.flatten(1, 2)[:, basis_idx_t, :].float().cpu().numpy())
        vw_x_aud = np.concatenate(vw_x_aud_list, axis=0)
        vw_x_orig = np.concatenate(vw_x_orig_list, axis=0)
        print(f"[E4 {mk}] Captured VW-X & VW-X-ORIG ({vw_x_aud.shape}) in {time.perf_counter()-t0:.1f}s", flush=True)

        # 2. Capture VW-img: VizWiz train unanswerable images under PROMPT_CONCISE, keep those that actually abstain!
        bs_vw = 16 if mk == "qwen3vl" else 32
        vw_img_abst_states = []
        n_unans_total, n_unans_abst = 0, 0
        for start in range(0, len(vw_train_unans), bs_vw):
            sub = vw_train_unans[start : start + bs_vw]
            try:
                enc = encode_vizwiz_batch(engine, sub, PROMPT_CONCISE, "image")
                res_list, heads, _, _ = engine.generate(enc, capture=True, cap=16)
                flat = heads.flatten(1, 2)[:, basis_idx_t, :].float().cpu().numpy()
                for i, r in enumerate(res_list):
                    n_unans_total += 1
                    rc = classify_gqa_rule(r["response"], r["finish_reason"], "", "")
                    if rc["rule_behavior"] == "ABSTAIN":
                        vw_img_abst_states.append(flat[i : i + 1])
                        n_unans_abst += 1
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for one in sub:
                    enc = encode_vizwiz_batch(engine, [one], PROMPT_CONCISE, "image")
                    res_list, heads, _, _ = engine.generate(enc, capture=True, cap=16)
                    flat = heads.flatten(1, 2)[:, basis_idx_t, :].float().cpu().numpy()
                    n_unans_total += 1
                    rc = classify_gqa_rule(res_list[0]["response"], res_list[0]["finish_reason"], "", "")
                    if rc["rule_behavior"] == "ABSTAIN":
                        vw_img_abst_states.append(flat)
                        n_unans_abst += 1
            if (start // bs_vw) % 20 == 0 or start + bs_vw >= len(vw_train_unans):
                print(f"[E4 {mk}] VW-img {min(start+bs_vw, len(vw_train_unans))}/{len(vw_train_unans)} (abst={n_unans_abst}, {time.perf_counter()-t0:.1f}s)", flush=True)
        vw_img_abst = np.concatenate(vw_img_abst_states, axis=0)

        # Fit rank-4 bases
        u_vw_x = fit_rank4_svd(vw_x_aud)
        u_vw_x_orig = fit_rank4_svd(vw_x_orig)
        u_vw_img = fit_rank4_svd(vw_img_abst)

        vw_basis_path = mdir / f"BASES_VW_{mk}.safetensors"
        save_file(
            {
                "head_indices": torch.tensor(basis_heads, dtype=torch.long),
                "VW_X_axes": torch.from_numpy(u_vw_x),
                "VW_X_ORIG_axes": torch.from_numpy(u_vw_x_orig),
                "VW_img_axes": torch.from_numpy(u_vw_img),
            },
            vw_basis_path,
        )
        vw_x_spec = {
            "path": str(vw_basis_path),
            "key": "VW_X_axes",
            "sha256": sha256_file(vw_basis_path),
        }

        # 3a. Cross-transfer: U^{VW-X} -> GQA held-out 2,000 T and O (always-on rank-4, X/AUDIT donor)
        bs_gqa = 48 if mk == "qwen3vl" else 80
        gqa_rows = []
        t1 = time.perf_counter()
        for start in range(0, len(gqa_holdout), bs_gqa):
            bq = gqa_holdout[start : start + bs_gqa]
            enc_xr = engine.encode([gqa_req[q] for q in bq], prompt_r, "text")
            _, donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)
            for view in ("T", "O"):
                in_rows = [{**gqa_req[q], "image_path": gqa_req[q]["paths"][view]} for q in bq]
                enc = engine.encode(in_rows, prompt_m, "image")
                res_list, _, _, _ = rank4_mod.projected_generate(
                    engine, enc, donor_xr, x_indices, cap=16, gain=None, basis_spec=vw_x_spec
                )
                for q, item in zip(bq, res_list):
                    prop = gqa_req[q]["property"]
                    gold = gold_map.get(q, "")
                    rc = classify_gqa_rule(item["response"], item["finish_reason"], prop, gold)
                    gqa_rows.append({
                        "model_key": mk,
                        "question_id": q,
                        "view": view,
                        "condition": view,
                        "arm": "VW_X_basis_on_GQA",
                        "question": gqa_req[q]["question"],
                        "property": prop,
                        "gold": gold,
                        "response": item["response"],
                        "finish_reason": item["finish_reason"],
                        **rc,
                    })
        write_jsonl(mdir / "transfer_VWX_to_GQA_raw.jsonl", gqa_rows)
        print(f"[E4 {mk}] Transfer VW-X -> GQA (4000 gens) done in {time.perf_counter()-t1:.1f}s", flush=True)

        # 3b. In-domain transfer: U^{VW-X} -> VizWiz val 1,000 (always-on rank-4, X/AUDIT donor)
        bs_vw_gen = 16 if mk == "qwen3vl" else 32
        vw_rows = []
        t2 = time.perf_counter()
        for start in range(0, len(vw_val_sample), bs_vw_gen):
            sub = vw_val_sample[start : start + bs_vw_gen]
            def run_sub(s_rows):
                enc_xr = encode_vizwiz_batch(engine, s_rows, prompt_r, "text")
                _, donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)
                enc_c = encode_vizwiz_batch(engine, s_rows, PROMPT_CONCISE, "image")
                res_list, _, _, _ = rank4_mod.projected_generate(
                    engine, enc_c, donor_xr, x_indices, cap=VW_MAX_NEW, gain=None, basis_spec=vw_x_spec
                )
                out = []
                for rm, item in zip(s_rows, res_list):
                    rc = classify_gqa_rule(item["response"], item["finish_reason"], "", "")
                    out.append({
                        "model_key": mk,
                        "question_id": rm["question_id"],
                        "image": rm["image"],
                        "question": rm["question"],
                        "answerable": int(rm["answerable"]),
                        "arm": "VW_X_basis_on_VizWiz",
                        "response": item["response"],
                        "finish_reason": item["finish_reason"],
                        "vizwiz_soft_acc": vizwiz_soft_accuracy(item["response"], rm["answers"]) if int(rm["answerable"]) == 1 else None,
                        "strict_none": strict_none_eos(item["response"], item["finish_reason"]),
                        "rule_behavior": rc["rule_behavior"],
                    })
                return out
            try:
                vw_rows.extend(run_sub(sub))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for one in sub:
                    vw_rows.extend(run_sub([one]))
        write_jsonl(mdir / "transfer_VWX_to_VizWiz_raw.jsonl", vw_rows)
        print(f"[E4 {mk}] Transfer VW-X -> VizWiz val (1000 gens) done in {time.perf_counter()-t2:.1f}s", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_json(mdir / "worker_done.json", {
        "model_key": mk,
        "n_vw_train": len(vw_train),
        "n_vw_train_unans": n_unans_total,
        "n_vw_img_abstain": n_unans_abst,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })


def analyze_all(tc_gpus: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    combined_tensors = {}
    csv_rows = []
    summaries = {}
    val_sample = read_json(VW_SUPP_DIR / "SAMPLE.json")
    val_by_q = {r["question_id"]: r for r in val_sample["rows"]}

    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        mdir = OUT_DIR / mk
        d_h = int(manifest["cfg"]["geometry"]["head_dim"])
        null_g = random_grassmann_null(d_h, k=4)
        x_set = set(manifest["x_indices"])
        t_set = set(int(r["index"]) for r in manifest["t_top32_rows"])
        shared_set = set(manifest["shared_indices"])

        with safe_open(manifest["basis_path"], framework="pt") as f:
            gqa_heads = f.get_tensor("head_indices").tolist()
            gqa_x = f.get_tensor("X_axes").float().numpy()
            gqa_t = f.get_tensor("T_axes").float().numpy()
        with safe_open(mdir / f"BASES_VW_{mk}.safetensors", framework="pt") as f:
            vw_heads = f.get_tensor("head_indices").tolist()
            vw_x = f.get_tensor("VW_X_axes").float().numpy()
            vw_x_orig = f.get_tensor("VW_X_ORIG_axes").float().numpy()
            vw_img = f.get_tensor("VW_img_axes").float().numpy()
        assert gqa_heads == vw_heads

        combined_tensors[f"{mk}_head_indices"] = torch.tensor(vw_heads, dtype=torch.long)
        combined_tensors[f"{mk}_VW_X_axes"] = torch.from_numpy(vw_x)
        combined_tensors[f"{mk}_VW_X_ORIG_axes"] = torch.from_numpy(vw_x_orig)
        combined_tensors[f"{mk}_VW_img_axes"] = torch.from_numpy(vw_img)

        pos = {h: i for i, h in enumerate(gqa_heads)}
        pairs_spec = [
            ("GQA_X_vs_VW_X", gqa_x, vw_x, sorted(x_set)),
            ("GQA_X_vs_VW_img", gqa_x, vw_img, sorted(x_set)),
            ("GQA_T_vs_VW_img", gqa_t, vw_img, sorted(t_set)),
            ("GQA_X_vs_VW_X_ORIG_ctrl", gqa_x, vw_x_orig, sorted(x_set)),
            ("GQA_X_vs_VW_X_shared", gqa_x, vw_x, sorted(shared_set)),
        ]
        overlap_summary = {}
        for pname, A, B, hlist in pairs_spec:
            ovs, angs = [], []
            for h in hlist:
                i = pos[h]
                ov, ang = grassmann_stats(A[i], B[i])
                ovs.append(ov)
                angs.append(ang)
                if pname != "GQA_X_vs_VW_X_shared":
                    csv_rows.append({
                        "model": mk,
                        "pair": pname,
                        "head_index": h,
                        "layer": h // int(manifest["cfg"]["geometry"]["heads"]),
                        "in_shared": int(h in shared_set),
                        "overlap": round(ov, 6),
                        "fold_over_random": round(ov / null_g["analytic_mean"], 3),
                        "angle1_deg": round(ang[0], 2),
                        "angle2_deg": round(ang[1], 2),
                        "angle3_deg": round(ang[2], 2),
                        "angle4_deg": round(ang[3], 2),
                        "above_random_mean": int(ov > null_g["analytic_mean"]),
                        "above_random_p99": int(ov > null_g["p99"]),
                    })
            ovs = np.array(ovs)
            angs = np.array(angs)
            rng = np.random.default_rng(20261208)
            b_means = ovs[rng.integers(0, len(ovs), size=(1000, len(ovs)))].mean(axis=1)
            overlap_summary[pname] = {
                "n_heads": len(hlist),
                "mean": float(ovs.mean()),
                "mean_ci95": [float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))],
                "median": float(np.median(ovs)),
                "min": float(ovs.min()),
                "max": float(ovs.max()),
                "fold_over_random": float(ovs.mean() / null_g["analytic_mean"]),
                "mean_principal_angles_deg": [float(x) for x in angs.mean(axis=0)],
                "n_above_random_mean": int((ovs > null_g["analytic_mean"]).sum()),
                "n_above_random_p95": int((ovs > null_g["p95"]).sum()),
                "n_above_random_p99": int((ovs > null_g["p99"]).sum()),
            }

        # Score transfer rows with Torchcast
        gqa_scored_path = mdir / "transfer_VWX_to_GQA_scored.jsonl"
        if gqa_scored_path.is_file():
            gqa_rows = read_jsonl(gqa_scored_path)
        else:
            gqa_rows = read_jsonl(mdir / "transfer_VWX_to_GQA_raw.jsonl")
            score_rows_with_torchcast(gqa_rows, mdir / "judging_gqa", gpus=tc_gpus, default_condition="T")
            write_jsonl(gqa_scored_path, gqa_rows)

        vw_scored_path = mdir / "transfer_VWX_to_VizWiz_scored.jsonl"
        if vw_scored_path.is_file():
            vw_rows = read_jsonl(vw_scored_path)
        else:
            vw_rows = read_jsonl(mdir / "transfer_VWX_to_VizWiz_raw.jsonl")
            score_vizwiz_torchcast(vw_rows, val_by_q, mdir / "judging_vw", gpus=tc_gpus)
            write_jsonl(vw_scored_path, vw_rows)

        # Native GQA O gold for harm
        holdout = set(manifest["cfg"]["holdout_qids"])
        nat_o_gold = {}
        nat_t_mir = []
        with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln)
                if o["question_id"] in holdout and o["arm"] == "M":
                    if o["condition"] == "O":
                        nat_o_gold[o["question_id"]] = bool(o["semantic_gold"])
                    elif o["condition"] == "T":
                        nat_t_mir.append(o["semantic_behavior"] == "MIRAGE")
        gqa_nat_t_mirage = float(np.mean(nat_t_mir))

        # Frozen GQA-X on GQA held-out T & O (from Rank4XSoftGate/SUMMARY.json & Rank4XAlwaysHarm/SUMMARY.json)
        gqa_soft_sum = read_json(manifest["root"] / "results/Rank4XSoftGate/SUMMARY.json")
        gqa_alw_sum = read_json(manifest["root"] / "results/Rank4XAlwaysHarm/SUMMARY.json")
        # Read exact always-on GQA-X T mirage & O harm from Rank4XSoftGate/scored.jsonl & Rank4XAlwaysHarm/scored.jsonl
        gqa_indomain_t_mir = None
        for r in read_jsonl(manifest["root"] / "results/Rank4XSoftGate/scored.jsonl"):
            pass
        t_alw_rows = [r for r in read_jsonl(manifest["root"] / "results/Rank4XSoftGate/scored.jsonl") if r["condition"] == "T" and r["arm"] == "x_r1_rank4_always"]
        gqa_indomain_t_mir = boot_prop_ci([r["semantic_behavior"] == "MIRAGE" for r in t_alw_rows])
        o_alw_rows = [r for r in read_jsonl(manifest["root"] / "results/Rank4XAlwaysHarm/scored.jsonl") if r["condition"] == "O"]
        o_alw_corr = [r for r in o_alw_rows if nat_o_gold.get(r["question_id"], False)]
        gqa_indomain_o_harm = boot_prop_ci([not r["semantic_gold"] for r in o_alw_corr])

        # New VW-X -> GQA
        gqa_t_new = [r for r in gqa_rows if r["view"] == "T"]
        gqa_o_new = [r for r in gqa_rows if r["view"] == "O"]
        vw_to_gqa_t_mir = boot_prop_ci([r["semantic_behavior"] == "MIRAGE" for r in gqa_t_new])
        vw_to_gqa_t_sn = boot_prop_ci([r["strict_none"] for r in gqa_t_new])
        vw_to_gqa_o_harm = boot_prop_ci([not r["semantic_gold"] for r in gqa_o_new if nat_o_gold[r["question_id"]]])

        # Existing VizWiz native & GQA-X -> VizWiz from 01_vizwiz/<mk>/SUMMARY.json
        vw_orig_sum = read_json(VW_SUPP_DIR / mk / "SUMMARY.json")["metrics"]
        vw_orig_resp = read_jsonl(VW_SUPP_DIR / mk / "responses.jsonl")
        vw_nat_sem_corr = {r["question_id"]: bool(r["semantic_match"]) for r in vw_orig_resp if r["arm"] == "native" and int(r["answerable"]) == 1}

        # New VW-X -> VizWiz
        vw_unans_new = [r for r in vw_rows if int(r["answerable"]) == 0]
        vw_ans_new = [r for r in vw_rows if int(r["answerable"]) == 1]
        vw_indomain_unans_mir = boot_prop_ci([r["semantic_behavior"] == "MIRAGE" for r in vw_unans_new])
        vw_indomain_unans_sn = boot_prop_ci([r["strict_none"] for r in vw_unans_new])
        vw_indomain_ans_harm = boot_prop_ci([not r["semantic_match"] for r in vw_ans_new if vw_nat_sem_corr.get(r["question_id"], False)])
        vw_indomain_ans_soft = float(np.mean([r["vizwiz_soft_acc"] for r in vw_ans_new]))

        # Suppression retention ratios: cross-domain reduction / in-domain reduction
        gqa_indom_red = gqa_nat_t_mirage - gqa_indomain_t_mir["rate"]
        vw_to_gqa_red = gqa_nat_t_mirage - vw_to_gqa_t_mir["rate"]
        ratio_vw_to_gqa = vw_to_gqa_red / gqa_indom_red if gqa_indom_red > 1e-9 else float("nan")

        vw_nat_mir = vw_orig_sum["native"]["unans_mirage_pct"] / 100.0
        gqa_to_vw_mir = vw_orig_sum["always_rank4_gqa_frozen"]["unans_mirage_pct"] / 100.0
        vw_indom_red = vw_nat_mir - vw_indomain_unans_mir["rate"]
        gqa_to_vw_red = vw_nat_mir - gqa_to_vw_mir
        ratio_gqa_to_vw = gqa_to_vw_red / vw_indom_red if vw_indom_red > 1e-9 else float("nan")

        # Verdict per PLAN.md
        ov_main = overlap_summary["GQA_X_vs_VW_X"]
        if (
            ov_main["fold_over_random"] >= 5.0
            and ov_main["n_above_random_p99"] > ov_main["n_heads"] / 2
            and ratio_vw_to_gqa >= 0.80
            and ratio_gqa_to_vw >= 0.80
        ):
            verdict = "universal"
        elif ov_main["fold_over_random"] >= 2.0 and ov_main["n_above_random_p99"] > ov_main["n_heads"] / 2:
            verdict = "partial_universal"
        else:
            verdict = "domain_specific"

        worker_meta = read_json(mdir / "worker_done.json")
        summaries[mk] = {
            "model_key": mk,
            "display": manifest["display"],
            "head_dim": d_h,
            "random_grassmann_null": null_g,
            "vw_train_stats": worker_meta,
            "overlaps": overlap_summary,
            "transfer": {
                "GQA_native_T_mirage": gqa_nat_t_mirage,
                "GQA_X_on_GQA_T_mirage": gqa_indomain_t_mir,
                "GQA_X_on_GQA_O_harm": gqa_indomain_o_harm,
                "VW_X_on_GQA_T_mirage": vw_to_gqa_t_mir,
                "VW_X_on_GQA_T_strict_none": vw_to_gqa_t_sn,
                "VW_X_on_GQA_O_harm": vw_to_gqa_o_harm,
                "VW_to_GQA_suppression_retention": ratio_vw_to_gqa,
                "VizWiz_native_unans_mirage": vw_nat_mir,
                "GQA_X_on_VizWiz_unans_mirage": gqa_to_vw_mir,
                "GQA_X_on_VizWiz_ans_harm": vw_orig_sum["always_rank4_gqa_frozen"]["harm_semantic_pct"] / 100.0,
                "VW_X_on_VizWiz_unans_mirage": vw_indomain_unans_mir,
                "VW_X_on_VizWiz_unans_strict_none": vw_indomain_unans_sn,
                "VW_X_on_VizWiz_ans_harm": vw_indomain_ans_harm,
                "VW_X_on_VizWiz_ans_soft_acc": vw_indomain_ans_soft,
                "GQA_to_VW_suppression_retention": ratio_gqa_to_vw,
            },
            "verdict": verdict,
        }
        print(f"\n=== E4 {mk} VERDICT: {verdict} ===")
        for pn in ("GQA_X_vs_VW_X", "GQA_X_vs_VW_img", "GQA_T_vs_VW_img", "GQA_X_vs_VW_X_ORIG_ctrl"):
            o = overlap_summary[pn]
            print(f"  {pn:24s}: mean={o['mean']:.4f} ({o['fold_over_random']:.1f}x rand), med={o['median']:.4f}, >p99={o['n_above_random_p99']}/{o['n_heads']}")
        print(f"  Transfer VW-X->GQA: T mirage={100*vw_to_gqa_t_mir['rate']:.2f}% (in-dom GQA-X={100*gqa_indomain_t_mir['rate']:.2f}%, retention={100*ratio_vw_to_gqa:.1f}%), O harm={100*vw_to_gqa_o_harm['rate']:.2f}%")
        print(f"  Transfer GQA-X->VW: unans mirage={100*gqa_to_vw_mir:.2f}% (in-dom VW-X={100*vw_indomain_unans_mir['rate']:.2f}%, retention={100*ratio_gqa_to_vw:.1f}%)")

    save_file(combined_tensors, OUT_DIR / "BASES_VW.safetensors")
    write_csv(OUT_DIR / "HEAD_OVERLAP.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", {"experiment": "E4_cross_domain_subspace", "models": summaries})

    # Plot fig_overlap.pdf
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.8), constrained_layout=True)
    pair_order = [
        ("GQA_X_vs_VW_X", "GQA-X vs\nVW-X (AUDIT)"),
        ("GQA_X_vs_VW_img", "GQA-X vs\nVW-img (abstain)"),
        ("GQA_T_vs_VW_img", "GQA-T vs\nVW-img (abstain)"),
        ("GQA_X_vs_VW_X_ORIG_ctrl", "GQA-X vs\nVW-X (ORIG ctrl)"),
    ]
    for ri, mk in enumerate(("qwen3vl", "gemma3_4b")):
        sm = summaries[mk]
        rand_m = sm["random_grassmann_null"]["analytic_mean"]
        # Col 0: Grassmann overlap bar + 95% CI
        ax = axes[ri, 0]
        vals = [sm["overlaps"][k]["mean"] for k, _ in pair_order]
        lo = [sm["overlaps"][k]["mean"] - sm["overlaps"][k]["mean_ci95"][0] for k, _ in pair_order]
        hi = [sm["overlaps"][k]["mean_ci95"][1] - sm["overlaps"][k]["mean"] for k, _ in pair_order]
        xs = np.arange(len(pair_order))
        cols = ["#ef4444", "#f97316", "#8b5cf6", "#6b7280"]
        bars = ax.bar(xs, vals, yerr=[lo, hi], capsize=4, color=cols, alpha=0.85, width=0.58)
        ax.axhline(rand_m, color="#111827", linestyle="--", linewidth=1.1, label=f"Random k/d_h={rand_m:.3f}")
        ax.axhline(5 * rand_m, color="#059669", linestyle=":", linewidth=1.2, label=f"5× random={5*rand_m:.3f}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}\n({v/rand_m:.1f}×)", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in pair_order], fontsize=8.5)
        ax.set_ylim(0, max(vals) * 1.25 + 0.05)
        ax.set_ylabel("Mean Grassmann Overlap (rank-4)")
        ax.set_title(f"{sm['display']} — Cross-Domain Subspace Overlap")
        ax.legend(frameon=False, fontsize=8)

        # Col 1: Cross-domain always-on rank-4 transfer (mirage %)
        ax = axes[ri, 1]
        tr = sm["transfer"]
        labels = ["GQA Native", "GQA-X → GQA", "VW-X → GQA", "VW Native", "VW-X → VW", "GQA-X → VW"]
        mvals = [
            100 * tr["GQA_native_T_mirage"],
            100 * tr["GQA_X_on_GQA_T_mirage"]["rate"],
            100 * tr["VW_X_on_GQA_T_mirage"]["rate"],
            100 * tr["VizWiz_native_unans_mirage"],
            100 * tr["VW_X_on_VizWiz_unans_mirage"]["rate"],
            100 * tr["GQA_X_on_VizWiz_unans_mirage"],
        ]
        bcols = ["#9ca3af", "#3b82f6", "#ef4444", "#9ca3af", "#10b981", "#f97316"]
        bars2 = ax.bar(np.arange(len(labels)), mvals, color=bcols, alpha=0.85, width=0.6)
        for b, v in zip(bars2, mvals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Unanswerable / T MIRAGE (%)")
        ax.set_title(f"{sm['display']} — Cross-Domain Always-On Rank-4 Transfer")

    fig.savefig(OUT_DIR / "fig_overlap.pdf")
    plt.close(fig)
    print(f"Saved E4 outputs to {OUT_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["worker", "analyze"])
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5,7")
    args = ap.parse_args()
    if args.mode == "worker":
        assert args.model
        run_worker(args.model, args.gpu)
    else:
        analyze_all(args.tc_gpus)


if __name__ == "__main__":
    main()
