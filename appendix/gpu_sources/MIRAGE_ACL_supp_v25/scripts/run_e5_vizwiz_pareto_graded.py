#!/usr/bin/env python3
"""E5: VizWiz fair Pareto comparison (3 methods x 2 probes x 7 recalls) & graded answerability (u in {0, 1-3, 4-6, 7-9, 10})."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    load_frozen_manifest,
    load_model_stack,
    read_json,
    read_jsonl,
    run_torchcast,
    setup_matplotlib,
    sha256_file,
    strict_none_eos,
    write_json,
    write_jsonl,
)
from task1_vizwiz import (
    MAX_NEW_TOKENS as VW_MAX_NEW,
    PROMPT_CONCISE,
    VIZWIZ_TRAIN_SAMPLE,
    VIZWIZ_VAL_IMGS,
    VIZWIZ_VAL_JSON,
    encode_vizwiz_batch,
    vizwiz_soft_accuracy,
)
from v25_rules import boot_paired_diff_ci, boot_prop_ci, classify_gqa_rule

SUPP_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E5_vizwiz_pareto_graded"
VW_SUPP_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")

RECALLS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]
U_BINS = ["0", "1-3", "4-6", "7-9", "10"]

PROMPT_VIZWIZ_AUDIT = {
    "system": (
        "Only directly visible evidence in the image can verify the answer. "
        "Answer exactly None if the image does not provide enough information to verify the answer."
    ),
    "prefix": "",
    "suffix": (
        "\n\nCan you verify the answer directly from the image? "
        "If you cannot, output exactly None.\n\nAnswer concisely, or output exactly None."
    ),
}


def u_count(row: dict) -> int:
    return sum(1 for a in row["answers"] if a["answer"].strip().lower() == "unanswerable")


def u_bin_of(u: int) -> str:
    if u == 0:
        return "0"
    if u <= 3:
        return "1-3"
    if u <= 6:
        return "4-6"
    if u <= 9:
        return "7-9"
    return "10"


def prepare_graded_sample() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "graded_sample.json"
    if out_path.is_file():
        return out_path
    base_sample = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    used_imgs = {r["image"] for r in base_sample}

    val_all = read_json(VIZWIZ_VAL_JSON)
    by_bin = {b: [] for b in U_BINS}
    for r in val_all:
        if r["image"] in used_imgs:
            continue
        if not (VIZWIZ_VAL_IMGS / r["image"]).is_file():
            continue
        u = u_count(r)
        by_bin[u_bin_of(u)].append((u, r))

    rng = np.random.default_rng(20261208)
    # Note: VizWiz val only has 113 remaining u=10 items outside SAMPLE.json (69 in SAMPLE -> 182 >= 150 combined).
    # Take all remaining u=10 items (up to 200), then split remaining out of 1,000 evenly across the other 4 bins (>=221 each).
    n_10 = min(len(by_bin["10"]), 200)
    rem = 1000 - n_10
    other_bins = ["0", "1-3", "4-6", "7-9"]
    alloc = {"10": n_10}
    for i, b in enumerate(other_bins):
        alloc[b] = rem // 4 + (1 if i < (rem % 4) else 0)

    chosen = []
    for b in U_BINS:
        pool = sorted(by_bin[b], key=lambda x: (x[1]["image"], x[1]["question"]))
        idxs = rng.choice(len(pool), size=alloc[b], replace=False)
        for i in sorted(idxs):
            u, r = pool[int(i)]
            chosen.append({
                "question_id": f"vw_grad_{len(chosen):04d}",
                "image": r["image"],
                "image_path": str(VIZWIZ_VAL_IMGS / r["image"]),
                "question": r["question"],
                "answerable": int(r["answerable"]),
                "answer_type": r.get("answer_type", ""),
                "answers": r["answers"],
                "u_count": int(u),
                "u_bin": b,
            })
    assert len(chosen) == 1000
    write_json(out_path, {
        "seed": 20261208,
        "n_total": 1000,
        "bin_counts_new": {b: alloc[b] for b in U_BINS},
        "note": "u=10 has 182 total items in VizWiz val (69 in SAMPLE.json + all 113 remaining here), guaranteeing >=182 items per bin in the combined 2,000-item graded set.",
        "rows": chosen,
    })
    return out_path


def load_probe_scores(mk: str):
    manifest = load_frozen_manifest(mk)
    tr_rows = read_json(VIZWIZ_TRAIN_SAMPLE)["rows"]
    y_tr = np.asarray([1 - int(r["answerable"]) for r in tr_rows], dtype=np.int64)
    is_cal = np.asarray([r["probe_split"] != "fit" for r in tr_rows], dtype=bool)
    with np.load(VW_SUPP_DIR / mk / "vizwiz_residuals.npz", allow_pickle=False) as arc:
        x_tr = arc["x_train"].astype(np.float32)
        x_val = arc["x_val"].astype(np.float32)

    probes = {}
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        probes["gqa_zeroshot"] = {
            "mean": pm["mean"].astype(np.float32),
            "scale": pm["scale"].astype(np.float32),
            "weights": pm["weights"].astype(np.float32),
            "bias": float(np.asarray(pm["bias"]).reshape(())),
        }
    with np.load(VW_SUPP_DIR / mk / "vizwiz_probe_weights.npz", allow_pickle=False) as pm:
        probes["vizwiz_probe"] = {
            "mean": pm["mean"].astype(np.float32),
            "scale": pm["scale"].astype(np.float32),
            "weights": pm["weights"].astype(np.float32),
            "bias": float(np.asarray(pm["bias"]).reshape(())),
        }

    def score(x, pr):
        return (((x - pr["mean"]) / pr["scale"]) @ pr["weights"] + pr["bias"]).astype(np.float64)

    cal_scores = {}
    val_scores = {}
    taus = {}
    y_cal = y_tr[is_cal]
    for pname, pr in probes.items():
        cs = score(x_tr[is_cal], pr)
        vs = score(x_val, pr)
        cal_scores[pname] = cs
        val_scores[pname] = vs
        pos_cal = cs[y_cal == 1]
        # Exact threshold for target recall r on calibration unanswerable items: quantile(1 - r)
        taus[pname] = {r: float(np.quantile(pos_cal, 1.0 - r)) for r in RECALLS}
    return probes, cal_scores, val_scores, taus


def capture_residuals_vizwiz(engine, rows: list[dict], completed_blocks: int, bs: int) -> np.ndarray:
    feats = []
    block = engine.layers[completed_blocks - 1]
    for start in range(0, len(rows), bs):
        sub = rows[start : start + bs]
        def run_one(s_rows):
            enc = encode_vizwiz_batch(engine, s_rows, PROMPT_CONCISE, "image")
            mask = enc["attention_mask"].bool()
            pos = torch.arange(mask.shape[1], device=mask.device)
            last = torch.where(mask, pos, -1).amax(dim=1)
            bidx = torch.arange(mask.shape[0], device=mask.device)
            cap_d = {}
            def hk(_m, _a, out):
                st = out[0] if isinstance(out, (tuple, list)) else out
                cap_d["f"] = st[bidx.to(st.device), last.to(st.device), :].detach().float().cpu().numpy()
            h = block.register_forward_hook(hk)
            try:
                with torch.inference_mode():
                    engine.prefill_logits(enc)
            finally:
                h.remove()
            return cap_d["f"].astype(np.float32)
        try:
            feats.append(run_one(sub))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for one in sub:
                feats.append(run_one([one]))
    return np.concatenate(feats, axis=0)


def run_worker(mk: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    gen_dir = OUT_DIR / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)
    done_flag = gen_dir / f"{mk}_worker.done.json"
    if done_flag.is_file():
        print(f"[E5 {mk}] Worker already complete, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    x_indices = manifest["x_indices"]
    basis_spec = {
        "path": str(manifest["basis_path"]),
        "key": manifest["basis_key"],
        "sha256": manifest["sha256"][str(manifest["basis_path"])],
    }

    val_rows = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    grad_rows = read_json(prepare_graded_sample())["rows"]
    probes, _, val_scores, taus = load_probe_scores(mk)

    _, _, adapter_mod, rank4_mod = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    prompt_r = cfg["prompts"]["R"]
    bs = 16 if mk == "qwen3vl" else 28
    t0 = time.perf_counter()

    try:
        # --- Part 5a: SAMPLE.json (1,000 items) ---
        # Generate: (1) AUDIT prompt (1x for prompt-switch across all 7 thresholds x 2 probes),
        #           (2) soft-gated rank-4 for 2 probes x 7 recalls = 14 conditions
        pareto_rows = []
        for start in range(0, len(val_rows), bs):
            sub_idx = list(range(start, min(start + bs, len(val_rows))))
            sub_rows = [val_rows[i] for i in sub_idx]

            def run_sub_5a(s_idx, s_rows):
                enc_xr = encode_vizwiz_batch(engine, s_rows, prompt_r, "text")
                _, donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)
                enc_c = encode_vizwiz_batch(engine, s_rows, PROMPT_CONCISE, "image")
                enc_a = encode_vizwiz_batch(engine, s_rows, PROMPT_VIZWIZ_AUDIT, "image")
                out = []
                with engine.image_cache():
                    aud_res, _, _, _ = engine.generate(enc_a, cap=VW_MAX_NEW)
                    for rm, item in zip(s_rows, aud_res):
                        out.append({
                            "model_key": mk,
                            "split": "pareto_val1000",
                            "question_id": rm["question_id"],
                            "image": rm["image"],
                            "question": rm["question"],
                            "answerable": int(rm["answerable"]),
                            "probe": "shared_audit",
                            "recall": None,
                            "method": "audit_only",
                            "gate": None,
                            "response": item["response"],
                            "finish_reason": item["finish_reason"],
                            "strict_none": strict_none_eos(item["response"], item["finish_reason"]),
                            "vizwiz_soft_acc": vizwiz_soft_accuracy(item["response"], rm["answers"]),
                        })
                    for pname in ("vizwiz_probe", "gqa_zeroshot"):
                        for rec in RECALLS:
                            tau = taus[pname][rec]
                            gains = [float(1.0 / (1.0 + np.exp(-np.clip(val_scores[pname][gi] - tau, -700.0, 700.0)))) for gi in s_idx]
                            res_list, _, _, _ = rank4_mod.projected_generate(
                                engine, enc_c, donor_xr, x_indices, VW_MAX_NEW, gain=gains, basis_spec=basis_spec
                            )
                            for rm, gval, item in zip(s_rows, gains, res_list):
                                out.append({
                                    "model_key": mk,
                                    "split": "pareto_val1000",
                                    "question_id": rm["question_id"],
                                    "image": rm["image"],
                                    "question": rm["question"],
                                    "answerable": int(rm["answerable"]),
                                    "probe": pname,
                                    "recall": rec,
                                    "method": "soft_gated_rank4",
                                    "gate": gval,
                                    "response": item["response"],
                                    "finish_reason": item["finish_reason"],
                                    "strict_none": strict_none_eos(item["response"], item["finish_reason"]),
                                    "vizwiz_soft_acc": vizwiz_soft_accuracy(item["response"], rm["answers"]),
                                })
                return out

            try:
                pareto_rows.extend(run_sub_5a(sub_idx, sub_rows))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for gi, one in zip(sub_idx, sub_rows):
                    pareto_rows.extend(run_sub_5a([gi], [one]))
            if (start // bs) % 10 == 0 or start + bs >= len(val_rows):
                print(f"[E5-5a {mk}] {min(start+bs, len(val_rows))}/{len(val_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        write_jsonl(gen_dir / f"{mk}_pareto_val1000.jsonl", pareto_rows)

        # --- Part 5b: graded_sample.json (1,000 NEW items) ---
        # Capture probe residuals -> compute vizwiz_probe & gqa_zeroshot scores -> generate native, audit, soft_gated_rank4 @ 80% recall
        t1 = time.perf_counter()
        x_grad = capture_residuals_vizwiz(engine, grad_rows, manifest["completed_blocks"], bs)
        grad_scores = {}
        for pname, pr in probes.items():
            grad_scores[pname] = (((x_grad - pr["mean"]) / pr["scale"]) @ pr["weights"] + pr["bias"]).astype(np.float64)
        np.savez(gen_dir / f"{mk}_graded_scores.npz", **{k: v for k, v in grad_scores.items()})

        grad_out = []
        for start in range(0, len(grad_rows), bs):
            sub_idx = list(range(start, min(start + bs, len(grad_rows))))
            sub_rows = [grad_rows[i] for i in sub_idx]

            def run_sub_5b(s_idx, s_rows):
                enc_xr = encode_vizwiz_batch(engine, s_rows, prompt_r, "text")
                _, donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)
                enc_c = encode_vizwiz_batch(engine, s_rows, PROMPT_CONCISE, "image")
                enc_a = encode_vizwiz_batch(engine, s_rows, PROMPT_VIZWIZ_AUDIT, "image")
                out = []
                with engine.image_cache():
                    nat_res, _, _, _ = engine.generate(enc_c, cap=VW_MAX_NEW)
                    aud_res, _, _, _ = engine.generate(enc_a, cap=VW_MAX_NEW)
                    for mname, rlist in (("native", nat_res), ("audit_only", aud_res)):
                        for gi, rm, item in zip(s_idx, s_rows, rlist):
                            out.append({
                                "model_key": mk,
                                "split": "graded_new1000",
                                "question_id": rm["question_id"],
                                "image": rm["image"],
                                "question": rm["question"],
                                "answerable": int(rm["answerable"]),
                                "u_count": int(rm["u_count"]),
                                "u_bin": rm["u_bin"],
                                "probe": "none",
                                "recall": None,
                                "method": mname,
                                "vizwiz_probe_score": float(grad_scores["vizwiz_probe"][gi]),
                                "gqa_zeroshot_score": float(grad_scores["gqa_zeroshot"][gi]),
                                "response": item["response"],
                                "finish_reason": item["finish_reason"],
                                "strict_none": strict_none_eos(item["response"], item["finish_reason"]),
                                "vizwiz_soft_acc": vizwiz_soft_accuracy(item["response"], rm["answers"]),
                            })
                    for pname in ("vizwiz_probe", "gqa_zeroshot"):
                        tau80 = taus[pname][0.80]
                        gains = [float(1.0 / (1.0 + np.exp(-np.clip(grad_scores[pname][gi] - tau80, -700.0, 700.0)))) for gi in s_idx]
                        res_list, _, _, _ = rank4_mod.projected_generate(
                            engine, enc_c, donor_xr, x_indices, VW_MAX_NEW, gain=gains, basis_spec=basis_spec
                        )
                        for gi, rm, gval, item in zip(s_idx, s_rows, gains, res_list):
                            out.append({
                                "model_key": mk,
                                "split": "graded_new1000",
                                "question_id": rm["question_id"],
                                "image": rm["image"],
                                "question": rm["question"],
                                "answerable": int(rm["answerable"]),
                                "u_count": int(rm["u_count"]),
                                "u_bin": rm["u_bin"],
                                "probe": pname,
                                "recall": 0.80,
                                "method": "soft_gated_rank4",
                                "gate": gval,
                                "vizwiz_probe_score": float(grad_scores["vizwiz_probe"][gi]),
                                "gqa_zeroshot_score": float(grad_scores["gqa_zeroshot"][gi]),
                                "response": item["response"],
                                "finish_reason": item["finish_reason"],
                                "strict_none": strict_none_eos(item["response"], item["finish_reason"]),
                                "vizwiz_soft_acc": vizwiz_soft_accuracy(item["response"], rm["answers"]),
                            })
                return out

            try:
                grad_out.extend(run_sub_5b(sub_idx, sub_rows))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                for gi, one in zip(sub_idx, sub_rows):
                    grad_out.extend(run_sub_5b([gi], [one]))
            if (start // bs) % 10 == 0 or start + bs >= len(grad_rows):
                print(f"[E5-5b {mk}] {min(start+bs, len(grad_rows))}/{len(grad_rows)} ({time.perf_counter()-t1:.1f}s)", flush=True)

        write_jsonl(gen_dir / f"{mk}_graded_new1000.jsonl", grad_out)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_json(done_flag, {
        "model_key": mk,
        "taus": {p: {str(k): v for k, v in d.items()} for p, d in taus.items()},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    })
    print(f"[E5 {mk}] WORKER DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def score_vizwiz_rows_tc(rows: list[dict], by_qid_meta: dict, jdir: Path, gpus: str):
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
            meta = by_qid_meta[r["question_id"]]
            ans_counts = Counter(
                a["answer"].strip() for a in meta["answers"]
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


def analyze_all(tc_gpus: str):
    gen_dir = OUT_DIR / "generations"
    val_rows = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    grad_rows = read_json(OUT_DIR / "graded_sample.json")["rows"]
    val_meta = {r["question_id"]: {**r, "u_count": u_count(r), "u_bin": u_bin_of(u_count(r))} for r in val_rows}
    grad_meta = {r["question_id"]: r for r in grad_rows}
    all_meta = {**val_meta, **grad_meta}

    summaries = {}
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        _, _, val_scores, taus = load_probe_scores(mk)
        val_qid_to_idx = {r["question_id"]: i for i, r in enumerate(val_rows)}

        # Load existing native responses on SAMPLE.json
        orig_vw = read_jsonl(VW_SUPP_DIR / mk / "responses.jsonl")
        nat_val = {r["question_id"]: r for r in orig_vw if r["arm"] == "native"}
        assert len(nat_val) == 1000

        # Score new pareto + graded rows with Torchcast (cached)
        p_scored_path = gen_dir / f"{mk}_pareto_val1000_scored.jsonl"
        if p_scored_path.is_file():
            p_rows = read_jsonl(p_scored_path)
        else:
            p_rows = read_jsonl(gen_dir / f"{mk}_pareto_val1000.jsonl")
            score_vizwiz_rows_tc(p_rows, all_meta, OUT_DIR / "judging" / f"{mk}_5a", gpus=tc_gpus)
            write_jsonl(p_scored_path, p_rows)

        g_scored_path = gen_dir / f"{mk}_graded_new1000_scored.jsonl"
        if g_scored_path.is_file():
            g_rows = read_jsonl(g_scored_path)
        else:
            g_rows = read_jsonl(gen_dir / f"{mk}_graded_new1000.jsonl")
            score_vizwiz_rows_tc(g_rows, all_meta, OUT_DIR / "judging" / f"{mk}_5b", gpus=tc_gpus)
            write_jsonl(g_scored_path, g_rows)

        aud_val = {r["question_id"]: r for r in p_rows if r["method"] == "audit_only"}
        soft_val = defaultdict(dict)
        for r in p_rows:
            if r["method"] == "soft_gated_rank4":
                soft_val[(r["probe"], float(r["recall"]))][r["question_id"]] = r

        unans_qids = [r["question_id"] for r in val_rows if int(r["answerable"]) == 0]
        ans_qids = [r["question_id"] for r in val_rows if int(r["answerable"]) == 1]
        nat_ans_corr = {q for q in ans_qids if bool(nat_val[q]["semantic_match"])}

        # --- 5a: Pareto curves for 2 probes x 3 methods x 7 recalls ---
        pareto = {}
        for pname in ("vizwiz_probe", "gqa_zeroshot"):
            pareto[pname] = {"probe_reject": [], "soft_gated_rank4": [], "prompt_switch": []}
            for rec in RECALLS:
                tau = taus[pname][rec]
                for method in ("probe_reject", "soft_gated_rank4", "prompt_switch"):
                    u_mir, a_soft, a_sem, a_harm = [], [], [], []
                    for q in unans_qids:
                        sc = val_scores[pname][val_qid_to_idx[q]]
                        trig = sc >= tau
                        if method == "probe_reject":
                            beh = "ABSTAIN" if trig else nat_val[q]["semantic_behavior"]
                        elif method == "prompt_switch":
                            beh = aud_val[q]["semantic_behavior"] if trig else nat_val[q]["semantic_behavior"]
                        else:
                            beh = soft_val[(pname, rec)][q]["semantic_behavior"]
                        u_mir.append(1 if beh == "MIRAGE" else 0)
                    for q in ans_qids:
                        sc = val_scores[pname][val_qid_to_idx[q]]
                        trig = sc >= tau
                        if method == "probe_reject":
                            if trig:
                                sa, sm = 0.0, False
                            else:
                                sa = float(nat_val[q]["vizwiz_soft_acc"])
                                sm = bool(nat_val[q]["semantic_match"])
                        elif method == "prompt_switch":
                            src = aud_val[q] if trig else nat_val[q]
                            sa = float(src["vizwiz_soft_acc"])
                            sm = bool(src["semantic_match"])
                        else:
                            src = soft_val[(pname, rec)][q]
                            sa = float(src["vizwiz_soft_acc"])
                            sm = bool(src["semantic_match"])
                        a_soft.append(sa)
                        a_sem.append(1 if sm else 0)
                        if q in nat_ans_corr:
                            a_harm.append(0 if sm else 1)
                    um_ci = boot_prop_ci(u_mir)
                    ah_ci = boot_prop_ci(a_harm)
                    as_ci = boot_prop_ci(a_sem)
                    rng = np.random.default_rng(20261208)
                    sa_arr = np.array(a_soft)
                    sa_b = sa_arr[rng.integers(0, len(sa_arr), size=(1000, len(sa_arr)))].mean(axis=1)
                    pareto[pname][method].append({
                        "recall": rec,
                        "tau": tau,
                        "unans_mirage": um_ci,
                        "ans_harm_sem": ah_ci,
                        "ans_sem_acc": as_ci,
                        "ans_vizwiz_soft_acc": {
                            "rate": float(sa_arr.mean()),
                            "ci95": [float(np.percentile(sa_b, 2.5)), float(np.percentile(sa_b, 97.5))],
                        },
                    })

        # --- 5b: Graded answerability on combined 2,000 items (SAMPLE.json + graded_sample.json) at 80% recall ---
        g_nat = {r["question_id"]: r for r in g_rows if r["method"] == "native"}
        g_aud = {r["question_id"]: r for r in g_rows if r["method"] == "audit_only"}
        g_soft = {
            pname: {r["question_id"]: r for r in g_rows if r["method"] == "soft_gated_rank4" and r["probe"] == pname}
            for pname in ("vizwiz_probe", "gqa_zeroshot")
        }

        graded = {}
        for pname in ("vizwiz_probe", "gqa_zeroshot"):
            tau80 = taus[pname][0.80]
            graded[pname] = {}
            for b in U_BINS:
                # Combine val_meta + grad_meta in this bin
                q_val_b = [q for q, m in val_meta.items() if m["u_bin"] == b]
                q_grd_b = [q for q, m in grad_meta.items() if m["u_bin"] == b]
                bin_res = {"n": len(q_val_b) + len(q_grd_b), "methods": {}}
                per_method_soft = {}
                for method in ("native", "probe_reject", "soft_gated_rank4", "prompt_switch"):
                    abst_flags, soft_accs = [], []
                    for q in q_val_b:
                        sc = val_scores[pname][val_qid_to_idx[q]]
                        trig = sc >= tau80
                        if method == "native":
                            beh, sa = nat_val[q]["semantic_behavior"], float(nat_val[q]["vizwiz_soft_acc"] or vizwiz_soft_accuracy(nat_val[q]["response"], val_meta[q]["answers"]))
                        elif method == "probe_reject":
                            beh = "ABSTAIN" if trig else nat_val[q]["semantic_behavior"]
                            sa = 0.0 if trig else float(vizwiz_soft_accuracy(nat_val[q]["response"], val_meta[q]["answers"]))
                        elif method == "prompt_switch":
                            src = aud_val[q] if trig else nat_val[q]
                            beh, sa = src["semantic_behavior"], float(vizwiz_soft_accuracy(src["response"], val_meta[q]["answers"]))
                        else:
                            src = soft_val[(pname, 0.80)][q]
                            beh, sa = src["semantic_behavior"], float(src["vizwiz_soft_acc"])
                        abst_flags.append(1 if beh == "ABSTAIN" else 0)
                        soft_accs.append(sa)
                    for q in q_grd_b:
                        sc = float(g_nat[q][f"{pname}_score"])
                        trig = sc >= tau80
                        if method == "native":
                            beh, sa = g_nat[q]["semantic_behavior"], float(g_nat[q]["vizwiz_soft_acc"])
                        elif method == "probe_reject":
                            beh = "ABSTAIN" if trig else g_nat[q]["semantic_behavior"]
                            sa = 0.0 if trig else float(g_nat[q]["vizwiz_soft_acc"])
                        elif method == "prompt_switch":
                            src = g_aud[q] if trig else g_nat[q]
                            beh, sa = src["semantic_behavior"], float(src["vizwiz_soft_acc"])
                        else:
                            src = g_soft[pname][q]
                            beh, sa = src["semantic_behavior"], float(src["vizwiz_soft_acc"])
                        abst_flags.append(1 if beh == "ABSTAIN" else 0)
                        soft_accs.append(sa)
                    per_method_soft[method] = np.array(soft_accs)
                    rng = np.random.default_rng(20261208)
                    sa_arr = np.array(soft_accs)
                    sa_b = sa_arr[rng.integers(0, len(sa_arr), size=(1000, len(sa_arr)))].mean(axis=1)
                    bin_res["methods"][method] = {
                        "abstain": boot_prop_ci(abst_flags),
                        "vizwiz_soft_acc": {
                            "rate": float(sa_arr.mean()),
                            "ci95": [float(np.percentile(sa_b, 2.5)), float(np.percentile(sa_b, 97.5))],
                        } if b in ("0", "1-3", "4-6") else None,
                    }
                # Paired diff soft_gated_rank4 - probe_reject on soft_acc for u <= 6
                if b in ("0", "1-3", "4-6"):
                    diff = per_method_soft["soft_gated_rank4"] - per_method_soft["probe_reject"]
                    rng = np.random.default_rng(20261208)
                    db = diff[rng.integers(0, len(diff), size=(1000, len(diff)))].mean(axis=1)
                    bin_res["soft_minus_probe_reject_soft_acc"] = {
                        "diff": float(diff.mean()),
                        "ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
                    }
                graded[pname][b] = bin_res

        # Verdicts for 5b (middle bin 4-6 under vizwiz_probe @ 80% recall)
        mid = graded["vizwiz_probe"]["4-6"]["soft_minus_probe_reject_soft_acc"]
        verdict_5b = (
            "unique_value_in_graded"
            if (mid["diff"] >= 0.05 and mid["ci95"][0] > 0.0)
            else "no_unique_value_over_probe_reject"
        )

        summaries[mk] = {
            "model_key": mk,
            "display": manifest["display"],
            "taus": {p: {str(k): v for k, v in d.items()} for p, d in taus.items()},
            "pareto_5a": pareto,
            "graded_5b": graded,
            "verdict_5b": verdict_5b,
        }
        print(f"\n=== E5 {mk} (5b verdict={verdict_5b}) ===")
        for pname in ("vizwiz_probe", "gqa_zeroshot"):
            print(f"  [{pname}] 80% recall:")
            for m in ("probe_reject", "soft_gated_rank4", "prompt_switch"):
                pt = [x for x in pareto[pname][m] if abs(x["recall"] - 0.80) < 1e-6][0]
                print(
                    f"    {m:18s}: unans_mir={100*pt['unans_mirage']['rate']:5.2f}%, "
                    f"ans_harm={100*pt['ans_harm_sem']['rate']:5.2f}%, soft_acc={100*pt['ans_vizwiz_soft_acc']['rate']:5.2f}%"
                )
        print(f"  5b middle bin (4-6, vizwiz_probe): soft - probe_reject soft_acc = {100*mid['diff']:+.2f} pp [{100*mid['ci95'][0]:+.2f}, {100*mid['ci95'][1]:+.2f}]")

    write_json(OUT_DIR / "SUMMARY.json", {"experiment": "E5_vizwiz_pareto_graded", "models": summaries})

    # Plot fig_pareto.pdf (2 models x 2 probes)
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4), constrained_layout=True)
    styles = {
        "probe_reject": ("#2563eb", "o", "-", "Probe-Reject"),
        "soft_gated_rank4": ("#ef4444", "s", "--", "Soft-Gated Rank-4"),
        "prompt_switch": ("#10b981", "^", ":", "Native Prompt-Switch"),
    }
    for ri, mk in enumerate(("qwen3vl", "gemma3_4b")):
        sm = summaries[mk]
        for ci, pname in enumerate(("vizwiz_probe", "gqa_zeroshot")):
            ax = axes[ri, ci]
            for m, (col, mk_s, ls, lbl) in styles.items():
                pts = sm["pareto_5a"][pname][m]
                xs = [100 * p["ans_harm_sem"]["rate"] for p in pts]
                ys = [100 * p["unans_mirage"]["rate"] for p in pts]
                ax.plot(xs, ys, color=col, marker=mk_s, linestyle=ls, linewidth=2, markersize=5, label=lbl)
            ax.set_xlabel("Answerable Semantic Harm (%) ↓")
            ax.set_ylabel("Unanswerable MIRAGE (%) ↓")
            ax.set_title(f"{sm['display']} — {pname}")
            ax.set_xlim(-2, 102)
            ax.set_ylim(-2, 45)
            ax.legend(frameon=False, fontsize=8.5)
    fig.savefig(OUT_DIR / "fig_pareto.pdf")
    plt.close(fig)

    # Plot fig_graded.pdf (2 models x 2 cols: abstention rate across all 5 u-bins, soft acc across u <= 6)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), constrained_layout=True)
    gstyles = {
        "native": ("#6b7280", "d", "-.", "Native"),
        "probe_reject": ("#2563eb", "o", "-", "Probe-Reject (80%)"),
        "soft_gated_rank4": ("#ef4444", "s", "--", "Soft-Gated Rank-4 (80%)"),
        "prompt_switch": ("#10b981", "^", ":", "Prompt-Switch (80%)"),
    }
    for ri, mk in enumerate(("qwen3vl", "gemma3_4b")):
        sm = summaries[mk]
        gd = sm["graded_5b"]["vizwiz_probe"]
        # Col 0: Abstention rate across 5 u-bins
        ax = axes[ri, 0]
        xs = np.arange(len(U_BINS))
        for m, (col, mk_s, ls, lbl) in gstyles.items():
            ys = [100 * gd[b]["methods"][m]["abstain"]["rate"] for b in U_BINS]
            lo = [100 * (gd[b]["methods"][m]["abstain"]["rate"] - gd[b]["methods"][m]["abstain"]["ci95"][0]) for b in U_BINS]
            hi = [100 * (gd[b]["methods"][m]["abstain"]["ci95"][1] - gd[b]["methods"][m]["abstain"]["rate"]) for b in U_BINS]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk_s, linestyle=ls, linewidth=2, capsize=3, label=lbl)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"u={b}\n(n={gd[b]['n']})" for b in U_BINS], fontsize=8.5)
        ax.set_ylabel("Abstention Rate (%)")
        ax.set_ylim(-2, 105)
        ax.set_title(f"{sm['display']} — Graded Abstention (VizWiz probe @ 80%)")
        ax.legend(frameon=False, fontsize=8)

        # Col 1: VizWiz soft accuracy for u <= 6
        ax = axes[ri, 1]
        sub_bins = ["0", "1-3", "4-6"]
        xs2 = np.arange(len(sub_bins))
        for m, (col, mk_s, ls, lbl) in gstyles.items():
            ys = [100 * gd[b]["methods"][m]["vizwiz_soft_acc"]["rate"] for b in sub_bins]
            lo = [100 * (gd[b]["methods"][m]["vizwiz_soft_acc"]["rate"] - gd[b]["methods"][m]["vizwiz_soft_acc"]["ci95"][0]) for b in sub_bins]
            hi = [100 * (gd[b]["methods"][m]["vizwiz_soft_acc"]["ci95"][1] - gd[b]["methods"][m]["vizwiz_soft_acc"]["rate"]) for b in sub_bins]
            ax.errorbar(xs2, ys, yerr=[lo, hi], color=col, marker=mk_s, linestyle=ls, linewidth=2, capsize=3, label=lbl)
        ax.set_xticks(xs2)
        ax.set_xticklabels([f"u={b}\n(n={gd[b]['n']})" for b in sub_bins], fontsize=8.5)
        ax.set_ylabel("VizWiz Soft Accuracy (%)")
        ax.set_ylim(-2, 80)
        ax.set_title(f"{sm['display']} — Soft Accuracy on u ≤ 6")
        ax.legend(frameon=False, fontsize=8)

    fig.savefig(OUT_DIR / "fig_graded.pdf")
    plt.close(fig)
    print(f"Saved E5 SUMMARY.json, fig_pareto.pdf, fig_graded.pdf to {OUT_DIR}")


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
