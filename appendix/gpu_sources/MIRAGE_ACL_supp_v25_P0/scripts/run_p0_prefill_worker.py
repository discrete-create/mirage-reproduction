#!/usr/bin/env python3
"""Unified GPU prefill-only worker for P0-2 (output baselines + graded VizWiz), P0-3 (graded d_md), and P0-4 (q_generic & q_shuffled)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl
from task1_vizwiz import PROMPT_CONCISE, encode_vizwiz_batch

P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
VW_SUPP_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/01_vizwiz")
E5_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/E5_vizwiz_pareto_graded")
SHAM_REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
GENERIC_Q = "What is shown in this image?"


def make_stratified_derangement(rows, seed=0):
    """Stratified shuffle of question text by answerable class, avoiding self-question match."""
    rng = np.random.default_rng(seed)
    shuffled_q = [None] * len(rows)
    for cls in (0, 1):
        idxs = [i for i, r in enumerate(rows) if int(r["answerable"]) == cls]
        qs = [rows[i]["question"] for i in idxs]
        n = len(idxs)
        perm = np.arange(n)
        for _ in range(100):
            perm = rng.permutation(n)
            # Ensure neither same index nor identical question string if possible
            if all(perm[j] != j for j in range(n)):
                break
        # Fix any residual identical question text by swapping with a random different-question partner
        for j in range(n):
            if qs[perm[j]].strip().lower() == qs[j].strip().lower():
                for k in range(n):
                    if k != j and qs[perm[k]].strip().lower() != qs[j].strip().lower() and qs[perm[j]].strip().lower() != qs[k].strip().lower():
                        perm[j], perm[k] = perm[k], perm[j]
                        break
        for j, idx in enumerate(idxs):
            shuffled_q[idx] = qs[perm[j]]
    return shuffled_q


def get_eos_ids(tokenizer):
    eos = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos.add(int(tokenizer.eos_token_id))
    for tok in ("<|im_end|>", "<end_of_turn>", "<eos>", "</s>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != tokenizer.unk_token_id and int(tid) >= 0:
            eos.add(int(tid))
    return eos


def strip_trailing_eos(tok_ids, eos_ids):
    arr = [int(t) for t in tok_ids]
    while len(arr) > 1 and arr[-1] in eos_ids:
        arr.pop()
    return arr


def get_first_token_ids(tokenizer, phrases):
    ids = set()
    for p in phrases:
        t = tokenizer.encode(p, add_special_tokens=False)
        if t:
            ids.add(int(t[0]))
    return sorted(ids)


def teacher_force_seq_logprob(engine, enc_single, ans_toks):
    """Exact teacher-forced mean log-prob for ans_toks (len >= 2) using batch=1 forward_prefill."""
    L_ans = len(ans_toks)
    device = enc_single["input_ids"].device
    prompt_len = enc_single["input_ids"].shape[1]
    extra = torch.tensor([ans_toks[:-1]], dtype=enc_single["input_ids"].dtype, device=device)
    enc_tf = dict(enc_single)
    enc_tf["input_ids"] = torch.cat([enc_single["input_ids"], extra], dim=1)
    enc_tf["attention_mask"] = torch.cat(
        [enc_single["attention_mask"], torch.ones((1, L_ans - 1), dtype=enc_single["attention_mask"].dtype, device=device)],
        dim=1,
    )
    if "token_type_ids" in enc_single and enc_single["token_type_ids"] is not None:
        enc_tf["token_type_ids"] = torch.cat(
            [enc_single["token_type_ids"], torch.zeros((1, L_ans - 1), dtype=enc_single["token_type_ids"].dtype, device=device)],
            dim=1,
        )
    if "mm_token_type_ids" in enc_single and enc_single["mm_token_type_ids"] is not None:
        enc_tf["mm_token_type_ids"] = torch.cat(
            [enc_single["mm_token_type_ids"], torch.zeros((1, L_ans - 1), dtype=enc_single["mm_token_type_ids"].dtype, device=device)],
            dim=1,
        )
    with torch.inference_mode():
        logits_all = engine.forward_prefill(enc_tf, full_sequence=True)  # [1, prompt_len + L_ans - 1, V]
        # Prediction for ans_toks[k] is at position (prompt_len - 1 + k)
        pred_logits = logits_all[0, prompt_len - 1 : prompt_len - 1 + L_ans, :].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        target = torch.tensor(ans_toks, dtype=torch.long, device=log_probs.device)
        tok_lps = log_probs[torch.arange(L_ans, device=log_probs.device), target]
        return float(tok_lps.mean().item()), float(tok_lps[0].item())


def compute_tstar_metrics(logits_tstar: torch.Tensor, none_ids, unans_ids):
    """logits_tstar: [B, V] float32 on GPU."""
    l32 = logits_tstar.float()
    logp = F.log_softmax(l32, dim=-1)
    probs = torch.exp(logp)
    max_prob = probs.max(dim=-1).values
    entropy = -(probs * logp).sum(dim=-1)
    max_logit = l32.max(dim=-1).values
    none_margin = l32[:, none_ids].max(dim=-1).values - max_logit
    unans_margin = l32[:, unans_ids].max(dim=-1).values - max_logit
    return max_prob.cpu().numpy(), entropy.cpu().numpy(), none_margin.cpu().numpy(), unans_margin.cpu().numpy(), logp


def run_prefill_with_hooks(engine, enc, layers_needed, d_md_main, d_md_f5, probe_params, main_l, paper_l, f5_lo, f5_hi):
    """Single forward pass returning t* logits AND scalar projections (s_LR, s_MD, s_MD_f5)."""
    mask = enc["attention_mask"].bool()
    pos = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, pos, -1).amax(dim=1)
    bidx = torch.arange(mask.shape[0], device=mask.device)

    buf = {}
    handles = []
    for li in sorted(layers_needed):
        def mk_h(idx):
            def hook(_m, _a, out):
                st = out[0] if isinstance(out, (tuple, list)) else out
                buf[idx] = st[bidx.to(st.device), last.to(st.device), :].detach().float()
            return hook
        handles.append(engine.layers[li].register_forward_hook(mk_h(li)))

    try:
        with torch.inference_mode():
            logits = engine.prefill_logits(enc)  # [B, V]
    finally:
        for h in handles:
            h.remove()

    # Clamp inf if any (Gemma safety)
    def clean(t):
        return torch.nan_to_num(t, posinf=65504.0, neginf=-65504.0)

    p_mu, p_sd, p_w, p_b = probe_params
    hp = clean(buf[paper_l])
    s_lr = (((hp - p_mu.to(hp.device)) / p_sd.to(hp.device)) @ p_w.to(hp.device) + p_b).cpu().numpy()

    hm = clean(buf[main_l])
    s_md = (hm @ d_md_main.to(hm.device)).cpu().numpy()

    f5_sum = None
    for li in range(f5_lo, f5_hi + 1):
        ht = clean(buf[li])
        f5_sum = ht.double() if f5_sum is None else (f5_sum + ht.double())
    h_f5 = (f5_sum / float(f5_hi - f5_lo + 1)).float()
    s_md_f5 = (h_f5 @ d_md_f5.to(h_f5.device)).cpu().numpy()

    return logits, s_lr, s_md, s_md_f5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mk = args.model
    out_p = P0_ROOT / "scripts" / f"prefill_cache_{mk}.pt"
    if out_p.is_file():
        print(f"[P0-prefill {mk}] Already exists at {out_p}, skipping.", flush=True)
        return

    t0 = time.perf_counter()
    dmd_cache = torch.load(P0_ROOT / "scripts" / "p0_dmd_cache.pt", map_location="cpu", weights_only=False)[mk]
    d_md_main = dmd_cache["d_md_main"].float()
    d_md_f5 = dmd_cache["d_md_f5"].float()
    main_l = int(dmd_cache["main_layer"])
    paper_l = int(dmd_cache["paper_layer"])
    f5_lo, f5_hi = int(dmd_cache["f5_layers"][0]), int(dmd_cache["f5_layers"][1])
    layers_needed = set([paper_l, main_l] + list(range(f5_lo, f5_hi + 1)))

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        probe_params = (
            torch.from_numpy(pm["mean"].astype(np.float32)),
            torch.from_numpy(pm["scale"].astype(np.float32)),
            torch.from_numpy(pm["weights"].astype(np.float32)),
            float(np.asarray(pm["bias"]).reshape(())),
        )

    # Load GQA held-out requests + native responses (T, O, S under ORIG arm="M")
    hold_qids = sorted(cfg["holdout_qids"])
    hold_set = set(hold_qids)
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"]) if r["question_id"] in hold_set}
    for sr in read_jsonl(SHAM_REQUESTS):
        if sr["question_id"] in req:
            req[sr["question_id"]]["paths"]["S"] = sr["paths"]["S"]

    gqa_native = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in hold_set and o.get("arm") == "M" and o.get("condition") in ("T", "O"):
                gqa_native[(q, o["condition"])] = {
                    "response": o.get("response", ""),
                    "output_token_ids": o.get("output_token_ids", []),
                    "semantic_behavior": o.get("semantic_behavior"),
                    "semantic_gold": bool(o.get("semantic_gold", False)),
                }
    with (manifest["root"] / "results/NativeSExpanded/SCORED.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in hold_set and o.get("arm") == "M" and o.get("condition") == "S":
                gqa_native[(q, "S")] = {
                    "response": o.get("response", ""),
                    "output_token_ids": o.get("output_token_ids", []),
                    "semantic_behavior": o.get("semantic_behavior"),
                    "semantic_gold": bool(o.get("semantic_gold", False)),
                }
    assert len(gqa_native) == 6000, f"Expected 6000 GQA native rows, got {len(gqa_native)}"

    # Load VizWiz SAMPLE.json (1000) and graded_sample.json (1000) native responses
    vw_sample = read_json(VW_SUPP_DIR / "SAMPLE.json")["rows"]
    vw_graded = read_json(E5_DIR / "graded_sample.json")["rows"]

    vw_native_toks = {}
    vw_native_resp = {}
    for r in read_jsonl(VW_SUPP_DIR / mk / "generations.jsonl"):
        if r.get("arm") == "native":
            vw_native_toks[r["question_id"]] = r.get("output_token_ids", [])
            vw_native_resp[r["question_id"]] = r.get("response", "")
    for r in read_jsonl(E5_DIR / "generations" / f"{mk}_graded_new1000_scored.jsonl"):
        if r.get("method") == "native":
            vw_native_resp[r["question_id"]] = r.get("response", "")

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    tok = engine.tokenizer
    eos_ids = get_eos_ids(tok)
    none_ids = get_first_token_ids(tok, ["None", " None"])
    unans_ids = get_first_token_ids(tok, ["None", " None", "Unanswerable", " Unanswerable", "unanswerable", " unanswerable"])
    print(f"[P0-prefill {mk}] none_ids={none_ids}, unans_ids={unans_ids}, eos_ids={sorted(eos_ids)}", flush=True)

    prompt_m = cfg["prompts"]["M"]
    bs_gqa = 48 if mk == "qwen3vl" else 80
    bs_vw = 24 if mk == "qwen3vl" else 40

    gqa_out = {}
    vw_out = {}
    tf_checked = 0

    try:
        # ---- PART A: GQA held-out output uncertainty baselines (T, O, S x 2000) ----
        for view in ("T", "O", "S"):
            tf_needed = []
            for start in range(0, len(hold_qids), bs_gqa):
                bq = hold_qids[start : start + bs_gqa]
                in_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in bq]
                enc = engine.encode(in_rows, prompt_m, "image")
                with torch.inference_mode():
                    logits = engine.prefill_logits(enc)
                mp, ent, nm, um, logp = compute_tstar_metrics(logits, none_ids, unans_ids)
                for i, q in enumerate(bq):
                    nat = gqa_native[(q, view)]
                    ans_toks = strip_trailing_eos(nat["output_token_ids"], eos_ids)
                    if not ans_toks:
                        ans_toks = tok.encode(nat["response"] or "None", add_special_tokens=False) or [none_ids[0]]
                    lp0 = float(logp[i, ans_toks[0]].item())
                    gqa_out[(q, view)] = {
                        "first_tok_max_prob": float(mp[i]),
                        "first_tok_entropy": float(ent[i]),
                        "none_logit_margin": float(nm[i]),
                        "unans_logit_margin": float(um[i]),
                        "seq_mean_logprob": lp0,
                        "ans_len": len(ans_toks),
                    }
                    if len(ans_toks) >= 2:
                        tf_needed.append((q, ans_toks, lp0))
            # Exact teacher-forcing for multi-token GQA native answers
            for q, ans_toks, lp0 in tf_needed:
                enc1 = engine.encode([{**req[q], "image_path": req[q]["paths"][view]}], prompt_m, "image")
                mlp, tf_lp0 = teacher_force_seq_logprob(engine, enc1, ans_toks)
                if tf_checked < 3:
                    assert abs(tf_lp0 - lp0) < 0.15, f"TF mismatch: {tf_lp0} vs {lp0}"
                    tf_checked += 1
                gqa_out[(q, view)]["seq_mean_logprob"] = mlp
            print(f"[P0-prefill {mk}] GQA view={view} done (multi-tok TF={len(tf_needed)}, {time.perf_counter()-t0:.1f}s)", flush=True)

        # ---- PART B: VizWiz SAMPLE.json (1000) + graded_sample.json (1000) ----
        for split_name, rows_list in (("sample1000", vw_sample), ("graded1000", vw_graded)):
            shuf_qs = make_stratified_derangement(rows_list, seed=0)
            q_variants = {
                "q_real": [r["question"] for r in rows_list],
                "q_generic": [GENERIC_Q] * len(rows_list),
                "q_shuffled": shuf_qs,
            }
            for r, sq in zip(rows_list, shuf_qs):
                vw_out[r["question_id"]] = {
                    "split": split_name,
                    "image": r["image"],
                    "answerable": int(r["answerable"]),
                    "q_real_text": r["question"],
                    "q_shuffled_text": sq,
                }

            tf_needed = []
            for vname, q_texts in q_variants.items():
                for start in range(0, len(rows_list), bs_vw):
                    sub_r = rows_list[start : start + bs_vw]
                    sub_in = [{**r, "question": q_texts[start + j]} for j, r in enumerate(sub_r)]
                    try:
                        enc = encode_vizwiz_batch(engine, sub_in, PROMPT_CONCISE, "image")
                        logits, slr, smd, sf5 = run_prefill_with_hooks(
                            engine, enc, layers_needed, d_md_main, d_md_f5, probe_params, main_l, paper_l, f5_lo, f5_hi
                        )
                        if vname == "q_real":
                            mp, ent, nm, um, logp = compute_tstar_metrics(logits, none_ids, unans_ids)
                        for j, r in enumerate(sub_r):
                            qid = r["question_id"]
                            vw_out[qid][f"s_LR_{vname}"] = float(slr[j])
                            vw_out[qid][f"s_MD_{vname}"] = float(smd[j])
                            vw_out[qid][f"s_MD_f5_{vname}"] = float(sf5[j])
                            if vname == "q_real":
                                raw_toks = vw_native_toks.get(qid)
                                if raw_toks:
                                    ans_toks = strip_trailing_eos(raw_toks, eos_ids)
                                else:
                                    ans_toks = tok.encode(vw_native_resp.get(qid, "") or "None", add_special_tokens=False) or [none_ids[0]]
                                lp0 = float(logp[j, ans_toks[0]].item())
                                vw_out[qid]["first_tok_max_prob"] = float(mp[j])
                                vw_out[qid]["first_tok_entropy"] = float(ent[j])
                                vw_out[qid]["none_logit_margin"] = float(nm[j])
                                vw_out[qid]["unans_logit_margin"] = float(um[j])
                                vw_out[qid]["seq_mean_logprob"] = lp0
                                vw_out[qid]["ans_len"] = len(ans_toks)
                                if len(ans_toks) >= 2:
                                    tf_needed.append((r, ans_toks, lp0))
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        for j, r in enumerate(sub_r):
                            one = [{**r, "question": q_texts[start + j]}]
                            enc = encode_vizwiz_batch(engine, one, PROMPT_CONCISE, "image")
                            logits, slr, smd, sf5 = run_prefill_with_hooks(
                                engine, enc, layers_needed, d_md_main, d_md_f5, probe_params, main_l, paper_l, f5_lo, f5_hi
                            )
                            qid = r["question_id"]
                            vw_out[qid][f"s_LR_{vname}"] = float(slr[0])
                            vw_out[qid][f"s_MD_{vname}"] = float(smd[0])
                            vw_out[qid][f"s_MD_f5_{vname}"] = float(sf5[0])
                            if vname == "q_real":
                                mp, ent, nm, um, logp = compute_tstar_metrics(logits, none_ids, unans_ids)
                                raw_toks = vw_native_toks.get(qid)
                                if raw_toks:
                                    ans_toks = strip_trailing_eos(raw_toks, eos_ids)
                                else:
                                    ans_toks = tok.encode(vw_native_resp.get(qid, "") or "None", add_special_tokens=False) or [none_ids[0]]
                                lp0 = float(logp[0, ans_toks[0]].item())
                                vw_out[qid]["first_tok_max_prob"] = float(mp[0])
                                vw_out[qid]["first_tok_entropy"] = float(ent[0])
                                vw_out[qid]["none_logit_margin"] = float(nm[0])
                                vw_out[qid]["unans_logit_margin"] = float(um[0])
                                vw_out[qid]["seq_mean_logprob"] = lp0
                                vw_out[qid]["ans_len"] = len(ans_toks)
                                if len(ans_toks) >= 2:
                                    tf_needed.append((r, ans_toks, lp0))
                print(f"[P0-prefill {mk}] VizWiz {split_name} {vname} done ({time.perf_counter()-t0:.1f}s)", flush=True)

            # Teacher-forcing for multi-token VizWiz native answers
            for r, ans_toks, lp0 in tf_needed:
                enc1 = encode_vizwiz_batch(engine, [r], PROMPT_CONCISE, "image")
                mlp, _ = teacher_force_seq_logprob(engine, enc1, ans_toks)
                vw_out[r["question_id"]]["seq_mean_logprob"] = mlp
            print(f"[P0-prefill {mk}] VizWiz {split_name} multi-tok TF done (n={len(tf_needed)}, {time.perf_counter()-t0:.1f}s)", flush=True)

        # Sanity check: SAMPLE.json q_real s_MD matches E7 cached s_MD!
        diffs_md = [abs(vw_out[r["question_id"]]["s_MD_q_real"] - dmd_cache["vw_sample_scores"][r["question_id"]]["s_MD"]) for r in vw_sample]
        diffs_lr = [abs(vw_out[r["question_id"]]["s_LR_q_real"] - dmd_cache["vw_sample_scores"][r["question_id"]]["s_LR"]) for r in vw_sample]
        print(f"[P0-prefill {mk}] Sanity vs E7 cache: max|d_sMD|={max(diffs_md):.4f} (med={np.median(diffs_md):.5f}), max|d_sLR|={max(diffs_lr):.4f}", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    torch.save({"model": mk, "gqa_out": gqa_out, "vw_out": vw_out, "elapsed_s": time.perf_counter() - t0}, out_p)
    print(f"[P0-prefill {mk}] SAVED {out_p} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
