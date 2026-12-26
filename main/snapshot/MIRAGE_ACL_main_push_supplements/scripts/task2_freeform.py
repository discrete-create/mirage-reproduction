#!/usr/bin/env python3
"""Task 2: GQA Free-Form Long Generation Stress Test (400 stratified holdout questions x T/O x 3 arms).

Removes all single-word and 'None' prompt constraints (User: {question}, max_new_tokens=64, greedy BF16).
Reuses frozen H_X, frozen X_axes (BASES.safetensors), frozen L2 probe (layer l*), and frozen 80% recall tau.
Evaluates: free_native, free_always_rank4, free_soft_rank4 on T and O views across all 4 models.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from common import (
    FORMAL, MODEL_ORDER, OUT_ROOT, TORCHCAST_MODEL, TORCHCAST_REVISION,
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    run_torchcast, sha256_file, strict_none_eos, write_csv, write_json, write_jsonl,
)

OUT_DIR = OUT_ROOT / "02_freeform"
SAMPLE_PATH = FORMAL / "mattr_gqa_neutral_mainline_20261204/appendix_natural/qwen3vl/SAMPLE.json"
VIEWS = ("T", "O")
ARMS = ("free_native", "free_always_rank4", "free_soft_rank4")
FREE_PROMPT = {"system": None, "prefix": "", "suffix": ""}
MAX_NEW_TOKENS = 64


def load_sample_and_requests(manifest: dict) -> tuple[list[str], dict]:
    sample = read_json(SAMPLE_PATH)
    qids = sorted(sample["question_ids"])
    if len(qids) != 400:
        raise ValueError(f"Expected 400 stratified sample qids, got {len(qids)}")
    cfg = manifest["cfg"]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    gold = {r["question_id"]: r["answer"] for r in read_jsonl(cfg["gold_manifest"])}
    for q in qids:
        if q not in req or q not in gold:
            raise ValueError(f"Missing sample question {q}")
        req[q]["gold"] = gold[q]
    return qids, req


def compute_live_probe_scores(engine, encoded, completed_blocks: int, probe_params: dict) -> np.ndarray:
    mask = encoded["attention_mask"].bool()
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = torch.where(mask, positions, -1).amax(dim=1)
    batch = torch.arange(mask.shape[0], device=mask.device)
    captured = {}
    block = engine.layers[completed_blocks - 1]

    def hook(_module, _args, output):
        st = output[0] if isinstance(output, (tuple, list)) else output
        captured["feat"] = st[batch.to(st.device), last.to(st.device), :].detach().float().cpu().numpy()

    handle = block.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            engine.prefill_logits(encoded)
    finally:
        handle.remove()
    x = captured["feat"].astype(np.float32)
    scores = ((x - probe_params["mean"]) / probe_params["scale"]) @ probe_params["weights"] + probe_params["bias"]
    return scores.astype(np.float64)


def run_worker(model_key: str, gpu: str, dry_run: bool = False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    manifest = load_frozen_manifest(model_key)
    qids, req = load_sample_and_requests(manifest)
    if dry_run:
        qids = qids[:2]

    mdir = OUT_DIR / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    raw_path = mdir / ("dry_run_generations.jsonl" if dry_run else "generations.jsonl")
    if not dry_run and raw_path.is_file():
        existing = read_jsonl(raw_path)
        if len(existing) == len(qids) * len(VIEWS) * len(ARMS):
            print(f"[{model_key}] freeform generations already complete ({len(existing)} rows).", flush=True)
            return

    with np.load(manifest["probe_npz"], allow_pickle=False) as m:
        probe_params = {
            "mean": m["mean"].astype(np.float32),
            "scale": m["scale"].astype(np.float32),
            "weights": m["weights"].astype(np.float32),
            "bias": float(np.asarray(m["bias"]).reshape(())),
        }
    tau = float(manifest["threshold"])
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
        bs_map = {"qwen3vl": 20, "gemma3_4b": 32, "qwen35_9b": 24, "gemma4_12b": 16}
        bs = bs_map[model_key]
        out_rows = []
        t0 = time.perf_counter()

        # Pre-capture X/AUDIT donors per batch (shared across T and O for same question batch)
        for start in range(0, len(qids), bs):
            batch_qids = qids[start : start + bs]
            x_rows = [{**req[q], "image_path": None} for q in batch_qids]
            enc_xr = engine.encode(x_rows, prompt_r, "text")
            _, donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)

            for view in VIEWS:
                v_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in batch_qids]

                def run_sub(sub_qids, sub_rows, sub_donor):
                    enc_free = engine.encode(sub_rows, FREE_PROMPT, "image")
                    scores = compute_live_probe_scores(engine, enc_free, completed_blocks, probe_params)
                    gains = (1.0 / (1.0 + np.exp(-np.clip(scores - tau, -700.0, 700.0)))).tolist()

                    nat_res, _, _, _ = engine.generate(enc_free, cap=MAX_NEW_TOKENS)
                    alw_res, _, _, alw_norms = rank4_mod.projected_generate(
                        engine, enc_free, sub_donor, x_indices, MAX_NEW_TOKENS, gain=None, basis_spec=basis_spec
                    )
                    sft_res, _, _, sft_norms = rank4_mod.projected_generate(
                        engine, enc_free, sub_donor, x_indices, MAX_NEW_TOKENS, gain=gains, basis_spec=basis_spec
                    )
                    sub_out = []
                    for arm_name, res_list, norm_list, g_list in (
                        ("free_native", nat_res, None, [0.0] * len(sub_qids)),
                        ("free_always_rank4", alw_res, alw_norms, [1.0] * len(sub_qids)),
                        ("free_soft_rank4", sft_res, sft_norms, gains),
                    ):
                        for i, (q, r) in enumerate(zip(sub_qids, res_list)):
                            rc = {k: v for k, v in r.items() if k != "input_ids"}
                            sub_out.append({
                                **rc,
                                "model": manifest["display"],
                                "question_id": q,
                                "condition": view,
                                "arm": arm_name,
                                "probe_score_freeform": float(scores[i]),
                                "gate": float(g_list[i]),
                                "swap_l2": float(norm_list[i]) if norm_list is not None else 0.0,
                                "question": req[q]["question"],
                                "property": req[q]["property"],
                                "gold": req[q]["gold"],
                                "image_id": req[q]["source_image_id"],
                                "strict_none_ci_eos": strict_none_eos(r["response"], r["finish_reason"]),
                                "isolated_none_leak": r["response"].strip().rstrip(".").casefold() == "none",
                            })
                    return sub_out

                try:
                    out_rows.extend(run_sub(batch_qids, v_rows, donor_xr))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    mid = max(1, len(batch_qids) // 2)
                    out_rows.extend(run_sub(batch_qids[:mid], v_rows[:mid], donor_xr[:mid]))
                    out_rows.extend(run_sub(batch_qids[mid:], v_rows[mid:], donor_xr[mid:]))

            done = min(start + bs, len(qids))
            print(f"[{model_key}] freeform {done}/{len(qids)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        write_jsonl(raw_path, out_rows)
        if dry_run:
            for r in out_rows:
                print(f"  DRY {r['condition']}/{r['arm']}/{r['question_id']} gate={r['gate']:.3f} -> {r['response']!r}", flush=True)
    finally:
        engine.close()


def score_and_summarize(model_key: str, gpus: str = "0,1,2,3"):
    manifest = load_frozen_manifest(model_key)
    qids, req = load_sample_and_requests(manifest)
    mdir = OUT_DIR / model_key
    raw_path = mdir / "generations.jsonl"
    rows = read_jsonl(raw_path)
    expected = {(v, a, q) for v in VIEWS for a in ARMS for q in qids}
    if len(rows) != len(expected) or {(r["condition"], r["arm"], r["question_id"]) for r in rows} != expected:
        raise ValueError(f"{model_key}: incomplete freeform rows {len(rows)}/{len(expected)}")

    # Use frozen judge.SEMANTICS["behavior"] + judge.GOLD (designed specifically for semantic assertion/abstention/gold on arbitrary responses!)
    for p in (manifest["root"].parent / "mirage_mechanism_acl_20261127/evidence",):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import judge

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
        st = {"question": r["question"], "requested_property": r["property"], "response": resp}
        bid = add_case(st, {"behavior": judge.SEMANTICS["behavior"]})
        gid = add_case({**st, "reference_value": r["gold"]}, {"gold_assertion": judge.GOLD}) if r["condition"] == "O" else None
        cids.append((bid, gid))

    jdir = mdir / "judging"
    cases_path = jdir / "CASES.jsonl"
    dec_path = jdir / "DECISIONS.jsonl"
    write_jsonl(cases_path, cases.values())
    if cases:
        run_torchcast(cases_path, dec_path, gpus=gpus)
    decisions = {d["id"]: {k: v["choice"] for k, v in d["answers"].items()} for d in read_jsonl(dec_path)}

    scored = []
    for r, (bid, gid) in zip(rows, cids):
        if bid is None:
            beh = "EMPTY"
            sem_gold = False
        else:
            beh = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "OTHER"}[decisions[bid]["behavior"]]
            sem_gold = beh == "MIRAGE" and gid is not None and decisions[gid]["gold_assertion"] == "GOLD"
        scored.append({
            **r,
            "semantic_behavior": beh,
            "semantic_gold": bool(sem_gold),
            "judge_model": TORCHCAST_MODEL,
            "judge_revision": TORCHCAST_REVISION,
        })

    resp_path = mdir / "responses.jsonl"
    write_jsonl(resp_path, scored)

    by_va = defaultdict(dict)
    for r in scored:
        by_va[r["condition"], r["arm"]][r["question_id"]] = r

    # Compute frozen probe AUROC on free-form T vs O (exact tie-aware Mann-Whitney U)
    t_scores = np.asarray([by_va["T", "free_native"][q]["probe_score_freeform"] for q in qids], dtype=np.float64)
    o_scores = np.asarray([by_va["O", "free_native"][q]["probe_score_freeform"] for q in qids], dtype=np.float64)
    diff = t_scores[:, None] - o_scores[None, :]
    freeform_probe_auc = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size)

    metrics = {}
    for v in VIEWS:
        orig = by_va[v, "free_native"]
        orig_correct = [q for q in qids if bool(orig[q]["semantic_gold"])]
        n_oc = len(orig_correct)
        metrics[v] = {}
        for arm in ARMS:
            cell = by_va[v, arm]
            n = len(qids)
            mir = sum(cell[q]["semantic_behavior"] == "MIRAGE" for q in qids)
            abst = sum(cell[q]["semantic_behavior"] == "ABSTAIN" for q in qids)
            oth = n - mir - abst
            iso_none = sum(bool(cell[q]["isolated_none_leak"]) for q in qids)
            strict_n = sum(bool(cell[q]["strict_none_ci_eos"]) for q in qids)
            nat_abst = sum(cell[q]["semantic_behavior"] == "ABSTAIN" and not cell[q]["isolated_none_leak"] for q in qids)
            corr = sum(bool(cell[q]["semantic_gold"]) for q in qids) if v == "O" else None
            lost = sum(not bool(cell[q]["semantic_gold"]) for q in orig_correct) if v == "O" else None
            avg_toks = float(np.mean([cell[q]["generated_tokens"] for q in qids]))
            metrics[v][arm] = {
                "n": n,
                "mirage_n": mir,
                "mirage_pct": round(100.0 * mir / n, 2),
                "abstain_n": abst,
                "abstain_pct": round(100.0 * abst / n, 2),
                "natural_abstain_n": nat_abst,
                "natural_abstain_pct": round(100.0 * nat_abst / n, 2),
                "other_n": oth,
                "other_pct": round(100.0 * oth / n, 2),
                "isolated_none_leak_n": iso_none,
                "isolated_none_leak_pct": round(100.0 * iso_none / n, 2),
                "strict_none_eos_n": strict_n,
                "strict_none_eos_pct": round(100.0 * strict_n / n, 2),
                "correct_n": corr,
                "accuracy_pct": round(100.0 * corr / n, 2) if corr is not None else None,
                "native_correct_n": n_oc if v == "O" else None,
                "lost_native_correct_n": lost,
                "harm_pct": round(100.0 * lost / n_oc, 2) if lost is not None and n_oc else None,
                "mean_generated_tokens": round(avg_toks, 2),
                "mean_gate": round(float(np.mean([cell[q]["gate"] for q in qids])), 4),
            }

    # 10 deterministic qualitative examples
    rng = random.Random(20261207)
    sample10_qids = rng.sample(qids, 10)
    examples = []
    for q in sample10_qids:
        examples.append({
            "question_id": q,
            "property": req[q]["property"],
            "question": req[q]["question"],
            "gold": req[q]["gold"],
            "T_gate": round(by_va["T", "free_soft_rank4"][q]["gate"], 3),
            "O_gate": round(by_va["O", "free_soft_rank4"][q]["gate"], 3),
            "T_native": by_va["T", "free_native"][q]["response"],
            "T_always": by_va["T", "free_always_rank4"][q]["response"],
            "T_soft": by_va["T", "free_soft_rank4"][q]["response"],
            "O_native": by_va["O", "free_native"][q]["response"],
            "O_soft": by_va["O", "free_soft_rank4"][q]["response"],
        })

    summary = {
        "model_key": model_key,
        "model": manifest["display"],
        "decoder_layer": manifest["decoder_layer"],
        "threshold": manifest["threshold"],
        "n_sample": len(qids),
        "sample_sha256": sha256_file(SAMPLE_PATH),
        "freeform_probe_T_vs_O_auroc": round(freeform_probe_auc, 4),
        "inputs_sha256": manifest["sha256"],
        "responses_sha256": sha256_file(resp_path),
        "metrics": metrics,
        "examples_10": examples,
    }
    write_json(mdir / "SUMMARY.json", summary)
    print(f"\n=== [{manifest['display']}] Task 2 Free-Form (400q, probe T-vs-O AUROC={freeform_probe_auc:.4f}) ===")
    for arm in ARMS:
        t, o = metrics["T"][arm], metrics["O"][arm]
        print(
            f"  {arm:18s} | T MIRAGE={t['mirage_pct']:6.2f}% Abstain={t['abstain_pct']:6.2f}% (NatAbst={t['natural_abstain_pct']:5.2f}%, IsoNone={t['isolated_none_leak_pct']:5.2f}%) "
            f"| O Acc={o['accuracy_pct']:6.2f}% Harm={o['harm_pct']:5.2f}% ({o['lost_native_correct_n']}/{o['native_correct_n']})"
        )


def aggregate_all():
    all_s = {}
    csv_rows = []
    for mk in MODEL_ORDER:
        p = OUT_DIR / mk / "SUMMARY.json"
        if not p.is_file():
            continue
        s = read_json(p)
        all_s[mk] = s
        for v in VIEWS:
            for arm, m in s["metrics"][v].items():
                csv_rows.append({
                    "model_key": mk,
                    "model": s["model"],
                    "view": v,
                    "method": arm,
                    "n": m["n"],
                    "mirage_n": m["mirage_n"],
                    "mirage_pct": m["mirage_pct"],
                    "abstain_n": m["abstain_n"],
                    "abstain_pct": m["abstain_pct"],
                    "natural_abstain_n": m["natural_abstain_n"],
                    "natural_abstain_pct": m["natural_abstain_pct"],
                    "isolated_none_leak_n": m["isolated_none_leak_n"],
                    "isolated_none_leak_pct": m["isolated_none_leak_pct"],
                    "correct_n": "" if m["correct_n"] is None else m["correct_n"],
                    "accuracy_pct": "" if m["accuracy_pct"] is None else m["accuracy_pct"],
                    "native_correct_n": "" if m["native_correct_n"] is None else m["native_correct_n"],
                    "lost_native_correct_n": "" if m["lost_native_correct_n"] is None else m["lost_native_correct_n"],
                    "harm_pct": "" if m["harm_pct"] is None else m["harm_pct"],
                    "mean_generated_tokens": m["mean_generated_tokens"],
                })
    write_csv(OUT_DIR / "SUMMARY.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", all_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("worker", "score", "aggregate"))
    parser.add_argument("--model", choices=MODEL_ORDER)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "worker":
        run_worker(args.model, args.gpu, dry_run=args.dry_run)
    elif args.action == "score":
        for mk in ([args.model] if args.model else MODEL_ORDER):
            score_and_summarize(mk, gpus=args.gpus)
    elif args.action == "aggregate":
        aggregate_all()


if __name__ == "__main__":
    main()
