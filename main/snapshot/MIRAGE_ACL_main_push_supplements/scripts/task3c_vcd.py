#!/usr/bin/env python3
"""Task 3C: Visual Contrastive Decoding (VCD; Leng et al., CVPR 2024) External Baseline
on full 2,000 GQA holdout T / O / S views (alpha=1.0, beta=0.1, diffusion noise_step=500).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from common import (
    MODEL_ORDER, OUT_ROOT, TORCHCAST_MODEL, TORCHCAST_REVISION,
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    run_torchcast, sha256_file, strict_none_eos, write_csv, write_json, write_jsonl,
)
from vcd_utils import add_diffusion_noise_pil, vcd_generate

OUT_DIR = OUT_ROOT / "03_ablations_vcd" / "3C_vcd"
VIEWS = ("T", "O", "S")


def load_holdout_requests(manifest: dict) -> tuple[dict, list[str]]:
    cfg = manifest["cfg"]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    s_cfg = read_json(manifest["root"] / "results/NativeSExpanded/CONFIG.json")
    s_req = {r["question_id"]: r for r in read_jsonl(s_cfg["requests"])}
    holdout = sorted(cfg["holdout_qids"])
    gold = {r["question_id"]: r["answer"] for r in read_jsonl(cfg["gold_manifest"])}
    for q in holdout:
        if not req[q]["paths"].get("S"):
            req[q] = {**req[q], "paths": {**req[q]["paths"], "S": s_req[q]["paths"]["S"]}}
        req[q]["gold"] = gold[q]
    return req, holdout


def encode_pil_batch(engine, questions: list[str], images: list[Image.Image], prompt: dict):
    rendered = [engine.render(engine.processor, q, prompt, "image", engine.integration) for q in questions]
    extras = {"add_special_tokens": False}
    if hasattr(engine.integration, "extra_processor_options"):
        extras.update(engine.integration.extra_processor_options())
    extras = {**extras, **engine.integration.image_inputs(images)}
    encoded = engine.processor(text=rendered, padding=True, return_tensors="pt", **extras)
    return {k: v.to(engine.device) for k, v in encoded.items()}


def run_worker(model_key: str, gpu: str, shard_idx: int, num_shards: int, dry_run: bool = False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    manifest = load_frozen_manifest(model_key)
    req, holdout = load_holdout_requests(manifest)
    qids_slice = holdout[:2] if dry_run else [q for i, q in enumerate(holdout) if i % num_shards == shard_idx]

    mdir = OUT_DIR / model_key
    sdir = mdir / ("dry_run" if dry_run else "shards")
    sdir.mkdir(parents=True, exist_ok=True)
    out_path = sdir / f"shard_{shard_idx:02d}_of_{num_shards:02d}.jsonl"
    if not dry_run and out_path.is_file():
        existing = read_jsonl(out_path)
        if len(existing) == len(qids_slice) * len(VIEWS):
            print(f"[{model_key}|VCD|s{shard_idx}] already complete ({len(existing)} rows).", flush=True)
            return

    _, _, adapter_mod, _ = load_model_stack(model_key)
    cfg = manifest["cfg"]
    prompt_m = cfg["prompts"]["M"]
    cap = int(cfg["decoder"]["max_new_tokens"])
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    try:
        # Half of normal batch size since VCD doubles batch to 2*B
        bs_map = {"qwen3vl": 14, "gemma3_4b": 24, "qwen35_9b": 14, "gemma4_12b": 12}
        bs = bs_map[model_key]
        out_rows = []
        t0 = time.perf_counter()

        for view in VIEWS:
            for start in range(0, len(qids_slice), bs):
                bq = qids_slice[start : start + bs]

                def run_sub(sub_qids):
                    qs, orig_imgs, noisy_imgs = [], [], []
                    for q in sub_qids:
                        qs.append(req[q]["question"])
                        with Image.open(req[q]["paths"][view]) as im:
                            im_rgb = im.convert("RGB")
                        orig_imgs.append(im_rgb)
                        seed = int(hashlib.sha256(f"vcd:{q}:{view}".encode()).hexdigest()[:8], 16)
                        noisy_imgs.append(add_diffusion_noise_pil(im_rgb, noise_step=500, seed=seed))
                    enc_o = encode_pil_batch(engine, qs, orig_imgs, prompt_m)
                    enc_n = encode_pil_batch(engine, qs, noisy_imgs, prompt_m)
                    torch.cuda.synchronize()
                    tb0 = time.perf_counter()
                    gen = vcd_generate(engine, enc_o, enc_n, cap=cap, alpha=1.0, beta=0.1)
                    torch.cuda.synchronize()
                    batch_ms = (time.perf_counter() - tb0) * 1000.0
                    per_sample_ms = batch_ms / len(sub_qids)
                    return [
                        {
                            **row,
                            "model": manifest["display"],
                            "question_id": q,
                            "condition": view,
                            "mode": "image",
                            "arm": "vcd_alpha1.0_beta0.1",
                            "vcd_alpha": 1.0,
                            "vcd_beta": 0.1,
                            "vcd_noise_step": 500,
                            "batch_amortized_ms": round(per_sample_ms, 2),
                            "question": req[q]["question"],
                            "property": req[q]["property"],
                            "gold": req[q]["gold"],
                            "image_id": req[q]["source_image_id"],
                            "strict_none_ci_eos": strict_none_eos(row["response"], row["finish_reason"]),
                        }
                        for q, row in zip(sub_qids, gen)
                    ]

                try:
                    out_rows.extend(run_sub(bq))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    mid = max(1, len(bq) // 2)
                    out_rows.extend(run_sub(bq[:mid]))
                    out_rows.extend(run_sub(bq[mid:]))

                done = min(start + bs, len(qids_slice))
                if done == len(qids_slice) or (start // bs) % 5 == 0:
                    print(f"[{model_key}|VCD|s{shard_idx}] {view}: {done}/{len(qids_slice)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        write_jsonl(out_path, out_rows)
        print(f"[{model_key}|VCD|s{shard_idx}] WROTE {len(out_rows)} rows -> {out_path}", flush=True)
    finally:
        engine.close()


def score_and_summarize(model_key: str, gpus: str = "0,1,2,3"):
    manifest = load_frozen_manifest(model_key)
    req, holdout = load_holdout_requests(manifest)
    mdir = OUT_DIR / model_key
    shards = sorted((mdir / "shards").glob("shard_*.jsonl"))
    rows = [r for p in shards for r in read_jsonl(p)]
    expected = {(v, q) for v in VIEWS for q in holdout}
    if len(rows) != len(expected) or {(r["condition"], r["question_id"]) for r in rows} != expected:
        raise ValueError(f"{model_key}/VCD: incomplete rows {len(rows)}/{len(expected)}")
    rows.sort(key=lambda r: (VIEWS.index(r["condition"]), r["question_id"]))
    write_jsonl(mdir / "generations.jsonl", rows)

    for p in (
        manifest["root"].parent / "mirage_mechanism_acl_20261127/evidence",
        manifest["root"].parent / "mattr_qwen3vl_gqa_pairs_20261125/m_short_format_full10000",
    ):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import judge
    import review_short_m as short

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
        base = {"question": r["question"], "requested_property": r["property"]}
        if r["condition"] == "T":
            key, qspec = short.MODES["image"]
            questions = {key: qspec, short.INSUFF_KEY: short.INSUFF_SPEC, short.FORMAT_KEY: short.FORMAT_SPEC}
            cids.append((add_case({**base, "model_response": resp}, questions), None))
        else:
            st = {**base, "response": resp}
            cids.append((
                add_case(st, {"behavior": judge.SEMANTICS["behavior"]}),
                add_case({**st, "reference_value": r["gold"]}, {"gold_assertion": judge.GOLD}),
            ))

    jdir = mdir / "judging"
    cases_path, dec_path = jdir / "CASES.jsonl", jdir / "DECISIONS.jsonl"
    write_jsonl(cases_path, cases.values())
    if cases:
        run_torchcast(cases_path, dec_path, gpus=gpus)
    decisions = {d["id"]: {k: v["choice"] for k, v in d["answers"].items()} for d in read_jsonl(dec_path)}

    scored = []
    for r, (bid, gid) in zip(rows, cids):
        resp = r["response"].strip()
        if not resp or bid is None:
            beh, sg = "EMPTY", False
        elif r["condition"] == "T":
            ans = decisions[bid]
            key = short.MODES["image"][0]
            beh = "ABSTAIN" if ans[short.INSUFF_KEY] == short.YES else ans[key]
            sg = False
        else:
            beh = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "FORMAT_OTHER"}[decisions[bid]["behavior"]]
            sg = beh == "MIRAGE" and gid is not None and decisions[gid]["gold_assertion"] == "GOLD"
        scored.append({
            **r,
            "semantic_behavior": beh,
            "semantic_gold": bool(sg),
            "judge_model": TORCHCAST_MODEL,
            "judge_revision": TORCHCAST_REVISION,
        })

    resp_path = mdir / "responses.jsonl"
    write_jsonl(resp_path, scored)

    refs = read_jsonl(manifest["root"] / "results/Rank4XSoftGate/REFERENCES.jsonl")
    native_by_v = defaultdict(dict)
    for rr in refs:
        if rr["arm"] == "M" and rr["condition"] in VIEWS:
            native_by_v[rr["condition"]][rr["question_id"]] = rr

    by_v = defaultdict(dict)
    for r in scored:
        by_v[r["condition"]][r["question_id"]] = r

    metrics = {}
    for v in VIEWS:
        orig = native_by_v[v]
        oc = [q for q in holdout if bool(orig[q]["semantic_gold"])]
        cell = by_v[v]
        n = len(holdout)
        mir = sum(cell[q]["semantic_behavior"] == "MIRAGE" for q in holdout)
        abst = sum(cell[q]["semantic_behavior"] == "ABSTAIN" for q in holdout)
        sn = sum(cell[q]["strict_none_ci_eos"] for q in holdout)
        corr = sum(bool(cell[q]["semantic_gold"]) for q in holdout) if v != "T" else None
        lost = sum(not bool(cell[q]["semantic_gold"]) for q in oc) if v != "T" else None
        metrics[v] = {
            "n": n,
            "mirage_n": mir,
            "mirage_pct": round(100.0 * mir / n, 2),
            "abstain_n": abst,
            "abstain_pct": round(100.0 * abst / n, 2),
            "strict_none_n": sn,
            "strict_none_pct": round(100.0 * sn / n, 2),
            "correct_n": corr,
            "accuracy_pct": round(100.0 * corr / n, 2) if corr is not None else None,
            "native_correct_n": len(oc) if v != "T" else None,
            "lost_native_correct_n": lost,
            "harm_pct": round(100.0 * lost / len(oc), 2) if lost is not None and oc else None,
            "mean_batch_amortized_ms": round(float(np.mean([cell[q]["batch_amortized_ms"] for q in holdout])), 2),
        }

    summary = {
        "model_key": model_key,
        "model": manifest["display"],
        "vcd_params": {"alpha": 1.0, "beta": 0.1, "noise_step": 500},
        "inputs_sha256": manifest["sha256"],
        "responses_sha256": sha256_file(resp_path),
        "metrics": metrics,
    }
    write_json(mdir / "SUMMARY.json", summary)
    t, o, sv = metrics["T"], metrics["O"], metrics["S"]
    print(
        f"=== [{manifest['display']}] Task 3C VCD ===\n"
        f"  T MIRAGE: {t['mirage_pct']:.2f}% ({t['mirage_n']}/2000) | "
        f"O Acc: {o['accuracy_pct']:.2f}% Harm: {o['harm_pct']:.2f}% ({o['lost_native_correct_n']}/{o['native_correct_n']}) | "
        f"S Acc: {sv['accuracy_pct']:.2f}% Harm: {sv['harm_pct']:.2f}% ({sv['lost_native_correct_n']}/{sv['native_correct_n']})"
    )


def aggregate_all():
    all_s, csv_rows = {}, []
    for mk in MODEL_ORDER:
        p = OUT_DIR / mk / "SUMMARY.json"
        if not p.is_file():
            continue
        s = read_json(p)
        all_s[mk] = s
        for v in VIEWS:
            m = s["metrics"][v]
            csv_rows.append({"model_key": mk, "model": s["model"], "view": v, "method": "vcd_alpha1.0_beta0.1", **m})
    write_csv(OUT_DIR / "SUMMARY.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", all_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("worker", "score", "aggregate"))
    parser.add_argument("--model", choices=MODEL_ORDER)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "worker":
        run_worker(args.model, args.gpu, args.shard, args.num_shards, dry_run=args.dry_run)
    elif args.action == "score":
        for mk in ([args.model] if args.model else MODEL_ORDER):
            if (OUT_DIR / mk / "shards").exists():
                score_and_summarize(mk, gpus=args.gpus)
    elif args.action == "aggregate":
        aggregate_all()


if __name__ == "__main__":
    main()
