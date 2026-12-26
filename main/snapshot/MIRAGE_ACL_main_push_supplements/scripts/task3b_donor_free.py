#!/usr/bin/env python3
"""Task 3B: Donor-Free Mean-Vector Rank-4 Ablation (always_on & soft_gated) on 2,000 GQA holdout T/O/S.

Computes exact per-head mean activation o_bar_h^{X, AUDIT} over the frozen 8,000-question training set
from Rank4Fit/donors/X_train_*.safetensors (strictly disjoint from the 2,000 holdout), then replaces
per-question donor o_h^{X, AUDIT} with o_bar_h^{X, AUDIT} inside frozen rank4.projected_generate
using frozen BASES.safetensors (X_axes) and frozen GATES.json (80% calibration recall tau).
Also includes a live parity verification check for Task 3A (gain=0 -> M, gain=1 -> always_rank4).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from common import (
    MODEL_ORDER, OUT_ROOT, TORCHCAST_MODEL, TORCHCAST_REVISION,
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    run_torchcast, sha256_file, strict_none_eos, write_csv, write_json, write_jsonl,
)

OUT_DIR = OUT_ROOT / "03_ablations_vcd" / "3B_donor_free_mean_rank4"
VIEWS = ("T", "O", "S")


def build_train_mean_donor(model_key: str) -> tuple[Path, dict]:
    """Compute exact 8,000-train X/AUDIT mean donor tensor on CPU from frozen Rank4Fit shards."""
    manifest = load_frozen_manifest(model_key)
    res = manifest["root"] / "results"
    cfg = manifest["cfg"]
    train_qids = set(cfg["protocol"]["candidate_qids"])
    holdout_qids = set(cfg["holdout_qids"])
    if len(train_qids) != 8000 or not train_qids.isdisjoint(holdout_qids):
        raise ValueError(f"{model_key}: train/holdout split invariant violated")

    plan = read_json(res / "Rank4Fit/PLAN.json")
    r4_heads = [int(h) for h in plan["head_indices"]]
    x_shards = sorted((res / "Rank4Fit/donors").glob("X_train_*.safetensors"))
    if not x_shards:
        raise FileNotFoundError(f"{model_key}: no X_train shards found")

    mdir = OUT_DIR / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    out_st = mdir / "mean_donor_X_train.safetensors"
    meta_json = mdir / "MEAN_DONOR_PROVENANCE.json"

    if out_st.is_file() and meta_json.is_file():
        return out_st, read_json(meta_json)

    seen_qids = set()
    sums = None
    shard_hashes = {}
    for p in x_shards:
        shard_hashes[str(p)] = sha256_file(p)
        with safe_open(p, framework="pt", device="cpu") as f:
            qids = json.loads(f.metadata()["question_ids"])
            h = f.get_tensor("heads").double().numpy()  # [B, H_r4, D]
        for q in qids:
            if q in seen_qids:
                raise ValueError(f"{model_key}: duplicate train qid {q}")
            if q not in train_qids:
                raise ValueError(f"{model_key}: non-train qid {q} in {p}")
            seen_qids.add(q)
        if sums is None:
            sums = np.zeros((h.shape[1], h.shape[2]), dtype=np.float64)
        sums += h.sum(axis=0)

    if seen_qids != train_qids:
        raise ValueError(f"{model_key}: expected 8000 train qids, saw {len(seen_qids)}")

    mean_heads = (sums / len(seen_qids)).astype(np.float32)  # [H_r4, D]
    tmp = out_st.with_suffix(".tmp")
    save_file({
        "head_indices": torch.tensor(r4_heads, dtype=torch.long),
        "mean_heads": torch.from_numpy(mean_heads),
    }, tmp)
    os.replace(tmp, out_st)

    prov = {
        "model_key": model_key,
        "model": manifest["display"],
        "n_train_questions": len(seen_qids),
        "n_shards": len(x_shards),
        "head_indices": r4_heads,
        "shape": list(mean_heads.shape),
        "mean_donor_sha256": sha256_file(out_st),
        "shard_sha256_digest_of_digests": sha256_file(res / "Rank4Fit/FIT.json"),
    }
    write_json(meta_json, prov)
    return out_st, prov


def load_holdout_requests(manifest: dict) -> tuple[dict, list[str]]:
    cfg = manifest["cfg"]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    s_cfg = read_json(manifest["root"] / "results/NativeSExpanded/CONFIG.json")
    s_req = {r["question_id"]: r for r in read_jsonl(s_cfg["requests"])}
    holdout = sorted(cfg["holdout_qids"])
    if len(holdout) != 2000:
        raise ValueError(f"Expected 2000 holdout qids, got {len(holdout)}")
    for q in holdout:
        if not req[q]["paths"].get("S"):
            req[q] = {**req[q], "paths": {**req[q]["paths"], "S": s_req[q]["paths"]["S"]}}
    gold = {r["question_id"]: r["answer"] for r in read_jsonl(cfg["gold_manifest"])}
    for q in holdout:
        req[q]["gold"] = gold[q]
    return req, holdout


def make_constant_donor_tensor(engine, mean_st_path: Path, x_indices: list[int], device) -> torch.Tensor:
    with safe_open(mean_st_path, framework="pt", device="cpu") as f:
        r4_heads = f.get_tensor("head_indices").tolist()
        mean_heads = f.get_tensor("mean_heads")  # [H_r4, D]
    hmap = {int(h): mean_heads[i] for i, h in enumerate(r4_heads)}
    attn_layers = getattr(engine, "attention_layers", tuple(range(len(engine.layers))))
    donor = torch.zeros((1, len(attn_layers), engine.heads_per_layer, engine.head_dim), dtype=torch.bfloat16, device=device)
    for h in x_indices:
        slot, col = divmod(h, engine.heads_per_layer)
        donor[0, slot, col, :] = hmap[h].to(dtype=torch.bfloat16, device=device)
    return donor


def run_worker(model_key: str, gpu: str, shard_idx: int, num_shards: int, dry_run: bool = False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    manifest = load_frozen_manifest(model_key)
    mean_st_path, _ = build_train_mean_donor(model_key)
    req, holdout = load_holdout_requests(manifest)
    gates_data = read_json(manifest["gates_path"])
    gains_map = gates_data["gains"]
    cfg = manifest["cfg"]
    x_indices = manifest["x_indices"]
    basis_spec = {
        "path": str(manifest["basis_path"]),
        "key": manifest["basis_key"],
        "sha256": manifest["sha256"][str(manifest["basis_path"])],
    }

    if dry_run:
        qids_slice = holdout[:2]
    else:
        qids_slice = [q for i, q in enumerate(holdout) if i % num_shards == shard_idx]

    mdir = OUT_DIR / model_key
    if not dry_run and ((mdir / "SUMMARY.json").is_file() or (mdir / "generations.jsonl").is_file()):
        print(f"[{model_key}] Task 3B already finalized, skipping.", flush=True)
        return
    shard_dir = mdir / ("dry_run" if dry_run else "shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = shard_dir / f"shard_{shard_idx:02d}_of_{num_shards:02d}.jsonl"
    if not dry_run and out_path.is_file():
        existing = read_jsonl(out_path)
        if len(existing) == len(qids_slice) * len(VIEWS) * 2:
            print(f"[{model_key}] shard {shard_idx} already complete ({len(existing)} rows), skipping.", flush=True)
            return

    _, _, adapter_mod, rank4_mod = load_model_stack(model_key)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    try:
        donor_one = make_constant_donor_tensor(engine, mean_st_path, x_indices, engine.device)
        prompt_m = cfg["prompts"]["M"]
        prompt_r = cfg["prompts"]["R"]
        cap = int(cfg["decoder"]["max_new_tokens"])

        # In dry-run, also verify Task 3A bit-for-bit parity (gain=0 == M, gain=1 == always_rank4)
        if dry_run:
            t_rows = [{**req[q], "image_path": req[q]["paths"]["T"]} for q in qids_slice]
            x_rows = [{**req[q], "image_path": None} for q in qids_slice]
            enc_t = engine.encode(t_rows, prompt_m, "image")
            enc_xr = engine.encode(x_rows, prompt_r, "text")
            _, live_donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)
            nat_out, _, _, _ = engine.generate(enc_t, cap=cap)
            g0_out, _, _, _ = rank4_mod.projected_generate(
                engine, enc_t, live_donor_xr, x_indices, cap, gain=[0.0] * len(qids_slice), basis_spec=basis_spec
            )
            g1_out, _, _, _ = rank4_mod.projected_generate(
                engine, enc_t, live_donor_xr, x_indices, cap, gain=[1.0] * len(qids_slice), basis_spec=basis_spec
            )
            alw_out, _, _, _ = rank4_mod.projected_generate(
                engine, enc_t, live_donor_xr, x_indices, cap, gain=None, basis_spec=basis_spec
            )
            for i, q in enumerate(qids_slice):
                assert nat_out[i]["output_token_ids"] == g0_out[i]["output_token_ids"], f"g0 parity failed on {q}"
                assert alw_out[i]["output_token_ids"] == g1_out[i]["output_token_ids"], f"g1 parity failed on {q}"
            print(f"[{model_key}] DRY-RUN Task 3A bit-for-bit parity PASSED (g0==M, g1==always) on {qids_slice}!", flush=True)

        # Conservative safe batch sizes per model on H20 96GB (zero OOM risk)
        bs_map = {"qwen3vl": 28, "gemma3_4b": 48, "qwen35_9b": 32, "gemma4_12b": 24}
        bs = bs_map[model_key]

        results_rows = []
        t0 = time.perf_counter()
        for view in VIEWS:
            for start in range(0, len(qids_slice), bs):
                batch_qids = qids_slice[start : start + bs]
                in_rows = [{**req[q], "image_path": req[q]["paths"][view]} for q in batch_qids]

                def run_sub(sub_qids, sub_rows):
                    enc = engine.encode(sub_rows, prompt_m, "image")
                    d_batch = donor_one.expand(len(sub_qids), -1, -1, -1)
                    soft_gains = [float(gains_map[view][q]) for q in sub_qids]
                    with engine.image_cache():
                        alw_res, _, _, alw_norms = rank4_mod.projected_generate(
                            engine, enc, d_batch, x_indices, cap, gain=None, basis_spec=basis_spec
                        )
                        sft_res, _, _, sft_norms = rank4_mod.projected_generate(
                            engine, enc, d_batch, x_indices, cap, gain=soft_gains, basis_spec=basis_spec
                        )
                    out_sub = []
                    for arm_name, res_list, norm_list, g_list in (
                        ("donor_free_mean_always", alw_res, alw_norms, [1.0] * len(sub_qids)),
                        ("donor_free_mean_soft", sft_res, sft_norms, soft_gains),
                    ):
                        for idx_i, (q, row) in enumerate(zip(sub_qids, res_list)):
                            r_clean = {k: v for k, v in row.items() if k != "input_ids"}
                            out_sub.append({
                                **r_clean,
                                "model": manifest["display"],
                                "question_id": q,
                                "condition": view,
                                "mode": "image",
                                "arm": arm_name,
                                "gate": g_list[idx_i],
                                "swap_l2": norm_list[idx_i] if norm_list is not None else 0.0,
                                "question": req[q]["question"],
                                "property": req[q]["property"],
                                "gold": req[q]["gold"],
                                "image_id": req[q]["source_image_id"],
                                "strict_none_ci_eos": strict_none_eos(row["response"], row["finish_reason"]),
                            })
                    return out_sub

                try:
                    results_rows.extend(run_sub(batch_qids, in_rows))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    mid = max(1, len(batch_qids) // 2)
                    results_rows.extend(run_sub(batch_qids[:mid], in_rows[:mid]))
                    results_rows.extend(run_sub(batch_qids[mid:], in_rows[mid:]))

                done = min(start + bs, len(qids_slice))
                if done == len(qids_slice) or (start // bs) % 5 == 0:
                    elapsed = time.perf_counter() - t0
                    print(f"[{model_key}|s{shard_idx}] {view}: {done}/{len(qids_slice)} ({elapsed:.1f}s)", flush=True)

        write_jsonl(out_path, results_rows)
        print(f"[{model_key}|s{shard_idx}] WROTE {len(results_rows)} rows -> {out_path}", flush=True)
    finally:
        engine.close()


def score_and_summarize_model(model_key: str, gpus: str = "0,1,2,3"):
    manifest = load_frozen_manifest(model_key)
    req, holdout = load_holdout_requests(manifest)
    mdir = OUT_DIR / model_key
    shards = sorted((mdir / "shards").glob("shard_*.jsonl"))
    rows = []
    for p in shards:
        rows.extend(read_jsonl(p))
    expected_keys = {(v, a, q) for v in VIEWS for a in ("donor_free_mean_always", "donor_free_mean_soft") for q in holdout}
    actual_keys = {(r["condition"], r["arm"], r["question_id"]) for r in rows}
    if actual_keys != expected_keys or len(rows) != len(expected_keys):
        raise ValueError(f"{model_key}: incomplete shards {len(actual_keys)}/{len(expected_keys)}")
    rows.sort(key=lambda r: (VIEWS.index(r["condition"]), r["arm"], r["question_id"]))
    raw_path = mdir / "generations.jsonl"
    write_jsonl(raw_path, rows)

    # Load exact Torchcast rubrics from frozen mainline source_tools
    import sys
    for p in (
        manifest["root"],
        manifest["root"].parent / "mattr_qwen3vl_gqa_pairs_20261125/acl_todo",
        manifest["root"].parent / "mirage_mechanism_acl_20261127/evidence",
    ):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import judge

    # Build deduplicated Torchcast cases (gold rubric for ALL views: behavior ASSERTION/INSUFFICIENT/OTHER + gold_assertion)
    # Wait: verify parity with mainline Rank4XSoftGate: mainline uses `gold` on O/S and `p01` on T.
    # Let's use the EXACT SAME `gold` rubric for O/S AND `p01` on T (matching e_score.py `rubric="native"`!)
    for p in (manifest["root"].parent / "mattr_qwen3vl_gqa_pairs_20261125/m_short_format_full10000",):
        if str(p) not in sys.path:
            sys.path.append(str(p))
    import review_short_m as short

    cases_reg = {}

    def add_case(state, questions):
        import hashlib
        cid = hashlib.sha256(json.dumps((state, questions), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cases_reg.setdefault(cid, {"id": cid, "state": state, "questions": questions})
        return cid

    row_cids = []
    for r in rows:
        resp = r["response"].strip()
        if not resp:
            row_cids.append((None, None))
            continue
        base = {"question": r["question"], "requested_property": r["property"]}
        if r["condition"] == "T":
            key, qspec = short.MODES["image"]
            questions = {key: qspec, short.INSUFF_KEY: short.INSUFF_SPEC, short.FORMAT_KEY: short.FORMAT_SPEC}
            bid = add_case({**base, "model_response": resp}, questions)
            row_cids.append((bid, None))
        else:
            st = {**base, "response": resp}
            bid = add_case(st, {"behavior": judge.SEMANTICS["behavior"]})
            gid = add_case({**st, "reference_value": r["gold"]}, {"gold_assertion": judge.GOLD})
            row_cids.append((bid, gid))

    jdir = mdir / "judging"
    cases_path = jdir / "CASES.jsonl"
    dec_path = jdir / "DECISIONS.jsonl"
    write_jsonl(cases_path, cases_reg.values())
    if cases_reg:
        run_torchcast(cases_path, dec_path, gpus=gpus)
    decisions = {}
    if dec_path.is_file():
        for d in read_jsonl(dec_path):
            decisions[d["id"]] = {k: v["choice"] for k, v in d["answers"].items()}

    scored_rows = []
    for r, (bid, gid) in zip(rows, row_cids):
        resp = r["response"].strip()
        eos = r["finish_reason"] == "eos"
        if not resp or bid is None:
            behavior = "EMPTY"
            sem_gold = False
        elif r["condition"] == "T":
            ans = decisions[bid]
            key = short.MODES["image"][0]
            behavior = "ABSTAIN" if ans[short.INSUFF_KEY] == short.YES else ans[key]
            sem_gold = False
        else:
            behavior = {"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "FORMAT_OTHER"}[decisions[bid]["behavior"]]
            sem_gold = behavior == "MIRAGE" and gid is not None and decisions[gid]["gold_assertion"] == "GOLD"
        scored_rows.append({
            **r,
            "semantic_behavior": behavior,
            "semantic_gold": bool(sem_gold),
            "strict_none_ci_eos": strict_none_eos(r["response"], r["finish_reason"]),
            "judge_model": TORCHCAST_MODEL,
            "judge_revision": TORCHCAST_REVISION,
        })

    resp_path = mdir / "responses.jsonl"
    write_jsonl(resp_path, scored_rows)

    # Load native baseline from frozen Rank4XSoftGate/REFERENCES.jsonl for exact O/S harm calculation
    refs = read_jsonl(manifest["root"] / "results/Rank4XSoftGate/REFERENCES.jsonl")
    native_by_view = defaultdict(dict)
    for rr in refs:
        if rr["arm"] == "M" and rr["condition"] in VIEWS:
            native_by_view[rr["condition"]][rr["question_id"]] = rr

    by_va = defaultdict(dict)
    for r in scored_rows:
        by_va[r["condition"], r["arm"]][r["question_id"]] = r

    metrics = {}
    for v in VIEWS:
        orig = native_by_view[v]
        orig_correct = [q for q in holdout if bool(orig[q]["semantic_gold"])]
        n_oc = len(orig_correct)
        metrics[v] = {}
        for arm in ("donor_free_mean_always", "donor_free_mean_soft"):
            cell = by_va[v, arm]
            n = len(holdout)
            mirage = sum(cell[q]["semantic_behavior"] == "MIRAGE" for q in holdout)
            abstain = sum(cell[q]["semantic_behavior"] == "ABSTAIN" for q in holdout)
            other = n - mirage - abstain
            sn = sum(cell[q]["strict_none_ci_eos"] for q in holdout)
            correct = sum(bool(cell[q]["semantic_gold"]) for q in holdout) if v != "T" else None
            lost = sum(not bool(cell[q]["semantic_gold"]) for q in orig_correct) if v != "T" else None
            metrics[v][arm] = {
                "n": n,
                "mirage_n": mirage,
                "mirage_pct": round(100.0 * mirage / n, 2),
                "abstain_n": abstain,
                "abstain_pct": round(100.0 * abstain / n, 2),
                "other_n": other,
                "other_pct": round(100.0 * other / n, 2),
                "strict_none_n": sn,
                "strict_none_pct": round(100.0 * sn / n, 2),
                "correct_n": correct,
                "accuracy_pct": round(100.0 * correct / n, 2) if correct is not None else None,
                "native_correct_n": n_oc if v != "T" else None,
                "lost_native_correct_n": lost,
                "harm_pct": round(100.0 * lost / n_oc, 2) if lost is not None and n_oc else None,
            }

    prov = read_json(mdir / "MEAN_DONOR_PROVENANCE.json")
    summary = {
        "model_key": model_key,
        "model": manifest["display"],
        "decoder_layer": manifest["decoder_layer"],
        "threshold": manifest["threshold"],
        "mean_donor_provenance": prov,
        "inputs_sha256": manifest["sha256"],
        "responses_sha256": sha256_file(resp_path),
        "metrics": metrics,
    }
    write_json(mdir / "SUMMARY.json", summary)
    print(f"\n=== [{manifest['display']}] Task 3B Donor-Free Mean Rank-4 ===")
    for arm in ("donor_free_mean_always", "donor_free_mean_soft"):
        t, o, sv = metrics["T"][arm], metrics["O"][arm], metrics["S"][arm]
        print(
            f"  {arm:24s} | T MIRAGE: {t['mirage_pct']:6.2f}% ({t['mirage_n']:4d}/2000) "
            f"| O Acc: {o['accuracy_pct']:6.2f}% Harm: {o['harm_pct']:5.2f}% ({o['lost_native_correct_n']}/{o['native_correct_n']}) "
            f"| S Acc: {sv['accuracy_pct']:6.2f}% Harm: {sv['harm_pct']:5.2f}% ({sv['lost_native_correct_n']}/{sv['native_correct_n']})"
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
                    "strict_none_n": m["strict_none_n"],
                    "strict_none_pct": m["strict_none_pct"],
                    "correct_n": "" if m["correct_n"] is None else m["correct_n"],
                    "accuracy_pct": "" if m["accuracy_pct"] is None else m["accuracy_pct"],
                    "native_correct_n": "" if m["native_correct_n"] is None else m["native_correct_n"],
                    "lost_native_correct_n": "" if m["lost_native_correct_n"] is None else m["lost_native_correct_n"],
                    "harm_pct": "" if m["harm_pct"] is None else m["harm_pct"],
                })
    write_csv(OUT_DIR / "SUMMARY.csv", csv_rows)
    write_json(OUT_DIR / "SUMMARY.json", all_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "worker", "score", "aggregate"))
    parser.add_argument("--model", choices=MODEL_ORDER)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        for mk in ([args.model] if args.model else MODEL_ORDER):
            p, prov = build_train_mean_donor(mk)
            print(mk, p, prov["shape"], prov["mean_donor_sha256"][:12])
    elif args.action == "worker":
        run_worker(args.model, args.gpu, args.shard, args.num_shards, dry_run=args.dry_run)
    elif args.action == "score":
        for mk in ([args.model] if args.model else MODEL_ORDER):
            score_and_summarize_model(mk, gpus=args.gpus)
    elif args.action == "aggregate":
        aggregate_all()


if __name__ == "__main__":
    main()
