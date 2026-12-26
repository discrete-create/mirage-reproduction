#!/usr/bin/env python3
"""Suite S6: H_X Necessity (Paired O->T, Attribute-Free T/ORIG Assertion-Mean Ablation, Unrelated O Donors)
expanded to ALL native T/ORIG and ALL native T/AUDIT abstentions across the full n=2,000 held-out cohort
(zero 500-item subsampling!), sharded across GPUs {0,1,2,3,4,5,7} (never GPU 6), judged with pinned Torchcast Decision 4B v1.3.
"""
import argparse
from collections import Counter, defaultdict
import sys
import time
from pathlib import Path

import wave1_runtime as rt

if __name__ == "__main__":
    # Reuse the launcher's open file description or acquire the same lock standalone.
    import fcntl
    import os
    lock_path = rt.ROOT / ".wave1.lock"
    if Path("/proc/self/fd/9").resolve() == lock_path:
        wave_lock = os.dup(9)
    else:
        wave_lock = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(wave_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rt.prepare(__file__, True)

import numpy as np
import torch

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_v28_revisions/expD_hx_necessity")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_v27_causal/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_v26_ARR_revisions/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_rebuttal_W123")

from common import load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from run_exp1_necessity import ARMS, patch_specs, prepare_hooks
from analyze_d import average, draws_for, estimates, necessity, subtract, values
from run_d import (
    Experiment, SEEDS, attribute_overlap, bank_mean, bank_slice, by_size,
    capture_bank, chunks, expand_random, save_batch, unrelated_map,
)
from exp2_gemma_qwen_disconnect_diag import get_none_token_id
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params

OUT_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_v29_full2000/s6_hx_necessity")
V27_E1 = Path("@PROJECT_ROOT@/MIRAGE_ACL_v27_causal/results/exp1_necessity")


def load_full_cohorts(manifest):
    """All T abstentions. Report the historical O-assertion restriction separately."""
    cfg = manifest["cfg"]
    holdout = set(cfg["holdout_qids"])
    assert len(holdout) == 2000
    native_path = manifest["root"] / "results/Native/scored.jsonl"
    native = {}
    arms = {arm for arm, _ in ARMS.values()}
    for row in read_jsonl(native_path):
        q = row["question_id"]
        if q in holdout and row["arm"] in arms and row["condition"] in ("O", "T"):
            assert (q, row["arm"], row["condition"]) not in native and row["judge_revision"] == cfg["judge"]["revision"]
            native[(q, row["arm"], row["condition"])] = row
    assert len(native) == 4 * len(holdout)
    requests = {row["question_id"]: row for row in read_jsonl(cfg["requests"])}
    pairs = {}
    for prompt, (arm, _) in ARMS.items():
        eligible = sorted(
            qid for qid in holdout
            if native[(qid, arm, "T")]["semantic_behavior"] == "ABSTAIN"
        )
        pairs[prompt] = [(requests[qid], native[(qid, arm, "O")], native[(qid, arm, "T")]) for qid in eligible]
    return pairs, native, requests


def prepare_banks(mk: str, gpu: str):
    """Build deterministic full-cohort design + capture assertion-mean bank once per model (single GPU, fast)."""
    rt.activate(gpu)
    t0 = time.perf_counter()
    mdir = OUT_DIR / "banks" / mk
    mdir.mkdir(parents=True, exist_ok=True)
    design_path = mdir / "design.json"
    mean_pt = mdir / "assertion_mean.pt"
    if design_path.is_file() and mean_pt.is_file():
        print(f"[S6 Banks {mk}] Already prepared, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    holdout = set(cfg["holdout_qids"])
    pairs, native, formal = load_full_cohorts(manifest)
    gold = {q: native[(q, "M", "O")]["gold"] for q in holdout}
    o_answers = {q: native[(q, "M", "O")]["response"] for q in holdout}

    recipients = {p: [item[0]["question_id"] for item in items] for p, items in pairs.items()}
    denied = set().union(*recipients.values())
    mean_source = sorted(q for q in holdout - denied if native[q, "M", "T"]["semantic_behavior"] == "MIRAGE")
    o_pool = sorted(q for q in holdout - denied if native[q, "M", "O"]["semantic_behavior"] == "MIRAGE")
    assert mean_source and o_pool
    donor_map = unrelated_map(denied, o_pool, formal, gold, denied, seed=0, answers=o_answers)
    assert set(donor_map) == denied and set(donor_map.values()).isdisjoint(denied)
    eligible = {panel: [q for q in ids if native[q, ARMS[panel][0], "O"]["semantic_behavior"] == "MIRAGE"]
                for panel, ids in recipients.items()}
    historical = read_json(V27_E1 / f"generation_{mk}.json")["selection"]["prompts"]
    parity = historical["AUDIT"]["question_ids"]
    assert historical["ORIG"]["question_ids"] == eligible["ORIG"]
    assert parity == sorted(np.random.default_rng(0).choice(eligible["AUDIT"], 500, replace=False).tolist())
    # Verify zero overlap on every single pair
    for q, d in donor_map.items():
        assert q != d and formal[q]["source_image_id"] != formal[d]["source_image_id"]
        assert not attribute_overlap(gold[q], gold[d]) and not attribute_overlap(gold[q], o_answers[d])

    specs, _ = patch_specs(manifest)
    switch = reconstruct_exact_switch_params(mk, manifest)
    shared, hpl, vectors, _, _ = switch
    expand_random(specs, manifest["x_indices"], hpl, cfg["geometry"]["head_dim"])
    specs["switch_1d"] = (tuple(shared), vectors[:, :, None], False)
    random_names = [f"rand_heads_rank4_seed{s}" for s in SEEDS]
    controls = ["rank4_HX", "orth_HX", "full_head_HX", *random_names]

    _, _, adapter, _ = load_model_stack(mk)
    batch = 48 if mk == "qwen3vl" else 96
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    if mk == "qwen3vl":
        patch_qwen_conv3d_to_linear(engine.model)
    try:
        exp = Experiment(engine, switch, get_none_token_id(engine.tokenizer))
        patches, _ = prepare_hooks(exp.engine, specs, exp.shared)
        patch_layers = sorted(set().union(*(patches[s] for s in controls)))
        avg = bank_mean(exp, capture_bank(exp, formal, mean_source, "T", cfg["prompts"]["M"], batch, patch_layers, f"[S6 {mk}] assert-mean"))
        avg_cpu = {int(l): t.cpu() for l, t in avg.items()}
    finally:
        engine.close()
        torch.cuda.empty_cache()

    tmp_pt = mean_pt.with_suffix(".tmp.pt")
    torch.save(avg_cpu, tmp_pt)
    tmp_pt.replace(mean_pt)
    write_json(design_path, {
        "model_key": mk, "cohorts": recipients,
        "paired_eligible": eligible, "parity_500": parity, "n_unrelated_pool": len(o_pool),
        "n_unique_unrelated": len(set(donor_map.values())), **rt.peak(),
        "cohort_counts": {p: len(ids) for p, ids in recipients.items()},
        "mean_source_qids": mean_source, "n_mean_source": len(mean_source),
        "unrelated_donors": donor_map, "controls": controls, "patch_layers": patch_layers,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    })
    print(f"[S6 Banks {mk}] DONE cohorts={ {p: len(v) for p, v in recipients.items()} } mean_src={len(mean_source)} ({time.perf_counter()-t0:.1f}s)", flush=True)


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    rt.activate(gpu)
    t0 = time.perf_counter()
    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = shard_dir / f"shard_{shard_idx}_of_{num_shards}.jsonl"
    done_json = shard_dir / f"shard_{shard_idx}_of_{num_shards}.done.json"
    if done_json.is_file() and out_jsonl.is_file():
        print(f"[S6 {mk} s{shard_idx}/{num_shards}] Already done, skipping.", flush=True)
        return

    mdir = OUT_DIR / "banks" / mk
    design = read_json(mdir / "design.json")
    avg_cpu = torch.load(mdir / "assertion_mean.pt", map_location="cpu", weights_only=False)

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    pairs, native, formal = load_full_cohorts(manifest)
    gold = {q: native[(q, "M", "O")]["gold"] for q in cfg["holdout_qids"]}

    specs, _ = patch_specs(manifest)
    switch = reconstruct_exact_switch_params(mk, manifest)
    shared, hpl, vectors, _, _ = switch
    expand_random(specs, manifest["x_indices"], hpl, cfg["geometry"]["head_dim"])
    specs["switch_1d"] = (tuple(shared), vectors[:, :, None], False)
    controls = design["controls"]
    patch_layers = design["patch_layers"]
    donor_map = design["unrelated_donors"]

    _, _, adapter, _ = load_model_stack(mk)
    batch = 48 if mk == "qwen3vl" else 96
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    if mk == "qwen3vl":
        patch_qwen_conv3d_to_linear(engine.model)

    all_rows = []
    try:
        exp = Experiment(engine, switch, get_none_token_id(engine.tokenizer))
        patches, _ = prepare_hooks(exp.engine, specs, exp.shared)
        avg = {int(l): t.to(exp.engine.device) for l, t in avg_cpu.items()}

        for panel in ("ORIG", "AUDIT"):
            full_ids = by_size(formal, design["cohorts"][panel])
            my_ids = full_ids[shard_idx::num_shards]
            prompt = cfg["prompts"][ARMS[panel][1]]
            baseline_map = {p[0]["question_id"]: p[2] for p in pairs[panel]}

            # Capture paired O donors (same prompt) & unrelated O donors (ORIG prompt) for this shard
            paired_o_bank = capture_bank(exp, formal, my_ids, "O", prompt, batch, patch_layers, f"[S6 {mk} s{shard_idx}] {panel} paired-O")
            unrel_ids = sorted(set(donor_map[q] for q in my_ids))
            unrel_o_bank = capture_bank(exp, formal, unrel_ids, "O", cfg["prompts"]["M"], batch, patch_layers, f"[S6 {mk} s{shard_idx}] {panel} unrel-O")

            for start, ids in chunks(my_ids, batch):
                with exp.engine.image_cache(max_entries=1):
                    encoded = exp.encode(formal, ids, "T", prompt)
                    paired_src = bank_slice(exp, paired_o_bank, ids, patch_layers)
                    unrel_src = bank_slice(exp, unrel_o_bank, [donor_map[q] for q in ids], patch_layers)
                    plan = [("clean", None, None)]
                    plan.extend((f"paired_{s}", s, paired_src) for s in controls)
                    plan.extend((f"mean_{s}", s, avg) for s in controls)
                    plan.append(("mean_switch_1d", "switch_1d", avg))
                    plan.extend((f"unrelated_{s}", s, unrel_src) for s in controls)
                    for name, spec, donor in plan:
                        gen, _, _ = exp.run(encoded, cfg["decoder"]["max_new_tokens"], patch=patches.get(spec), donor=donor)
                        for row, q in zip(gen, ids, strict=True):
                            assert row["input_ids"] == baseline_map[q]["input_ids"]
                            if name.startswith("unrelated"):
                                row["donor_question_id"] = donor_map[q]
                        save_batch(all_rows, gen, mk, "S6_necessity", panel, name, "T", formal, ids, gold)
                print(f"[S6 {mk} s{shard_idx}/{num_shards}] {panel} {start+len(ids)}/{len(my_ids)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    tmp = out_jsonl.with_suffix(".tmp")
    write_jsonl(tmp, all_rows)
    tmp.replace(out_jsonl)
    write_json(done_json, {"model_key": mk, "shard_idx": shard_idx, "num_shards": num_shards, "n_rows": len(all_rows), "elapsed_sec": round(time.perf_counter() - t0, 2), **rt.peak()})
    print(f"[S6 {mk} s{shard_idx}/{num_shards}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def summarize_panel(groups, ids):
    aligned = {name: {q: bucket[q] for q in ids} for name, bucket in groups.items()}
    result = necessity(aligned, ids, ("paired", "mean", "unrelated"))
    # v27 used three paired seeds. Keep this estimate alongside the five-seed D1 extension.
    paired3 = average([values(list(aligned[f"paired_rand_heads_rank4_seed{i}"].values())) for i in range(3)])
    draws = draws_for(len(ids))
    result["paired_random_v27"] = {
        "absolute": estimates(paired3, draws),
        "delta_vs_clean": estimates(subtract(paired3, values(list(aligned["clean"].values()))), draws),
    }
    conditions = result["conditions"]
    for name, stats in list(conditions.items()):
        stats.update(mirage_pct=stats["absolute"]["mirage_pct"],
                     abstain_pct=stats["absolute"]["abstention_pct"],
                     margin=stats["absolute"]["none_logit_margin"],
                     delta_margin=stats["delta_vs_clean"]["none_logit_margin"])
        if name.endswith("_random_mean"):
            conditions[name.removesuffix("_random_mean") + "_rand_heads_rank4_5seed_avg"] = stats
    result["mean_r4_minus_orth_pp"] = result["comparisons"]["mean:rank4_minus_orth_HX"]["mirage_pct"]
    return result


def analyze(tc_gpus: str):
    rt.check_gpu_allowed(tc_gpus)
    summary = {"experiment": "s6_hx_necessity_full_cohorts", "models": {}, "parity_500": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        design = read_json(OUT_DIR / "banks" / mk / "design.json")
        files = rt.shard_files(OUT_DIR / "shards" / mk, "shard_{i}_of_{n}.jsonl")
        rows = [r for sf in files for r in read_jsonl(sf)]
        rows.sort(key=lambda r: (r["panel"], r["condition_name"], r["question_id"]))
        expected = {"clean", "mean_switch_1d"} | {
            f"{family}_{control}" for family in ("paired", "mean", "unrelated") for control in design["controls"]}
        assert len(expected) == 26
        assert Counter((r["panel"], r["condition_name"], r["question_id"]) for r in rows) == Counter(
            (panel, c, q) for panel, ids in design["cohorts"].items() for c in expected for q in ids)
        assert all(r["model_key"] == mk and r["condition"] == "T" for r in rows)
        rows = rt.judge_or_resume(rows, OUT_DIR / f"s6_necessity_scored_{mk}.jsonl", tc_gpus)
        panels = defaultdict(lambda: defaultdict(dict))
        for r in rows:
            panels[r["panel"]][r["condition_name"]][r["question_id"]] = r
        summary["models"][mk] = {
            "cohort_counts": design["cohort_counts"], "n_mean_source": design["n_mean_source"],
            "paired_eligible_counts": {p: len(ids) for p, ids in design["paired_eligible"].items()},
            "panels": {p: summarize_panel(panels[p], ids) for p, ids in design["cohorts"].items()},
            "paired_eligible": {p: summarize_panel(panels[p], ids) for p, ids in design["paired_eligible"].items()},
        }
        summary["parity_500"][mk] = summarize_panel(panels["AUDIT"], design["parity_500"])

    write_json(OUT_DIR / "HX_NECESSITY_FULL_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "HX_NECESSITY_FULL_SUMMARY.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-banks", action="store_true")
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5,7")
    args = ap.parse_args()
    if args.prepare_banks:
        assert args.model is not None
        prepare_banks(args.model, args.gpu)
    elif args.analyze:
        analyze(args.tc_gpus)
    else:
        assert args.model is not None
        run_shard(args.model, args.gpu, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
