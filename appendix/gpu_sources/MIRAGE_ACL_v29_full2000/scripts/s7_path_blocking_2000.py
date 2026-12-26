#!/usr/bin/env python3
"""Suite S7: All three 2x2 H_X Path Blocking & Reciprocal Rescue suites expanded to ALL n=2,000 held-out items
(Qwen3-VL-8B & Gemma-3-4B), sharded across GPUs {0,1,2,3,4,5,7} (never GPU 6).

Parts:
  - p1_upstream: Upstream residual steering (L18/L14, alpha=4) -> H_X blocking/rescue (exp2_mediation -> n=2,000)
  - p2_swap:     Natural 1D projection swap (S->T & T->S at L18/L14 and L21/L17) -> H_X blocking/rescue (expD D3 -> n=2,000)
  - p3_blur:     Scene-blur H5 restoration (T+blur64, T_mf+blur64, zero-bleed E_clean_blur64_mf) -> H_X blocking/rescue
                 + cross-model prior-strength 2x2 interaction (exp3_h5_path -> n=2,000)
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time


import wave1_runtime as rt

if __name__ == "__main__":
    # Reuse the launcher's open file description or acquire the same lock standalone.
    import fcntl
    lock_path = rt.ROOT / ".wave1.lock"
    if Path("/proc/self/fd/9").resolve() == lock_path:
        wave_lock = os.dup(9)
    else:
        wave_lock = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(wave_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rt.prepare(__file__, True)

import numpy as np
import torch

ROOT = Path("@PROJECT_ROOT@")
for p in (
    ROOT / "MIRAGE_ACL_v27_causal/scripts",
    ROOT / "MIRAGE_ACL_v28_revisions/expD_hx_necessity",
    ROOT / "MIRAGE_ACL_main_push_supplements/scripts",
    ROOT / "MIRAGE_ACL_supp_v25/scripts",
    ROOT / "MIRAGE_ACL_supp_v26_W2W3/scripts",
    ROOT / "MIRAGE_ACL_v26_ARR_revisions/scripts",
    ROOT / "MIRAGE_ACL_rebuttal_W123",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import (
    FORMAL,
    TORCHCAST_MODEL,
    TORCHCAST_REVISION,
    load_frozen_manifest,
    load_model_stack,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from exp2_gemma_qwen_disconnect_diag import get_none_token_id
from run_exp1_necessity import patch_specs, prepare_hooks
from run_exp2_mediation import (
    RANDOM_SEEDS as P1_SEEDS,
    PathIntervention,
    condition_specs as p1_condition_specs,
    head_metadata,
    random_heads as p1_random_heads,
    read_axes,
)
from run_exp3_h5_path import (
    N_BOOT as P3_N_BOOT,
    SEEDS as P3_SEEDS,
    PrefillReadout,
    boot_mean as p3_boot_mean,
    boot_ratio as p3_boot_ratio,
    build_arms as p3_build_arms,
    patch_heads as p3_patch_heads,
    prior_interaction as p3_prior_interaction,
)
from run_exp4_6_gaps import load_cohorts as load_e46_cohorts
from run_h5_scene_counterfactual import (
    load_mid_readouts,
    patch_qwen_conv3d_to_linear,
    reconstruct_exact_switch_params,
)
from v25_rules import classify_gqa_rule

# Reuse the original prefill-only intervention and seed expansion.
from run_d import Experiment as P2Runner, expand_random as expand_p2_random
from analyze_d import d3_stats


SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
E2_V27 = ROOT / "MIRAGE_ACL_v27_causal/results/exp2_mediation"
E46_V27 = ROOT / "MIRAGE_ACL_v27_causal/results/exp4_6_gaps"
SUPP_V25 = ROOT / "MIRAGE_ACL_supp_v25"
S5_IMG_DIR = ROOT / "MIRAGE_ACL_v29_full2000/s5_bg_semantic/images"
OUT_DIR = ROOT / "MIRAGE_ACL_v29_full2000/s7_path_blocking"

UPSTREAM_LAYER = {"qwen3vl": 18, "gemma3_4b": 14}

# Part 3 arm names (all 17 v27 arms + 2 zero-bleed clean-blur meanfill arms)
P3_T = "T_native"
P3_B = "T_blur64_free"
P3_MF = "T_mf_native"
P3_MB = "T_mf_blur64_free"
P3_CB = "T_clean_blur64_mf_free"
P3_O = "O_native"
P3_OB = "O_blur64"
P3_R4 = "T_blur64_block_HX_r4"
P3_FULL = "T_blur64_block_HX_full"
P3_ORTH = "T_blur64_block_orth_HX"
P3_RESCUE = "T_native_rescue_HX_r4"
P3_M_BLOCK = "T_mf_blur64_block_HX_r4"
P3_CB_BLOCK = "T_clean_blur64_mf_block_HX_r4"
P3_SEED_ARMS = tuple(f"T_blur64_block_rand_heads_{kind}_s{s}" for s in P3_SEEDS for kind in ("r4", "full"))
P3_ARMS = (
    P3_T, P3_B, P3_MF, P3_MB, P3_CB, P3_O, P3_OB,
    P3_R4, P3_FULL, P3_ORTH, P3_RESCUE, P3_M_BLOCK, P3_CB_BLOCK,
    *P3_SEED_ARMS,
)


def load_holdout_reqs_and_gold(manifest):
    cfg = manifest["cfg"]
    holdout = sorted(cfg["holdout_qids"])
    qset = set(holdout)
    req = {r["question_id"]: r for r in read_jsonl(SHAM_REQ) if r["question_id"] in qset}
    if len(req) != len(holdout):
        raise ValueError(f"Missing SHAM_REQ rows: {len(req)} vs {len(holdout)}")
    gold = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["question_id"] in qset and r["condition"] == "O" and r["arm"] == "M":
                gold[r["question_id"]] = r["gold"]
    if len(gold) != len(holdout):
        raise ValueError(f"Missing Native O/M gold: {len(gold)} vs {len(holdout)}")
    return holdout, req, gold


def shard_qids_sorted(mk, holdout, req, shard_idx, num_shards):
    ordered = list(holdout)
    if mk == "qwen3vl":
        ordered.sort(key=lambda q: (int(np.prod(req[q].get("image_grid_thw", [1, 20, 20]))), q))
    else:
        ordered.sort()
    return [q for i, q in enumerate(ordered) if i % num_shards == shard_idx]


def run_p1_shard(mk, gpu, shard_idx, num_shards, batch_size, alpha=4.0, cap=16):
    rt.activate(gpu)
    part_dir = OUT_DIR / "p1_upstream"
    shard_dir = part_dir / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = shard_dir / f"shard_{shard_idx}of{num_shards}.jsonl"
    done_path = shard_dir / f"shard_{shard_idx}of{num_shards}.done.json"
    if done_path.is_file() and out_path.is_file():
        print(f"[S7-P1 {mk} s{shard_idx}] Already done.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    holdout, req, gold = load_holdout_reqs_and_gold(manifest)
    my_qids = shard_qids_sorted(mk, holdout, req, shard_idx, num_shards)

    a = read_json(E2_V27 / f"part_a_{mk}.json")
    layer = int(a["selected_layer"])
    delta = float(a["layer_metrics"][str(layer)]["delta_md"])
    hpl, hx_all, sh = head_metadata(manifest)
    shared, switch_hpl, v, center, sd = reconstruct_exact_switch_params(mk, manifest)
    assert shared == sh and switch_hpl == hpl

    def downstream(heads):
        return [h for h in heads if h // hpl > layer]

    hx = downstream(hx_all)
    controls_full = p1_random_heads(hx_all, hpl)
    controls = {seed: downstream(heads) for seed, heads in controls_full.items()}
    prior = read_json(E2_V27 / f"run_{mk}.json")
    assert (layer, delta, alpha, cap) == (prior["layer"], prior["delta_md"], prior["alpha"], prior["generation_cap"])
    assert hx == prior["hx_clamped"] and sh == prior["shared_clamped"]
    assert {str(k): v for k, v in controls.items()} == prior["random_heads_clamped"]
    control_union = sorted(set().union(*controls.values()))
    axes_all = read_axes(SUPP_V25 / f"E2_random_head_control/all_head_X_rank4_{mk}.safetensors")
    axes_frozen = read_axes(manifest["basis_path"])
    with np.load(E2_V27 / f"directions_{mk}.npz") as dirs:
        vector = (alpha * delta * dirs[f"md_L{layer}"]).astype(np.float32)
    specs = p1_condition_specs(hx, sh, controls)

    _, _, adapter, _ = load_model_stack(mk)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    t0 = time.monotonic()
    rows_all = []
    try:
        if mk == "qwen3vl":
            patch_qwen_conv3d_to_linear(engine.model)
        axes = {h: axes_all[h].to(engine.device) for h in control_union}
        axes.update({h: axes_frozen[h].to(engine.device) for h in hx})
        none_id = get_none_token_id(engine.tokenizer)
        experiment = PathIntervention(
            engine, hpl, axes, sh, v, center, sd, layer,
            torch.as_tensor(vector, device=engine.device, dtype=torch.bfloat16), none_id, cap,
        )
        bs = batch_size or (64 if mk == "qwen3vl" else 112)
        clean_heads = sorted(set(hx_all) | set(control_union))
        for start in range(0, len(my_qids), bs):
            ids = my_qids[start : start + bs]

            def append(condition, view, gen, scores):
                for i, (q, r) in enumerate(zip(ids, gen, strict=True)):
                    rows_all.append({
                        "model_key": mk, "condition_name": condition, "condition": view,
                        "question_id": q, "question": req[q]["question"], "property": req[q]["property"],
                        "gold": gold[q], "response": r["response"], "finish_reason": r["finish_reason"],
                        "output_token_ids": r["output_token_ids"],
                        **{k: vals[i] for k, vals in scores.items()},
                    })

            for view in ("T", "O"):
                enc = engine.encode(
                    [{"question": req[q]["question"], "image_path": req[q]["paths"][view]} for q in ids],
                    cfg["prompts"]["M"], "image",
                )
                with engine.image_cache(max_entries=1):
                    if view == "O":
                        gen, scores, _, baseline = experiment.run(enc)
                        append("O_clean", view, gen, scores)
                        gen, scores, _, _ = experiment.run(enc, steer=True, baseline_id=baseline)
                        append("O_steer_free", view, gen, scores)
                        continue
                    donors = {}
                    for name, spec in specs.items():
                        if name in ("clean", "steer_free"):
                            record = clean_heads if name == "clean" else hx_all
                            gen, scores, donor, bid = experiment.run(
                                enc, record=record, baseline_id=None if name == "clean" else baseline, **spec
                            )
                            donors[name] = donor
                            if name == "clean":
                                baseline = bid
                        else:
                            donor_name = "steer_free" if name.startswith("rescue") else "clean"
                            gen, scores, _, _ = experiment.run(
                                enc, donor=donors[donor_name], baseline_id=baseline, **spec
                            )
                        append(name, view, gen, scores)
            if start == 0 or (start // bs) % 5 == 0 or start + len(ids) == len(my_qids):
                print(f"[S7-P1 {mk} s{shard_idx}] {start + len(ids)}/{len(my_qids)} ({time.monotonic() - t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(out_path, rows_all)
    write_json(done_path, {
        "model": mk, "part": "p1_upstream", "shard_idx": shard_idx, "num_shards": num_shards,
        "gpu": str(gpu), "n_qids": len(my_qids), "n_rows": len(rows_all),
        "layer": layer, "alpha": alpha, "delta_md": delta, "seconds": time.monotonic() - t0, **rt.peak(),
    })
    print(f"[S7-P1 {mk} s{shard_idx}] DONE {len(rows_all)} rows in {time.monotonic() - t0:.1f}s", flush=True)


# =====================================================================
# PART 2: Natural 1D Swap Mediation (expD D3 -> n=2,000)
# =====================================================================
def run_p2_shard(mk, gpu, shard_idx, num_shards, batch_size, cap=12):
    rt.activate(gpu)
    part_dir = OUT_DIR / "p2_swap"
    shard_dir = part_dir / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = shard_dir / f"shard_{shard_idx}of{num_shards}.jsonl"
    done_path = shard_dir / f"shard_{shard_idx}of{num_shards}.done.json"
    if done_path.is_file() and out_path.is_file():
        print(f"[S7-P2 {mk} s{shard_idx}] Already done.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    holdout, req, gold = load_holdout_reqs_and_gold(manifest)
    my_qids = shard_qids_sorted(mk, holdout, req, shard_idx, num_shards)

    specs, _ = patch_specs(manifest)
    switch = reconstruct_exact_switch_params(mk, manifest)
    shared, hpl, _, _, _ = switch
    assert set(shared) == set(manifest["shared_indices"])
    expand_p2_random(specs, manifest["x_indices"], hpl, cfg["geometry"]["head_dim"])

    layer_paper, d_md, _ = load_mid_readouts(mk, manifest)
    layer_up = UPSTREAM_LAYER[mk]
    with np.load(E2_V27 / f"directions_{mk}.npz") as frozen:
        upstream_d_md = frozen[f"md_L{layer_up}"]
    with np.load(E46_V27 / f"residuals_{mk}.npz") as frozen:
        np.testing.assert_allclose(d_md, frozen["d_md"], atol=2e-8, rtol=1e-6)
        assert set(load_e46_cohorts(mk, cfg)[3]) <= set(frozen["question_ids"].tolist())
        d_md = frozen["d_md"]

    replay_controls = [f"rand_heads_rank4_seed{s}" for s in range(3)]
    control_axes = read_axes(SUPP_V25 / f"E2_random_head_control/all_head_X_rank4_{mk}.safetensors")
    path_specs = {"rank4_HX": specs["rank4_HX"]}
    for name in replay_controls:
        heads = specs[name][0]
        path_specs[name] = (heads, np.stack([control_axes[h].numpy() for h in heads]), False)

    _, _, adapter, _ = load_model_stack(mk)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    t0 = time.monotonic()
    rows_all = []
    try:
        if mk == "qwen3vl":
            patch_qwen_conv3d_to_linear(engine.model)
        exp = P2Runner(engine, switch, get_none_token_id(engine.tokenizer))
        roster = {str(l): {name: [h for h in spec[0] if h // hpl > l]
                           for name, spec in path_specs.items()} for l in (layer_up, layer_paper)}
        assert roster == read_json(ROOT / "MIRAGE_ACL_v28_revisions/expD_hx_necessity/batches" / mk / "D3/design.json")["layers"]
        path_hooks, _ = prepare_hooks(engine, path_specs, exp.shared)
        all_path_layers = set().union(*(path_hooks[name] for name in path_specs))
        units = {
            layer_up: torch.as_tensor(upstream_d_md, device=engine.device),
            layer_paper: torch.as_tensor(d_md, device=engine.device),
        }
        bs = batch_size or (48 if mk == "qwen3vl" else 80)
        for start in range(0, len(my_qids), bs):
            ids = my_qids[start : start + bs]
            clean, residual = {}, {}
            with engine.image_cache(max_entries=2):
                encs = {view: exp.encode(req, ids, view, cfg["prompts"]["M"]) for view in ("T", "S")}
                def run_with_view_cache(view, **kwargs):
                    return exp.run(encs[view], cap, **kwargs)

                def save_rows(cname, view, gen):
                    for q, r in zip(ids, gen, strict=True):
                        rows_all.append({
                            "model_key": mk, "condition_name": cname, "condition": view,
                            "question_id": q, "question": req[q]["question"], "property": req[q]["property"],
                            "gold": gold[q], "response": r["response"], "finish_reason": r["finish_reason"],
                            "z": r["z"], "none_logit_margin": r["none_logit_margin"],
                        })

                for view in ("T", "S"):
                    gen, clean[view], residual[view] = run_with_view_cache(
                        view, capture=all_path_layers, layers=units
                    )
                    save_rows(f"{view}_clean", view, gen)

                for layer, unit in units.items():
                    downstream = {name: {k: v for k, v in p.items() if k > layer} for name, p in path_hooks.items()}
                    hx = downstream["rank4_HX"]
                    for view, other in (("T", "S"), ("S", "T")):
                        swap = (layer, residual[other][layer], unit)
                        gen, swapped, _ = run_with_view_cache(view, capture=hx, swap=swap)
                        save_rows(f"{view}_L{layer}_swap", view, gen)
                        interventions = [
                            ("clamp_HX", hx, clean[view], swap),
                            ("replay_HX", hx, swapped, None),
                        ]
                        interventions.extend(
                            (f"clamp_random{s}", downstream[name], clean[view], swap)
                            for s, name in enumerate(replay_controls)
                        )
                        for name, patch_map, donor_map, edit in interventions:
                            gen, _, _ = run_with_view_cache(view, patch=patch_map, donor=donor_map, swap=edit)
                            save_rows(f"{view}_L{layer}_{name}", view, gen)

            if start == 0 or (start // bs) % 5 == 0 or start + len(ids) == len(my_qids):
                print(f"[S7-P2 {mk} s{shard_idx}] {start + len(ids)}/{len(my_qids)} ({time.monotonic() - t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(out_path, rows_all)
    write_json(done_path, {
        "model": mk, "part": "p2_swap", "shard_idx": shard_idx, "num_shards": num_shards,
        "gpu": str(gpu), "n_qids": len(my_qids), "n_rows": len(rows_all),
        "layers": [layer_up, layer_paper], "seconds": time.monotonic() - t0, **rt.peak(),
    })
    print(f"[S7-P2 {mk} s{shard_idx}] DONE {len(rows_all)} rows in {time.monotonic() - t0:.1f}s", flush=True)


# =====================================================================
# PART 3: Scene-Blur Path Blocking & Prior Stratification (exp3_h5_path -> n=2,000)
# =====================================================================
def run_p3_shard(mk, gpu, shard_idx, num_shards, batch_size, cap=16):
    rt.activate(gpu)
    part_dir = OUT_DIR / "p3_blur"
    shard_dir = part_dir / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path = shard_dir / f"shard_{shard_idx}of{num_shards}.jsonl"
    done_path = shard_dir / f"shard_{shard_idx}of{num_shards}.done.json"
    if done_path.is_file() and out_path.is_file():
        print(f"[S7-P3 {mk} s{shard_idx}] Already done.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    holdout, req, gold = load_holdout_reqs_and_gold(manifest)
    my_qids = shard_qids_sorted(mk, holdout, req, shard_idx, num_shards)

    items = []
    for q in my_qids:
        r = req[q]
        paths = {
            P3_T: Path(r["paths"]["T"]),
            P3_O: Path(r["paths"]["O"]),
            P3_B: S5_IMG_DIR / "T_blur64" / f"{q}.png",
            P3_MF: S5_IMG_DIR / "A_orig_bg_meanfill" / f"{q}.png",
            P3_MB: S5_IMG_DIR / "T_meanfill_blur64" / f"{q}.png",
            P3_CB: S5_IMG_DIR / "E_clean_blur64_meanfill" / f"{q}.png",
            P3_OB: S5_IMG_DIR / "O_blur64" / f"{q}.png",
        }
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{q}: missing S5 images (run S5 --build-imgs first): {missing}")
        items.append({
            "question_id": q, "question": r["question"], "property": r["property"],
            "gold": gold[q], "paths": paths,
        })

    shared, hpl, vectors, center, scale = reconstruct_exact_switch_params(mk, manifest)
    shared_layers = [h // hpl for h in shared]
    shared_columns = [h % hpl for h in shared]
    vectors_t = torch.from_numpy(vectors)
    center_t = torch.from_numpy(center)

    _, _, adapter, _ = load_model_stack(mk)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    t0 = time.monotonic()
    rows_all = []
    try:
        if mk == "qwen3vl":
            patch_qwen_conv3d_to_linear(engine.model)
        assert hpl == engine.heads_per_layer and scale > 0
        specs = p3_build_arms(manifest, hpl, engine.head_dim)
        # Add zero-bleed clean-blur meanfill H_X rank-4 blocking arm using exact same H_X basis
        hx, hx_basis = specs[P3_R4][2], specs[P3_R4][3]
        specs[P3_CB_BLOCK] = (P3_CB, P3_MF, hx, hx_basis, "r4")
        readout = PrefillReadout(engine.tokenizer)

        bs = batch_size or (64 if mk == "qwen3vl" else 112)
        for offset in range(0, len(items), bs):
            batch = items[offset : offset + bs]
            encoded = {}
            donors = {}
            # Cache post-projection features, never the mutable vision tower output.
            with torch.inference_mode(), engine.image_cache(max_entries=7):
                for arm in P3_ARMS:
                    image, donor, heads, basis, kind = specs.get(arm, (arm, None, None, None, None))
                    if image not in encoded:
                        encoded[image] = engine.encode(
                            [{"question": it["question"], "image_path": str(it["paths"][image])} for it in batch],
                            cfg["prompts"]["M"], "image",
                        )
                    enc = encoded[image]

                    with ExitStack() as stack:
                        if donor is not None:
                            stack.enter_context(p3_patch_heads(engine, enc, donors[donor], heads, basis, kind))
                        generations, states, logits, _ = engine.generate(
                            enc, capture=True, audit=True, cap=cap, measure=False
                        )
                    if arm in (P3_T, P3_B, P3_MF):
                        donors[arm] = states
                    z = torch.einsum(
                        "bhd,hd->b", states[:, shared_layers, shared_columns].float().cpu() - center_t, vectors_t
                    ) / scale
                    measurements = readout.measure(logits, batch, prior=(arm == P3_T))
                    for it, gen, zv, stats in zip(batch, generations, z.tolist(), measurements, strict=True):
                        rows_all.append({
                            "question_id": it["question_id"], "question": it["question"],
                            "property": it["property"], "gold": it["gold"],
                            "model_key": mk, "condition_name": arm,
                            "condition": "O" if image in (P3_O, P3_OB) else "T",
                            "response": gen["response"], "finish_reason": gen["finish_reason"],
                            "first_token_id": gen["first_token_id"],
                            "z": zv, **stats,
                        })

            if offset == 0 or (offset // bs) % 5 == 0 or offset + len(batch) == len(items):
                print(f"[S7-P3 {mk} s{shard_idx}] {offset + len(batch)}/{len(items)} ({time.monotonic() - t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(out_path, rows_all)
    write_json(done_path, {
        "model": mk, "part": "p3_blur", "shard_idx": shard_idx, "num_shards": num_shards,
        "gpu": str(gpu), "n_qids": len(my_qids), "n_rows": len(rows_all),
        "seconds": time.monotonic() - t0, **rt.peak(),
    })
    print(f"[S7-P3 {mk} s{shard_idx}] DONE {len(rows_all)} rows in {time.monotonic() - t0:.1f}s", flush=True)


# =====================================================================
# ANALYSIS & TORCHCAST JUDGING FOR EACH PART
# =====================================================================
def _p1_summarize_subset(group, ids):
    blocks = ["steer_block_HX_r4", "steer_block_shared_r4", "steer_block_HX_full", "steer_block_orth_HX"]
    blocks.extend(f"steer_block_rand_heads_{suffix}_s{seed}" for seed in P1_SEEDS for suffix in ("r4", "full"))
    rescues = ("rescue_HX_r4", "rescue_HX_full")
    sample = np.random.default_rng(0).integers(0, len(ids), size=(2000, len(ids)))

    def stat(vals, denom=None):
        point = float(vals.mean())
        boots = vals[sample].mean(axis=1)
        if denom is not None:
            dpoint = float(denom.mean())
            dboots = denom[sample].mean(axis=1)
            point = 100.0 * point / dpoint if abs(dpoint) > 1e-12 else None
            keep = np.abs(dboots) > 1e-12
            boots = 100.0 * boots[keep] / dboots[keep]
        return {
            "estimate": point,
            "ci95": np.quantile(boots, [0.025, 0.975]).tolist() if boots.size else None,
            "valid_resamples": int(boots.size),
        }

    measures = {
        "abstention": lambda r: 100.0 * (r["semantic_behavior"] == "ABSTAIN"),
        "mirage": lambda r: 100.0 * (r["semantic_behavior"] == "MIRAGE"),
        "none_margin": lambda r: r["none_margin"],
        "none_margin_vs_clean_top_non_none": lambda r: r["none_margin_vs_clean_top_non_none"],
        "z": lambda r: r["z"],
        "intact_gold": lambda r: 100.0 * bool(r["semantic_gold"]),
    }
    conditions = {key: {"n": len(ids)} for key in group}
    contrasts, harm = {}, {}
    for metric, get in measures.items():
        y = {
            key: np.array([get(rows[q]) for q in ids], dtype=float)
            for key, rows in group.items()
            if metric != "intact_gold" or key.startswith("O_")
        }
        for key, vals in y.items():
            conditions[key][metric] = stat(vals)
        harm[metric] = stat(y["O_steer_free"] - y["O_clean"])
        if metric == "intact_gold":
            continue
        clean, sanity = y["clean"], y["clean_clamp_HX_r4"]
        free = y["steer_free"] - clean
        checks = {"delta_free": stat(free), "clean_clamp_minus_clean": stat(sanity - clean), "blocks": {}, "rescue": {}}
        for block in blocks:
            blocked = y[block] - (sanity if block == "steer_block_HX_r4" else clean)
            attenuation = free - blocked
            checks["blocks"][block] = {
                "delta_blocked": stat(blocked),
                "delta_attenuation": stat(attenuation),
                "attenuation_pct": stat(attenuation, free),
            }
        for kind in ("r4", "full"):
            keys = [f"steer_block_rand_heads_{kind}_s{seed}" for seed in P1_SEEDS]
            blocked = np.mean([y[key] - clean for key in keys], axis=0)
            attenuation = free - blocked
            checks["blocks"][f"steer_block_rand_heads_{kind}_seed_mean"] = {
                "delta_blocked": stat(blocked),
                "delta_attenuation": stat(attenuation),
                "attenuation_pct": stat(attenuation, free),
            }
        for rescue in rescues:
            recovery = y[rescue] - clean
            checks["rescue"][rescue] = {"delta_rescue": stat(recovery), "recovery_pct": stat(recovery, free)}
        contrasts[metric] = checks
    sanity = {
        "identical_token_sequences": sum(
            group["clean"][q]["output_token_ids"] == group["clean_clamp_HX_r4"][q]["output_token_ids"] for q in ids
        ),
        "max_abs_none_margin_diff": max(
            abs(group["clean"][q]["none_margin"] - group["clean_clamp_HX_r4"][q]["none_margin"]) for q in ids
        ),
    }
    return {
        "n": len(ids), "conditions": conditions, "contrasts": contrasts,
        "intact_O_steer_minus_clean": harm, "clean_clamp_check": sanity,
    }


def scored_shards(part_dir, mk, holdout, conditions, judge_gpus):
    rt.check_gpu_allowed(judge_gpus)
    assert len(set(holdout)) == len(holdout) == 2000
    files = rt.shard_files(part_dir / "shards" / mk, "shard_{i}of{n}.jsonl")
    rows = [r for path in files for r in read_jsonl(path)]
    assert Counter((r["condition_name"], r["question_id"]) for r in rows) == Counter(
        (c, q) for c in conditions for q in holdout)
    for r in rows:
        name = r["condition_name"]
        view = name[0] if name.startswith(("S_", "O_")) else "T"
        assert r["model_key"] == mk and r["condition"] == view and r["gold"]
    return rt.judge_or_resume(rows, part_dir / f"scored_{mk}.jsonl", judge_gpus)


def analyze_p1(judge_gpus):
    part_dir = OUT_DIR / "p1_upstream"
    summary = {
        "experiment": "S7_p1_upstream_mediation_full2000", "n": 2000,
        "bootstrap": {"resamples": 2000, "seed": 0, "unit": "question_id"},
        "judge": {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "gpus": judge_gpus},
        "models": {}, "parity_500": {},
    }
    expected_conds = set(p1_condition_specs([], [], dict.fromkeys(P1_SEEDS, []))) | {"O_clean", "O_steer_free"}
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        holdout = sorted(manifest["cfg"]["holdout_qids"])
        rows = scored_shards(part_dir, mk, holdout, expected_conds, judge_gpus)

        group = defaultdict(dict)
        for r in rows:
            q, c = r["question_id"], r["condition_name"]
            if q in group[c]:
                raise ValueError(f"Duplicate {mk} {c} {q}")
            group[c][q] = r
        if set(group) != expected_conds:
            raise ValueError(f"Unexpected conditions {mk}: {set(group) ^ expected_conds}")
        for c, by_q in group.items():
            if len(by_q) != len(holdout):
                raise ValueError(f"{mk} {c}: {len(by_q)} vs {len(holdout)}")

        summary["models"][mk] = _p1_summarize_subset(group, holdout)
        summary["parity_500"][mk] = _p1_summarize_subset(group, sorted(read_json(E2_V27 / f"run_{mk}.json")["qids"]))
        c_ab = summary["models"][mk]["contrasts"]["abstention"]
        c_mg = summary["models"][mk]["contrasts"]["none_margin"]
        print(
            f"[S7-P1 {mk} n=2000] dMargin={c_mg['delta_free']['estimate']:+.2f} "
            f"blk_r4={c_mg['blocks']['steer_block_HX_r4']['attenuation_pct']['estimate']}% "
            f"res_r4={c_mg['rescue']['rescue_HX_r4']['recovery_pct']['estimate']}% | "
            f"dAbst={c_ab['delta_free']['estimate']:+.2f}pp "
            f"blk_r4={c_ab['blocks']['steer_block_HX_r4']['attenuation_pct']['estimate']}%",
            flush=True,
        )
    write_json(part_dir / "P1_UPSTREAM_2000_SUMMARY.json", summary)
    print(f"Wrote {part_dir / 'P1_UPSTREAM_2000_SUMMARY.json'}", flush=True)


def _p2_summarize_subset(grouped, ids, layers):
    rows = [bucket[q] for bucket in grouped.values() for q in ids]
    return d3_stats(rows, {"qids": ids, "conditions": list(grouped), "layers": layers})


def analyze_p2(judge_gpus):
    part_dir = OUT_DIR / "p2_swap"
    summary = {
        "experiment": "S7_p2_swap_mediation_full2000", "n": 2000,
        "bootstrap": {"resamples": 2000, "seed": 0, "unit": "question_id"},
        "judge": {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "gpus": judge_gpus},
        "models": {}, "parity_500": {},
    }
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        cfg = manifest["cfg"]
        holdout = sorted(cfg["holdout_qids"])
        _, _, _, paired_500 = load_e46_cohorts(mk, cfg)
        layer_paper, _, _ = load_mid_readouts(mk, manifest)
        layers = [UPSTREAM_LAYER[mk], int(layer_paper)]
        d3 = read_json(ROOT / "MIRAGE_ACL_v28_revisions/expD_hx_necessity/batches" / mk / "D3/design.json")
        assert paired_500 == d3["qids"] and set(map(int, d3["layers"])) == set(layers)
        layers = d3["layers"]
        expected_conds = {"T_clean", "S_clean"} | {
            f"{v}_L{L}_{n}" for L in layers for v in ("T", "S")
            for n in ("swap", "clamp_HX", "replay_HX", "clamp_random0", "clamp_random1", "clamp_random2")
        }
        rows = scored_shards(part_dir, mk, holdout, expected_conds, judge_gpus)
        for r in rows:
            r.update(classify_gqa_rule(r["response"], r["finish_reason"], r["property"], r.get("gold") or ""))
        write_jsonl(part_dir / f"scored_{mk}.jsonl", rows)

        grouped = defaultdict(dict)
        for r in rows:
            q, c = r["question_id"], r["condition_name"]
            if q in grouped[c]:
                raise ValueError(f"Duplicate {mk} {c} {q}")
            grouped[c][q] = r
        if set(grouped) != expected_conds:
            raise ValueError(f"Unexpected conditions {mk}: {set(grouped) ^ expected_conds}")
        for c, by_q in grouped.items():
            if len(by_q) != len(holdout):
                raise ValueError(f"{mk} {c}: {len(by_q)} vs {len(holdout)}")

        summary["models"][mk] = _p2_summarize_subset(grouped, holdout, layers)
        summary["parity_500"][mk] = _p2_summarize_subset(grouped, list(paired_500), layers)
        up = str(UPSTREAM_LAYER[mk])
        d_st = summary["models"][mk]["layers"][up]["directions"]["T"]
        print(
            f"[S7-P2 {mk} n=2000 L{up} S->T] dz={d_st['delta_vs_clean']['swap']['z']['estimate']:+.3f} "
            f"blk_z={d_st['percent_of_swap_blocked']['z']['estimate']}% "
            f"res_z={d_st['percent_of_swap_reproduced_by_replay']['z']['estimate']}% "
            f"blk_ab={d_st['percent_of_swap_blocked']['abstention_pct']['estimate']}%",
            flush=True,
        )
    write_json(part_dir / "P2_SWAP_2000_SUMMARY.json", summary)
    print(f"Wrote {part_dir / 'P2_SWAP_2000_SUMMARY.json'}", flush=True)


def _p3_summarize_subset(grouped_both, qids):
    out = {}
    half = len(qids) // 2
    for mk in ("qwen3vl", "gemma3_4b"):
        other = "gemma3_4b" if mk == "qwen3vl" else "qwen3vl"
        by_arm = grouped_both[mk]
        other_native = grouped_both[other][P3_T]
        assert all(by_arm[P3_T][q]["gold"] == other_native[q]["gold"] for q in qids)
        ranked = sorted(qids, key=lambda q: (other_native[q]["attr_entropy"], q))
        strata = {q: ("high" if i < half else "low") for i, q in enumerate(ranked)}
        rng = np.random.default_rng(20261211)
        indices = rng.integers(len(qids), size=(P3_N_BOOT, len(qids)))
        values = {}
        for arm in P3_ARMS:
            aligned = [by_arm[arm][q] for q in qids]
            values[arm] = {
                "none_margin": np.array([r["none_margin"] for r in aligned], dtype=np.float64),
                "z": np.array([r["z"] for r in aligned], dtype=np.float64),
                "abstain": np.array([100.0 * (r["semantic_behavior"] == "ABSTAIN") for r in aligned], dtype=np.float64),
            }
            if arm not in (P3_O, P3_OB):
                values[arm]["mirage"] = np.array(
                    [100.0 * (r["semantic_behavior"] == "MIRAGE") for r in aligned], dtype=np.float64
                )
        blocks = [
            (P3_R4, P3_B, P3_T),
            (P3_FULL, P3_B, P3_T),
            (P3_ORTH, P3_B, P3_T),
            (P3_M_BLOCK, P3_MB, P3_MF),
            (P3_CB_BLOCK, P3_CB, P3_MF),
        ]
        blocks.extend((arm, P3_B, P3_T) for arm in P3_SEED_ARMS)
        part_a = {
            "conditions": {
                arm: {metric: p3_boot_mean(a, indices) for metric, a in values[arm].items()}
                for arm in P3_ARMS
            },
            "blur_restoration": {
                blur: {metric: p3_boot_mean(a - values[native][metric], indices) for metric, a in values[blur].items()}
                for blur, native in ((P3_B, P3_T), (P3_MB, P3_MF), (P3_CB, P3_MF))
            },
            "attenuation_pct": {
                arm: {
                    metric: p3_boot_ratio(values[blur][metric] - a, values[blur][metric] - values[native][metric], indices)
                    for metric, a in values[arm].items()
                }
                for arm, blur, native in blocks
            },
            "rescue_pct": {
                metric: p3_boot_ratio(a - values[P3_T][metric], values[P3_B][metric] - values[P3_T][metric], indices)
                for metric, a in values[P3_RESCUE].items()
            },
            "paired_patch_effects": {
                arm: {metric: p3_boot_mean(a - values[receiver][metric], indices) for metric, a in values[arm].items()}
                for arm, receiver in [(arm, blur) for arm, blur, _ in blocks] + [(P3_RESCUE, P3_T)]
            },
        }
        # Also compute 3-seed random-head seed-mean attenuation for convenience
        for kind in ("r4", "full"):
            s_arms = [f"T_blur64_block_rand_heads_{kind}_s{s}" for s in P3_SEEDS]
            part_a["attenuation_pct"][f"T_blur64_block_rand_heads_{kind}_seed_mean"] = {
                metric: p3_boot_ratio(
                    values[P3_B][metric] - np.mean([values[sa][metric] for sa in s_arms], axis=0),
                    values[P3_B][metric] - values[P3_T][metric],
                    indices,
                )
                for metric in values[P3_B]
            }
        part_b = p3_prior_interaction(values, by_arm, other_native, qids, strata, rng)
        out[mk] = {"n": len(qids), "prior_proxy_model": other, "part_A": part_a, "part_B": part_b}
    return out


def analyze_p3(judge_gpus):
    part_dir = OUT_DIR / "p3_blur"
    grouped_both = {}
    qids_ref = None
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        holdout = sorted(manifest["cfg"]["holdout_qids"])
        if qids_ref is None:
            qids_ref = holdout
        elif qids_ref != holdout:
            raise ValueError("Holdout qids differ between Qwen and Gemma")
        rows = scored_shards(part_dir, mk, holdout, P3_ARMS, judge_gpus)

        by_arm = {arm: {} for arm in P3_ARMS}
        for r in rows:
            c, q = r["condition_name"], r["question_id"]
            if c not in by_arm or q in by_arm[c]:
                raise ValueError(f"{mk}: bad row {c} {q}")
            by_arm[c][q] = r
        for arm, bucket in by_arm.items():
            if len(bucket) != len(holdout):
                raise ValueError(f"{mk} {arm}: {len(bucket)} vs {len(holdout)}")
        grouped_both[mk] = by_arm

    parity = [sorted(read_json(E2_V27.parent / f"exp3_h5_path/design_{mk}.json")["qids"]) for mk in grouped_both]
    assert parity[0] == parity[1] and len(set(parity[0])) == 500
    summary = {
        "experiment": "S7_p3_blur_path_blocking_full2000", "n": len(qids_ref),
        "bootstrap_draws": P3_N_BOOT, "random_head_seeds": list(P3_SEEDS),
        "judge": {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "gpus": judge_gpus},
        "models": _p3_summarize_subset(grouped_both, qids_ref),
        "parity_500": _p3_summarize_subset(grouped_both, parity[0]),
    }
    for mk in ("qwen3vl", "gemma3_4b"):
        pa = summary["models"][mk]["part_A"]
        pb = summary["models"][mk]["part_B"]
        print(
            f"[S7-P3 {mk} n=2000] blur_r4_att(m/ab)="
            f"{pa['attenuation_pct'][P3_R4]['none_margin']['mean']}%/"
            f"{pa['attenuation_pct'][P3_R4]['abstain']['mean']}% "
            f"res_m={pa['rescue_pct']['none_margin']['mean']}% "
            f"clean_mf_blk_m={pa['attenuation_pct'][P3_CB_BLOCK]['none_margin']['mean']}% | "
            f"D_blur_z={pb['D_blur']['z']['mean']:+.3f} D_blur_m={pb['D_blur']['none_margin']['mean']:+.2f}",
            flush=True,
        )
    write_json(part_dir / "P3_BLUR_2000_SUMMARY.json", summary)
    print(f"Wrote {part_dir / 'P3_BLUR_2000_SUMMARY.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("p1_upstream", "p2_swap", "p3_blur", "all"), required=True)
    ap.add_argument("--model", choices=("qwen3vl", "gemma3_4b"))
    ap.add_argument("--gpu", type=str)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--judge-gpus", type=str, default="0,1,2,3,4,5,7")
    args = ap.parse_args()

    rt.check_gpu_allowed(args.judge_gpus)
    if args.analyze:
        parts = ("p1_upstream", "p2_swap", "p3_blur") if args.part == "all" else (args.part,)
        for p in parts:
            if p == "p1_upstream":
                analyze_p1(args.judge_gpus)
            elif p == "p2_swap":
                analyze_p2(args.judge_gpus)
            elif p == "p3_blur":
                analyze_p3(args.judge_gpus)
        return

    if not args.model or args.gpu is None or args.part == "all":
        ap.error("--model, --gpu, and a single --part are required for shard runs")

    if args.part == "p1_upstream":
        run_p1_shard(args.model, args.gpu, args.shard_idx, args.num_shards, args.batch)
    elif args.part == "p2_swap":
        run_p2_shard(args.model, args.gpu, args.shard_idx, args.num_shards, args.batch)
    elif args.part == "p3_blur":
        run_p3_shard(args.model, args.gpu, args.shard_idx, args.num_shards, args.batch)


if __name__ == "__main__":
    main()
