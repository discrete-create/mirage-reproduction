#!/usr/bin/env python3
"""H5 Causal Counterfactual Experiment: Progressive Background Removal & Blur on T/ORIG.

Tests whether visible scene context causally suppresses abstention switch bias E[z] and drives MIRAGE:
  Axis 1 (Nested 16x16 patch gray-out on non-target background, keeping target black box identical):
    T_bg0 (0%) -> T_bg25 (25%) -> T_bg50 (50%) -> T_bg75 (75%) -> T_bg100 (100% uniform gray background)
  Axis 2 (Progressive Gaussian blur on non-target background, keeping target black box razor-sharp):
    T_bg0 (sigma=0) -> T_blur8 (sigma=8) -> T_blur24 (sigma=24) -> T_blur64 (sigma=64)
  Positive Control (defeats OOD gray-canvas objection):
    O_bg100: exact same 100% uniform gray background, EXCEPT target object crop [x1,y1,x2,y2] is intact & visible!
  References:
    O_bg0 (native O/ORIG), X_ORIG (image-absent text-only).

Measures BOTH switch coordinate z(x) inside H_T cap H_X, mid-layer evidence s_MD / s_LR,
AND greedy behavioral MIRAGE / abstention / accuracy (rule + Torchcast Decision 4B).
Zero pandas dependency.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageFilter
from safetensors import safe_open

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25_P0/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from v25_rules import classify_gqa_rule

E1_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E1_bridge")
E3_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v25/E3_residual_steering")
SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why")
IMG_CACHE = OUT_DIR / "h5_counterfactual_imgs"


def reconstruct_exact_switch_params(mk: str, manifest: dict):
    """Exact switch parameters matching run_why_interventions_z.py / E1_bridge."""
    recorded = E1_DIR.parents[1] / "frozen" / f"switch_{mk}.npz"
    if recorded.is_file():
        with np.load(recorded, allow_pickle=False) as frozen:
            archived_heads = frozen["heads"].tolist()
            assert set(archived_heads) == set(manifest["shared_indices"])
            return archived_heads, int(frozen["hpl"]), frozen["V"], frozen["M"], float(frozen["sd"])
    head_sets = read_json(E1_DIR / f"head_sets_{mk}.json")
    shared = head_sets["shared"]
    union_heads = head_sets["union_heads"]
    u_pos = {h: i for i, h in enumerate(union_heads)}
    hpl = int(head_sets["heads_per_layer"])

    shard_dir = E1_DIR / "shards" / mk
    num_shards = 4 if mk == "qwen3vl" else 3
    tr_qids, tr_o, tr_a = [], [], []
    for si in range(num_shards):
        z = np.load(shard_dir / f"shard_{si}_of_{num_shards}_e1.npz", allow_pickle=False)
        tr_qids.extend(z["my_train"].tolist())
        tr_o.append(z["train_T_ORIG_wo"])
        tr_a.append(z["train_T_AUDIT_wo"])
    order = np.argsort(tr_qids)
    tr_qids = [tr_qids[i] for i in order]
    tr_o = np.concatenate(tr_o, axis=0)[order]
    tr_a = np.concatenate(tr_a, axis=0)[order]

    train_set = set(tr_qids)
    train_beh = {}
    with open(manifest["root"] / "results/Native/scored.jsonl") as f:
        for line in f:
            o = json.loads(line)
            q = o["question_id"]
            if q in train_set and o.get("condition") == "T":
                if o.get("arm") == "M":
                    train_beh[(q, "ORIG")] = o["semantic_behavior"]
                elif o.get("arm") == "R1_neutral":
                    train_beh[(q, "AUDIT")] = o["semantic_behavior"]

    mask_abst = np.array([train_beh[(q, "AUDIT")] == "ABSTAIN" for q in tr_qids], dtype=bool)
    mask_assert = np.array([train_beh[(q, "ORIG")] == "MIRAGE" for q in tr_qids], dtype=bool)
    mu_abst = tr_a[mask_abst].astype(np.float64).mean(axis=0)
    mu_assert = tr_o[mask_assert].astype(np.float64).mean(axis=0)
    mu_all = 0.5 * (tr_o.astype(np.float64).mean(axis=0) + tr_a.astype(np.float64).mean(axis=0))

    with safe_open(manifest["basis_path"], framework="pt") as f:
        f_heads = f.get_tensor("head_indices").tolist()
        f_x_axes = f.get_tensor("X_axes").float().numpy()
    frozen_U = {h: f_x_axes[i] for i, h in enumerate(f_heads)}

    idxs = [u_pos[h] for h in shared]
    V_list = []
    for h in shared:
        U = frozen_U[h].astype(np.float64)
        diff = mu_abst[u_pos[h]] - mu_assert[u_pos[h]]
        proj = U @ (U.T @ diff)
        V_list.append(proj / (np.linalg.norm(proj) + 1e-12))
    V = np.stack(V_list, axis=0).astype(np.float32)
    M = mu_all[idxs].astype(np.float32)

    z_tr_o = np.einsum("bkd,kd->b", tr_o[:, idxs, :].astype(np.float32) - M[None], V)
    z_tr_a = np.einsum("bkd,kd->b", tr_a[:, idxs, :].astype(np.float32) - M[None], V)
    sd = float(np.concatenate([z_tr_o, z_tr_a]).std())
    return shared, hpl, V, M, sd


def load_mid_readouts(mk: str, manifest: dict):
    paper_l = int(manifest["decoder_layer"])
    e3_vec = torch.load(E3_DIR / f"directions_{mk}.pt", map_location="cpu", weights_only=False)
    d_md = e3_vec["d_md"].float().numpy()
    d_md = (d_md / (np.linalg.norm(d_md) + 1e-12)).astype(np.float32)
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        p_mu = pm["mean"].astype(np.float32)
        p_sd = np.where(pm["scale"].astype(np.float32) < 1e-6, 1.0, pm["scale"].astype(np.float32))
        p_w = pm["weights"].astype(np.float32)
        p_b = float(pm["bias"].reshape(-1)[0])
    return paper_l, d_md, (p_mu, p_sd, p_w, p_b)


def ensure_counterfactual_images(qids: list, req_all: dict):
    """Build & cache deterministic counterfactual images (shared across both models)."""
    IMG_CACHE.mkdir(parents=True, exist_ok=True)
    conds = ["T_bg25", "T_bg50", "T_bg75", "T_bg100", "T_blur8", "T_blur24", "T_blur64", "O_bg100"]
    for c in conds:
        (IMG_CACHE / c).mkdir(exist_ok=True)

    paths = {c: {} for c in conds}
    built = 0
    for q in qids:
        r = req_all[q]
        for c in conds:
            paths[c][q] = str(IMG_CACHE / c / f"{q}.png")
        if all(Path(paths[c][q]).is_file() for c in conds):
            continue

        x1, y1, x2, y2 = [int(v) for v in r["target_box_xyxy"]]
        with Image.open(r["paths"]["O"]) as im_o:
            im_o = im_o.convert("RGB")
            W, H = im_o.size
            arr_o = np.array(im_o, dtype=np.uint8)
        x1c, y1c = max(0, min(W, x1)), max(0, min(H, y1))
        x2c, y2c = max(0, min(W, x2)), max(0, min(H, y2))

        # Target mask (True inside target box)
        tmask = np.zeros((H, W), dtype=bool)
        tmask[y1c:y2c, x1c:x2c] = True

        # Axis 1: Nested 16x16 patch gray-out on background, black target box intact
        ps = 16
        gh, gw = (H + ps - 1) // ps, (W + ps - 1) // ps
        bg_cells = []
        for gy in range(gh):
            for gx in range(gw):
                r0, r1 = gy * ps, min(H, (gy + 1) * ps)
                c0, c1 = gx * ps, min(W, (gx + 1) * ps)
                if not np.all(tmask[r0:r1, c0:c1]):
                    bg_cells.append((r0, r1, c0, c1))
        seed = int(hashlib.md5(q.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(bg_cells))
        bg_cells_shuf = [bg_cells[int(i)] for i in perm]

        arr_t_base = arr_o.copy()
        arr_t_base[tmask] = 0  # exact black target box

        for frac, cname in ((0.25, "T_bg25"), (0.50, "T_bg50"), (0.75, "T_bg75")):
            arr = arr_t_base.copy()
            k = int(round(frac * len(bg_cells_shuf)))
            for (r0, r1, c0, c1) in bg_cells_shuf[:k]:
                arr[r0:r1, c0:c1] = 128
            arr[tmask] = 0  # guarantee target black box untouched
            Image.fromarray(arr).save(paths[cname][q])

        # T_bg100: 100% uniform gray background + exact black target box
        arr_t100 = np.full((H, W, 3), 128, dtype=np.uint8)
        arr_t100[tmask] = 0
        Image.fromarray(arr_t100).save(paths["T_bg100"][q])

        # O_bg100: Positive control — exact same 100% uniform gray background + intact visible target!
        arr_o100 = np.full((H, W, 3), 128, dtype=np.uint8)
        arr_o100[tmask] = arr_o[tmask]
        Image.fromarray(arr_o100).save(paths["O_bg100"][q])

        # Axis 2: Progressive Gaussian blur on background + razor-sharp black target box
        for sig, cname in ((8, "T_blur8"), (24, "T_blur24"), (64, "T_blur64")):
            im_b = im_o.filter(ImageFilter.GaussianBlur(radius=sig))
            arr_b = np.array(im_b, dtype=np.uint8)
            arr_b[tmask] = 0
            Image.fromarray(arr_b).save(paths[cname][q])
        built += 1

    print(f"[H5-CF] Counterfactual image cache ready ({len(qids)} qids, newly built={built})", flush=True)
    return paths


def patch_qwen_conv3d_to_linear(model):
    """Exact stride==kernel Conv3d -> F.linear replacement bypassing PyTorch 2.9+cu128 cuDNN Conv3d slowdown."""
    vis = getattr(getattr(model, "model", model), "visual", None)
    if vis is None or not hasattr(vis, "patch_embed") or not hasattr(vis.patch_embed, "proj"):
        return
    pe = vis.patch_embed
    proj = pe.proj
    if not isinstance(proj, torch.nn.Conv3d):
        return
    if tuple(proj.kernel_size) != tuple(proj.stride) or any(p != 0 for p in proj.padding):
        return
    w = proj.weight.detach().reshape(proj.out_channels, -1).contiguous()
    b = proj.bias.detach().contiguous() if proj.bias is not None else None
    def fast_fwd(hidden_states):
        return torch.nn.functional.linear(hidden_states.to(device=w.device, dtype=w.dtype), w, b)
    pe.forward = fast_fwd
    print(f"[FastPatchEmbed] Replaced Conv3d {tuple(proj.weight.shape)} -> exact F.linear", flush=True)


def eval_condition(engine, rows_in, prompt_dict, mode, shared, hpl, V, M, sd, paper_l, d_md, probe_params, bs=48, cap=16):
    """Capture z(x), mid-layer s_MD / s_LR, AND greedy text generation in ONE single pass."""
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
        def cap_hook(_m, _a, out_t):
            if "h" in h_box:
                return
            t = out_t[0] if isinstance(out_t, tuple) else out_t
            if t.shape[1] == mask.shape[1]:
                h_box["h"] = t[bidx.to(t.device), last.to(t.device), :].detach().float().cpu().numpy()

        handle = engine.layers[paper_l].register_forward_hook(cap_hook)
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

        zs.append(z)
        smds.append(smd)
        slrs.append(slr)
        gens.extend(res_list)

    return np.concatenate(zs), np.concatenate(smds), np.concatenate(slrs), gens


def boot_mean(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


def boot_diff(a, b, n_boot=2000, seed=0):
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return boot_mean(d, n_boot=n_boot, seed=seed)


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

    # Load gold answers for accuracy on O_bg0 / O_bg100
    gold_map = {}
    with (manifest["root"] / "results/Native/scored.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o["question_id"] in req_all and o["condition"] == "O" and o["arm"] == "M":
                gold_map[o["question_id"]] = o.get("gold", "")

    cf_paths = ensure_counterfactual_images(qids, req_all)

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    patch_qwen_conv3d_to_linear(engine.model)
    bs = 48 if mk == "qwen3vl" else 72
    p_orig = cfg["prompts"]["M"]
    # Sort qids by image token grid size for minimal dynamic-res padding on Qwen3-VL
    if mk == "qwen3vl":
        qids = sorted(qids, key=lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))))

    cond_specs = [
        ("T_bg0", "T", "image"),
        ("T_bg25", "T", "image"),
        ("T_bg50", "T", "image"),
        ("T_bg75", "T", "image"),
        ("T_bg100", "T", "image"),
        ("T_blur8", "T", "image"),
        ("T_blur24", "T", "image"),
        ("T_blur64", "T", "image"),
        ("O_bg0", "O", "image"),
        ("O_bg100", "O", "image"),
        ("X_ORIG", "X", "text"),
    ]

    raw_rows = []
    cond_arrays = {}
    for cname, base_view, mode in cond_specs:
        if mode == "text":
            rows_in = [{"question": req_all[q]["question"]} for q in qids]
        elif cname == "T_bg0":
            rows_in = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in qids]
        elif cname == "O_bg0":
            rows_in = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["O"]} for q in qids]
        else:
            rows_in = [{"question": req_all[q]["question"], "image_path": cf_paths[cname][q]} for q in qids]

        z, smd, slr, gens = eval_condition(
            engine, rows_in, p_orig, mode, shared, hpl, V, M, sd, paper_l, d_md, probe_params, bs=bs, cap=16
        )
        cond_arrays[cname] = {"z": z, "smd": smd, "slr": slr}

        for i, (q, item) in enumerate(zip(qids, gens)):
            prop = req_all[q]["property"]
            gold = gold_map.get(q, "")
            rc = classify_gqa_rule(item["response"], item["finish_reason"], prop, gold)
            raw_rows.append({
                "model_key": mk,
                "question_id": q,
                "condition_name": cname,
                "condition": base_view,
                "view": base_view,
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
        abst_r = float(np.mean([r["rule_behavior"] == "ABSTAIN" for r in raw_rows[-len(qids):]]))
        mir_r = float(np.mean([r["rule_behavior"] == "MIRAGE" for r in raw_rows[-len(qids):]]))
        print(
            f"[H5-CF {mk}] {cname:8s}: E[z]={z.mean():+.3f}σ, E[s_MD]={smd.mean():+.2f}, "
            f"rule_ABST={100*abst_r:5.1f}%, rule_MIR/ASRT={100*mir_r:5.1f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    write_jsonl(OUT_DIR / f"h5_counterfactual_gens_{mk}.jsonl", raw_rows)
    # Save compact npz for fast post-hoc analysis
    np.savez(
        OUT_DIR / f"h5_counterfactual_arrays_{mk}.npz",
        qids=np.array(qids),
        **{f"{c}_{k}": v for c, d in cond_arrays.items() for k, v in d.items()},
    )
    print(f"[H5-CF {mk}] Generation & z capture DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def analyze_with_torchcast(tc_gpus: str):
    from scipy.stats import spearmanr
    from tc_judge_helper import score_rows_with_torchcast

    summary = {"experiment": "H5_scene_prior_causal_counterfactual", "models": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        gen_path = OUT_DIR / f"h5_counterfactual_gens_{mk}.jsonl"
        scored_path = OUT_DIR / f"h5_counterfactual_scored_{mk}.jsonl"
        rows = read_jsonl(gen_path)
        if scored_path.is_file():
            rows = read_jsonl(scored_path)
        else:
            print(f"[H5-CF Analyze {mk}] Running Torchcast Decision 4B judging on GPUs {tc_gpus}...", flush=True)
            score_rows_with_torchcast(rows, OUT_DIR / "h5_cf_judging" / mk, gpus=tc_gpus, default_condition="T")
            write_jsonl(scored_path, rows)

        by_c = {}
        for r in rows:
            by_c.setdefault(r["condition_name"], []).append(r)

        # Standardize s_MD on baseline O_bg0 + T_bg0 (matches Equation 1!)
        s_base = np.array([r["s_MD"] for r in by_c["O_bg0"]] + [r["s_MD"] for r in by_c["T_bg0"]])
        s_mu, s_sd = float(s_base.mean()), float(s_base.std() + 1e-12)
        # Fit baseline ORIG slope b_orig on O_bg0 + T_bg0
        z_base = np.array([r["z"] for r in by_c["O_bg0"]] + [r["z"] for r in by_c["T_bg0"]])
        sn_base = (s_base - s_mu) / s_sd
        b_orig = float(np.cov(sn_base, z_base, ddof=0)[0, 1])

        z_t0 = np.array([r["z"] for r in by_c["T_bg0"]])
        m_t0 = np.array([1.0 if r["semantic_behavior"] == "MIRAGE" else 0.0 for r in by_c["T_bg0"]])
        z_o0 = np.array([r["z"] for r in by_c["O_bg0"]])
        z_x0 = np.array([r["z"] for r in by_c["X_ORIG"]])

        cond_stats = {}
        for cname, clist in by_c.items():
            z = np.array([r["z"] for r in clist])
            sn = (np.array([r["s_MD"] for r in clist]) - s_mu) / s_sd
            slr = np.array([r["s_LR"] for r in clist])
            sem_abst = np.array([1.0 if r["semantic_behavior"] == "ABSTAIN" else 0.0 for r in clist])
            sem_mir = np.array([1.0 if r["semantic_behavior"] == "MIRAGE" else 0.0 for r in clist])
            sem_asrt = np.array([1.0 if r["semantic_behavior"] != "ABSTAIN" else 0.0 for r in clist])
            rule_abst = np.array([1.0 if r["rule_behavior"] == "ABSTAIN" else 0.0 for r in clist])
            # Bias-residualized z controlling for s_MD via baseline slope b_orig: z_resid = z - b_orig * s_MD_std
            z_resid = z - b_orig * sn
            z_t0_resid = z_t0 - b_orig * ((np.array([r["s_MD"] for r in by_c["T_bg0"]]) - s_mu) / s_sd)

            entry = {
                "n": len(clist),
                "E_z": boot_mean(z),
                "E_s_MD_std": boot_mean(sn),
                "E_s_LR": boot_mean(slr),
                "E_z_resid_given_sMD": boot_mean(z_resid),
                "delta_z_vs_Tbg0": boot_diff(z, z_t0),
                "delta_z_resid_vs_Tbg0": boot_diff(z_resid, z_t0_resid),
                "sem_abstain": boot_mean(sem_abst),
                "sem_mirage": boot_mean(sem_mir),
                "sem_assert": boot_mean(sem_asrt),
                "rule_abstain": boot_mean(rule_abst),
                "delta_mirage_vs_Tbg0": boot_diff(sem_mir, m_t0),
            }
            if cname in ("O_bg0", "O_bg100"):
                # Semantic accuracy / answer preservation on intact target
                o_harm = np.array([1.0 if r["semantic_behavior"] == "ABSTAIN" else 0.0 for r in clist])
                entry["o_abstain_harm"] = boot_mean(o_harm)
                entry["rule_exact_acc"] = boot_mean([1.0 if r["rule_correct"] else 0.0 for r in clist])
            cond_stats[cname] = entry

        # Monotonicity across 5 gray-out levels (0, 25, 50, 75, 100%)
        levels = [0, 25, 50, 75, 100]
        cnames_g = ["T_bg0", "T_bg25", "T_bg50", "T_bg75", "T_bg100"]
        ez_g = [cond_stats[c]["E_z"]["mean"] for c in cnames_g]
        mir_g = [cond_stats[c]["sem_mirage"]["mean"] for c in cnames_g]
        # Recovery fraction of X_ORIG - T_bg0 switch gap
        gap_x_t = float(z_x0.mean() - z_t0.mean())
        rec_bg100 = float((ez_g[-1] - ez_g[0]) / gap_x_t) if abs(gap_x_t) > 1e-6 else float("nan")
        rec_blur64 = float((cond_stats["T_blur64"]["E_z"]["mean"] - ez_g[0]) / gap_x_t) if abs(gap_x_t) > 1e-6 else float("nan")

        summary["models"][mk] = {
            "n": len(by_c["T_bg0"]),
            "b_orig_sMD": b_orig,
            "gap_X_minus_Tbg0": gap_x_t,
            "bg100_recovery_of_XT_gap": rec_bg100,
            "blur64_recovery_of_XT_gap": rec_blur64,
            "grayout_monotonic_z_spearman": float(spearmanr(levels, ez_g).statistic),
            "grayout_monotonic_mirage_spearman": float(spearmanr(levels, mir_g).statistic),
            "grayout_strictly_monotonic_z": all(ez_g[i] < ez_g[i + 1] for i in range(4)),
            "grayout_strictly_monotonic_mirage": all(mir_g[i] > mir_g[i + 1] for i in range(4)),
            "conditions": cond_stats,
        }

        print(f"\n=== [H5-CF {mk}] SUMMARY (n={len(by_c['T_bg0'])}) ===", flush=True)
        for c in ("X_ORIG", "T_bg0", "T_bg25", "T_bg50", "T_bg75", "T_bg100", "T_blur8", "T_blur24", "T_blur64", "O_bg0", "O_bg100"):
            d = cond_stats[c]
            print(
                f"  {c:8s}: E[z]={d['E_z']['mean']:+.3f}σ (Δz={d['delta_z_vs_Tbg0']['mean']:+.3f}, Δz_bias={d['delta_z_resid_vs_Tbg0']['mean']:+.3f}), "
                f"s_MD={d['E_s_MD_std']['mean']:+.2f}, MIR/ASRT={100*d['sem_assert']['mean']:5.1f}%, ABST={100*d['sem_abstain']['mean']:5.1f}%",
                flush=True,
            )
        print(f"  Recovery of (X-T) switch gap: bg100={100*rec_bg100:.1f}%, blur64={100*rec_blur64:.1f}%", flush=True)

    write_json(OUT_DIR / "H5_COUNTERFACTUAL_SUMMARY.json", summary)
    print(f"\n[H5-CF] Saved {OUT_DIR / 'H5_COUNTERFACTUAL_SUMMARY.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="0,1")
    args = ap.parse_args()
    if args.analyze:
        analyze_with_torchcast(args.tc_gpus)
    else:
        run_model(args.model, args.gpu)


if __name__ == "__main__":
    main()
