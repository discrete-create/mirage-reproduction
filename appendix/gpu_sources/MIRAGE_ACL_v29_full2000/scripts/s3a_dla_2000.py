#!/usr/bin/env python3
"""Suite S3a: Exact Dual-Margin Direct Logit Attribution (DLA) expanded to full held-out n=2,000.
Matches expA_dla_whitening/run_dla_live.py math identically (Gemma post-attention/post-FFN RMSNorms
and (1+w) scaling, fixed-competitor m_fixed vs dynamic m_dyn, exact competitor-change tracking),
sharded across GPUs {0,1,2,3,4,5,7} (never GPU 6).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import wave1_runtime as wave
wave.prepare(__file__, __name__ == "__main__")

import numpy as np
import torch

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_v28_revisions/expA_dla_whitening")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from audit_cached import interval
from run_sweeps import bootstrap_weights
from v25_rules import classify_gqa_rule
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params
from run_why_interventions_z import build_norm_matched_vectors

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_DIR = Path("@PROJECT_ROOT@/MIRAGE_ACL_v29_full2000/s3a_dla")


def get_none_token_id(tokenizer):
    for s in ("None", " None"):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    return int(tokenizer.encode("None", add_special_tokens=False)[0])


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    wave.activate(gpu)
    t0 = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    npz_path = shard_dir / f"dla_shard_{shard_idx}_of_{num_shards}.npz"
    meta_path = shard_dir / f"dla_shard_{shard_idx}_of_{num_shards}.done.json"
    gen_path = shard_dir / f"gens_shard_{shard_idx}_of_{num_shards}.jsonl"
    if npz_path.is_file() and gen_path.is_file() and meta_path.is_file() and "diagnostics" in read_json(meta_path):
        print(f"[S3a DLA {mk} s{shard_idx}/{num_shards}] Already done, skipping.", flush=True)
        return

    memory_fraction = min(1.0, 80_000_000_000 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    dl = int(manifest["decoder_layer"])
    shared, hpl, V, M, sd_z = reconstruct_exact_switch_params(mk, manifest)
    shared_set = set(shared)
    hx_set = set(int(h) for h in manifest["x_indices"])
    hx_only_set = hx_set - shared_set
    vecs, target_norm = build_norm_matched_vectors(mk, manifest)

    all_qids = sorted(cfg["holdout_qids"])
    assert len(all_qids) == 2000 and len(set(all_qids)) == 2000
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    if mk == "qwen3vl":
        ordered_qids = sorted(all_qids, key=lambda q: (int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))), q))
    else:
        ordered_qids = all_qids
    my_qids = ordered_qids[shard_idx::num_shards]

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    patch_qwen_conv3d_to_linear(engine.model)
    n_layers = engine.n_layers
    head_dim = engine.head_dim
    is_gemma = (mk == "gemma3_4b")

    fn_eps = float(getattr(engine.final_norm, "eps", getattr(engine.final_norm, "variance_epsilon", 1e-6)))
    fn_w = engine.final_norm.weight.detach().float()
    fn_gain = (1.0 + fn_w) if is_gemma else fn_w
    W_U = engine.lm_head.weight.detach().float()
    none_id = get_none_token_id(engine.tokenizer)

    o_weights, post_attn_gains, post_attn_eps = [], [], []
    for l in range(n_layers):
        w_o = engine.layers[l].self_attn.o_proj.weight.detach().float()
        o_weights.append(w_o.view(w_o.shape[0], hpl, head_dim))
        if is_gemma:
            ln = engine.layers[l].post_attention_layernorm
            post_attn_gains.append(1.0 + ln.weight.detach().float())
            post_attn_eps.append(float(getattr(ln, "eps", 1e-6)))
        else:
            post_attn_gains.append(None)
            post_attn_eps.append(0.0)

    bs = 24 if mk == "qwen3vl" else 36
    p_orig = cfg["prompts"]["M"]
    rows_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in my_qids]
    V_t, M_t = torch.from_numpy(V), torch.from_numpy(M)
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]

    cond_list = [("baseline_ORIG", None)] + [(f"steer_{k}", v) for k, v in vecs.items()]
    base_top_non_none = None
    base_h_final = None
    shard_arrays = {"qids": np.asarray(my_qids)}
    diagnostics = {}
    max_errs = {}
    gens_out = []

    try:
        for cname, svec in cond_list:
            zs_all, l_none_all, l_max_other_all, l_wbase_all, p_none_all, ent_all, top1p_all = [], [], [], [], [], [], []
            h_final_list, h_pre_norm_ratio, h_cos_list = [], [], []
            dla_direct_l, dla_sh_l, dla_hxonly_l, dla_other_l, dla_mlp_l, dla_err_l = [], [], [], [], [], []
            head_sum = np.zeros((n_layers, hpl), dtype=np.float64)
            mlp_sum = np.zeros(n_layers, dtype=np.float64)
            norm_sum = np.zeros(n_layers, dtype=np.float64)
            gens_all, w_base_collector, other_id_collector = [], [], []

            for st in range(0, len(rows_T), bs):
                sub = rows_T[st : st + bs]
                B = len(sub)
                enc = engine.encode(sub, p_orig, "image")
                mask = enc["attention_mask"].bool()
                pos = torch.arange(mask.shape[1], device=mask.device)
                last = torch.where(mask, pos, -1).amax(dim=1)
                bidx = torch.arange(B, device=mask.device)

                cap = {"h_dl": None, "o_pre": {}, "attn_post": {}, "mlp_delta": {}, "layer_out": {}}
                handles = []

                sv = torch.from_numpy(svec.astype(np.float32)) if svec is not None else None
                def mk_dl_hook():
                    def hook(_m, _a, out_t):
                        t = out_t[0] if isinstance(out_t, tuple) else out_t
                        if t.shape[1] != mask.shape[1]:
                            return out_t
                        if sv is not None:
                            t = t.clone()
                            t[bidx.to(t.device), last.to(t.device), :] += sv.to(device=t.device, dtype=t.dtype)
                        cap["h_dl"] = t[bidx.to(t.device), last.to(t.device), :].detach().float()
                        return (t,) + out_t[1:] if isinstance(out_t, tuple) else t
                    return hook
                handles.append(engine.layers[dl].register_forward_hook(mk_dl_hook()))

                for l in range(n_layers):
                    def mk_oproj_pre(li):
                        def pre_h(_m, args):
                            x = args[0]
                            if x.shape[1] == mask.shape[1]:
                                cap["o_pre"][li] = x[bidx.to(x.device), last.to(x.device), :].detach().float().view(B, hpl, head_dim)
                        return pre_h
                    handles.append(engine.layers[l].self_attn.o_proj.register_forward_pre_hook(mk_oproj_pre(l)))

                    if l > dl:
                        if is_gemma:
                            def mk_pa(li):
                                def h(_m, _a, out):
                                    if out.shape[1] == mask.shape[1]:
                                        cap["attn_post"][li] = out[bidx.to(out.device), last.to(out.device), :].detach().float()
                                return h
                            def mk_pf(li):
                                def h(_m, _a, out):
                                    if out.shape[1] == mask.shape[1]:
                                        cap["mlp_delta"][li] = out[bidx.to(out.device), last.to(out.device), :].detach().float()
                                return h
                            handles.append(engine.layers[l].post_attention_layernorm.register_forward_hook(mk_pa(l)))
                            handles.append(engine.layers[l].post_feedforward_layernorm.register_forward_hook(mk_pf(l)))
                        else:
                            def mk_pa(li):
                                def h(_m, _a, out):
                                    t = out[0] if isinstance(out, tuple) else out
                                    if t.shape[1] == mask.shape[1]:
                                        cap["attn_post"][li] = t[bidx.to(t.device), last.to(t.device), :].detach().float()
                                return h
                            def mk_pf(li):
                                def h(_m, _a, out):
                                    t = out[0] if isinstance(out, tuple) else out
                                    if t.shape[1] == mask.shape[1]:
                                        cap["mlp_delta"][li] = t[bidx.to(t.device), last.to(t.device), :].detach().float()
                                return h
                            handles.append(engine.layers[l].self_attn.o_proj.register_forward_hook(mk_pa(l)))
                            handles.append(engine.layers[l].mlp.register_forward_hook(mk_pf(l)))

                    def mk_lout(li):
                        def h(_m, _a, out):
                            t = out[0] if isinstance(out, tuple) else out
                            if t.shape[1] == mask.shape[1]:
                                cap["layer_out"][li] = t[bidx.to(t.device), last.to(t.device), :].detach().float()
                        return h
                    handles.append(engine.layers[l].register_forward_hook(mk_lout(l)))

                try:
                    with torch.inference_mode():
                        res_list, _, logits_t, _ = engine.generate(enc, capture=False, cap=12, audit=True, measure=False)
                finally:
                    for h in handles:
                        h.remove()

                gens_all.extend(res_list)
                wo_stack = torch.stack([cap["o_pre"][l] for l in range(n_layers)], dim=1).cpu()
                sh = wo_stack[:, layers_sh, cols_sh, :]
                z_b = (torch.einsum("bkd,kd->b", sh - M_t[None], V_t) / (sd_z + 1e-12)).numpy()
                zs_all.append(z_b)

                logits = logits_t.detach().float().to(W_U.device).clone()
                probs = torch.softmax(logits, dim=-1)
                ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                l_none = logits[:, none_id].clone()
                logits_masked = logits.clone()
                logits_masked[:, none_id] = -1e9
                top_other_vals, top_other_ids = logits_masked.max(dim=-1)

                other_id_collector.append(top_other_ids.cpu().numpy())
                if cname == "baseline_ORIG":
                    w_base_b = top_other_ids.cpu().numpy()
                    w_base_collector.append(w_base_b)
                else:
                    w_base_b = base_top_non_none[st : st + B]

                w_base_t = torch.from_numpy(w_base_b).to(logits.device)
                l_wbase = logits[torch.arange(B, device=logits.device), w_base_t]

                l_none_all.append(l_none.cpu().numpy())
                l_max_other_all.append(top_other_vals.cpu().numpy())
                l_wbase_all.append(l_wbase.cpu().numpy())
                p_none_all.append(probs[:, none_id].cpu().numpy())
                ent_all.append(ent.cpu().numpy())
                top1p_all.append(probs.max(dim=-1).values.cpu().numpy())

                h_fin = cap["layer_out"][n_layers - 1]
                h_final_list.append(h_fin.cpu().numpy())
                if cname != "baseline_ORIG":
                    hf0 = torch.from_numpy(base_h_final[st : st + B]).to(h_fin.device)
                    h_pre_norm_ratio.append((h_fin.norm(dim=-1) / hf0.norm(dim=-1).clamp_min(1e-6)).cpu().numpy())
                    h_cos_list.append(torch.nn.functional.cosine_similarity(h_fin, hf0, dim=-1).cpu().numpy())
                else:
                    h_pre_norm_ratio.append(np.ones(B, dtype=np.float32))
                    h_cos_list.append(np.ones(B, dtype=np.float32))

                for l in range(n_layers):
                    norm_sum[l] += cap["layer_out"][l].norm(dim=-1).sum().item()
                rms = torch.sqrt(h_fin.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
                softcap = getattr(engine.model.config.text_config if hasattr(engine.model.config, "text_config") else engine.model.config, "final_logit_softcapping", None)
                wu_diff = W_U[none_id].unsqueeze(0) - W_U[w_base_t.to(W_U.device)]
                u_margin = (fn_gain.unsqueeze(0) / rms) * wu_diff

                c_direct = (cap["h_dl"] * u_margin).sum(dim=-1)
                c_sh = torch.zeros(B, device=h_fin.device)
                c_hxonly = torch.zeros(B, device=h_fin.device)
                c_other = torch.zeros(B, device=h_fin.device)
                c_mlp = torch.zeros(B, device=h_fin.device)

                for l in range(dl + 1, n_layers):
                    o_l = cap["o_pre"][l]
                    head_outs = torch.einsum("bhd,khd->bhk", o_l, o_weights[l])
                    if is_gemma:
                        attn_pre_ln = head_outs.sum(dim=1)
                        rms_pa = torch.sqrt(attn_pre_ln.pow(2).mean(dim=-1, keepdim=True) + post_attn_eps[l])
                        pa_scale = post_attn_gains[l].unsqueeze(0) / rms_pa
                        head_res = head_outs * pa_scale.unsqueeze(1)
                    else:
                        head_res = head_outs
                    h_dla_m = torch.einsum("bhk,bk->bh", head_res, u_margin)
                    head_sum[l] += h_dla_m.sum(dim=0).cpu().numpy()
                    for hi in range(hpl):
                        gidx = l * hpl + hi
                        if gidx in shared_set:
                            c_sh += h_dla_m[:, hi]
                        elif gidx in hx_only_set:
                            c_hxonly += h_dla_m[:, hi]
                        else:
                            c_other += h_dla_m[:, hi]
                    m_dla = (cap["mlp_delta"][l] * u_margin).sum(dim=-1)
                    mlp_sum[l] += m_dla.sum().item()
                    c_mlp += m_dla

                total_rec = c_direct + c_sh + c_hxonly + c_other + c_mlp
                actual_margin = l_none - l_wbase
                if softcap is not None and softcap > 0:
                    actual_pre = ((h_fin * (fn_gain.unsqueeze(0) / rms)) * wu_diff).sum(dim=-1)
                    err = (total_rec - actual_pre).abs().max().item()
                else:
                    err = (total_rec - actual_margin.to(total_rec.device)).abs().max().item()

                dla_direct_l.append(c_direct.cpu().numpy())
                dla_sh_l.append(c_sh.cpu().numpy())
                dla_hxonly_l.append(c_hxonly.cpu().numpy())
                dla_other_l.append(c_other.cpu().numpy())
                dla_mlp_l.append(c_mlp.cpu().numpy())
                dla_err_l.append(err)

            if cname == "baseline_ORIG":
                base_top_non_none = np.concatenate(w_base_collector)
                base_h_final = np.concatenate(h_final_list, axis=0)

            z_arr = np.concatenate(zs_all)
            ln_arr = np.concatenate(l_none_all)
            lo_arr = np.concatenate(l_max_other_all)
            lw_arr = np.concatenate(l_wbase_all)
            comp_ids = np.concatenate(other_id_collector)
            beh_list = [classify_gqa_rule(g["response"], g["finish_reason"], req_all[q]["property"], "")["rule_behavior"] for q, g in zip(my_qids, gens_all, strict=True)]
            for q, g, b in zip(my_qids, gens_all, beh_list, strict=True):
                gens_out.append({"condition_name": cname, "question_id": q, "response": g["response"], "finish_reason": g["finish_reason"], "rule_behavior": b})

            arrays = {
                "z": z_arr,
                "m_dyn": ln_arr - lo_arr,
                "m_fixed": ln_arr - lw_arr,
                "logit_none": ln_arr,
                "logit_w_base": lw_arr,
                "dynamic_competitor_logit": lo_arr,
                "cosine": np.concatenate(h_cos_list),
                "norm_ratio": np.concatenate(h_pre_norm_ratio),
                "entropy": np.concatenate(ent_all),
                "p_none": np.concatenate(p_none_all),
                "top1_prob": np.concatenate(top1p_all),
                "mirage_pct_rule": 100.0 * (np.asarray(beh_list) == "MIRAGE"),
                "competitor_changed_pct": 100.0 * (comp_ids != base_top_non_none),
                "competitor_id": comp_ids,
                "dla_direct": np.concatenate(dla_direct_l),
                "dla_shared": np.concatenate(dla_sh_l),
                "dla_hx_only": np.concatenate(dla_hxonly_l),
                "dla_other": np.concatenate(dla_other_l),
                "dla_mlp": np.concatenate(dla_mlp_l),
            }
            arrays["dla_sum"] = arrays["dla_direct"] + arrays["dla_shared"] + arrays["dla_hx_only"] + arrays["dla_other"] + arrays["dla_mlp"]
            for k, v in arrays.items():
                shard_arrays[f"{cname}.{k}"] = v
            diagnostics[cname] = {"head": head_sum.tolist(), "mlp": mlp_sum.tolist(), "norm": norm_sum.tolist()}
            max_errs[cname] = float(max(dla_err_l))
            print(f"[S3a DLA {mk} s{shard_idx}/{num_shards}] {cname:16s} z={z_arr.mean():+.3f} m_fix={arrays['m_fixed'].mean():+.2f} m_dyn={arrays['m_dyn'].mean():+.2f} max_err={max_errs[cname]:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        none_tok_str = engine.tokenizer.decode([none_id])
        engine.close()
        torch.cuda.empty_cache()

    tmp_npz = npz_path.with_name("." + npz_path.name + ".tmp.npz")
    np.savez(tmp_npz, **shard_arrays)
    tmp_npz.replace(npz_path)
    write_jsonl(gen_path, gens_out)
    write_json(meta_path, {
        "model_key": mk, "layer": dl, "target_norm": target_norm, "none_id": none_id, "none_token": none_tok_str,
        "shard_idx": shard_idx, "num_shards": num_shards, "n": len(my_qids), "max_abs_reconstruction_err": max_errs,
        "diagnostics": diagnostics, "shared_heads": sorted(map(int, shared)),
        **wave.peak(), "elapsed_sec": round(time.perf_counter() - t0, 2),
    })
    print(f"[S3a DLA {mk} s{shard_idx}/{num_shards}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def summarize_dla_arrays(qids, data_by_cond, idx_mask=None):
    if idx_mask is not None:
        q_sub = [q for q, keep in zip(qids, idx_mask) if keep]
        sub = {c: {m: v[idx_mask] for m, v in arrs.items()} for c, arrs in data_by_cond.items()}
    else:
        q_sub = list(qids)
        sub = data_by_cond
    weights = bootstrap_weights(q_sub)
    base = sub["baseline_ORIG"]
    out = {}
    for cname, arrs in sub.items():
        row = {}
        # Combine hx_only + other as "dla_other_all" matching Table 19 "Oth" column
        arrs_ext = {**arrs, "dla_other_all": arrs["dla_hx_only"] + arrs["dla_other"],
                    "competitor_gap": arrs["m_fixed"] - arrs["m_dyn"],
                    "dla_residual": arrs["dla_sum"] - arrs["m_fixed"]}
        base_ext = {**base, "dla_other_all": base["dla_hx_only"] + base["dla_other"],
                    "competitor_gap": base["m_fixed"] - base["m_dyn"],
                    "dla_residual": base["dla_sum"] - base["m_fixed"]}
        for metric, v in arrs_ext.items():
            if metric == "competitor_id":
                continue
            row[metric] = interval(weights @ v / len(q_sub))
            row["delta_" + metric] = interval(weights @ (v - base_ext[metric]) / len(q_sub))
        row["n_competitor_changed"] = int(np.sum(arrs["competitor_id"] != base["competitor_id"]))
        row["n_strictly_higher_competitor"] = int(np.sum((arrs["m_fixed"] - arrs["m_dyn"]) > 1e-6))
        out[cname] = row
    return out


def diagnostics_full(metas, data, gens, manifest):
    """Reconstruct v28 compact diagnostics from unrounded shard totals."""
    dl = metas[0]["layer"]
    shared_set = set(metas[0]["shared_heads"])
    hx_set = set(manifest["x_indices"])
    results = {}
    for cname, arr in data.items():
        gens_all = [g for g in gens if g["condition_name"] == cname]
        n_items_seen = len(gens_all)
        parts = [m["diagnostics"][cname] for m in metas]
        per_head_dla_sum, per_layer_mlp_sum, per_layer_norm_sum = (
            np.sum([p[k] for p in parts], axis=0) for k in ("head", "mlp", "norm"))
        n_layers, hpl = per_head_dla_sum.shape
        dla_err_l = [m["max_abs_reconstruction_err"][cname] for m in metas]
        z_arr, ln_arr = arr["z"], arr["logit_none"]
        lo_arr, lw_arr = arr["dynamic_competitor_logit"], arr["logit_w_base"]
        margin_other, margin_wbase = arr["m_dyn"], arr["m_fixed"]
        beh_list = [g["rule_behavior"] for g in gens_all]
        mir_pct = 100.0 * float(np.mean([b == "MIRAGE" for b in beh_list]))
        abst_pct = 100.0 * float(np.mean([b == "ABSTAIN" for b in beh_list]))
        other_pct = 100.0 * float(np.mean([b not in ("MIRAGE", "ABSTAIN") for b in beh_list]))
        # Check degenerate / repetitive / empty outputs
        empty_pct = 100.0 * float(np.mean([len(g["response"].strip()) == 0 for g in gens_all]))
        mean_len = float(np.mean([len(g["response"].strip().split()) for g in gens_all]))

        results[cname] = {
            "z_stats": {
                "mean": round(float(z_arr.mean()), 4), "std": round(float(z_arr.std()), 4),
                "p10": round(float(np.quantile(z_arr, 0.10)), 4), "p25": round(float(np.quantile(z_arr, 0.25)), 4),
                "median": round(float(np.median(z_arr)), 4), "p75": round(float(np.quantile(z_arr, 0.75)), 4),
                "p90": round(float(np.quantile(z_arr, 0.90)), 4),
                "frac_gt_0": round(100.0 * float((z_arr > 0.0).mean()), 2),
                "frac_gt_m025": round(100.0 * float((z_arr > -0.25).mean()), 2),
            },
            "logits": {
                "mean_logit_none": round(float(ln_arr.mean()), 4),
                "mean_logit_max_other": round(float(lo_arr.mean()), 4),
                "mean_logit_wbase": round(float(lw_arr.mean()), 4),
                "mean_margin_vs_max_other": round(float(margin_other.mean()), 4),
                "mean_margin_vs_wbase": round(float(margin_wbase.mean()), 4),
                "frac_margin_gt_0": round(100.0 * float((margin_other > 0).mean()), 2),
                "mean_p_none": round(float(arr["p_none"].mean()), 4),
                "mean_entropy": round(float(arr["entropy"].mean()), 4),
                "mean_top1_prob": round(float(arr["top1_prob"].mean()), 4),
            },
            "behavior_rule": {
                "mirage_pct": round(mir_pct, 2), "abstain_pct": round(abst_pct, 2),
                "other_pct": round(other_pct, 2), "empty_pct": round(empty_pct, 2),
                "mean_words": round(mean_len, 2),
                "sample_responses": [g["response"][:40] for g in gens_all[:10]],
            },
            "residual_distortion": {
                "final_norm_ratio_mean": round(float(arr["norm_ratio"].mean()), 4),
                "final_cos_vs_base_mean": round(float(arr["cosine"].mean()), 4),
                "layer_mean_norms": [round(float(x / n_items_seen), 2) for x in per_layer_norm_sum],
            },
            "dla_margin_wbase": {
                "direct_h_dl": round(float(arr["dla_direct"].mean()), 4),
                "shared_switch_heads": round(float(arr["dla_shared"].mean()), 4),
                "hx_only_heads": round(float(arr["dla_hx_only"].mean()), 4),
                "other_downstream_heads": round(float(arr["dla_other"].mean()), 4),
                "downstream_mlps": round(float(arr["dla_mlp"].mean()), 4),
                "max_abs_reconstruction_err": round(float(max(dla_err_l)), 5),
            },
            "per_head_dla_mean": (per_head_dla_sum / n_items_seen).tolist(),
            "per_layer_mlp_mean": (per_layer_mlp_sum / n_items_seen).tolist(),
        }
    base_d = results["baseline_ORIG"]
    deltas = {}
    base_ph = np.array(base_d["per_head_dla_mean"])
    for cname, d in results.items():
        if cname == "baseline_ORIG":
            continue
        ph_diff = np.array(d["per_head_dla_mean"]) - base_ph
        flat = [(float(ph_diff[l, h]), f"L{l:02d}.H{h:02d}", (l * hpl + h) in shared_set, (l * hpl + h) in hx_set)
                for l in range(dl + 1, n_layers) for h in range(hpl)]
        flat.sort(key=lambda x: x[0])
        deltas[cname] = {
            "delta_z_mean": round(d["z_stats"]["mean"] - base_d["z_stats"]["mean"], 4),
            "delta_margin_other": round(d["logits"]["mean_margin_vs_max_other"] - base_d["logits"]["mean_margin_vs_max_other"], 4),
            "delta_margin_wbase": round(d["logits"]["mean_margin_vs_wbase"] - base_d["logits"]["mean_margin_vs_wbase"], 4),
            "delta_logit_none": round(d["logits"]["mean_logit_none"] - base_d["logits"]["mean_logit_none"], 4),
            "delta_logit_wbase": round(d["logits"]["mean_logit_wbase"] - base_d["logits"]["mean_logit_wbase"], 4),
            "delta_mirage_pp": round(d["behavior_rule"]["mirage_pct"] - base_d["behavior_rule"]["mirage_pct"], 2),
            "dla_deltas": {k: round(d["dla_margin_wbase"][k] - base_d["dla_margin_wbase"][k], 4)
                           for k in ("direct_h_dl", "shared_switch_heads", "hx_only_heads", "other_downstream_heads", "downstream_mlps")},
            "top5_opposing_heads": [{"head": x[1], "delta_margin": round(x[0], 4), "in_shared": x[2], "in_hx": x[3]} for x in flat[:5]],
            "top5_supporting_heads": [{"head": x[1], "delta_margin": round(x[0], 4), "in_shared": x[2], "in_hx": x[3]} for x in flat[-5:][::-1]],
        }
    for result in results.values():
        del result["per_head_dla_mean"]
    return results, deltas


def analyze():
    summary = {"experiment": "s3a_exact_dual_margin_dla_full2000", "n": 2000, "models": {}, "parity_500": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        all_qids = sorted(manifest["cfg"]["holdout_qids"])
        shard_dir = OUT_DIR / "shards" / mk
        npz_files = wave.shard_files(shard_dir, "dla_shard_{i}_of_{n}.npz")
        metas = [read_json(p.with_suffix(".done.json")) for p in npz_files]
        for i, meta in enumerate(metas):
            assert (meta["model_key"], meta["shard_idx"], meta["num_shards"]) == (mk, i, len(metas))
            assert all(meta[k] == metas[0][k] for k in ("layer", "target_norm", "none_id", "none_token"))

        raw_qids = []
        collected = {}
        for nf, meta in zip(npz_files, metas, strict=True):
            with np.load(nf, allow_pickle=False) as z:
                assert len(z["qids"]) == meta["n"]
                if collected:
                    assert set(z.files) == set(collected) | {"qids"}
                raw_qids.extend(z["qids"].tolist())
                for k in z.files:
                    if k == "qids":
                        continue
                    part = z[k]
                    assert part.shape == (meta["n"],)
                    collected.setdefault(k, []).append(part)
        assert len(raw_qids) == 2000 and set(raw_qids) == set(all_qids)
        order = np.argsort(raw_qids)
        qids = [raw_qids[i] for i in order]
        assert qids == all_qids

        data_by_cond = {}
        flat_save = {"qids": np.asarray(qids)}
        for k, parts in collected.items():
            arr = np.concatenate(parts)[order]
            flat_save[k] = arr
            cname, metric = k.split(".", 1)
            data_by_cond.setdefault(cname, {})[metric] = arr

        assert set(data_by_cond) == {"baseline_ORIG", "steer_d_md", "steer_d_md_perp", "steer_d_probe_raw", "steer_d_probe_std"}
        np.savez(OUT_DIR / f"dla_items_2000_{mk}.npz", **flat_save)
        max_err_by_cond = {c: max(m["max_abs_reconstruction_err"][c] for m in metas) for c in data_by_cond}

        gens = [r for nf in npz_files for r in read_jsonl(nf.with_name(
            nf.name.replace("dla_shard_", "gens_shard_")).with_suffix(".jsonl"))]
        gens.sort(key=lambda r: (r["condition_name"], r["question_id"]))
        assert [(r["condition_name"], r["question_id"]) for r in gens] == [
            (c, q) for c in sorted(data_by_cond) for q in qids]
        write_jsonl(OUT_DIR / f"dla_gens_2000_{mk}.jsonl", gens)
        compact, deltas = diagnostics_full(metas, data_by_cond, gens, manifest)
        write_json(OUT_DIR / f"diag_live_2000_{mk}.json", {
            "model_key": mk, "layer": metas[0]["layer"], "target_norm": metas[0]["target_norm"],
            "n": len(qids), "conditions": compact, "deltas_vs_baseline": deltas})
        full_boot = summarize_dla_arrays(qids, data_by_cond)
        p01_qids = set(sorted(read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk].get("sample_qids") or all_qids[:500])[:500])
        mask500 = np.array([q in p01_qids for q in qids], dtype=bool)
        assert int(mask500.sum()) == 500
        boot500 = summarize_dla_arrays(qids, data_by_cond, idx_mask=mask500)

        summary["models"][mk] = {
            "layer": metas[0]["layer"], "target_norm": metas[0]["target_norm"], "n": 2000,
            "none_id": metas[0]["none_id"], "none_token": metas[0]["none_token"],
            "max_abs_reconstruction_err": max_err_by_cond,
            "conditions": full_boot, "historical_diagnostic_format_deltas": deltas,
        }
        summary["parity_500"][mk] = {"n": 500, "conditions": boot500}

        print(f"\n=== [S3a DLA FULL 2000 {mk}] ===")
        for cname, row in full_boot.items():
            if cname == "baseline_ORIG":
                print(f"  {cname:16s} | z={row['z']['estimate']:+.3f} m_fix={row['m_fixed']['estimate']:+.2f} ΣDLA={row['dla_sum']['estimate']:+.2f} MIR={row['mirage_pct_rule']['estimate']:.1f}%")
            else:
                print(
                    f"  {cname:16s} | Δz={row['delta_z']['estimate']:+.3f} Δm_fix={row['delta_m_fixed']['estimate']:+.2f} "
                    f"Δm_dyn={row['delta_m_dyn']['estimate']:+.2f} chg={row['n_competitor_changed']}/2000 "
                    f"ΔDLA={row['delta_dla_sum']['estimate']:+.2f} (res={row['delta_dla_residual']['estimate']:+.4f}) ΔMIR={row['delta_mirage_pct_rule']['estimate']:+.1f} pp"
                )

    write_json(OUT_DIR / "DLA_2000_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "DLA_2000_SUMMARY.json", flush=True)


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        analyze()
    else:
        assert args.model is not None
        run_shard(args.model, args.gpu, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
