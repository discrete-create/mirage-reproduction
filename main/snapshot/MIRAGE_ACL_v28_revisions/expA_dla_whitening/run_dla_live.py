#!/usr/bin/env python3
"""EXP 2 (P0-2 / Q1): Exact Mechanistic Diagnosis of Gemma-3-4B (and Qwen3-VL-8B) Switch-Behavior Disconnect.
Compares baseline_ORIG, +4 d_md, +4 d_md_perp, +4 d_probe_raw, +4 d_probe_std at exact same layer (L17 Gemma / L21 Qwen)
on n=500 held-out T/ORIG queries, measuring:
  1. Full z(x) distribution (mean, std, median, IQR, p90, frac crossing z > 0 / z > -0.25)
  2. Exact prefill logits at t*: logit(None), logit(w_base), max_other_logit, None-margin, P(None), entropy H(p), top-1 prob, greedy response
  3. Exact additive Direct Logit Attribution (DLA) of [logit(None) - logit(w_base)] decomposed into:
       - direct pass-through of h^(l*) (including injected v)
       - shared switch heads H_T cap H_X (l > l*)
       - H_X \ H_T heads (l > l*)
       - all OTHER non-switch downstream attention heads (l > l*)
       - all downstream MLPs (l > l*)
       - RMSNorm final scaling & residual norm distortion ||h_steer|| / ||h_base||, cos(h_steer, h_base)
       - Top opposing / supporting downstream heads!
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json
from audit_cached import interval, write
from run_sweeps import bootstrap_weights
from v25_rules import classify_gqa_rule
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params
from run_why_interventions_z import build_norm_matched_vectors

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_DIR = Path(__file__).resolve().parent


def get_none_token_id(tokenizer):
    for s in ("None", " None"):
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    return int(tokenizer.encode("None", add_special_tokens=False)[0])


def run_model(mk: str, gpu: str):
    assert gpu == os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = "91268055040"
    memory_fraction = min(1.0, 80_000_000_000 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    torch.cuda.reset_peak_memory_stats(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    dl = int(manifest["decoder_layer"])  # 17 Gemma, 21 Qwen
    shared, hpl, V, M, sd_z = reconstruct_exact_switch_params(mk, manifest)
    shared_set = set(shared)
    hx_set = set(int(h) for h in manifest["x_indices"])
    hx_only_set = hx_set - shared_set
    vecs, target_norm = build_norm_matched_vectors(mk, manifest)

    p01 = read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk]
    qids = sorted(p01.get("sample_qids") or sorted(cfg["holdout_qids"])[:500])[:500]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    if mk == "qwen3vl":
        qids = sorted(qids, key=lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))))

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
    patch_qwen_conv3d_to_linear(engine.model)
    n_layers = engine.n_layers
    head_dim = engine.head_dim
    is_gemma = (mk == "gemma3_4b")

    # Exact final RMSNorm gain and unembedding weight W_U
    fn_eps = float(getattr(engine.final_norm, "eps", getattr(engine.final_norm, "variance_epsilon", 1e-6)))
    fn_w = engine.final_norm.weight.detach().float()
    fn_gain = (1.0 + fn_w) if is_gemma else fn_w  # [D] on GPU
    W_U = engine.lm_head.weight.detach().float()  # [V, D] on GPU
    none_id = get_none_token_id(engine.tokenizer)
    print(f"[EXP2 {mk}] L_steer={dl}, n_layers={n_layers}, hpl={hpl}, none_id={none_id} ({engine.tokenizer.decode([none_id])!r}), target_norm={target_norm:.2f}", flush=True)

    # Pre-cache per-layer O_proj weight [H, D_out, d_h] and post_attn_ln weights (for Gemma3)
    o_weights = []
    post_attn_gains = []
    post_attn_eps = []
    for l in range(n_layers):
        w_o = engine.layers[l].self_attn.o_proj.weight.detach().float()  # [D, H*d_h]
        o_weights.append(w_o.view(w_o.shape[0], hpl, head_dim))  # [D, H, d_h]
        if is_gemma:
            ln = engine.layers[l].post_attention_layernorm
            post_attn_gains.append(1.0 + ln.weight.detach().float())
            post_attn_eps.append(float(getattr(ln, "eps", 1e-6)))
        else:
            post_attn_gains.append(None)
            post_attn_eps.append(0.0)

    bs = 24 if mk == "qwen3vl" else 36
    p_orig = cfg["prompts"]["M"]
    rows_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in qids]
    V_t, M_t = torch.from_numpy(V), torch.from_numpy(M)
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]

    # Run baseline first to capture exact w_base (top-1 predicted non-None token per item) & h_final_base
    cond_list = [("baseline_ORIG", None)] + [(f"steer_{k}", v) for k, v in vecs.items()]
    base_top_non_none = None
    base_h_final = None
    results = {}
    boot_data = {}

    try:
        for cname, svec in cond_list:
            zs_all, l_none_all, l_max_other_all, l_wbase_all, p_none_all, ent_all, top1p_all = [], [], [], [], [], [], []
            h_final_list, h_pre_norm_ratio, h_cos_list = [], [], []
            dla_direct_l, dla_sh_l, dla_hxonly_l, dla_other_l, dla_mlp_l, dla_err_l = [], [], [], [], [], []
            per_head_dla_sum = np.zeros((n_layers, hpl), dtype=np.float64)
            per_head_none_sum = np.zeros((n_layers, hpl), dtype=np.float64)
            per_layer_mlp_sum = np.zeros(n_layers, dtype=np.float64)
            per_layer_norm_sum = np.zeros(n_layers, dtype=np.float64)
            n_items_seen = 0
            gens_all = []
            w_base_collector, other_id_collector = [], []

            for st in range(0, len(rows_T), bs):
                sub = rows_T[st : st + bs]
                B = len(sub)
                enc = engine.encode(sub, p_orig, "image")
                mask = enc["attention_mask"].bool()
                pos = torch.arange(mask.shape[1], device=mask.device)
                last = torch.where(mask, pos, -1).amax(dim=1)
                bidx = torch.arange(B, device=mask.device)

                # Capture during prefill:
                # 1. h_after_steer at dl (including injected v!)
                # 2. For every l > dl: pre-o_proj head outputs o_h, attn_out (post-o_proj), post-attn residual delta, post-mlp residual delta, layer output norm
                # 3. h_final (layer n_layers-1 output)
                cap = {
                    "h_dl": None, "h_final": None,
                    "o_pre": {}, "attn_post": {}, "mlp_delta": {}, "layer_out": {},
                }
                handles = []

                # Steer + capture at layer dl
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

                # Capture pre-o_proj & exact attn/mlp residual contributions for every layer l
                for l in range(n_layers):
                    def mk_oproj_pre(li):
                        def pre_h(_m, args):
                            x = args[0]
                            if x.shape[1] == mask.shape[1]:
                                cap["o_pre"][li] = x[bidx.to(x.device), last.to(x.device), :].detach().float().view(B, hpl, head_dim)
                        return pre_h
                    handles.append(engine.layers[l].self_attn.o_proj.register_forward_pre_hook(mk_oproj_pre(l)))

                    if l > dl:
                        # Capture post-attn residual addition and post-mlp residual addition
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
                # Compute z(x) from captured o_pre
                wo_stack = torch.stack([cap["o_pre"][l] for l in range(n_layers)], dim=1).cpu()  # [B, L, H, d_h]
                sh = wo_stack[:, layers_sh, cols_sh, :]
                z_b = (torch.einsum("bkd,kd->b", sh - M_t[None], V_t) / (sd_z + 1e-12)).numpy()
                zs_all.append(z_b)

                # Logits stats
                logits = logits_t.detach().float().to(W_U.device)  # [B, V]
                probs = torch.softmax(logits, dim=-1)
                ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                l_none = logits[:, none_id]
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

                # Exact Final RMSNorm linear readout vector u_i for [logit(None) - logit(w_base)] AND u_none for logit(None)
                h_fin = cap["layer_out"][n_layers - 1]  # [B, D]
                h_final_list.append(h_fin.cpu().numpy())
                if cname != "baseline_ORIG":
                    hf0 = torch.from_numpy(base_h_final[st : st + B]).to(h_fin.device)
                    h_pre_norm_ratio.append((h_fin.norm(dim=-1) / hf0.norm(dim=-1).clamp_min(1e-6)).cpu().numpy())
                    h_cos_list.append(torch.nn.functional.cosine_similarity(h_fin, hf0, dim=-1).cpu().numpy())
                else:
                    h_pre_norm_ratio.append(np.ones(B, dtype=np.float32))
                    h_cos_list.append(np.ones(B, dtype=np.float32))

                for l in range(n_layers):
                    per_layer_norm_sum[l] += float(cap["layer_out"][l].norm(dim=-1).sum().item())

                rms = torch.sqrt(h_fin.pow(2).mean(dim=-1, keepdim=True) + fn_eps)  # [B, 1]
                # Gemma3 applies logit softcapping? Check config!
                softcap = getattr(engine.model.config.text_config if hasattr(engine.model.config, "text_config") else engine.model.config, "final_logit_softcapping", None)
                wu_diff = W_U[none_id].unsqueeze(0) - W_U[w_base_t.to(W_U.device)]  # [B, D]
                u_margin = (fn_gain.unsqueeze(0) / rms) * wu_diff  # [B, D]
                u_none = (fn_gain.unsqueeze(0) / rms) * W_U[none_id].unsqueeze(0)  # [B, D]

                # Direct pass-through of h_dl (after steering!)
                c_direct = (cap["h_dl"] * u_margin).sum(dim=-1)
                c_sh = torch.zeros(B, device=h_fin.device)
                c_hxonly = torch.zeros(B, device=h_fin.device)
                c_other = torch.zeros(B, device=h_fin.device)
                c_mlp = torch.zeros(B, device=h_fin.device)

                for l in range(dl + 1, n_layers):
                    # Exact head contributions to attn_post[l]
                    o_l = cap["o_pre"][l]  # [B, H, d_h]
                    # Per-head pre-norm output in [B, H, D]: einsum("bhd,dhk->bhk")? Wait o_weights[l] is [D, H, d_h]
                    head_outs = torch.einsum("bhd,khd->bhk", o_l, o_weights[l])  # [B, H, D]
                    if is_gemma:
                        attn_pre_ln = head_outs.sum(dim=1)  # [B, D] (matches o_proj output before post_attn_ln)
                        rms_pa = torch.sqrt(attn_pre_ln.pow(2).mean(dim=-1, keepdim=True) + post_attn_eps[l])  # [B, 1]
                        pa_scale = post_attn_gains[l].unsqueeze(0) / rms_pa  # [B, D]
                        head_res = head_outs * pa_scale.unsqueeze(1)  # [B, H, D]
                    else:
                        head_res = head_outs
                    # Project each head onto u_margin and u_none
                    h_dla_m = torch.einsum("bhk,bk->bh", head_res, u_margin)  # [B, H]
                    h_dla_n = torch.einsum("bhk,bk->bh", head_res, u_none)
                    per_head_dla_sum[l] += h_dla_m.sum(dim=0).cpu().numpy()
                    per_head_none_sum[l] += h_dla_n.sum(dim=0).cpu().numpy()

                    for hi in range(hpl):
                        gidx = l * hpl + hi
                        if gidx in shared_set:
                            c_sh += h_dla_m[:, hi]
                        elif gidx in hx_only_set:
                            c_hxonly += h_dla_m[:, hi]
                        else:
                            c_other += h_dla_m[:, hi]

                    m_dla = (cap["mlp_delta"][l] * u_margin).sum(dim=-1)
                    c_mlp += m_dla
                    per_layer_mlp_sum[l] += float(m_dla.sum().item())

                total_rec = c_direct + c_sh + c_hxonly + c_other + c_mlp
                actual_margin = l_none - l_wbase
                if softcap is not None and softcap > 0:
                    # Compare pre-softcap!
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
                n_items_seen += B

            if cname == "baseline_ORIG":
                base_top_non_none = np.concatenate(w_base_collector)
                base_h_final = np.concatenate(h_final_list, axis=0)

            z_arr = np.concatenate(zs_all)
            ln_arr = np.concatenate(l_none_all)
            lo_arr = np.concatenate(l_max_other_all)
            lw_arr = np.concatenate(l_wbase_all)
            margin_other = ln_arr - lo_arr
            margin_wbase = ln_arr - lw_arr
            beh_list = [classify_gqa_rule(g["response"], g["finish_reason"], req_all[q]["property"], "")["rule_behavior"] for q, g in zip(qids, gens_all)]
            mir_pct = 100.0 * float(np.mean([b == "MIRAGE" for b in beh_list]))
            abst_pct = 100.0 * float(np.mean([b == "ABSTAIN" for b in beh_list]))
            other_pct = 100.0 * float(np.mean([b not in ("MIRAGE", "ABSTAIN") for b in beh_list]))
            # Check degenerate / repetitive / empty outputs
            empty_pct = 100.0 * float(np.mean([len(g["response"].strip()) == 0 for g in gens_all]))
            mean_len = float(np.mean([len(g["response"].strip().split()) for g in gens_all]))

            boot_data[cname] = {
                "z": z_arr, "m_dyn": margin_other, "m_fixed": margin_wbase,
                "logit_none": ln_arr, "logit_w_base": lw_arr, "dynamic_competitor_logit": lo_arr,
                "cosine": np.concatenate(h_cos_list), "entropy": np.concatenate(ent_all),
                "mirage_pct_rule": 100.0 * (np.asarray(beh_list) == "MIRAGE"),
                "competitor_changed_pct": 100.0 * (np.concatenate(other_id_collector) != base_top_non_none),
                "competitor_id": np.concatenate(other_id_collector),
                "dla_direct": np.concatenate(dla_direct_l), "dla_shared": np.concatenate(dla_sh_l),
                "dla_hx_only": np.concatenate(dla_hxonly_l), "dla_other": np.concatenate(dla_other_l),
                "dla_mlp": np.concatenate(dla_mlp_l),
            }
            boot_data[cname]["dla_sum"] = sum(boot_data[cname][k] for k in
                                                 ("dla_direct", "dla_shared", "dla_hx_only", "dla_other", "dla_mlp"))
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
                    "mean_p_none": round(float(np.concatenate(p_none_all).mean()), 4),
                    "mean_entropy": round(float(np.concatenate(ent_all).mean()), 4),
                    "mean_top1_prob": round(float(np.concatenate(top1p_all).mean()), 4),
                },
                "behavior_rule": {
                    "mirage_pct": round(mir_pct, 2), "abstain_pct": round(abst_pct, 2),
                    "other_pct": round(other_pct, 2), "empty_pct": round(empty_pct, 2),
                    "mean_words": round(mean_len, 2),
                    "sample_responses": [g["response"][:40] for g in gens_all[:10]],
                },
                "residual_distortion": {
                    "final_norm_ratio_mean": round(float(np.concatenate(h_pre_norm_ratio).mean()), 4),
                    "final_cos_vs_base_mean": round(float(np.concatenate(h_cos_list).mean()), 4),
                    "layer_mean_norms": [round(float(x / n_items_seen), 2) for x in per_layer_norm_sum],
                },
                "dla_margin_wbase": {
                    "direct_h_dl": round(float(np.concatenate(dla_direct_l).mean()), 4),
                    "shared_switch_heads": round(float(np.concatenate(dla_sh_l).mean()), 4),
                    "hx_only_heads": round(float(np.concatenate(dla_hxonly_l).mean()), 4),
                    "other_downstream_heads": round(float(np.concatenate(dla_other_l).mean()), 4),
                    "downstream_mlps": round(float(np.concatenate(dla_mlp_l).mean()), 4),
                    "max_abs_reconstruction_err": round(float(max(dla_err_l)), 5),
                },
                "per_head_dla_mean": (per_head_dla_sum / n_items_seen).tolist(),
                "per_head_none_mean": (per_head_none_sum / n_items_seen).tolist(),
                "per_layer_mlp_mean": (per_layer_mlp_sum / n_items_seen).tolist(),
            }
            dm = results[cname]["dla_margin_wbase"]
            zgt0 = results[cname]["z_stats"]["frac_gt_0"]
            ment = results[cname]["logits"]["mean_entropy"]
            nrat = results[cname]["residual_distortion"]["final_norm_ratio_mean"]
            ncos = results[cname]["residual_distortion"]["final_cos_vs_base_mean"]
            d_dir, d_sh, d_oth, d_mlp, d_err = dm["direct_h_dl"], dm["shared_switch_heads"], dm["other_downstream_heads"], dm["downstream_mlps"], dm["max_abs_reconstruction_err"]
            print(
                f"[EXP2 {mk}] {cname:16s} | E[z]={z_arr.mean():+.3f} (sd={z_arr.std():.2f}, >0:{zgt0:4.1f}%) "
                f"| margin={margin_other.mean():+.2f} (lN={ln_arr.mean():+.2f}, lO={lo_arr.mean():+.2f}, H={ment:.2f}) "
                f"| MIR={mir_pct:5.1f}% | DLA[dir={d_dir:+.2f}, sh={d_sh:+.2f}, oth={d_oth:+.2f}, mlp={d_mlp:+.2f}, err={d_err:.4f}] "
                f"| normR={nrat:.3f} cos={ncos:.3f}",
                flush=True,
            )
    finally:
        engine.close()
        torch.cuda.empty_cache()

    # Compute exact deltas vs baseline_ORIG for clean interpretation!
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
    weights = bootstrap_weights(qids)
    boot = {}
    baseline = boot_data["baseline_ORIG"]
    for name, arrays in boot_data.items():
        boot[name] = {}
        for metric, v in arrays.items():
            if metric == "competitor_id":
                continue
            boot[name][metric] = interval(weights @ v / len(qids))
            boot[name]["delta_" + metric] = interval(weights @ (v - baseline[metric]) / len(qids))
        boot[name]["n_competitor_changed"] = int(np.sum(arrays["competitor_id"] != baseline["competitor_id"]))
    np.savez(OUT_DIR / f"dla_items_{mk}.npz", qids=qids, **{
        f"{cond}.{metric}": values for cond, arrays in boot_data.items() for metric, values in arrays.items()
    })
    write(OUT_DIR / f"a1_live_{mk}.json", {
        "model_key": mk, "layer": dl, "target_norm": target_norm, "n": len(qids),
        "none_id": none_id, "none_token": engine.tokenizer.decode([none_id]),
        "conditions": boot, "historical_diagnostic_format_deltas": deltas,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
    })
    # Strip huge per-head matrices before saving compact summary
    compact = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_head_")} for k, v in results.items()}
    write_json(OUT_DIR / f"diag_live_{mk}.json", {
        "model_key": mk, "layer": dl, "target_norm": target_norm, "n": len(qids),
        "conditions": compact, "deltas_vs_baseline": deltas,
    })
    print(f"\n[EXP2 {mk}] DELTAS VS BASELINE:\n{json.dumps(deltas, indent=2)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    args = ap.parse_args()
    run_model(args.model, args.gpu)
