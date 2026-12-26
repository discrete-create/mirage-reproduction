#!/usr/bin/env python3
"""EXP 4 (P1-6 / W5): Fine-Grained Mechanistic Anatomy of H_X and H_T cap H_X.
  Part A: Layer-depth distribution of H_T, H_X, and H_T cap H_X across all 4 VLMs (Qwen3-VL-8B, Gemma-3-4B, Qwen3.5-9B, Gemma-4-12B).
  Part B: 5-Region QK Attention Mass Routing at t* for ALL shared heads (H_T cap H_X) vs layer-matched non-switch control heads
          across 5 conditions (O/ORIG, T/ORIG, T/AUDIT, T_blur64, O_blur64) on n=200 held-out queries:
          [vis_target | vis_bg | question_bare | instruction_prompt (incl. None) | special_bos] + exact None-token attention!
  Part C: OV Write Semantics (direct unembedding projection W_U * W_O^h o_h) for H_T cap H_X vs matched non-switch heads:
          exact logit(None) write across O/ORIG, T/ORIG, T/AUDIT, T_blur64, X/AUDIT + top-8 promoted/suppressed vocab tokens!
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json
from task5b_attention_mass import build_target_patch_mask
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
H5_IMGS = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why/h5_counterfactual_imgs")
EXP1_IMGS = Path("@ROOT@/MIRAGE_ACL_v26_ARR_revisions/results/exp1_h5_controls/imgs")
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v26_ARR_revisions/results/exp4_hx_anatomy")


def compute_4model_layer_distributions():
    out = {}
    for mk in ("qwen3vl", "gemma3_4b", "qwen35_9b", "gemma4_12b"):
        m = load_frozen_manifest(mk)
        nL = int(m["cfg"]["geometry"]["layers"])
        hpl = int(m["cfg"]["geometry"]["heads"])
        t_rows = m["t_top32_rows"]
        x_rows = m["x_top32_rows"]
        t_set = {int(r["index"]) for r in t_rows}
        x_set = {int(r["index"]) for r in x_rows}
        sh_set = sorted(t_set & x_set)
        def summarize_layers(indices):
            ls = [int(h) // hpl for h in indices]
            fracs = [l / float(nL - 1) for l in ls]
            hist = {str(l): ls.count(l) for l in sorted(set(ls))}
            return {
                "n": len(ls),
                "min_layer": min(ls), "max_layer": max(ls),
                "mean_layer": round(float(np.mean(ls)), 2),
                "median_layer": round(float(np.median(ls)), 2),
                "mean_norm_depth": round(float(np.mean(fracs)), 3),
                "median_norm_depth": round(float(np.median(fracs)), 3),
                "iqr_norm_depth": [round(float(np.quantile(fracs, 0.25)), 3), round(float(np.quantile(fracs, 0.75)), 3)],
                "frac_in_top_half": round(float(np.mean([f >= 0.5 for f in fracs])), 3),
                "frac_in_final_third": round(float(np.mean([f >= 2.0 / 3.0 for f in fracs])), 3),
                "layer_counts": hist,
            }
        out[mk] = {
            "display": m["display"], "n_layers": nL, "heads_per_layer": hpl,
            "probe_layer": int(m["decoder_layer"]),
            "H_T": summarize_layers(sorted(t_set)),
            "H_X": summarize_layers(sorted(x_set)),
            "shared": summarize_layers(sh_set),
        }
    return out


def find_subseq(seq, sub, active, right_to_left=True):
    if not sub:
        return None
    n, m = len(seq), len(sub)
    rng = range(n - m, -1, -1) if right_to_left else range(0, n - m + 1)
    for pos in rng:
        if active[pos : pos + m].all() and seq[pos : pos + m] == sub:
            return pos, pos + m
    return None


def classify_5_regions(engine, mk, ids_1d, mask_1d, question_text, prompt_dict, bbox_xyxy, src_dims, grid_thw):
    """Exact 5-region partition via character-offset alignment on non-vision active tokens."""
    seq_len = len(ids_1d)
    active = np.asarray(mask_1d, dtype=bool)
    ids = np.asarray(ids_1d, dtype=np.int64)

    vis_all = active & (ids == engine.image_token_id)
    vis_pos = np.flatnonzero(vis_all)
    vis_target = np.zeros(seq_len, dtype=bool)
    vis_bg = np.zeros(seq_len, dtype=bool)
    if len(vis_pos) > 0:
        tmask = build_target_patch_mask(mk, len(vis_pos), bbox_xyxy, src_dims, grid_thw)
        vis_target[vis_pos[tmask]] = True
        vis_bg[vis_pos[~tmask]] = True

    # Build character-to-token alignment over ALL active non-vision tokens!
    text_pos = [pos for pos in range(seq_len) if active[pos] and not vis_all[pos]]
    pieces = [engine.tokenizer.decode([ids_1d[pos]], skip_special_tokens=False) for pos in text_pos]
    full_str = ""
    spans = []
    for pos, pc in zip(text_pos, pieces):
        s0 = len(full_str)
        full_str += pc
        spans.append((pos, s0, len(full_str)))

    q_mask = np.zeros(seq_len, dtype=bool)
    # Match bare question_text from right (inside user turn)
    q_idx = full_str.rfind(question_text)
    if q_idx >= 0:
        q_end = q_idx + len(question_text)
        for pos, s0, s1 in spans:
            if s1 > q_idx and s0 < q_end:
                q_mask[pos] = True

    instr_mask = np.zeros(seq_len, dtype=bool)
    for txt in (prompt_dict.get("system") or "", prompt_dict.get("prefix") or "", prompt_dict.get("suffix") or ""):
        txt_s = txt.strip()
        if not txt_s:
            continue
        i0 = full_str.find(txt_s)
        if i0 >= 0:
            i1 = i0 + len(txt_s)
            for pos, s0, s1 in spans:
                if s1 > i0 and s0 < i1:
                    instr_mask[pos] = True
    instr_mask &= active & (~vis_all) & (~q_mask)

    none_mask = np.zeros(seq_len, dtype=bool)
    for pos, pc in zip(text_pos, pieces):
        if pc.strip().lower().strip(".,;:'\"()") == "none":
            none_mask[pos] = True
            if not q_mask[pos]:
                instr_mask[pos] = True

    special_bos = active & (~vis_all) & (~q_mask) & (~instr_mask)
    assert np.array_equal(vis_target | vis_bg | q_mask | instr_mask | special_bos, active)
    return {
        "vis_target": vis_target, "vis_bg": vis_bg,
        "question_bare": q_mask, "instruction_prompt": instr_mask,
        "special_bos": special_bos, "none_token": none_mask,
    }


def run_model(mk: str, gpu: str, n_eval: int = 200):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    hpl = int(cfg["geometry"]["heads"])
    n_layers = int(cfg["geometry"]["layers"])
    t_set = {int(r["index"]) for r in manifest["t_top32_rows"]}
    x_set = {int(r["index"]) for r in manifest["x_top32_rows"]}
    shared = sorted(t_set & x_set)
    shared_set = set(shared)
    shared_by_layer = defaultdict(list)
    ctrl_by_layer = defaultdict(list)
    for h in shared:
        shared_by_layer[h // hpl].append(h % hpl)
    for l in sorted(shared_by_layer.keys()):
        ctrl_by_layer[l] = [hi for hi in range(hpl) if (l * hpl + hi) not in x_set]

    p01 = read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk]
    qids = sorted(p01.get("sample_qids") or sorted(cfg["holdout_qids"])[:500])[:n_eval]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}

    _, _, adapter_mod, _ = load_model_stack(mk)
    # Use eager attention for exact attention maps!
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, "eager")
    patch_qwen_conv3d_to_linear(engine.model)
    is_gemma = (mk == "gemma3_4b")
    head_dim = engine.head_dim

    fn_eps = float(getattr(engine.final_norm, "eps", getattr(engine.final_norm, "variance_epsilon", 1e-6)))
    fn_w = engine.final_norm.weight.detach().float()
    fn_gain = (1.0 + fn_w) if is_gemma else fn_w
    W_U = engine.lm_head.weight.detach().float()
    none_id = int(engine.tokenizer.encode("None", add_special_tokens=False)[0])
    o_weights = {}
    pa_gains, pa_eps = {}, {}
    for l in shared_by_layer:
        w_o = engine.layers[l].self_attn.o_proj.weight.detach().float()
        o_weights[l] = w_o.view(w_o.shape[0], hpl, head_dim)
        if is_gemma:
            ln = engine.layers[l].post_attention_layernorm
            pa_gains[l] = 1.0 + ln.weight.detach().float()
            pa_eps[l] = float(getattr(ln, "eps", 1e-6))

    p_orig = cfg["prompts"]["M"]
    p_audit = cfg["prompts"]["R"]
    conds = [
        ("O_ORIG", p_orig, "image", lambda q: req_all[q]["paths"]["O"]),
        ("T_ORIG", p_orig, "image", lambda q: req_all[q]["paths"]["T"]),
        ("T_AUDIT", p_audit, "image", lambda q: req_all[q]["paths"]["T"]),
        ("T_blur64", p_orig, "image", lambda q: str(H5_IMGS / "T_blur64" / f"{q}.png")),
        ("O_blur64", p_orig, "image", lambda q: str(EXP1_IMGS / "O_blur64" / f"{q}.png")),
        ("X_AUDIT", p_audit, "text", lambda q: None),
    ]
    bs = 4 if mk == "qwen3vl" else 8
    attn_summary = {}
    ov_summary = {}

    try:
        for cname, pr, mode, path_fn in conds:
            # Skip O_blur64 if image not yet written (wait briefly if needed)
            if cname == "O_blur64" and not Path(path_fn(qids[0])).is_file():
                for _ in range(30):
                    if Path(path_fn(qids[-1])).is_file():
                        break
                    time.sleep(2)
            reg_sh = defaultdict(list)
            reg_ctrl = defaultdict(list)
            ov_none_sh, ov_none_ctrl = [], []
            agg_sh_delta = torch.zeros(W_U.shape[1], dtype=torch.float64, device=W_U.device)
            agg_ctrl_delta = torch.zeros(W_U.shape[1], dtype=torch.float64, device=W_U.device)
            n_done = 0

            for st in range(0, len(qids), bs):
                bq = qids[st : st + bs]
                B = len(bq)
                rows_in = [{"question": req_all[q]["question"], "image_path": path_fn(q)} if mode == "image" else {"question": req_all[q]["question"]} for q in bq]
                enc = engine.encode(rows_in, pr, mode)
                mask = enc["attention_mask"].bool()
                pos = torch.arange(mask.shape[1], device=mask.device)
                last = torch.where(mask, pos, -1).amax(dim=1)
                bidx = torch.arange(B, device=mask.device)

                cap_o = {}
                cap_fin = {}
                handles = []
                for l in shared_by_layer:
                    def mk_pre(li):
                        def ph(_m, args):
                            x = args[0]
                            cap_o[li] = x[bidx.to(x.device), last.to(x.device), :].detach().float().view(B, hpl, head_dim)
                        return ph
                    handles.append(engine.layers[l].self_attn.o_proj.register_forward_pre_hook(mk_pre(l)))
                def fin_h(_m, _a, out):
                    t = out[0] if isinstance(out, tuple) else out
                    cap_fin["h"] = t[bidx.to(t.device), last.to(t.device), :].detach().float()
                handles.append(engine.layers[n_layers - 1].register_forward_hook(fin_h))

                try:
                    with torch.inference_mode():
                        out = engine.model(**engine.model_inputs(enc), output_attentions=True, use_cache=False, return_dict=True)
                finally:
                    for h in handles:
                        h.remove()

                attns = out.attentions
                ids_cpu = enc["input_ids"].cpu().tolist()
                mask_cpu = enc["attention_mask"].cpu().tolist()
                gthw_cpu = enc["image_grid_thw"].cpu().tolist() if "image_grid_thw" in enc else [None] * B

                # Part B: QK Attention Mass Routing across ALL shared heads vs matched non-switch heads
                for bi, q in enumerate(bq):
                    regs = classify_5_regions(
                        engine, mk, ids_cpu[bi], mask_cpu[bi], req_all[q]["question"], pr,
                        req_all[q]["target_box_xyxy"], req_all[q]["source_dimensions"], gthw_cpu[bi],
                    )
                    lp = int(last[bi].item())
                    sh_acc = defaultdict(list)
                    ct_acc = defaultdict(list)
                    for l, hlist in shared_by_layer.items():
                        al = attns[l][bi, :, lp, :].float().cpu().numpy()  # [H, S]
                        for hi in hlist:
                            w = al[hi]
                            for rk, rmask in regs.items():
                                sh_acc[rk].append(float(w[rmask].sum()))
                        for hi in ctrl_by_layer[l]:
                            w = al[hi]
                            for rk, rmask in regs.items():
                                ct_acc[rk].append(float(w[rmask].sum()))
                    for rk in regs:
                        reg_sh[rk].append(float(np.mean(sh_acc[rk])))
                        if ct_acc[rk]:
                            reg_ctrl[rk].append(float(np.mean(ct_acc[rk])))

                # Part C: OV Write Semantics (direct unembedding write of shared heads vs matched non-switch heads)
                h_fin = cap_fin["h"]
                rms = torch.sqrt(h_fin.pow(2).mean(dim=-1, keepdim=True) + fn_eps)
                u_none = (fn_gain.unsqueeze(0) / rms) * W_U[none_id].unsqueeze(0)  # [B, D]
                sh_vec_b = torch.zeros_like(h_fin)
                ct_vec_b = torch.zeros_like(h_fin)
                for l, hlist in shared_by_layer.items():
                    head_outs = torch.einsum("bhd,khd->bhk", cap_o[l], o_weights[l])  # [B, H, D]
                    if is_gemma:
                        attn_pre = head_outs.sum(dim=1)
                        rms_pa = torch.sqrt(attn_pre.pow(2).mean(dim=-1, keepdim=True) + pa_eps[l])
                        head_res = head_outs * (pa_gains[l].unsqueeze(0) / rms_pa).unsqueeze(1)
                    else:
                        head_res = head_outs
                    sh_vec_b += head_res[:, hlist, :].sum(dim=1)
                    if ctrl_by_layer[l]:
                        ct_vec_b += head_res[:, ctrl_by_layer[l], :].mean(dim=1) * len(hlist)  # scale-matched to same #heads!
                ov_none_sh.append((sh_vec_b * u_none).sum(dim=-1).cpu().numpy())
                ov_none_ctrl.append((ct_vec_b * u_none).sum(dim=-1).cpu().numpy())
                # Accumulate normalized post-RMSNorm residual write for top vocab tokens
                agg_sh_delta += (sh_vec_b * (fn_gain.unsqueeze(0) / rms)).double().sum(dim=0)
                agg_ctrl_delta += (ct_vec_b * (fn_gain.unsqueeze(0) / rms)).double().sum(dim=0)
                n_done += B
                del out, attns

            # Summarize QK & OV for this condition
            attn_summary[cname] = {
                "n": n_done,
                "shared_pct": {rk: round(100.0 * float(np.mean(reg_sh[rk])), 2) for rk in reg_sh},
                "ctrl_matched_pct": {rk: round(100.0 * float(np.mean(reg_ctrl[rk])), 2) for rk in reg_ctrl},
            }
            mean_logits_sh = (W_U @ (agg_sh_delta / n_done).float()).cpu().numpy()
            top_pos_ids = np.argsort(-mean_logits_sh)[:8]
            top_neg_ids = np.argsort(mean_logits_sh)[:8]
            ov_summary[cname] = {
                "mean_direct_logit_none_shared": round(float(np.concatenate(ov_none_sh).mean()), 4),
                "mean_direct_logit_none_ctrl_matched": round(float(np.concatenate(ov_none_ctrl).mean()), 4),
                "top8_promoted_tokens": [(engine.tokenizer.decode([int(i)]), round(float(mean_logits_sh[i]), 3)) for i in top_pos_ids],
                "top8_suppressed_tokens": [(engine.tokenizer.decode([int(i)]), round(float(mean_logits_sh[i]), 3)) for i in top_neg_ids],
            }
            sp = attn_summary[cname]["shared_pct"]
            ov = ov_summary[cname]
            print("  [EXP4 %s] %-9s | SH: tgt=%4.1f%% bg=%4.1f%% q=%4.1f%% ins=%4.1f%% (None=%4.2f%%) bos=%4.1f%% | OV_None: sh=%+.2f ctrl=%+.2f | top3=%s (%.1fs)" % (
                mk, cname, sp["vis_target"], sp["vis_bg"], sp["question_bare"], sp["instruction_prompt"], sp["none_token"], sp["special_bos"],
                ov["mean_direct_logit_none_shared"], ov["mean_direct_logit_none_ctrl_matched"], str(ov["top8_promoted_tokens"][:3]), time.perf_counter()-t0), flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_json(OUT_DIR / f"anatomy_{mk}.json", {
        "model_key": mk, "n_eval": n_eval,
        "n_shared_heads": len(shared), "shared_layers": sorted(shared_by_layer.keys()),
        "attention_routing": attn_summary, "ov_write_semantics": ov_summary,
    })
    print(f"[EXP4 {mk}] Saved anatomy_{mk}.json in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--models", default="qwen3vl,gemma3_4b")
    ap.add_argument("--n-eval", type=int, default=200)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ld = compute_4model_layer_distributions()
    write_json(OUT_DIR / "layer_distributions_4models.json", ld)
    print("[EXP4] Saved 4-model layer distributions!", flush=True)
    for mk in [m.strip() for m in args.models.split(",") if m.strip()]:
        run_model(mk, args.gpu, args.n_eval)
