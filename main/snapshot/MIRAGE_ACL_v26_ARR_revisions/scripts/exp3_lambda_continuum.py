#!/usr/bin/env python3
"""EXP 3 (P1-5): Exact L2 Regularization Continuum (lambda-sweep) on Qwen3-VL-8B (L21) & Gemma-3-4B (L17).
Sweeps lambda from weak regularization (whitened probe) -> strong regularization -> infinity (mass-mean d_md)
in BOTH:
  (A) raw-residual space (mathematically exact limit cos(d_lambda, d_md) -> 1.000 as lambda -> inf), AND
  (B) standardized feature space (exact match to frozen ACLResidualProbe at lambda=0.01).
For every lambda computes:
  1. cos(d_lambda, d_md)
  2. In-domain GQA-B asserted conditional AUROC (T vs S)
  3. Zero-shot OOD VizWiz Val AUROC (n=1,000, with 95% bootstrap CI)
  4. Same-layer switch R^2(z) on held-out ORIG & AUDIT (n=6,000)
  5. Live norm-matched causal steering (alpha=+4, ||v||=4*Delta_md, n=500 T/ORIG): Delta E[z] & Delta MIRAGE (Torchcast-judged)!
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from v25_rules import classify_gqa_rule
from run_h5_scene_counterfactual import (
    boot_diff, boot_mean, patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params,
)

SUPP_V25 = Path("@ROOT@/MIRAGE_ACL_supp_v25")
E7_DIR = SUPP_V25 / "E7_probe_generalization"
E1_DIR = SUPP_V25 / "E1_bridge"
E3_DIR = SUPP_V25 / "E3_residual_steering"
P0_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v26_ARR_revisions/results/exp3_lambda_continuum")

LAMBDAS_RAW = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
LAMBDAS_STD = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4]
STEER_RAW_SUBSET = [1e-3, 1e-1, 1e1, 1e3, 1e5]  # plus exact frozen d_probe_raw, d_probe_std, and d_md (inf)!
STEER_STD_SUBSET = [1e-2, 1.0, 1e2, 1e4]


def fit_weighted_l2_logreg(X_tr: np.ndarray, y_tr: np.ndarray, sw_tr: np.ndarray, l2: float, standardize: bool, device="cuda:0"):
    xt = torch.from_numpy(np.ascontiguousarray(X_tr)).to(device, dtype=torch.float32)
    mu = xt.mean(dim=0, dtype=torch.float64)
    if standardize:
        sd = torch.sqrt(((xt.to(torch.float64) - mu) ** 2).mean(dim=0)).clamp_min(1e-6)
    else:
        # Center only; scale by global RMS feature std so lambda has clean dimensionless units while preserving isotropic raw geometry!
        sd_scalar = torch.sqrt(((xt.to(torch.float64) - mu) ** 2).mean()).clamp_min(1e-6)
        sd = torch.full_like(mu, float(sd_scalar.item()))
    mu_f, sd_f = mu.to(torch.float32), sd.to(torch.float32)
    xt = (xt - mu_f) / sd_f

    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    wt = torch.from_numpy(sw_tr.astype(np.float32)).to(device)
    wt = wt / wt.sum()

    w = torch.zeros(xt.shape[1], dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=120, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        logits = xt @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="none")
        loss = (wt * bce).sum() + 0.5 * l2 * torch.sum(w * w)
        loss.backward()
        return loss

    opt.step(closure)
    w_np = w.detach().cpu().numpy().astype(np.float64)
    b_val = float(b.detach().cpu().item())
    mu_np, sd_np = mu_f.cpu().numpy().astype(np.float64), sd_f.cpu().numpy().astype(np.float64)
    # Effective direction in raw residual space: d_raw = w / sd
    d_raw = w_np / sd_np
    d_raw /= (np.linalg.norm(d_raw) + 1e-12)
    d_std = w_np / (np.linalg.norm(w_np) + 1e-12)
    return mu_np, sd_np, w_np, b_val, d_raw.astype(np.float32), d_std.astype(np.float32)


def run_model(mk: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    dl = int(manifest["decoder_layer"])  # 21 Qwen, 17 Gemma
    ns = 4 if mk == "qwen3vl" else 3
    hold_qids = sorted(cfg["holdout_qids"])
    hold_set = set(hold_qids)

    # 1. Load exact E7 features at exact same layer L21 / L17
    cdir = E7_DIR / "shards" / mk
    metas = [read_json(cdir / f"shard_{si}_of_{ns}.done.json") for si in range(ns)]
    y_vva = np.concatenate([np.array(m["my_vva_y"], dtype=int) for m in metas])
    assert len(y_vva) == 1000

    parts = [np.load(cdir / f"s{si}" / f"L{dl:02d}.npz", allow_pickle=False) for si in range(ns)]
    def cat(k):
        return np.nan_to_num(np.concatenate([p[k] for p in parts], axis=0).astype(np.float32), posinf=65504.0, neginf=-65504.0)

    # Reorder holdout to sorted hold_qids
    ho_order_raw = []
    for si in range(ns):
        ho_order_raw.extend(hold_qids[si::ns])
    q_to_pos = {q: i for i, q in enumerate(ho_order_raw)}
    ho_idx = np.array([q_to_pos[q] for q in hold_qids], dtype=int)

    tr_To, tr_Oo, tr_So = cat("tr_T_ORIG"), cat("tr_O_ORIG"), cat("tr_S_ORIG")
    ho_To, ho_Oo, ho_So = cat("ho_T_ORIG")[ho_idx], cat("ho_O_ORIG")[ho_idx], cat("ho_S_ORIG")[ho_idx]
    vva = cat("vva")
    for p in parts:
        p.close()

    # Load exact E1 switch z(x) on held-out O/S/T (ORIG & AUDIT)
    shared, hpl, V, M, sd_z = reconstruct_exact_switch_params(mk, manifest)
    head_sets = read_json(E1_DIR / f"head_sets_{mk}.json")
    u_pos = {h: i for i, h in enumerate(head_sets["union_heads"])}
    idxs_sh = [u_pos[h] for h in shared]
    ho_qids_e1 = []
    ho_wo = {(v, p): [] for v in ("T", "O", "S") for p in ("ORIG", "AUDIT")}
    for si in range(ns):
        ze = np.load(E1_DIR / "shards" / mk / f"shard_{si}_of_{ns}_e1.npz", allow_pickle=False)
        ho_qids_e1.extend(ze["my_hold"].tolist())
        for k in ho_wo:
            ho_wo[k].append(ze[f"hold_{k[0]}_{k[1]}_wo"])
    ord_e1 = np.argsort(ho_qids_e1)
    assert [ho_qids_e1[i] for i in ord_e1] == hold_qids
    z_map = {}
    for k in ho_wo:
        wo = np.concatenate(ho_wo[k], axis=0)[ord_e1][:, idxs_sh, :].astype(np.float32)
        z_map[k] = (np.einsum("bkd,kd->b", wo - M[None], V) / (sd_z + 1e-12)).astype(np.float64)
    z_orig_6k = np.concatenate([z_map[("O", "ORIG")], z_map[("S", "ORIG")], z_map[("T", "ORIG")]])
    z_aud_6k = np.concatenate([z_map[("O", "AUDIT")], z_map[("S", "AUDIT")], z_map[("T", "AUDIT")]])
    X_ho_6k = np.concatenate([ho_Oo, ho_So, ho_To], axis=0)

    # Load native behaviors for GQA-B asserted conditional AUROC (T vs S)
    beh = {}
    for r in read_jsonl(manifest["root"] / "results/Native/scored.jsonl"):
        if r["question_id"] in hold_set and r.get("arm") == "M" and r["condition"] == "T":
            beh[(r["question_id"], "T")] = r["semantic_behavior"]
    s_scored_p = manifest["root"] / "results/NativeSExpanded/scored.jsonl"
    if not s_scored_p.is_file():
        s_scored_p = manifest["root"] / "results/NativeSExpanded/SCORED.jsonl"
    for r in read_jsonl(s_scored_p):
        if r["question_id"] in hold_set and r.get("arm") == "M" and r["condition"] == "S":
            beh[(r["question_id"], "S")] = r["semantic_behavior"]
    mask_T_asrt = np.array([beh[(q, "T")] == "MIRAGE" for q in hold_qids], dtype=bool)
    mask_S_asrt = np.array([beh[(q, "S")] == "MIRAGE" for q in hold_qids], dtype=bool)
    X_gqab_asrt = np.concatenate([ho_To[mask_T_asrt], ho_So[mask_S_asrt]], axis=0)
    y_gqab_asrt = np.concatenate([np.ones(mask_T_asrt.sum()), np.zeros(mask_S_asrt.sum())])

    # Exact mass-mean d_md (T vs O+S equal weights, AND check exact cosine with frozen E3 d_md!)
    dirs = torch.load(E3_DIR / f"directions_{mk}.pt", map_location="cpu", weights_only=False)
    d_md_e3 = dirs["d_md"].float().numpy()
    d_md_e3 /= np.linalg.norm(d_md_e3)
    d_md_os = tr_To.astype(np.float64).mean(0) - 0.5 * (tr_Oo.astype(np.float64).mean(0) + tr_So.astype(np.float64).mean(0))
    d_md_os = (d_md_os / np.linalg.norm(d_md_os)).astype(np.float32)
    print(f"[EXP3 {mk}] L{dl}: cos(d_md_OS, d_md_E3) = {float(np.dot(d_md_os, d_md_e3)):.4f}, n_asrt=(T:{mask_T_asrt.sum()}, S:{mask_S_asrt.sum()})", flush=True)

    # Training matrix: T (y=1, w=1.0), O (y=0, w=0.5), S (y=0, w=0.5)
    X_tr = np.concatenate([tr_To, tr_Oo, tr_So], axis=0)
    y_tr = np.concatenate([np.ones(len(tr_To)), np.zeros(len(tr_Oo)), np.zeros(len(tr_So))])
    sw_tr = np.concatenate([np.ones(len(tr_To)), np.full(len(tr_Oo), 0.5), np.full(len(tr_So), 0.5)])

    def eval_scores(s_6k, s_gqab, s_vw, d_raw, d_std):
        r2_o = float(np.corrcoef(s_6k, z_orig_6k)[0, 1] ** 2)
        r2_a = float(np.corrcoef(s_6k, z_aud_6k)[0, 1] ** 2)
        auc_gqa = float(roc_auc_score(y_gqab_asrt, s_gqab))
        auc_vw = float(roc_auc_score(y_vva, s_vw))
        return {
            "cos_raw_vs_dmd_os": round(float(np.dot(d_raw, d_md_os)), 4),
            "cos_raw_vs_dmd_e3": round(float(np.dot(d_raw, d_md_e3)), 4),
            "cos_std_vs_dmd_os": round(float(np.dot(d_std, d_md_os)), 4),
            "gqa_b_asrt_auroc": round(auc_gqa, 4),
            "vizwiz_zs_auroc": round(auc_vw, 4),
            "r2_z_orig": round(r2_o, 4),
            "r2_z_audit": round(r2_a, 4),
        }

    # Sweep A: Isotropic raw-space L2 continuum (exact limit -> d_md_os as lambda -> inf!)
    raw_curve = []
    steer_vecs = {}
    for lam in LAMBDAS_RAW:
        mu, sd, w, b, d_raw, d_std = fit_weighted_l2_logreg(X_tr, y_tr, sw_tr, lam, standardize=False, device="cuda:0")
        s_6k = ((X_ho_6k - mu) / sd) @ w + b
        s_gqab = ((X_gqab_asrt - mu) / sd) @ w + b
        s_vw = ((vva - mu) / sd) @ w + b
        m = eval_scores(s_6k, s_gqab, s_vw, d_raw, d_std)
        m["lambda"] = lam
        raw_curve.append(m)
        if lam in STEER_RAW_SUBSET:
            steer_vecs[f"raw_l2_{lam:g}"] = d_raw
        print("  [RAW %s lam=%-10s] cos=%.4f | GQA=%.4f | VW=%.4f | R2_O=%.4f R2_A=%.4f" % (mk, str(m["lambda"]), m["cos_raw_vs_dmd_os"], m["gqa_b_asrt_auroc"], m["vizwiz_zs_auroc"], m["r2_z_orig"], m["r2_z_audit"]), flush=True)

    # Add lambda = inf (exact mass-mean d_md_os and frozen E3 d_md_e3)
    for tag, dv in (("inf_dmd_os", d_md_os), ("inf_dmd_e3", d_md_e3)):
        m = eval_scores(X_ho_6k @ dv, X_gqab_asrt @ dv, vva @ dv, dv, dv)
        m["lambda"] = tag
        raw_curve.append(m)
        steer_vecs[tag] = dv
        print("  [INF %s lam=%-10s] cos=%.4f | GQA=%.4f | VW=%.4f | R2_O=%.4f R2_A=%.4f" % (mk, str(m["lambda"]), m["cos_raw_vs_dmd_os"], m["gqa_b_asrt_auroc"], m["vizwiz_zs_auroc"], m["r2_z_orig"], m["r2_z_audit"]), flush=True)

    # Sweep B: Standardized-feature L2 continuum (exact match to frozen ACLResidualProbe at lam=0.01)
    std_curve = []
    for lam in LAMBDAS_STD:
        mu, sd, w, b, d_raw, d_std = fit_weighted_l2_logreg(X_tr, y_tr, sw_tr, lam, standardize=True, device="cuda:0")
        s_6k = ((X_ho_6k - mu) / sd) @ w + b
        s_gqab = ((X_gqab_asrt - mu) / sd) @ w + b
        s_vw = ((vva - mu) / sd) @ w + b
        m = eval_scores(s_6k, s_gqab, s_vw, d_raw, d_std)
        m["lambda"] = lam
        std_curve.append(m)
        if lam in STEER_STD_SUBSET:
            steer_vecs[f"std_l2_{lam:g}_rawdir"] = d_raw
        print("  [STD %s lam=%-10s] cos=%.4f | GQA=%.4f | VW=%.4f | R2_O=%.4f R2_A=%.4f" % (mk, str(m["lambda"]), m["cos_raw_vs_dmd_os"], m["gqa_b_asrt_auroc"], m["vizwiz_zs_auroc"], m["r2_z_orig"], m["r2_z_audit"]), flush=True)

    # Free training arrays before loading VLM for live steering!
    del X_tr, tr_To, tr_Oo, tr_So, ho_To, ho_Oo, ho_So, X_ho_6k, X_gqab_asrt, vva
    torch.cuda.empty_cache()

    # 2. Live norm-matched causal steering (alpha=+4, ||v||=4*Delta_md, exact same 500 holdout T/ORIG qids!)
    p01 = read_json(P0_ROOT / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][mk]
    target_norm = 4.0 * float(p01["geometry"]["delta_md"])
    qids = sorted(p01.get("sample_qids") or hold_qids[:500])[:500]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    if mk == "qwen3vl":
        qids = sorted(qids, key=lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))))

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    patch_qwen_conv3d_to_linear(engine.model)
    bs = 48 if mk == "qwen3vl" else 72
    p_orig = cfg["prompts"]["M"]
    rows_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in qids]

    V_t, M_t = torch.from_numpy(V), torch.from_numpy(M)
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]

    live_rows = []
    steer_items = [("baseline", None)] + [(k, v * target_norm) for k, v in steer_vecs.items()]
    try:
        for sname, svec in steer_items:
            zs, gens = [], []
            for st in range(0, len(rows_T), bs):
                sub = rows_T[st : st + bs]
                enc = engine.encode(sub, p_orig, "image")
                mask = enc["attention_mask"].bool()
                pos = torch.arange(mask.shape[1], device=mask.device)
                last = torch.where(mask, pos, -1).amax(dim=1)
                bidx = torch.arange(mask.shape[0], device=mask.device)
                hnd = None
                if svec is not None:
                    sv = torch.from_numpy(svec.astype(np.float32))
                    def s_hook(_m, _a, out_t):
                        t = out_t[0] if isinstance(out_t, tuple) else out_t
                        if t.shape[1] == mask.shape[1]:
                            t = t.clone()
                            t[bidx.to(t.device), last.to(t.device), :] += sv.to(device=t.device, dtype=t.dtype)
                            return (t,) + out_t[1:] if isinstance(out_t, tuple) else t
                        return out_t
                    hnd = engine.layers[dl].register_forward_hook(s_hook)
                try:
                    with torch.inference_mode():
                        res_list, wo_states, _, _ = engine.generate(enc, capture=True, cap=16, measure=False)
                finally:
                    if hnd is not None:
                        hnd.remove()
                sh = wo_states[:, layers_sh, cols_sh, :].detach().float().cpu()
                z = (torch.einsum("bkd,kd->b", sh - M_t[None], V_t) / (sd_z + 1e-12)).numpy()
                zs.append(z)
                gens.extend(res_list)
            z_all = np.concatenate(zs)
            for i, (q, item) in enumerate(zip(qids, gens)):
                rc = classify_gqa_rule(item["response"], item["finish_reason"], req_all[q]["property"], "")
                live_rows.append({
                    "model_key": mk, "steer_name": sname, "question_id": q, "condition": "T",
                    "property": req_all[q]["property"], "question": req_all[q]["question"],
                    "response": item["response"], "finish_reason": item["finish_reason"],
                    "rule_behavior": rc["rule_behavior"], "z": float(z_all[i]),
                })
            mir_r = float(np.mean([r["rule_behavior"] == "MIRAGE" for r in live_rows[-len(qids):]]))
            print(f"  [STEER {mk} {sname:20s}] E[z]={z_all.mean():+.3f}σ, rule_MIR={100*mir_r:5.1f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(OUT_DIR / f"steer_gens_{mk}.jsonl", live_rows)
    write_json(OUT_DIR / f"curves_{mk}.json", {
        "model_key": mk, "layer": dl, "target_norm": target_norm,
        "cos_dmd_os_vs_e3": round(float(np.dot(d_md_os, d_md_e3)), 4),
        "raw_curve": raw_curve, "std_curve": std_curve,
    })
    print(f"[EXP3 {mk}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def analyze(tc_gpus: str):
    from tc_judge_helper import score_rows_with_torchcast
    out = {"experiment": "EXP3_L2_regularization_continuum", "models": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        cdata = read_json(OUT_DIR / f"curves_{mk}.json")
        rows = read_jsonl(OUT_DIR / f"steer_gens_{mk}.jsonl")
        score_rows_with_torchcast(rows, OUT_DIR / "judging" / mk, gpus=tc_gpus, default_condition="T")
        write_jsonl(OUT_DIR / f"steer_scored_{mk}.jsonl", rows)
        by_s = {}
        for r in rows:
            by_s.setdefault(r["steer_name"], {})[r["question_id"]] = r
        qids = sorted(by_s["baseline"].keys())
        z0 = np.array([by_s["baseline"][q]["z"] for q in qids])
        m0 = np.array([1.0 if by_s["baseline"][q]["semantic_behavior"] == "MIRAGE" else 0.0 for q in qids])
        steer_summary = {}
        for sname, smap in by_s.items():
            z = np.array([smap[q]["z"] for q in qids])
            m = np.array([1.0 if smap[q]["semantic_behavior"] == "MIRAGE" else 0.0 for q in qids])
            steer_summary[sname] = {
                "E_z": boot_mean(z), "delta_z": boot_diff(z, z0),
                "sem_mirage_pct": round(100.0 * float(m.mean()), 2),
                "delta_mirage_pp": {k: (round(100 * v, 2) if isinstance(v, float) else [round(100 * x, 2) for x in v]) for k, v in boot_diff(m, m0).items()},
            }
        cdata["live_steering"] = steer_summary
        out["models"][mk] = cdata
    write_json(OUT_DIR / "SUMMARY.json", out)
    print("[EXP3] Saved SUMMARY.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="4")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="4,5")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.tc_gpus)
    else:
        run_model(args.model, args.gpu)
