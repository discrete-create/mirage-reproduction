#!/usr/bin/env python3
"""EXP 6b (P1-7a): Exact Same-Layer H4 R^2(z) Replication on Gemma-4-12B (n_train=1,200, n_hold=1,000)."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v26_ARR_revisions/results/exp6_4model_h4")


def capture_wo_only(engine, rows_in, prompt_dict, shared, hpl, bs):
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]
    wo_list = []
    for st in range(0, len(rows_in), bs):
        sub = rows_in[st : st + bs]
        enc = engine.encode(sub, prompt_dict, "image")
        with torch.inference_mode():
            wo_states, _ = engine.collect_wo(enc)
        if isinstance(wo_states, list):
            sh = torch.stack([wo_states[l][:, c, :].detach().float().cpu() for l, c in zip(layers_sh, cols_sh)], dim=1)
        else:
            sh = wo_states[:, layers_sh, cols_sh, :].detach().float().cpu()
        wo_list.append(sh)
    return torch.cat(wo_list, dim=0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="2")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    mk = "gemma4_12b"
    m = load_frozen_manifest(mk)
    cfg = m["cfg"]
    root = m["root"]
    sel = read_json(root / "results/ACLResidualProbe/SELECTED.json")
    probe_cfg = read_json(root / "results/ACLResidualProbe/CONFIG.json")
    cb = int(sel["completed_blocks"])
    dl = int(sel["decoder_layer"])
    hpl = int(cfg["geometry"]["heads"])
    shared = sorted(int(h) for h in m["shared_indices"])
    train_qids = sorted(cfg["protocol"]["candidate_qids"])[:1200]
    hold_qids = sorted(cfg["holdout_qids"])[:1000]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}

    beh = {}
    with open(root / "results/Native/scored.jsonl") as f:
        for line in f:
            o = json.loads(line)
            if o.get("condition") == "T":
                if o.get("arm") == "M": beh[(o["question_id"], "T", "ORIG")] = o["semantic_behavior"]
                elif o.get("arm") == "R1_neutral": beh[(o["question_id"], "T", "AUDIT")] = o["semantic_behavior"]

    with safe_open(m["basis_path"], framework="pt") as f:
        fh = f.get_tensor("head_indices").tolist()
        fx = f.get_tensor("X_axes").float().numpy()
    fU = {h: fx[i] for i, h in enumerate(fh)}

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    p_orig, p_audit = cfg["prompts"]["M"], cfg["prompts"]["R"]
    bs = 32
    try:
        tr_rows_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in train_qids]
        wo_tr_o = capture_wo_only(engine, tr_rows_T, p_orig, shared, hpl, bs)
        wo_tr_a = capture_wo_only(engine, tr_rows_T, p_audit, shared, hpl, bs)

        mask_abst = np.array([beh[(q, "T", "AUDIT")] == "ABSTAIN" for q in train_qids], dtype=bool)
        mask_asrt = np.array([beh[(q, "T", "ORIG")] == "MIRAGE" for q in train_qids], dtype=bool)
        mu_abst = wo_tr_a[mask_abst].astype(np.float64).mean(0)
        mu_asrt = wo_tr_o[mask_asrt].astype(np.float64).mean(0)
        mu_all = 0.5 * (wo_tr_o.astype(np.float64).mean(0) + wo_tr_a.astype(np.float64).mean(0))
        V_list = []
        for i, h in enumerate(shared):
            diff = mu_abst[i] - mu_asrt[i]
            U = fU[h][: diff.shape[0], :].astype(np.float64)
            proj = U @ (U.T @ diff)
            V_list.append(proj / (np.linalg.norm(proj) + 1e-12))
        V = np.stack(V_list, axis=0).astype(np.float32)
        M = mu_all.astype(np.float32)
        sd_z = float(np.concatenate([
            np.einsum("bkd,kd->b", wo_tr_o.astype(np.float32) - M[None], V),
            np.einsum("bkd,kd->b", wo_tr_a.astype(np.float32) - M[None], V),
        ]).std() + 1e-12)
        proj_z = lambda W: (np.einsum("bkd,kd->b", W.astype(np.float32) - M[None], V) / sd_z).astype(np.float64)

        z_ho = {}
        for v in ("O", "S", "T"):
            rows_v = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"][v]} for q in hold_qids]
            for pn, pd in (("ORIG", p_orig), ("AUDIT", p_audit)):
                z_ho[(v, pn)] = proj_z(capture_wo_only(engine, rows_v, pd, shared, hpl, bs))
                print(f"[EXP6b gemma4_12b] {v}_{pn}: E[z]={z_ho[(v, pn)].mean():+.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    # Now load exact cached probe-layer activations from ACLResidualProbe/capture!
    n_pos = int(probe_cfg["positions"])
    fit_qids = probe_cfg["qids"]["fit"]
    with np.load(m["probe_npz"], allow_pickle=False) as pm:
        p_mu, p_sd, p_w, p_b = pm["mean"].astype(np.float64), pm["scale"].astype(np.float64), pm["weights"].astype(np.float64), float(np.asarray(pm["bias"]).reshape(()))
    d_probe_raw = p_w / np.where(p_sd < 1e-6, 1.0, p_sd); d_probe_raw /= np.linalg.norm(d_probe_raw)
    d_probe_std = p_w / np.linalg.norm(p_w)

    z_orig_3k = np.concatenate([z_ho[("O", "ORIG")], z_ho[("S", "ORIG")], z_ho[("T", "ORIG")]])
    z_aud_3k = np.concatenate([z_ho[("O", "AUDIT")], z_ho[("S", "AUDIT")], z_ho[("T", "AUDIT")]])

    # Load exact probe layer cb (L28) + neighbor layers (cb+2, cb+4, cb+6, cb+9=L37)
    check_pos = sorted({cb, min(n_pos-1, cb+4), min(n_pos-1, cb+6), min(n_pos-1, 38)})
    h_by_pos = {pi: {"T": {}, "O": {}, "S": {}} for pi in check_pos}
    for job in probe_cfg["jobs"]:
        c = job["condition"]
        if c not in ("T", "O", "S"): continue
        arr = np.load(job["output"], mmap_mode="r")
        for pi in check_pos:
            v = np.asarray(arr[pi], dtype=np.float32)
            for i, q in enumerate(job["qids"]):
                h_by_pos[pi][c][q] = v[i]

    def eval_pos(pi):
        hc = h_by_pos[pi]
        hT = np.stack([hc["T"][q] for q in fit_qids]).astype(np.float64)
        hO = np.stack([hc["O"][q] for q in fit_qids]).astype(np.float64)
        hS = np.stack([hc["S"][q] for q in fit_qids]).astype(np.float64)
        d_to = hT.mean(0) - hO.mean(0); d_to /= np.linalg.norm(d_to)
        d_tos = hT.mean(0) - 0.5 * (hO.mean(0) + hS.mean(0)); d_tos /= np.linalg.norm(d_tos)
        h3 = np.concatenate([np.stack([hc[c][q] for q in hold_qids]) for c in ("O", "S", "T")], axis=0).astype(np.float64)
        return d_to, d_tos, h3

    d_to, d_tos, h3 = eval_pos(cb)
    s_lr = ((h3 - p_mu) / np.where(p_sd < 1e-6, 1.0, p_sd)) @ p_w + p_b
    layer_r2 = {}
    for pi in check_pos:
        dto_i, dtos_i, h3_i = eval_pos(pi)
        s_i = h3_i @ dto_i
        layer_r2[f"L{pi-1}"] = {
            "r2_orig": round(float(np.corrcoef(s_i, z_orig_3k)[0, 1] ** 2), 4),
            "r2_audit": round(float(np.corrcoef(s_i, z_aud_3k)[0, 1] ** 2), 4),
        }

    res = {
        "model": mk, "n_hold": len(hold_qids), "same_layer": dl,
        "cos_dmd_TO_vs_dprobe_raw": round(float(np.dot(d_to, d_probe_raw)), 4),
        "cos_dmd_TO_vs_dprobe_std": round(float(np.dot(d_to, d_probe_std)), 4),
        "R2_ORIG_sLR_same": round(float(np.corrcoef(s_lr, z_orig_3k)[0, 1] ** 2), 4),
        "R2_ORIG_sMD_TO_same": round(float(np.corrcoef(h3 @ d_to, z_orig_3k)[0, 1] ** 2), 4),
        "R2_ORIG_sMD_TOS_same": round(float(np.corrcoef(h3 @ d_tos, z_orig_3k)[0, 1] ** 2), 4),
        "R2_AUDIT_sLR_same": round(float(np.corrcoef(s_lr, z_aud_3k)[0, 1] ** 2), 4),
        "R2_AUDIT_sMD_TO_same": round(float(np.corrcoef(h3 @ d_to, z_aud_3k)[0, 1] ** 2), 4),
        "R2_AUDIT_sMD_TOS_same": round(float(np.corrcoef(h3 @ d_tos, z_aud_3k)[0, 1] ** 2), 4),
        "layer_sMD_R2": layer_r2,
    }
    write_json(OUT_DIR / "h4_gemma4_12b.json", res)
    print("GEMMA-4-12B H4 RESULT:\n" + json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
