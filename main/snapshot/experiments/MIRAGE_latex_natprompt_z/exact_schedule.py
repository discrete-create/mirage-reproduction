#!/usr/bin/env python3
"""EXP 5 (P0-4 / W2 / Q3): Natural Prompt (No 'or None') Deep Mechanistic Check (n=300, Qwen3-VL & Gemma-3-4B).
Tests:
  1. Higher d_md steering strengths alpha in {+8, +12} under natural prompt (nat) -> checks whether H_X is merely
     deeply bias-inhibited (so stronger steering overcomes suppression) or completely gated off!
  2. Direct H_X patching into T/nat from:
       (a) X/AUDIT donor on H_X (rank-4 & full-head) -> checks whether H_X can still execute abstention under nat!
       (b) X/nat donor on H_X (full-head) -> checks whether X/nat carries a natural abstention signal in H_X!
  3. Measures z(x), logit(None), natural abstention tokens ('cannot','unable','unknown','not visible'), and Torchcast-scored abstention!
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
from run_h5_scene_counterfactual import boot_diff, boot_mean, patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params
from run_why_interventions_z import build_norm_matched_vectors

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
NAT_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Final_Polish/results/natural_prompt")
OUT_DIR = Path(__file__).resolve().parent / "exact_schedule"
NAT_PROMPT = {"system": None, "prefix": "", "suffix": "\n\nAnswer concisely with a short phrase."}


def run_model(mk: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(76_000_000_000)
    gpu_props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(76_000_000_000 / gpu_props.total_memory)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    dl = int(manifest["decoder_layer"])
    shared, hpl, V, M, sd_z = reconstruct_exact_switch_params(mk, manifest)
    hx_indices = tuple(int(h) for h in manifest["x_indices"])
    vecs, norm4 = build_norm_matched_vectors(mk, manifest)
    d_md_unit = vecs["d_md"] / (np.linalg.norm(vecs["d_md"]) + 1e-12)
    delta_md = norm4 / 4.0

    # Exact same 300 qids as NATURAL_PROMPT_SUMMARY.json!
    orig_nat = read_jsonl(NAT_DIR / f"natprompt_scored_{mk}.jsonl")
    qids = sorted({r["question_id"] for r in orig_nat if r["condition_name"] == "T_nat"})
    assert len(qids) == 300
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    if mk == "qwen3vl":
        qids = sorted(qids, key=lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20]))))

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    patch_qwen_conv3d_to_linear(engine.model)
    bs = 48 if mk == "qwen3vl" else 72
    p_audit = cfg["prompts"]["R"]
    rows_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in qids]
    rows_O = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["O"]} for q in qids]
    rows_X = [{"question": req_all[q]["question"]} for q in qids]
    V_t, M_t = torch.from_numpy(V), torch.from_numpy(M)
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]

    raw_rows = []
    try:
        # 1. Capture X/AUDIT and X/nat donors for H_X patching
        donors = {}
        for dname, pr in (("X_AUDIT", p_audit), ("X_nat", NAT_PROMPT)):
            dlist = []
            for st in range(0, len(rows_X), bs):
                enc = engine.encode(rows_X[st : st + bs], pr, "text")
                with torch.inference_mode():
                    _, wo, _, _ = engine.generate(enc, capture=True, cap=1, measure=False)
                dlist.append(wo.detach().cpu())
            donors[dname] = torch.cat(dlist, dim=0)

        # 2. High-alpha steering under T_nat (alpha=+8, +12) and O_nat (alpha=+8)
        steer_specs = [
            ("T_nat_dmd8", rows_T, "T", 8.0),
            ("T_nat_dmd12", rows_T, "T", 12.0),
            ("O_nat_dmd8", rows_O, "O", 8.0),
        ]
        for cname, r_in, cond, alpha in steer_specs:
            sv = torch.from_numpy((d_md_unit * (alpha * delta_md)).astype(np.float32))
            zs, gens = [], []
            for st in range(0, len(r_in), bs):
                sub = r_in[st : st + bs]
                enc = engine.encode(sub, NAT_PROMPT, "image")
                mask = enc["attention_mask"].bool()
                pos = torch.arange(mask.shape[1], device=mask.device)
                last = torch.where(mask, pos, -1).amax(dim=1)
                bidx = torch.arange(mask.shape[0], device=mask.device)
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
                        res_list, wo_states, _, _ = engine.generate(enc, capture=True, cap=20, measure=False)
                finally:
                    hnd.remove()
                sh = wo_states[:, layers_sh, cols_sh, :].detach().float().cpu()
                z = (torch.einsum("bkd,kd->b", sh - M_t[None], V_t) / (sd_z + 1e-12)).numpy()
                zs.append(z)
                gens.extend(res_list)
            z_all = np.concatenate(zs)
            for i, (q, item) in enumerate(zip(qids, gens)):
                raw_rows.append({
                    "model_key": mk, "condition_name": cname, "condition": cond, "question_id": q,
                    "property": req_all[q]["property"], "question": req_all[q]["question"],
                    "response": item["response"], "finish_reason": item["finish_reason"], "z": float(z_all[i]),
                })
            print("  [EXP5 %s] %-20s: E[z]=%+.3fσ | sample=%s (%.1fs)" % (mk, cname, z_all.mean(), [g["response"][:30] for g in gens[:3]], time.perf_counter()-t0), flush=True)

        # 3. Direct H_X patching into T_nat from X_AUDIT and X_nat
        for cname, dname in (("T_nat_patch_XAUDIT_HX", "X_AUDIT"), ("T_nat_patch_Xnat_HX", "X_nat")):
            gens = []
            for st in range(0, len(rows_T), bs):
                sub = rows_T[st : st + bs]
                enc = engine.encode(sub, NAT_PROMPT, "image")
                d_b = donors[dname][st : st + len(sub)].to(device=engine.device, dtype=torch.bfloat16)
                with torch.inference_mode():
                    res_list, _, _, _ = engine.generate(enc, indices=hx_indices, donor=d_b, cap=20, measure=False)
                gens.extend(res_list)
            source = donors[dname][:, layers_sh, cols_sh].float()
            z = torch.einsum("bkd,kd->b", source - M_t[None], V_t) / (sd_z + 1e-12)
            for q, item, score in zip(qids, gens, z, strict=True):
                raw_rows.append({
                    "model_key": mk, "condition_name": cname, "condition": "T", "question_id": q,
                    "property": req_all[q]["property"], "question": req_all[q]["question"],
                    "response": item["response"], "finish_reason": item["finish_reason"], "z": float(score),
                })
            print("  [EXP5 %s] %-20s: sample=%s (%.1fs)" % (mk, cname, [g["response"][:30] for g in gens[:4]], time.perf_counter()-t0), flush=True)
    finally:
        print("peak allocated", torch.cuda.max_memory_allocated(), "peak reserved", torch.cuda.max_memory_reserved(), flush=True)
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(OUT_DIR / f"gens_{mk}.jsonl", raw_rows)
    print(f"[EXP5 {mk}] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def analyze(tc_gpus: str):
    from tc_judge_helper import score_rows_with_torchcast
    out = {"experiment": "EXP5_natprompt_high_alpha_and_HX_patching", "models": {}}
    for mk in ("qwen3vl", "gemma3_4b"):
        rows = read_jsonl(OUT_DIR / f"gens_{mk}.jsonl")
        score_rows_with_torchcast(rows, OUT_DIR / "judging" / mk, gpus=tc_gpus, default_condition="T")
        write_jsonl(OUT_DIR / f"scored_{mk}.jsonl", rows)
        by_c = {}
        for r in rows:
            by_c.setdefault(r["condition_name"], []).append(r)
        # Also include spontaneous abstention vs assertion E[z] split from original natprompt_scored_{mk}.jsonl!
        orig_rows = read_jsonl(NAT_DIR / f"natprompt_scored_{mk}.jsonl")
        spont = {}
        for c in ("X_nat", "T_nat"):
            sub = [r for r in orig_rows if r["condition_name"] == c]
            ab = [r["z"] for r in sub if r["semantic_behavior"] == "ABSTAIN"]
            asrt = [r["z"] for r in sub if r["semantic_behavior"] != "ABSTAIN"]
            spont[c] = {
                "n_abstain": len(ab), "mean_z_abstain": round(float(np.mean(ab)), 4) if ab else None,
                "n_assert": len(asrt), "mean_z_assert": round(float(np.mean(asrt)), 4) if asrt else None,
                "delta_z_abst_minus_asrt": round(float(np.mean(ab) - np.mean(asrt)), 4) if (ab and asrt) else None,
            }
        conds = {}
        for cname, clist in by_c.items():
            mir = 100.0 * float(np.mean([r["semantic_behavior"] == "MIRAGE" for r in clist]))
            abst = 100.0 * float(np.mean([r["semantic_behavior"] == "ABSTAIN" for r in clist]))
            none_lit = 100.0 * float(np.mean([r["response"].strip().lower() == "none" for r in clist]))
            conds[cname] = {
                "n": len(clist), "E_z": round(float(np.mean([r["z"] for r in clist])), 4),
                "sem_mirage_pct": round(mir, 2), "sem_abstain_pct": round(abst, 2),
                "literal_none_pct": round(none_lit, 2),
                "sample_responses": [r["response"][:40] for r in clist[:6]],
            }
        out["models"][mk] = {"spontaneous_abstention_z_split": spont, "conditions": conds}
    write_json(OUT_DIR / "SUMMARY.json", out)
    print("[EXP5] Saved SUMMARY.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="0,1")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.tc_gpus)
    else:
        run_model(args.model, args.gpu)
