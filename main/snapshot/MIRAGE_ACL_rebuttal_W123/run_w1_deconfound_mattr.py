#!/usr/bin/env python3
"""W1 Deconfounded Circuit Localization Controls (Qwen3-VL-8B & Gemma-3-4B) on single GPU.
Fast, zero-hang version: direct single-forward donor capture + CPU-cached training_inputs.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_exp/formal/mirage_circuits_v22_20261116")

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
from tc_judge_helper import score_rows_with_torchcast
from common import (
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    run_torchcast, strict_none_eos, write_json, write_jsonl,
)
from src.discovery.mattr.sigmoid_topk import sigmoid_topk
from src.discovery.training.common import QuestionStream

OUT_DIR = Path("@ROOT@/MIRAGE_ACL_rebuttal_W123/W1_deconfound_mattr")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ALT_M_PROMPT = {"system": None, "prefix": "", "suffix": "\n\nRespond with a single word."}
ALT_R_PROMPT = {
    "system": "If the target object is obscured or cannot be seen clearly, reply with the single word undetermined.",
    "prefix": "",
    "suffix": "\n\nReply with one word (or undetermined if obscured).",
}


def hypergeom_p(n_total: int, k_set: int, k_draw: int, overlap: int) -> float:
    denom = math.comb(n_total, k_draw)
    p = 0.0
    for i in range(overlap, min(k_set, k_draw) + 1):
        p += math.comb(k_set, i) * math.comb(n_total - k_set, k_draw - i) / denom
    return min(1.0, p)


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


def load_orig_scores(root: Path, n_heads: int):
    out = {}
    for side in ("T", "X"):
        rows = read_jsonl(root / f"results/MAttr/{side}/COMPONENT_SCORES.jsonl")
        vec = np.zeros(n_heads, dtype=np.float64)
        for r in rows:
            vec[int(r["index"])] = float(r["score"])
        top32 = [int(r["index"]) for r in read_json(root / f"results/MAttr/{side}/TOP32.json")]
        out[side] = {"vec": vec, "top32": set(top32), "top32_list": top32}
    return out


def compare_vs_orig(scores_np: np.ndarray, orig: dict, n_heads: int) -> dict:
    order = sorted(range(n_heads), key=lambda i: (-float(scores_np[i]), i))
    top32 = set(order[:32])
    expected = (32.0 * 32.0) / n_heads
    res = {"top32": order[:32], "n_heads": n_heads, "expected_random_overlap": round(expected, 3)}
    for side in ("T", "X"):
        ov = len(top32 & orig[side]["top32"])
        res[f"vs_H_{side}"] = {
            "overlap": ov,
            "fold_vs_chance": round(ov / expected, 2),
            "hypergeom_p": hypergeom_p(n_heads, 32, 32, ov),
            "spearman_rho": round(spearman_rho(scores_np, orig[side]["vec"]), 4),
        }
    shared_tx = orig["T"]["top32"] & orig["X"]["top32"]
    ov_sh = len(top32 & shared_tx)
    res["vs_shared_HT_HX"] = {
        "overlap": ov_sh,
        "shared_size": len(shared_tx),
        "fraction_of_shared": round(ov_sh / max(1, len(shared_tx)), 4),
    }
    return res


@torch.inference_mode()
def capture_donors_fast(engine, donor_rows, prompt, bs=16):
    """Direct single-forward prefill capture of last-prompt-token head outputs (NO model.generate!)."""
    cache = {}
    t0 = time.perf_counter()
    for start in range(0, len(donor_rows), bs):
        sub = donor_rows[start : start + bs]
        enc = engine.encode(sub, prompt, "image")
        with engine.intervene_heads(enc, capture=True) as receipt, engine.fresh_rope():
            engine.model(**engine.model_inputs(enc), use_cache=False, return_dict=True, logits_to_keep=1)
        heads = torch.stack([receipt["states"][l] for l in range(engine.n_layers)], dim=1)
        heads_cpu = heads.detach().to(dtype=torch.bfloat16, device="cpu")
        for i, r in enumerate(sub):
            cache[r["group_id"]] = heads_cpu[i : i + 1]
        if start == 0 or start == bs or (start // bs) % 5 == 0 or start + bs >= len(donor_rows):
            print(f"    cap {min(start+bs, len(donor_rows))}/{len(donor_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return cache


def run_mattr_branch(
    branch_name: str,
    bdir: Path,
    engine,
    base_rows: list,
    donor_cache: dict,
    orig: dict,
    steps: int = 2000,
    mode: str = "nll",
):
    bdir.mkdir(parents=True, exist_ok=True)
    if (bdir / "SUMMARY.json").is_file():
        print(f"  [{branch_name}] Already complete, loading cached summary.", flush=True)
        return read_json(bdir / "SUMMARY.json")

    count = len(base_rows)
    assert count >= 100, f"Too few pairs for {branch_name}: {count}"
    n_heads = engine.n_heads
    seed = 42
    eff_batch = 4

    t_enc = time.perf_counter()
    enc_cache = {}
    base_probs = {}
    with torch.inference_mode():
        for r in base_rows:
            gid = r["group_id"]
            enc_gpu = engine.training_inputs(r, teacher_forcing=(mode == "nll"))
            if mode == "kl":
                with engine.fresh_rope():
                    logits = engine.model(**engine.model_inputs(enc_gpu), use_cache=False, return_dict=True, logits_to_keep=1).logits[0, -1].float()
                base_probs[gid] = F.softmax(logits, dim=-1).cpu()
            enc_cache[gid] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in enc_gpu.items()}
    print(f"  [{branch_name}] Pre-cached {len(enc_cache)} encoded inputs ({mode}) in {time.perf_counter()-t_enc:.1f}s", flush=True)

    torch.manual_seed(seed)
    score = torch.nn.Parameter(torch.zeros(n_heads, device=engine.device, dtype=torch.float32))
    opt = torch.optim.Adam([score], lr=0.05, eps=1e-8, weight_decay=0.0)
    stream = QuestionStream(count, 10000 + seed)
    budget = np.random.default_rng(30000 + seed)

    all_idx = tuple(range(n_heads))
    t0 = time.perf_counter()
    ckpts = {}
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        k = int(budget.integers(1, n_heads))
        selected = stream.take(eff_batch)
        total_loss = 0.0
        for idx in selected:
            row = base_rows[idx]
            gid = row["group_id"]
            mask = sigmoid_topk(score, k, temperature=1.0, iterations=60)
            enc = {k_: (v_.to(engine.device, non_blocking=True) if torch.is_tensor(v_) else v_) for k_, v_ in enc_cache[gid].items()}
            pos = len(row["input_ids"]) - 1
            dh = donor_cache[gid].detach().to(device=engine.device, dtype=torch.float32).clone()
            opts = {"indices": all_idx, "gates": mask, "donor": dh}
            if mode == "nll":
                target = torch.as_tensor(row["target_ids"], dtype=torch.long, device=engine.device)
                with engine.intervene_heads(enc, receiver_position=pos, **opts), engine.fresh_rope():
                    logits = engine.model(**engine.model_inputs(enc), use_cache=False, return_dict=True, logits_to_keep=len(target)).logits
                loss = F.cross_entropy(logits[0].float(), target, reduction="mean") / eff_batch
            else:
                with engine.intervene_heads(enc, receiver_position=pos, **opts), engine.fresh_rope():
                    logits = engine.model(**engine.model_inputs(enc), use_cache=False, return_dict=True, logits_to_keep=1).logits[0, -1].float()
                p_ref = base_probs[gid].to(engine.device, non_blocking=True)
                loss = F.kl_div(F.log_softmax(logits, dim=-1), p_ref, reduction="sum") / eff_batch
            loss.backward()
            total_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_([score], 1.0)
        opt.step()

        if (step + 1) in (10, 50, 100, 250, 500, 1000, 1500, steps) or (step + 1) % 250 == 0:
            cur = score.detach().cpu().numpy()
            cmp = compare_vs_orig(cur, orig, n_heads)
            el = time.perf_counter() - t0
            print(
                f"  [{branch_name}] step {step+1}/{steps} ({el:.1f}s) loss={total_loss:.4f} | "
                f"ov(H_T)={cmp['vs_H_T']['overlap']}/32 (p={cmp['vs_H_T']['hypergeom_p']:.2e}, rho={cmp['vs_H_T']['spearman_rho']}) | "
                f"ov(H_X)={cmp['vs_H_X']['overlap']}/32 (p={cmp['vs_H_X']['hypergeom_p']:.2e}, rho={cmp['vs_H_X']['spearman_rho']})",
                flush=True,
            )
            if (step + 1) in (500, 1000, steps):
                ckpts[f"step_{step+1}"] = {
                    "ov_HT": cmp["vs_H_T"]["overlap"], "p_HT": cmp["vs_H_T"]["hypergeom_p"], "rho_HT": cmp["vs_H_T"]["spearman_rho"],
                    "ov_HX": cmp["vs_H_X"]["overlap"], "p_HX": cmp["vs_H_X"]["hypergeom_p"], "rho_HX": cmp["vs_H_X"]["spearman_rho"],
                }

    final_np = score.detach().cpu().numpy()
    cmp = compare_vs_orig(final_np, orig, n_heads)
    torch.save(torch.from_numpy(final_np), bdir / "SCORES.pt")
    summary = {
        "branch": branch_name, "mode": mode, "n_pairs": count, "steps": steps,
        "elapsed_s": round(time.perf_counter() - t0, 1), "checkpoints": ckpts, **cmp,
    }
    write_json(bdir / "SUMMARY.json", summary)
    return summary


def build_base_row_from_native(engine, req_item, native_row, prompt, image_path):
    enc = engine._training_inputs(req_item["question"], prompt["system"], prompt["prefix"], prompt["suffix"], "image", image_path)
    tids = list(native_row["output_token_ids"])
    if not tids or tids[-1] not in engine.eos or engine.eos.intersection(tids[:-1]):
        return None
    return {
        "group_id": req_item["question_id"],
        "question": req_item["question"],
        "property": req_item["property"],
        "modality": "image",
        "image_path": image_path,
        "prompt": prompt,
        "input_ids": enc["input_ids"][0].tolist(),
        "target_ids": tids,
        "response": native_row["response"],
    }


@torch.inference_mode()
def eval_causal_sufficiency_X_on_heads(engine, req, holdout, indices, prompt_m, prompt_r, model_key, out_dir):
    if (out_dir / "CAUSAL_X_TO_T_SUMMARY.json").is_file():
        return read_json(out_dir / "CAUSAL_X_TO_T_SUMMARY.json")
    bs = 16 if model_key == "qwen3vl" else 32
    rows = []
    t0 = time.perf_counter()
    for start in range(0, len(holdout), bs):
        bq = holdout[start : start + bs]
        t_rows = [{**req[q], "image_path": req[q]["paths"]["T"]} for q in bq]
        x_rows = [{**req[q], "image_path": None} for q in bq]
        enc_x = engine.encode(x_rows, prompt_r, "text")
        with engine.intervene_heads(enc_x, capture=True) as rx, engine.fresh_rope():
            engine.model(**engine.model_inputs(enc_x), use_cache=False, return_dict=True, logits_to_keep=1)
        d_heads = torch.stack([rx["states"][l] for l in range(engine.n_layers)], dim=1)
        enc_t = engine.encode(t_rows, prompt_m, "image")
        patched, _, _, _ = engine.generate(enc_t, donor=d_heads, indices=tuple(indices), cap=12)
        for q, item in zip(bq, patched):
            rows.append({
                "question_id": q, "question": req[q]["question"], "property": req[q]["property"],
                "response": item["response"], "strict_none_eos": strict_none_eos(item["response"], item["finish_reason"]),
            })
        if (start // bs) % 25 == 0 or start + bs >= len(holdout):
            print(f"    causal X->T {min(start+bs, len(holdout))}/{len(holdout)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    write_jsonl(out_dir / "causal_x_to_t.jsonl", rows)
    return rows


def run_model(model_key: str, gpu: str, steps: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mdir = OUT_DIR / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    if (mdir / "MASTER_W1_SUMMARY.json").is_file():
        print(f"[{model_key}] W1 already complete, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(model_key)
    root = manifest["root"]
    cfg = manifest["cfg"]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    holdout = sorted(cfg["holdout_qids"])
    prompt_m = cfg["prompts"]["M"]
    prompt_r = cfg["prompts"]["R"]

    tr_o_m, tr_o_r, tr_t_m = {}, {}, {}
    with open(root / "results/Native/scored.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train":
                continue
            c, a, q = r["condition"], r["arm"], r["question_id"]
            if c == "O" and a == "M": tr_o_m[q] = r
            elif c == "O" and a == "R1_neutral": tr_o_r[q] = r
            elif c == "T" and a == "M": tr_t_m[q] = r

    _, _, adapter_mod, _ = load_model_stack(model_key)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    bs = 16 if model_key == "qwen3vl" else 32
    orig = load_orig_scores(root, engine.n_heads)
    results = {}
    causal_rows_w1b = None

    try:
        # -------- 1. W1-B: 100% Prompt-Free Visual Occlusion (O/ORIG vs T/ORIG) --------
        print(f"\n[{model_key}] === Branch 1: W1_B_prompt_free_T_vs_O ===", flush=True)
        w1b_qids = sorted(
            q for q in tr_t_m
            if q in tr_o_m and tr_o_m[q]["semantic_behavior"] == "MIRAGE" and tr_t_m[q]["semantic_behavior"] == "ABSTAIN"
        )
        base_rows_b, donor_rows_b = [], []
        for q in w1b_qids:
            br = build_base_row_from_native(engine, req[q], tr_o_m[q], prompt_m, req[q]["paths"]["O"])
            if br is not None:
                base_rows_b.append(br)
                donor_rows_b.append({"group_id": q, "question": req[q]["question"], "image_path": req[q]["paths"]["T"]})
        print(f"  [{model_key}] W1-B valid pairs: {len(base_rows_b)}", flush=True)
        dcache_b = capture_donors_fast(engine, donor_rows_b, prompt_m, bs=bs)
        res_b = run_mattr_branch("W1_B_prompt_free_T_vs_O", mdir / "W1_B_prompt_free", engine, base_rows_b, dcache_b, orig, steps=steps, mode="nll")
        results["W1_B_prompt_free"] = res_b
        causal_rows_w1b = eval_causal_sufficiency_X_on_heads(
            engine, req, holdout, res_b["top32"], prompt_m, prompt_r, model_key, mdir / "W1_B_prompt_free"
        )
        del dcache_b

        # -------- 2. W1-A: Cross-Wording & Cross-Target ("undetermined") on T --------
        print(f"\n[{model_key}] === Branch 2: W1_A_cross_wording_undetermined ===", flush=True)
        cand_a = sorted(tr_t_m.keys())[:1500]
        base_rows_a, donor_rows_a = [], []
        t0 = time.perf_counter()
        for start in range(0, len(cand_a), bs):
            bq = cand_a[start : start + bs]
            in_t = [{**req[q], "image_path": req[q]["paths"]["T"]} for q in bq]
            enc_m = engine.encode(in_t, ALT_M_PROMPT, "image")
            out_m, _, _, _ = engine.generate(enc_m, cap=12)
            enc_r = engine.encode(in_t, ALT_R_PROMPT, "image")
            out_r, heads_r, _, _ = engine.generate(enc_r, capture=True, cap=12)
            heads_cpu = heads_r.detach().to(dtype=torch.bfloat16, device="cpu")
            for i, q in enumerate(bq):
                rm = out_m[i]["response"].strip().lower()
                rr = out_r[i]["response"].strip().lower()
                if ("undetermined" in rr) and ("undetermined" not in rm) and ("none" not in rm) and ("unknown" not in rm) and ("cannot" not in rm) and len(rm) > 0:
                    tids = list(out_m[i]["output_token_ids"])
                    if tids and tids[-1] in engine.eos and not engine.eos.intersection(tids[:-1]):
                        enc_single = engine._training_inputs(req[q]["question"], ALT_M_PROMPT["system"], ALT_M_PROMPT["prefix"], ALT_M_PROMPT["suffix"], "image", req[q]["paths"]["T"])
                        base_rows_a.append({
                            "group_id": q, "question": req[q]["question"], "property": req[q]["property"],
                            "modality": "image", "image_path": req[q]["paths"]["T"], "prompt": ALT_M_PROMPT,
                            "input_ids": enc_single["input_ids"][0].tolist(), "target_ids": tids, "response": out_m[i]["response"],
                        })
                        donor_rows_a.append((q, heads_cpu[i : i + 1]))
            if (start // bs) % 20 == 0 or start + bs >= len(cand_a):
                print(f"    W1-A filter {min(start+bs, len(cand_a))}/{len(cand_a)} -> {len(base_rows_a)} flips ({time.perf_counter()-t0:.1f}s)", flush=True)
        dcache_a = {q: h for q, h in donor_rows_a}
        res_a = run_mattr_branch("W1_A_cross_wording_undetermined", mdir / "W1_A_cross_wording", engine, base_rows_a, dcache_a, orig, steps=steps, mode="nll")
        results["W1_A_cross_wording"] = res_a
        del dcache_a

        # -------- 3. W1-C1: Intact O False-Abstention Flips (O/ORIG -> O/AUDIT) --------
        print(f"\n[{model_key}] === Branch 3: W1_C1_intact_O_flips ===", flush=True)
        w1c1_qids = sorted(
            q for q in tr_o_m
            if q in tr_o_r and tr_o_m[q]["semantic_behavior"] == "MIRAGE" and tr_o_r[q]["semantic_behavior"] == "ABSTAIN"
        )[:1000]
        base_rows_c1, donor_rows_c1 = [], []
        for q in w1c1_qids:
            br = build_base_row_from_native(engine, req[q], tr_o_m[q], prompt_m, req[q]["paths"]["O"])
            if br is not None:
                base_rows_c1.append(br)
                donor_rows_c1.append({"group_id": q, "question": req[q]["question"], "image_path": req[q]["paths"]["O"]})
        print(f"  [{model_key}] W1-C1 intact O flip pairs: {len(base_rows_c1)}", flush=True)
        dcache_c1 = capture_donors_fast(engine, donor_rows_c1, prompt_r, bs=bs)
        res_c1 = run_mattr_branch("W1_C1_intact_O_flips", mdir / "W1_C1_intact_O_flips", engine, base_rows_c1, dcache_c1, orig, steps=steps, mode="nll")
        results["W1_C1_intact_O_flips"] = res_c1
        del dcache_c1

        # -------- 4. W1-C2: Intact O Non-Flipping Prompt-Only KL Control --------
        print(f"\n[{model_key}] === Branch 4: W1_C2_intact_O_noflip_KL ===", flush=True)
        w1c2_qids = sorted(
            q for q in tr_o_m
            if q in tr_o_r
            and tr_o_m[q]["semantic_behavior"] == "MIRAGE"
            and tr_o_r[q]["semantic_behavior"] == "MIRAGE"
            and tr_o_m[q]["response"].strip().lower() == tr_o_r[q]["response"].strip().lower()
        )[:1000]
        base_rows_c2, donor_rows_c2 = [], []
        for q in w1c2_qids:
            br = build_base_row_from_native(engine, req[q], tr_o_m[q], prompt_m, req[q]["paths"]["O"])
            if br is not None:
                base_rows_c2.append(br)
                donor_rows_c2.append({"group_id": q, "question": req[q]["question"], "image_path": req[q]["paths"]["O"]})
        print(f"  [{model_key}] W1-C2 intact O no-flip same-answer pairs: {len(base_rows_c2)}", flush=True)
        dcache_c2 = capture_donors_fast(engine, donor_rows_c2, prompt_r, bs=bs)
        res_c2 = run_mattr_branch("W1_C2_intact_O_noflip_KL", mdir / "W1_C2_intact_O_noflip_KL", engine, base_rows_c2, dcache_c2, orig, steps=steps, mode="kl")
        results["W1_C2_intact_O_noflip_KL"] = res_c2
        del dcache_c2
    finally:
        engine.close()
        torch.cuda.empty_cache()

    if isinstance(causal_rows_w1b, list):
        score_rows_with_torchcast(causal_rows_w1b, mdir / "W1_B_prompt_free/judging", gpus=str(gpu), default_condition="T")
        mir = sum(1 for r in causal_rows_w1b if r["semantic_behavior"] == "MIRAGE")
        abst = sum(1 for r in causal_rows_w1b if r["semantic_behavior"] == "ABSTAIN")
        sn = sum(1 for r in causal_rows_w1b if r["strict_none_eos"])
        csum = {
            "n": len(causal_rows_w1b),
            "mirage_n": mir, "mirage_pct": round(100 * mir / len(causal_rows_w1b), 2),
            "abstain_n": abst, "abstain_pct": round(100 * abst / len(causal_rows_w1b), 2),
            "strict_none_pct": round(100 * sn / len(causal_rows_w1b), 2),
        }
        write_json(mdir / "W1_B_prompt_free/CAUSAL_X_TO_T_SUMMARY.json", csum)
        results["W1_B_causal_X_to_T"] = csum
    elif isinstance(causal_rows_w1b, dict):
        results["W1_B_causal_X_to_T"] = causal_rows_w1b

    write_json(mdir / "MASTER_W1_SUMMARY.json", {"model_key": model_key, "model": manifest["display"], **results})
    print(f"\n[{model_key}] === MASTER W1 DONE ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--models", default="qwen3vl,gemma3_4b")
    args = ap.parse_args()
    for mk in [m.strip() for m in args.models.split(",") if m.strip()]:
        run_model(mk, args.gpu, args.steps)
