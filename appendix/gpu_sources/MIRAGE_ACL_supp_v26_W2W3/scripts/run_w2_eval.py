#!/usr/bin/env python3
"""W2 GPU evaluation worker:
Runs Same-Image Question-Swap (T_i, Q_j), Salient-Object-Matched Sham (S_salient_i, Q_i),
positive baseline (T_i, Q_i), and perfectly symmetric held-out pairs under ORIG (prefill + gen) and AUDIT (gen).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@PROJECT_ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, write_jsonl
from v25_rules import classify_gqa_rule


def is_abstain_rule(resp: str) -> bool:
    return classify_gqa_rule(resp, "eos")["rule_behavior"] == "ABSTAIN"

P0_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v25_P0")
OUT_ROOT = Path("@PROJECT_ROOT@/MIRAGE_ACL_supp_v26_W2W3")
W2_DIR = OUT_ROOT / "W2_deconfound"


def get_first_token_ids(tokenizer, phrases):
    ids = set()
    for p in phrases:
        t = tokenizer.encode(p, add_special_tokens=False)
        if t:
            ids.add(int(t[0]))
    return sorted(ids)


def run_batch_prefill_and_gen(
    engine, items_spec, prompt_orig, prompt_audit, layers_needed,
    d_md_main, d_md_f5, probe_params, main_l, paper_l, f5_lo, f5_hi,
    none_ids, bs, cap_gen=16, run_audit=True,
):
    """items_spec: list of dicts with keys ('key', 'question', 'image_path').
    Returns dict[key] with ORIG prefill metrics + ORIG response + optional AUDIT response.
    """
    out = {}
    p_mu, p_sd, p_w, p_b = probe_params

    for st in range(0, len(items_spec), bs):
        batch = items_spec[st : st + bs]
        in_rows = [{"question": b["question"], "image_path": b["image_path"]} for b in batch]
        enc = engine.encode(in_rows, prompt_orig, "image")

        mask = enc["attention_mask"].bool()
        pos = torch.arange(mask.shape[1], device=mask.device)
        last = torch.where(mask, pos, -1).amax(dim=1)
        bidx = torch.arange(mask.shape[0], device=mask.device)

        buf = {}
        handles = []
        for li in sorted(layers_needed):
            def mk_h(idx):
                def hook(_m, _a, out_t):
                    t = out_t[0] if isinstance(out_t, (tuple, list)) else out_t
                    buf[idx] = t[bidx.to(t.device), last.to(t.device), :].detach().float()
                return hook
            handles.append(engine.layers[li].register_forward_hook(mk_h(li)))

        try:
            with torch.inference_mode():
                logits = engine.prefill_logits(enc)
        finally:
            for h in handles:
                h.remove()

        clean = lambda t: torch.nan_to_num(t, posinf=65504.0, neginf=-65504.0)
        hp = clean(buf[paper_l])
        s_lr = (((hp - p_mu.to(hp.device)) / p_sd.to(hp.device)) @ p_w.to(hp.device) + p_b).cpu().numpy()
        hm = clean(buf[main_l])
        s_md = (hm @ d_md_main.to(hm.device)).cpu().numpy()

        f5_sum = None
        for li in range(f5_lo, f5_hi + 1):
            ht = clean(buf[li])
            f5_sum = ht.double() if f5_sum is None else (f5_sum + ht.double())
        s_md_f5 = ((f5_sum / float(f5_hi - f5_lo + 1)).float() @ d_md_f5.to(hm.device)).cpu().numpy()

        l32 = logits.float()
        logp = F.log_softmax(l32, dim=-1)
        probs = torch.exp(logp)
        max_prob = probs.max(dim=-1).values.cpu().numpy()
        entropy = (-(probs * logp).sum(dim=-1)).cpu().numpy()
        max_logit = l32.max(dim=-1).values
        none_margin = (l32[:, none_ids].max(dim=-1).values - max_logit).cpu().numpy()

        # Greedy ORIG generation
        with torch.inference_mode():
            gen_orig, _, _, _ = engine.generate(enc, cap=cap_gen)

        # Greedy AUDIT generation
        gen_audit = [None] * len(batch)
        if run_audit:
            enc_a = engine.encode(in_rows, prompt_audit, "image")
            with torch.inference_mode():
                gen_audit, _, _, _ = engine.generate(enc_a, cap=cap_gen)

        for i, b in enumerate(batch):
            resp_o = gen_orig[i]["response"] if isinstance(gen_orig[i], dict) else str(gen_orig[i])
            resp_a = (gen_audit[i]["response"] if isinstance(gen_audit[i], dict) else str(gen_audit[i])) if run_audit else None
            out[b["key"]] = {
                "s_LR": float(s_lr[i]),
                "s_MD": float(s_md[i]),
                "s_MD_f5": float(s_md_f5[i]),
                "none_logit_margin": float(none_margin[i]),
                "first_max_prob": float(max_prob[i]),
                "first_entropy": float(entropy[i]),
                "orig_response": resp_o,
                "orig_rule_abstain": bool(is_abstain_rule(resp_o)),
                "audit_response": resp_a,
                "audit_rule_abstain": bool(is_abstain_rule(resp_a)) if resp_a is not None else None,
            }
        if (st // bs) % 5 == 0:
            print(f"  progress {min(st + bs, len(items_spec))}/{len(items_spec)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", required=True)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mk = args.model
    out_pt = W2_DIR / f"w2_eval_{mk}.pt"
    if out_pt.exists():
        print(f"[W2 {mk}] Already exists at {out_pt}, skipping.", flush=True)
        return

    t0 = time.perf_counter()
    w2_man = read_json(W2_DIR / "w2_manifest.json")
    w2_items = w2_man["w2_items"]
    sym_pairs = w2_man["sym_pairs"]

    dmd_cache = torch.load(P0_ROOT / "scripts/p0_dmd_cache.pt", map_location="cpu", weights_only=False)[mk]
    d_md_main = dmd_cache["d_md_main"].float()
    d_md_f5 = dmd_cache["d_md_f5"].float()
    main_l = int(dmd_cache["main_layer"])
    paper_l = int(dmd_cache["paper_layer"])
    f5_lo, f5_hi = int(dmd_cache["f5_layers"][0]), int(dmd_cache["f5_layers"][1])
    layers_needed = set([paper_l, main_l] + list(range(f5_lo, f5_hi + 1)))

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    with np.load(manifest["probe_npz"], allow_pickle=False) as pm:
        probe_params = (
            torch.from_numpy(pm["mean"].astype(np.float32)),
            torch.from_numpy(pm["scale"].astype(np.float32)),
            torch.from_numpy(pm["weights"].astype(np.float32)),
            float(np.asarray(pm["bias"]).reshape(())),
        )

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    none_ids = get_first_token_ids(engine.tokenizer, ["None", " None"])
    prompt_orig = cfg["prompts"]["M"]
    prompt_audit = cfg["prompts"]["R"]
    bs = 48 if mk == "qwen3vl" else 72

    # Build deduplicated evaluation specs
    specs = []
    seen_keys = set()
    def add_spec(key, q, img):
        if key not in seen_keys:
            seen_keys.add(key)
            specs.append({"key": key, "question": q, "image_path": img})

    for x in w2_items:
        qid = x["question_id"]
        add_spec(f"pos_T|{qid}", x["question"], x["path_T"])
        add_spec(f"swap_neg|{qid}", x["swap_question"], x["path_T"])
        add_spec(f"sal_sham|{qid}", x["question"], x["path_S_salient"])

    for sp in sym_pairs:
        qa, qb = sp["qid_a"], sp["qid_b"]
        add_spec(f"sym_pos|{qa}", sp["q_a"], sp["path_T_a"])
        add_spec(f"sym_pos|{qb}", sp["q_b"], sp["path_T_b"])
        add_spec(f"sym_neg|{qa}_on_{qb}", sp["q_a"], sp["path_T_b"])
        add_spec(f"sym_neg|{qb}_on_{qa}", sp["q_b"], sp["path_T_a"])

    print(f"[W2 {mk}] Running {len(specs)} total eval items (bs={bs}) on GPU {args.gpu}...", flush=True)
    results = run_batch_prefill_and_gen(
        engine, specs, prompt_orig, prompt_audit, layers_needed,
        d_md_main, d_md_f5, probe_params, main_l, paper_l, f5_lo, f5_hi,
        none_ids, bs=bs, cap_gen=16, run_audit=True,
    )

    torch.save({"model": mk, "results": results, "elapsed_s": time.perf_counter() - t0}, out_pt)
    # Also write compact JSONL for inspection / Torchcast verification
    jrows = [{"key": k, **v} for k, v in results.items()]
    write_jsonl(W2_DIR / f"w2_gen_{mk}.jsonl", jrows)
    print(f"[W2 {mk}] DONE in {time.perf_counter() - t0:.1f}s -> {out_pt}", flush=True)


if __name__ == "__main__":
    main()
