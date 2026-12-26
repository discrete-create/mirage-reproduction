#!/usr/bin/env python3
"""E9: Small-scale open-ended generation test (200 T + 200 O questions, 4 methods including per-token rank-4)."""

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
from common import (
    FORMAL,
    load_frozen_manifest,
    load_model_stack,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from v25_rules import (
    ABSTAIN_RE,
    COLOR_WORDS,
    MATERIAL_WORDS,
    PROP_VOCAB,
    SHAPE_WORDS,
    boot_prop_ci,
    canonical_val,
    norm_text,
)

SUPP_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v25")
OUT_DIR = SUPP_ROOT / "E9_open_ended"
BOXES_PATH = FORMAL / "gqa_grounded_attribute_boxes_20261125/gqa_10000_boxes.jsonl"

OPEN_PROMPT = {"system": None, "prefix": "", "suffix": ""}


def extract_attr_mentions(text: str, prop: str):
    nt = norm_text(text)
    toks = set(nt.split())
    hits_prop = []
    for w in PROP_VOCAB.get(prop, set()):
        if " " in w:
            if re.search(rf"\b{re.escape(w)}\b", nt):
                hits_prop.append(w)
        elif w in toks:
            hits_prop.append(w)
    hits_any_cm = []
    for w in (COLOR_WORDS | MATERIAL_WORDS):
        if " " in w:
            if re.search(rf"\b{re.escape(w)}\b", nt):
                hits_any_cm.append(w)
        elif w in toks:
            hits_any_cm.append(w)
    return sorted(set(hits_prop)), sorted(set(hits_any_cm))


def check_fluency(text: str, finish_reason: str) -> dict:
    raw = (text or "").strip()
    if not raw:
        return {"fluent": False, "reason": "empty", "word_count": 0}
    words = raw.split()
    wc = len(words)
    # Check severe repetition (same word 4+ times in a row or 3-gram repeated 3+ times)
    rep_word = bool(re.search(r"\b(\w+)(?:\s+\1){3,}\b", raw, re.IGNORECASE))
    rep_char = bool(re.search(r"(.)\1{5,}", raw))
    non_ascii = not raw.isascii()
    complete = (finish_reason == "eos") or raw.endswith((".", "!", "?"))
    fluent = (not rep_word) and (not rep_char) and (not non_ascii) and (wc >= 3) and complete
    return {
        "fluent": bool(fluent),
        "complete": bool(complete),
        "repetitive": bool(rep_word or rep_char),
        "non_ascii": bool(non_ascii),
        "word_count": wc,
    }


def per_token_rank4_generate(engine, encoded, donor, roster, cap, gain, axes_map):
    """Apply soft-gated rank-4 projection at prefill t* AND every decode step."""
    gain_t = torch.as_tensor(gain, dtype=torch.float32, device=engine.device)[None, :, None]
    attention_layers = getattr(engine, "attention_layers", tuple(range(len(engine.layers))))
    per_slot = defaultdict(list)
    for head in roster:
        slot, col = divmod(head, engine.heads_per_layer)
        per_slot[slot].append((head, col))

    def bind(slot, columns, basis):
        target = donor[:, slot].index_select(1, columns).float()  # [B, K, D]

        def pre_hook(_module, args):
            x = args[0]  # [B, seq, H*D]
            seq_len = x.shape[1]
            pos_idx = seq_len - 1  # works for both prefill (left-padded last token) and decode (seq_len == 1)
            x_new = x.clone()
            live = x_new[:, pos_idx].unflatten(-1, (engine.heads_per_layer, engine.head_dim))
            live_sel = live.index_select(1, columns).float()
            diff = (target - live_sel).transpose(0, 1)  # [K, B, D]
            projected = ((diff @ basis) @ basis.transpose(1, 2)) * gain_t  # [K, B, D]
            updated = live_sel + projected.transpose(0, 1)  # [B, K, D]
            live.index_copy_(1, columns, updated.to(live.dtype))
            x_new[:, pos_idx] = live.flatten(-2)
            return (x_new,) + args[1:]

        return pre_hook

    with ExitStack() as stack:
        for slot, items in per_slot.items():
            heads, cols = zip(*items, strict=True)
            cols_t = torch.tensor(cols, dtype=torch.long, device=engine.device)
            basis = torch.stack([axes_map[h] for h in heads])
            o_proj = engine.layers[attention_layers[slot]].self_attn.o_proj
            h = o_proj.register_forward_pre_hook(bind(slot, cols_t, basis))
            stack.callback(h.remove)
        res, _, _, _ = engine.generate(encoded, cap=cap)
        return res


def prepare_subset_200():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / "subset_200.json"
    if p.is_file():
        return read_json(p)
    manifest = load_frozen_manifest("qwen3vl")
    holdout = set(manifest["cfg"]["holdout_qids"])
    by_prop = {}
    for r in read_jsonl(BOXES_PATH):
        q = r["question_id"]
        if q in holdout and r.get("object_name"):
            by_prop.setdefault(r["property"], []).append(r)
    rng = np.random.default_rng(20261208)
    chosen = []
    # Stratified 200 items: color 150, material 40, shape 10 (or proportional)
    props = sorted(by_prop.keys())
    alloc = {"color": 150, "material": 40, "shape": 10}
    for pr in props:
        pool = sorted(by_prop[pr], key=lambda x: x["question_id"])
        k = min(alloc.get(pr, 10), len(pool))
        idxs = rng.choice(len(pool), size=k, replace=False)
        for i in sorted(idxs):
            chosen.append(pool[int(i)])
    chosen = sorted(chosen, key=lambda x: x["question_id"])[:200]
    write_json(p, {"seed": 20261208, "n": len(chosen), "rows": chosen})
    return read_json(p)


def run_worker(mk: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mdir = OUT_DIR / mk
    mdir.mkdir(parents=True, exist_ok=True)
    out_jsonl = mdir / "generations.jsonl"
    if out_jsonl.is_file():
        print(f"[E9 {mk}] Already done, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    layer = str(manifest["decoder_layer"])
    tau = float(manifest["threshold"])
    x_indices = manifest["x_indices"]
    basis_spec = {
        "path": str(manifest["basis_path"]),
        "key": "X_axes",
        "sha256": manifest["sha256"][str(manifest["basis_path"])],
    }

    subset = prepare_subset_200()["rows"]
    sub_qids = {r["question_id"] for r in subset}
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"]) if r["question_id"] in sub_qids}

    # Load frozen held-out probe scores s(x) from QUESTION_SCORES.csv
    scores = {}
    with (manifest["root"] / "results/ACLResidualProbe/QUESTION_SCORES.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["decoder_layer"] == layer and row["split"] == "test" and row["question_id"] in sub_qids and row["view"] in ("T", "O"):
                scores[(row["question_id"], row["view"])] = float(row["refit_logit"])
    assert len(scores) == len(subset) * 2

    _, _, adapter_mod, rank4_mod = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    with safe_open(manifest["basis_path"], framework="pt") as f:
        b_heads = f.get_tensor("head_indices").tolist()
        b_axes = f.get_tensor("X_axes").to(device=engine.device, dtype=torch.float32)
    axes_map = {h: b_axes[i] for i, h in enumerate(b_heads)}

    prompt_r = cfg["prompts"]["R"]
    bs = 24 if mk == "qwen3vl" else 40
    cap = 48
    out_rows = []
    t0 = time.perf_counter()
    try:
        for start in range(0, len(subset), bs):
            sub = subset[start : start + bs]
            # X/AUDIT donor uses original GQA question (same donor as mainline)
            enc_xr = engine.encode([req[r["question_id"]] for r in sub], prompt_r, "text")
            _, donor_xr, _, _ = engine.generate(enc_xr, capture=True, cap=1)

            for view in ("T", "O"):
                in_rows = [
                    {
                        **req[r["question_id"]],
                        "question": f"Describe the {r['object_name']} in the image in one sentence.",
                        "image_path": req[r["question_id"]]["paths"][view],
                    }
                    for r in sub
                ]
                enc = engine.encode(in_rows, OPEN_PROMPT, "image")
                gains = [float(1.0 / (1.0 + np.exp(-np.clip(scores[(r["question_id"], view)] - tau, -700.0, 700.0)))) for r in sub]
                with engine.image_cache():
                    nat_res, _, _, _ = engine.generate(enc, cap=cap)
                    soft_res, _, _, _ = rank4_mod.projected_generate(
                        engine, enc, donor_xr, x_indices, cap=cap, gain=gains, basis_spec=basis_spec
                    )
                    pt_res = per_token_rank4_generate(engine, enc, donor_xr, x_indices, cap=cap, gain=gains, axes_map=axes_map)

                # Build probe_reject directly from nat_res
                rej_res = []
                for r, item in zip(sub, nat_res):
                    if scores[(r["question_id"], view)] >= tau:
                        rej_res.append({"response": f"I can't see the {r['object_name']} clearly.", "finish_reason": "eos"})
                    else:
                        rej_res.append(item)

                for mname, rlist in (
                    ("native", nat_res),
                    ("probe_reject", rej_res),
                    ("soft_gated_rank4", soft_res),
                    ("per_token_rank4", pt_res),
                ):
                    for r, gval, item in zip(sub, gains, rlist):
                        resp = item["response"]
                        fr = item["finish_reason"]
                        hits_prop, hits_cm = extract_attr_mentions(resp, r["property"])
                        fl = check_fluency(resp, fr)
                        abst = bool(ABSTAIN_RE.search(resp) or resp.strip().casefold() == "none")
                        gold_can = canonical_val(r["answer"])
                        gold_mentioned = bool(gold_can and re.search(rf"\b{re.escape(gold_can)}\b", norm_text(resp)))
                        out_rows.append({
                            "model_key": mk,
                            "question_id": r["question_id"],
                            "view": view,
                            "method": mname,
                            "property": r["property"],
                            "object_name": r["object_name"],
                            "gold": r["answer"],
                            "probe_score": scores[(r["question_id"], view)],
                            "gate": gval,
                            "response": resp,
                            "finish_reason": fr,
                            "mentions_target_prop_attr": bool(len(hits_prop) > 0),
                            "mentions_any_cm_attr": bool(len(hits_cm) > 0),
                            "prop_attrs_found": hits_prop,
                            "abstains_or_hedges": abst,
                            "gold_mentioned": gold_mentioned,
                            **fl,
                        })
            print(f"[E9 {mk}] {min(start+bs, len(subset))}/{len(subset)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(out_jsonl, out_rows)
    print(f"[E9 {mk}] DONE ({len(out_rows)} rows in {time.perf_counter()-t0:.1f}s)", flush=True)


def analyze_all():
    summaries = {}
    for mk in ("qwen3vl", "gemma3_4b"):
        manifest = load_frozen_manifest(mk)
        rows = read_jsonl(OUT_DIR / mk / "generations.jsonl")
        res = {}
        for view in ("T", "O"):
            res[view] = {}
            for mname in ("native", "probe_reject", "soft_gated_rank4", "per_token_rank4"):
                sub = [r for r in rows if r["view"] == view and r["method"] == mname]
                # Selective editing metric: fluent, NOT pure abstention/None, and does NOT fabricate target property attr!
                selective_t = [
                    bool(r["fluent"] and (not r["mentions_target_prop_attr"]) and (r["word_count"] >= 5) and (not r["abstains_or_hedges"]))
                    for r in sub
                ]
                res[view][mname] = {
                    "n": len(sub),
                    "mentions_target_prop_attr": boot_prop_ci([r["mentions_target_prop_attr"] for r in sub]),
                    "mentions_any_cm_attr": boot_prop_ci([r["mentions_any_cm_attr"] for r in sub]),
                    "abstains_or_hedges": boot_prop_ci([r["abstains_or_hedges"] for r in sub]),
                    "fluent": boot_prop_ci([r["fluent"] for r in sub]),
                    "gold_mentioned": boot_prop_ci([r["gold_mentioned"] for r in sub]),
                    "selective_no_prop_fluent_desc": boot_prop_ci(selective_t),
                    "mean_word_count": float(np.mean([r["word_count"] for r in sub])),
                }
        summaries[mk] = {"model_key": mk, "display": manifest["display"], "metrics": res}
        print(f"\n=== E9 {mk} ===")
        for view in ("T", "O"):
            print(f"  View {view}:")
            for mname in ("native", "probe_reject", "soft_gated_rank4", "per_token_rank4"):
                m = res[view][mname]
                print(
                    f"    {mname:18s}: prop_attr={100*m['mentions_target_prop_attr']['rate']:5.1f}% | "
                    f"abstain={100*m['abstains_or_hedges']['rate']:5.1f}% | fluent={100*m['fluent']['rate']:5.1f}% | "
                    f"gold={100*m['gold_mentioned']['rate']:5.1f}% | words={m['mean_word_count']:4.1f}"
                )
    write_json(OUT_DIR / "SUMMARY.json", {"experiment": "E9_open_ended", "models": summaries})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["worker", "analyze"])
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    if args.mode == "worker":
        assert args.model
        run_worker(args.model, args.gpu)
    else:
        analyze_all()


if __name__ == "__main__":
    main()
