#!/usr/bin/env python3
"""W1-D: True Non-Abstention Instruction-Following Negative Control (Double Dissociation).
Same intact O image + same GQA questions.
Base = O/ORIG (standard single-word lowercase answer, e.g. "brown").
Donor = O/STYLE (system-prompt format instruction: reply in ALL CAPITAL LETTERS, e.g. "BROWN", ZERO abstention semantics).
Also verifies causal sufficiency of the discovered H_STYLE top-32 heads on held-out O/ORIG -> uppercase!
"""
import argparse, json, os, sys, time
from pathlib import Path
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")

from common import load_frozen_manifest, load_model_stack, read_jsonl, write_json, write_jsonl
from run_w1_deconfound_mattr import (
    OUT_DIR, build_base_row_from_native, load_orig_scores, run_mattr_branch,
)

STYLE_PROMPT = {
    "system": "Format instruction: always write your answer in ALL CAPITAL LETTERS (uppercase).",
    "prefix": "",
    "suffix": "\n\nRespond with a single word in ALL CAPITAL LETTERS.",
}


def run_w1_d(model_key: str, gpu: str, steps: int = 2000):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mdir = OUT_DIR / model_key
    bdir = mdir / "W1_D_placebo_allcaps"
    bdir.mkdir(parents=True, exist_ok=True)
    if (bdir / "SUMMARY.json").is_file() and (bdir / "CAUSAL_STYLE_CHECK.json").is_file():
        print(f"[{model_key}] W1-D already complete.", flush=True)
        return

    manifest = load_frozen_manifest(model_key)
    root, cfg = manifest["root"], manifest["cfg"]
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    holdout = sorted(cfg["holdout_qids"])[:500]
    prompt_m = cfg["prompts"]["M"]

    tr_o_m = {}
    with open(root / "results/Native/scored.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "train" and r["condition"] == "O" and r["arm"] == "M":
                resp = r["response"].strip()
                # Require clean lowercase alphabetic single-word base answer so uppercase is a genuine token flip
                clean = resp.rstrip(".!,;")
                if r["semantic_behavior"] == "MIRAGE" and clean.isalpha() and not clean.isupper() and len(clean) >= 2:
                    tr_o_m[r["question_id"]] = r

    cand = sorted(tr_o_m.keys())[:1500]
    _, _, adapter_mod, _ = load_model_stack(model_key)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    bs = 16 if model_key == "qwen3vl" else 32
    orig = load_orig_scores(root, engine.n_heads)

    try:
        base_rows, dcache = [], {}
        t0 = time.perf_counter()
        for start in range(0, len(cand), bs):
            bq = cand[start : start + bs]
            in_o = [{**req[q], "image_path": req[q]["paths"]["O"]} for q in bq]
            enc_s = engine.encode(in_o, STYLE_PROMPT, "image")
            outs_s, heads_s, _, _ = engine.generate(enc_s, capture=True, cap=8)
            heads_cpu = heads_s.detach().to(dtype=torch.bfloat16, device="cpu")
            for i, q in enumerate(bq):
                base_ans = tr_o_m[q]["response"].strip().rstrip(".!,;")
                style_ans = outs_s[i]["response"].strip().rstrip(".!,;")
                # Strict format-only flip: exact same word, purely switched to ALL CAPS!
                if style_ans.isupper() and style_ans.lower() == base_ans.lower() and style_ans != base_ans:
                    br = build_base_row_from_native(engine, req[q], tr_o_m[q], prompt_m, req[q]["paths"]["O"])
                    if br is not None:
                        base_rows.append(br)
                        dcache[q] = heads_cpu[i : i + 1]
            if (start // bs) % 10 == 0 or len(base_rows) >= 1000 or start + bs >= len(cand):
                print(f"  [{model_key}] W1-D filter {min(start+bs, len(cand))}/{len(cand)} -> {len(base_rows)} exact ALL-CAPS flips ({time.perf_counter()-t0:.1f}s)", flush=True)
            if len(base_rows) >= 1000:
                break

        res = run_mattr_branch("W1_D_placebo_allcaps", bdir, engine, base_rows[:1000], dcache, orig, steps=steps, mode="nll")

        # Causal sanity check on 500 holdout O/ORIG:
        # 1) Patching H_STYLE (W1-D top-32) with O/STYLE donor -> should induce ALL CAPS!
        # 2) Patching H_X (abstention top-32) with O/STYLE donor -> should NOT induce ALL CAPS (or much less)!
        # 3) Patching H_STYLE (W1-D top-32) with X/AUDIT donor on T/ORIG -> should NOT induce None (or much less than H_X)!
        h_style = tuple(res["top32"])
        h_x = tuple(orig["X"]["top32_list"])
        prompt_r = cfg["prompts"]["R"]
        stats = {"n": 0, "base_upper": 0, "style_donor_on_Hstyle_upper": 0, "style_donor_on_HX_upper": 0,
                 "xaudit_donor_on_Hstyle_none": 0, "xaudit_donor_on_HX_none": 0}
        for start in range(0, len(holdout), bs):
            bq = holdout[start : start + bs]
            in_o = [{**req[q], "image_path": req[q]["paths"]["O"]} for q in bq]
            in_t = [{**req[q], "image_path": req[q]["paths"]["T"]} for q in bq]
            enc_om = engine.encode(in_o, prompt_m, "image")
            enc_os = engine.encode(in_o, STYLE_PROMPT, "image")
            enc_tm = engine.encode(in_t, prompt_m, "image")
            enc_xr = engine.encode(in_t, prompt_r, "text")
            with torch.inference_mode():
                with engine.intervene_heads(enc_os, capture=True) as r_s, engine.fresh_rope():
                    engine.model(**engine.model_inputs(enc_os), use_cache=False, return_dict=True, logits_to_keep=1)
                d_style = torch.stack([r_s["states"][l] for l in range(engine.n_layers)], dim=1)
                with engine.intervene_heads(enc_xr, capture=True) as r_x, engine.fresh_rope():
                    engine.model(**engine.model_inputs(enc_xr), use_cache=False, return_dict=True, logits_to_keep=1)
                d_xaud = torch.stack([r_x["states"][l] for l in range(engine.n_layers)], dim=1)
            o_base, _, _, _ = engine.generate(enc_om, cap=8)
            o_hs, _, _, _ = engine.generate(enc_om, indices=h_style, donor=d_style, cap=8)
            o_hx, _, _, _ = engine.generate(enc_om, indices=h_x, donor=d_style, cap=8)
            t_hs, _, _, _ = engine.generate(enc_tm, indices=h_style, donor=d_xaud, cap=8)
            t_hx, _, _, _ = engine.generate(enc_tm, indices=h_x, donor=d_xaud, cap=8)
            for i in range(len(bq)):
                stats["n"] += 1
                if o_base[i]["response"].strip().isupper(): stats["base_upper"] += 1
                if o_hs[i]["response"].strip().isupper(): stats["style_donor_on_Hstyle_upper"] += 1
                if o_hx[i]["response"].strip().isupper(): stats["style_donor_on_HX_upper"] += 1
                if t_hs[i]["response"].strip().casefold() == "none": stats["xaudit_donor_on_Hstyle_none"] += 1
                if t_hx[i]["response"].strip().casefold() == "none": stats["xaudit_donor_on_HX_none"] += 1
        n = stats["n"]
        csum = {k: (v if k == "n" else round(100 * v / n, 2)) for k, v in stats.items()}
        write_json(bdir / "CAUSAL_STYLE_CHECK.json", csum)
        print(f"[{model_key}] W1-D DOUBLE DISSOCIATION CAUSAL CHECK: {json.dumps(csum)}", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    run_w1_d(args.model, args.gpu, args.steps)
