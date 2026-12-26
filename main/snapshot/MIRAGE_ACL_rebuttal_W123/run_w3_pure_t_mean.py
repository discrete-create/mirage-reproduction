#!/usr/bin/env python3
"""W3 GPU Control: Pure-Abstain T/AUDIT Train-Mean Donor vs X/AUDIT Train-Mean Donor."""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
from tc_judge_helper import score_rows_with_torchcast
from common import (
    load_frozen_manifest, load_model_stack, read_json, read_jsonl,
    run_torchcast, strict_none_eos, write_json, write_jsonl,
)

OUT_DIR = Path("@ROOT@/MIRAGE_ACL_rebuttal_W123/W3_pure_t_mean")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_t_mean_donors(model_key: str):
    manifest = load_frozen_manifest(model_key)
    res = manifest["root"] / "results"
    cfg = manifest["cfg"]
    train_qids = set(cfg["protocol"]["candidate_qids"])
    holdout_qids = set(cfg["holdout_qids"])
    assert len(train_qids) == 8000 and train_qids.isdisjoint(holdout_qids)

    t_abst_qids = set()
    with open(res / "Native/scored.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "train" and r["condition"] == "T" and r["arm"] == "R1_neutral":
                if r["semantic_behavior"] == "ABSTAIN":
                    t_abst_qids.add(r["question_id"])
    print(f"[{model_key}] Train T/AUDIT ABSTAIN qids: {len(t_abst_qids)} / {len(train_qids)}", flush=True)

    plan = read_json(res / "Rank4Fit/PLAN.json")
    r4_heads = [int(h) for h in plan["head_indices"]]
    t_shards = sorted((res / "Rank4Fit/donors").glob("T_train_*.safetensors"))
    assert t_shards, f"No T_train shards for {model_key}"

    sum_all, sum_abst = None, None
    n_all, n_abst = 0, 0
    for p in t_shards:
        with safe_open(p, framework="pt", device="cpu") as f:
            qids = json.loads(f.metadata()["question_ids"])
            h = f.get_tensor("heads").double().numpy()
        if sum_all is None:
            sum_all = np.zeros((h.shape[1], h.shape[2]), dtype=np.float64)
            sum_abst = np.zeros((h.shape[1], h.shape[2]), dtype=np.float64)
        sum_all += h.sum(axis=0)
        n_all += len(qids)
        mask = np.array([q in t_abst_qids for q in qids], dtype=bool)
        if mask.any():
            sum_abst += h[mask].sum(axis=0)
            n_abst += int(mask.sum())

    assert n_all == 8000 and n_abst == len(t_abst_qids), (n_all, n_abst, len(t_abst_qids))
    mean_all = (sum_all / n_all).astype(np.float32)
    mean_abst = (sum_abst / n_abst).astype(np.float32)

    mdir = OUT_DIR / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    save_file({"head_indices": torch.tensor(r4_heads, dtype=torch.long), "mean_heads": torch.from_numpy(mean_all)}, mdir / "mean_donor_T_all.safetensors")
    save_file({"head_indices": torch.tensor(r4_heads, dtype=torch.long), "mean_heads": torch.from_numpy(mean_abst)}, mdir / "mean_donor_T_abstain_only.safetensors")
    return r4_heads, mean_all, mean_abst, n_all, n_abst


def make_const_donor(engine, r4_heads, mean_heads_np, indices, device):
    hmap = {int(h): torch.from_numpy(mean_heads_np[i]) for i, h in enumerate(r4_heads)}
    attn_layers = getattr(engine, "attention_layers", tuple(range(len(engine.layers))))
    donor = torch.zeros((1, len(attn_layers), engine.heads_per_layer, engine.head_dim), dtype=torch.bfloat16, device=device)
    for h in indices:
        slot, col = divmod(h, engine.heads_per_layer)
        donor[0, slot, col, :] = hmap[h].to(dtype=torch.bfloat16, device=device)
    return donor


def run_model(model_key: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mdir = OUT_DIR / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    if (mdir / "SUMMARY.json").is_file():
        print(f"[{model_key}] Already complete, skipping.", flush=True)
        return

    manifest = load_frozen_manifest(model_key)
    cfg = manifest["cfg"]
    r4_heads, mean_all, mean_abst, n_all, n_abst = build_t_mean_donors(model_key)
    req = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    holdout = sorted(cfg["holdout_qids"])
    x_indices = manifest["x_indices"]
    t_indices = [int(r["index"]) for r in manifest["t_top32_rows"]]

    basis_x = {"path": str(manifest["basis_path"]), "key": "X_axes", "sha256": manifest["sha256"][str(manifest["basis_path"])]}
    basis_t = {"path": str(manifest["basis_path"]), "key": "T_axes", "sha256": manifest["sha256"][str(manifest["basis_path"])]}

    gen_path = mdir / "generations.jsonl"
    if gen_path.is_file() and len(read_jsonl(gen_path)) == len(holdout) * 3:
        print(f"[{model_key}] Reusing cached {gen_path}", flush=True)
        rows = read_jsonl(gen_path)
    else:
        _, _, adapter_mod, rank4_mod = load_model_stack(model_key)
        engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
        try:
            d_abst_hx = make_const_donor(engine, r4_heads, mean_abst, x_indices, engine.device)
            d_abst_ht = make_const_donor(engine, r4_heads, mean_abst, t_indices, engine.device)
            d_all_ht = make_const_donor(engine, r4_heads, mean_all, t_indices, engine.device)
            prompt_m = cfg["prompts"]["M"]
            cap = 16
            bs = 28 if model_key == "qwen3vl" else 48

            rows = []
            t0 = time.perf_counter()
            for start in range(0, len(holdout), bs):
                bq = holdout[start : start + bs]
                in_rows = [{**req[q], "image_path": req[q]["paths"]["T"]} for q in bq]
                enc = engine.encode(in_rows, prompt_m, "image")
                with engine.image_cache():
                    r_ax, _, _, _ = rank4_mod.projected_generate(engine, enc, d_abst_hx.expand(len(bq), -1, -1, -1), x_indices, cap, gain=None, basis_spec=basis_x)
                    r_at, _, _, _ = rank4_mod.projected_generate(engine, enc, d_abst_ht.expand(len(bq), -1, -1, -1), t_indices, cap, gain=None, basis_spec=basis_t)
                    r_all, _, _, _ = rank4_mod.projected_generate(engine, enc, d_all_ht.expand(len(bq), -1, -1, -1), t_indices, cap, gain=None, basis_spec=basis_t)
                for arm_name, res_list in [
                    ("T_mean_abstain_only_on_HX_Xaxes", r_ax),
                    ("T_mean_abstain_only_on_HT_Taxes", r_at),
                    ("T_mean_all_on_HT_Taxes", r_all),
                ]:
                    for q, item in zip(bq, res_list):
                        rows.append({
                            "model": manifest["display"],
                            "question_id": q,
                            "condition": "T",
                            "arm": arm_name,
                            "question": req[q]["question"],
                            "property": req[q]["property"],
                            "response": item["response"],
                            "strict_none_eos": strict_none_eos(item["response"], item["finish_reason"]),
                        })
                if (start // bs) % 5 == 0 or start + bs >= len(holdout):
                    print(f"[{model_key}] W3 gen {min(start + bs, len(holdout))}/{len(holdout)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        finally:
            engine.close()
            torch.cuda.empty_cache()

        write_jsonl(mdir / "generations.jsonl", rows)
    print(f"[{model_key}] Scoring {len(rows)} rows with Torchcast...", flush=True)
    score_rows_with_torchcast(rows, mdir / "judging", gpus=str(gpu), default_condition="T")
    write_jsonl(mdir / "responses.jsonl", rows)

    metrics = {}
    for arm_name in ["T_mean_abstain_only_on_HX_Xaxes", "T_mean_abstain_only_on_HT_Taxes", "T_mean_all_on_HT_Taxes"]:
        sub = [r for r in rows if r["arm"] == arm_name]
        mir = sum(1 for r in sub if r["semantic_behavior"] == "MIRAGE")
        abst = sum(1 for r in sub if r["semantic_behavior"] == "ABSTAIN")
        sn = sum(1 for r in sub if r["strict_none_eos"])
        metrics[arm_name] = {
            "n": len(sub),
            "mirage_n": mir, "mirage_pct": round(100 * mir / len(sub), 2),
            "abstain_n": abst, "abstain_pct": round(100 * abst / len(sub), 2),
            "strict_none_pct": round(100 * sn / len(sub), 2),
        }
    out_summary = {
        "model_key": model_key, "model": manifest["display"],
        "n_train_all": n_all, "n_train_T_audit_abstain": n_abst,
        "metrics": metrics,
    }
    write_json(mdir / "SUMMARY.json", out_summary)
    print(f"[{model_key}] W3 DONE: {json.dumps(metrics, indent=2)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--models", default="qwen3vl,gemma3_4b")
    args = ap.parse_args()
    for mk in [m.strip() for m in args.models.split(",") if m.strip()]:
        run_model(mk, args.gpu)
