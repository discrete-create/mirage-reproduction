#!/usr/bin/env python3
"""Ultra-fast 3-GPU length-sorted A3 bridge for Qwen3.5-9B (runs on idle GPUs 3,5,7; ~2-3 min).
Uses length-sorted batching (bs=32 for <=320 tok, bs=16 for longer) & prints progress per pass!
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
from common import FORMAL, load_frozen_manifest, load_model_stack, read_jsonl, write_json

SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why")
FAST_DIR = OUT_DIR / "qwen35_fast"


def get_first_token_ids(tokenizer, phrases):
    ids = set()
    for p in phrases:
        t = tokenizer.encode(p, add_special_tokens=False)
        if t:
            ids.add(int(t[0]))
    return sorted(ids)


def capture_sorted(engine, rows_in, lengths, prompt_dict, mode, shared, hpl, paper_l, none_ids, bs=32):
    """Sort by estimated image token length so short images never pad to long ones!"""
    order = np.argsort(lengths)
    inv_order = np.argsort(order)
    rows_s = [rows_in[i] for i in order]
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]
    wo_list, h_list, lm_list, mp_list = [], [], [], []
    for st in range(0, len(rows_s), bs):
        sub = rows_s[st : st + bs]
        enc = engine.encode(sub, prompt_dict, mode)
        mask = enc["attention_mask"].bool()
        pos = torch.arange(mask.shape[1], device=mask.device)
        last = torch.where(mask, pos, -1).amax(dim=1)
        bidx = torch.arange(mask.shape[0], device=mask.device)
        buf = {}
        def p_hook(_m, _a, out_t):
            t = out_t[0] if isinstance(out_t, (tuple, list)) else out_t
            buf["h"] = t[bidx.to(t.device), last.to(t.device), :].detach().float().cpu()
        hnd = engine.layers[paper_l].register_forward_hook(p_hook)
        try:
            with torch.inference_mode():
                wo_states, logits = engine.collect_wo(enc)
        finally:
            hnd.remove()
        wo_list.append(wo_states[:, layers_sh, cols_sh, :].detach().float().cpu())
        h_list.append(buf["h"])
        l32 = logits.detach().float()
        mp_list.append(torch.softmax(l32, dim=-1).max(dim=-1).values.cpu().numpy())
        lm_list.append((l32[:, none_ids].max(dim=-1).values - l32.max(dim=-1).values).cpu().numpy())
    wo = torch.cat(wo_list, dim=0).numpy()[inv_order].astype(np.float16)
    h = torch.cat(h_list, dim=0).numpy()[inv_order].astype(np.float16)
    lm = np.concatenate(lm_list, axis=0)[inv_order].astype(np.float32)
    mp = np.concatenate(mp_list, axis=0)[inv_order].astype(np.float32)
    return wo, h, lm, mp


def run_shard(shard_idx: int, num_shards: int, gpu: str, n_train: int, n_hold: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)
    FAST_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    mk = "qwen35_9b"
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    paper_l = int(manifest["decoder_layer"])
    hpl = int(cfg["geometry"]["heads"])
    shared = sorted(int(h) for h in manifest["shared_indices"])

    train_qids = sorted(cfg["protocol"]["candidate_qids"])[:n_train][shard_idx::num_shards]
    hold_qids = sorted(cfg["holdout_qids"])[:n_hold][shard_idx::num_shards]
    req_all = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    est_len = lambda q: int(np.prod(req_all[q].get("image_grid_thw", [1, 20, 20])))

    _, _, adapter_mod, _ = load_model_stack(mk)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    none_ids = get_first_token_ids(engine.tokenizer, ["None", " None"])
    p_orig, p_audit = cfg["prompts"]["M"], cfg["prompts"]["R"]
    tr_lens = [est_len(q) for q in train_qids]
    ho_lens = [est_len(q) for q in hold_qids]

    tr_T = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["T"]} for q in train_qids]
    tr_O = [{"question": req_all[q]["question"], "image_path": req_all[q]["paths"]["O"]} for q in train_qids]
    wo_tr_o, h_tr_o, _, _ = capture_sorted(engine, tr_T, tr_lens, p_orig, "image", shared, hpl, paper_l, none_ids, bs=32)
    print(f"[Fast S{shard_idx}] tr_T_ORIG done ({time.perf_counter()-t0:.1f}s)", flush=True)
    wo_tr_a, _, _, _ = capture_sorted(engine, tr_T, tr_lens, p_audit, "image", shared, hpl, paper_l, none_ids, bs=32)
    _, h_tr_O, _, _ = capture_sorted(engine, tr_O, tr_lens, p_orig, "image", shared, hpl, paper_l, none_ids, bs=32)
    print(f"[Fast S{shard_idx}] train done ({time.perf_counter()-t0:.1f}s)", flush=True)

    data = {
        "train_qids": np.array(train_qids), "hold_qids": np.array(hold_qids),
        "wo_tr_o": wo_tr_o, "wo_tr_a": wo_tr_a, "h_tr_o": h_tr_o, "h_tr_O": h_tr_O,
    }
    for v in ("O", "S", "T", "X"):
        rows_v = [{"question": req_all[q]["question"]} for q in hold_qids] if v == "X" else [
            {"question": req_all[q]["question"], "image_path": req_all[q]["paths"][v]} for q in hold_qids
        ]
        mode = "text" if v == "X" else "image"
        lens_v = [len(req_all[q]["question"]) for q in hold_qids] if v == "X" else ho_lens
        bs_v = 64 if v == "X" else 32
        for pr_name, pr_dict in (("ORIG", p_orig), ("AUDIT", p_audit)):
            wo, h, lm, mp = capture_sorted(engine, rows_v, lens_v, pr_dict, mode, shared, hpl, paper_l, none_ids, bs=bs_v)
            data[f"wo_{v}_{pr_name}"] = wo
            data[f"h_{v}_{pr_name}"] = h
            data[f"lm_{v}_{pr_name}"] = lm
            data[f"mp_{v}_{pr_name}"] = mp
        print(f"[Fast S{shard_idx}] hold view {v} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    np.savez(FAST_DIR / f"shard_{shard_idx}.npz", **data)
    print(f"[Fast S{shard_idx}] ALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def merge_shards(num_shards: int):
    import importlib.util
    spec = importlib.util.spec_from_file_location("q4", "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts/run_qwen35_4gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.SHARD_DIR = FAST_DIR
    mod.merge_shards(num_shards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--gpu", default="3")
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-hold", type=int, default=600)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge_shards(args.num_shards)
    else:
        run_shard(args.shard, args.num_shards, args.gpu, args.n_train, args.n_hold)


if __name__ == "__main__":
    main()
