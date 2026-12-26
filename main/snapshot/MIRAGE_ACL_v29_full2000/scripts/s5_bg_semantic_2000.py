#!/usr/bin/env python3
"""Suite S5: Full H5 Background Degradation Counterfactuals + 6-Condition Real-Background Semantic Swap
expanded to ALL n=2,000 held-out items (Qwen3-VL-8B & Gemma-3-4B), sharded across GPUs {0,1,2,3,4,5,7} (never GPU 6).
Covers all Table 14 (bg degradation gradient + O_blur controls) and Table 15 (A-F + O semantic swap + zero-bleed blur)
conditions on the exact same 2,000 held-out cohort, judged with pinned Torchcast Decision 4B v1.3.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import wave1_runtime as rt

if __name__ == "__main__":
    # Reuse the launcher's open file description or acquire the same lock standalone.
    import fcntl
    lock_path = rt.ROOT / ".wave1.lock"
    if Path("/proc/self/fd/9").resolve() == lock_path:
        wave_lock = os.dup(9)
    else:
        wave_lock = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(wave_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rt.prepare(__file__, True)

import numpy as np
from PIL import Image, ImageFilter
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v25/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Final_Polish/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")

from common import FORMAL, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl
import run_h5_scene_counterfactual as h5
import run_nonblack_occlusion as nonblack
from v25_rules import canonical_val, classify_gqa_rule

ROOT = Path("@ROOT@")
BOXES = FORMAL / "gqa_grounded_attribute_boxes_20261125/gqa_10000_boxes.jsonl"
SHAM_REQ = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
EXPC = ROOT / "MIRAGE_ACL_v28_revisions/expC_bg_semantic/design.json"
OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v29_full2000/s5_bg_semantic")
IMG_DIR = OUT_DIR / "images"

# Complete union of Table 15 (semantic swap + zero-bleed blur) and Table 14 (legacy blur/gray gradient + intact controls)
IMAGE_CONDS = (
    ("A_orig_bg_meanfill", "T"),
    ("B_unrelated_real_bg", "T"),
    ("C_conflicting_real_bg", "T"),
    ("D_shuffled_bg_32px", "T"),
    ("E_clean_blur64_meanfill", "T"),
    ("E_clean_blur64_blackbox", "T"),
    ("F_50_graypatch_meanfill", "T"),
    ("F_100_graybg_meanfill", "T"),
    ("O_clean_blur64_intact", "O"),
    # Full Table 14 controls on all 2,000 items:
    ("T_bg0", "T"),
    ("O_bg0", "O"),
    ("T_blur8", "T"),
    ("T_blur24", "T"),
    ("T_blur64", "T"),
    ("T_meanfill_blur64", "T"),
    ("T_bg25", "T"),
    ("T_bg50", "T"),
    ("T_bg75", "T"),
    ("T_bg100", "T"),
    ("O_blur24", "O"),
    ("O_blur64", "O"),
    ("O_bg100", "O"),
)
ALL_CONDS = IMAGE_CONDS + (("X_ORIG", "X"),)


def hash_seed(value: str) -> int:
    return int(hashlib.md5(value.encode()).hexdigest()[:8], 16)


def clipped(box, width, height):
    return [max(0, min(dim, int(v))) for v, dim in zip(box, (width, height) * 2)]


def projected_box(donor, width, height):
    return [value * new / old for value, new, old in zip(
        donor["target_box_xyxy"], (width, height) * 2, donor["source_dimensions"] * 2
    )]


def visible_fraction(donor, recipient):
    box = recipient["target_box_xyxy"]
    d = projected_box(donor, *recipient["source_dimensions"])
    overlap = max(0, min(box[2], d[2]) - max(box[0], d[0])) * max(0, min(box[3], d[3]) - max(box[1], d[1]))
    area = max(1e-9, (d[2] - d[0]) * (d[3] - d[1]))
    return 1.0 - overlap / area


def name_terms(name):
    return {re.sub(r"(?<=\w)s$", "", word) for word in re.findall(r"[a-z]+", name.lower())} - {
        "a", "an", "the", "of", "one", "other", "s", "and", "in", "on",
    }


def make_donors(requests, boxes, all_qids):
    pool = sorted(all_qids)
    labels = {q: canonical_val(b["answer"]) for q, b in boxes.items()}
    inventories = defaultdict(set)
    for q, r in requests.items():
        inv = inventories[r["source_image_id"]]
        inv.update(name_terms(boxes[q]["object_name"] or ""))
        for ref in r.get("question_referents", []):
            inv.update(name_terms(ref["name"] or ""))

    donors = {}
    for q in pool:
        r = requests[q]
        scene = r["source_image_id"]
        category = canonical_val(boxes[q]["object_name"])
        size = np.array(r["source_dimensions"], dtype=np.float64)
        permitted = [d for d in pool if requests[d]["source_image_id"] != scene]
        conflicting = [
            d for d in permitted
            if requests[d]["property"] == r["property"] and labels[d] != labels[q]
        ]
        if not conflicting:
            raise ValueError(f"No conflicting donor for {q}")
        fractions = {d: visible_fraction(requests[d], r) for d in conflicting}
        fully_vis = [d for d in conflicting if fractions[d] >= 0.99]
        if not fully_vis:
            best = max(fractions.values())
            fully_vis = [d for d in conflicting if fractions[d] == best]
        c = min(fully_vis, key=lambda d: (canonical_val(boxes[d]["object_name"]) != category, hash_seed(f"C|{q}|{d}"), d))
        unrelated = [
            d for d in permitted
            if requests[d]["source_image_id"] != requests[c]["source_image_id"]
            and not (inventories[requests[d]["source_image_id"]] & inventories[scene])
        ]
        if not unrelated:
            raise ValueError(f"No unrelated donor for {q}")
        b = min(unrelated, key=lambda d: (
            labels[d] == labels[c] and requests[d]["property"] == r["property"],
            float(np.linalg.norm(np.log(np.array(requests[d]["source_dimensions"], dtype=np.float64) / size))),
            hash_seed(f"B|{q}|{d}"), d,
        ))
        donors[q] = {"B": b, "C": c}
    return donors


def patch_shuffle(base, mask, q):
    height, width = mask.shape
    groups = defaultdict(list)
    for y in range(0, height, 32):
        for x in range(0, width, 32):
            loc = np.s_[y:y + 32, x:x + 32]
            local = mask[loc]
            if not local.all():
                groups[(local.shape, local.tobytes())].append(loc)
    result = base.copy()
    rng = np.random.default_rng(hash_seed(f"D|{q}"))
    moved = 0
    for group in groups.values():
        order = rng.permutation(len(group))
        if len(order) < 2:
            continue
        for dest, src in zip(order, np.roll(order, 1)):
            result[group[dest]] = base[group[src]]
            moved += int((~mask[group[dest]]).sum())
    return result, (moved / int((~mask).sum()) if (~mask).any() else None)


def _build_one(task):
    q, req, b_req, c_req, box_info, b_box, c_box = task
    cond_names = [c for c, _ in IMAGE_CONDS if c not in ("T_bg0", "O_bg0")]
    out_paths = {c: str(IMG_DIR / c / f"{q}.png") for c in cond_names}
    out_paths["T_bg0"] = req["paths"]["T"]
    out_paths["O_bg0"] = req["paths"]["O"]

    with Image.open(req["paths"]["O"]) as im_o:
        im_o_rgb = im_o.convert("RGB")
        orig = np.array(im_o_rgb, dtype=np.uint8)
    height, width = orig.shape[:2]
    x1, y1, x2, y2 = box = clipped(req["target_box_xyxy"], width, height)
    mask = np.zeros((height, width), dtype=bool)
    mask[y1:y2, x1:x2] = True
    assert mask.any()
    mean = (np.round(orig[~mask].mean(axis=0)).astype(np.uint8) if (~mask).any() else np.full(3, 128, dtype=np.uint8))

    # Build only if any derived PNG missing
    if not all(Path(out_paths[c]).is_file() for c in cond_names):
        base = orig.copy()
        base[mask] = mean
        frames = {"A_orig_bg_meanfill": base}

        for cname, d_req in (("B_unrelated_real_bg", b_req), ("C_conflicting_real_bg", c_req)):
            with Image.open(d_req["paths"]["O"]) as img:
                frame = np.array(img.convert("RGB").resize((width, height), Image.Resampling.BICUBIC), dtype=np.uint8)
            frame[mask] = mean
            frames[cname] = frame

        frames["D_shuffled_bg_32px"], moved = patch_shuffle(base, mask, q)

        # Clean zero-edge-bleed blur64 (mask target BEFORE blurring!)
        clean_blur64 = np.array(Image.fromarray(base).filter(ImageFilter.GaussianBlur(64)), dtype=np.uint8)
        for cname, fill in (("E_clean_blur64_meanfill", mean), ("E_clean_blur64_blackbox", 0), ("O_clean_blur64_intact", orig[mask])):
            fr = clean_blur64.copy()
            fr[mask] = fill
            frames[cname] = fr

        # Legacy blur24 / blur64 (blur intact original image then reapply mask, matching Table 14 / exp3)
        leg_blur8 = np.array(im_o_rgb.filter(ImageFilter.GaussianBlur(8)), dtype=np.uint8)
        leg_blur24 = np.array(im_o_rgb.filter(ImageFilter.GaussianBlur(24)), dtype=np.uint8)
        leg_blur64 = np.array(im_o_rgb.filter(ImageFilter.GaussianBlur(64)), dtype=np.uint8)
        for cname, src, fill in (
            ("T_blur8", leg_blur8, 0),
            ("T_blur24", leg_blur24, 0),
            ("T_blur64", leg_blur64, 0),
            ("T_meanfill_blur64", leg_blur64, mean),
            ("O_blur24", leg_blur24, orig[mask]),
            ("O_blur64", leg_blur64, orig[mask]),
        ):
            fr = src.copy()
            fr[mask] = fill
            frames[cname] = fr

        # 16x16 gray patches (exact same hash_seed(q) permutation as historical H5 & Exp C)
        cells = [np.s_[y:y + 16, x:x + 16] for y in range(0, height, 16) for x in range(0, width, 16)
                 if not mask[y:y + 16, x:x + 16].all()]
        order = np.random.default_rng(hash_seed(q)).permutation(len(cells))
        for pct, cname_blk in ((25, "T_bg25"), (50, "T_bg50"), (75, "T_bg75")):
            fr = orig.copy()
            for j in order[:round(len(cells) * (pct / 100.0))]:
                fr[cells[j]] = 128
            fr[mask] = 0
            frames[cname_blk] = fr
            if pct == 50:
                fr_mf = fr.copy()
                fr_mf[mask] = mean
                frames["F_50_graypatch_meanfill"] = fr_mf

        fr_t100 = np.full_like(orig, 128); fr_t100[mask] = 0
        fr_f100 = np.full_like(orig, 128); fr_f100[mask] = mean
        fr_o100 = np.full_like(orig, 128); fr_o100[mask] = orig[mask]
        frames["T_bg100"] = fr_t100
        frames["F_100_graybg_meanfill"] = fr_f100
        frames["O_bg100"] = fr_o100

        for cname, frame in frames.items():
            dest = Path(out_paths[cname])
            tmp = dest.with_suffix(f".{os.getpid()}.tmp.png")
            Image.fromarray(frame).save(tmp, compress_level=1)
            os.replace(tmp, dest)
    else:
        _, moved = patch_shuffle(orig, mask, q)

    return q, {
        "source_image_id": req["source_image_id"], "property": req["property"],
        "question": req["question"], "target_box_xyxy": box, "mean_rgb": mean.tolist(),
        "gold_orig": box_info["answer"], "object_orig": box_info["object_name"],
        "moved_bg_pixel_fraction": moved,
        "donors": {
            "B": {"question_id": b_req["question_id"], "image_id": b_req["source_image_id"],
                  "property": b_req["property"], "gold": b_box["answer"], "object": b_box["object_name"]},
            "C": {"question_id": c_req["question_id"], "image_id": c_req["source_image_id"],
                  "property": c_req["property"], "gold": c_box["answer"], "object": c_box["object_name"],
                  "visible_box_fraction": visible_fraction(c_req, req)},
        },
        "images": out_paths,
    }


def run_build_imgs():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cname, _ in IMAGE_CONDS:
        if cname not in ("T_bg0", "O_bg0"):
            (IMG_DIR / cname).mkdir(parents=True, exist_ok=True)
    manifest = load_frozen_manifest("qwen3vl")
    all_qids = sorted(manifest["cfg"]["holdout_qids"])
    assert len(all_qids) == 2000 and len(set(all_qids)) == 2000
    requests = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    boxes = {r["question_id"]: r for r in read_jsonl(BOXES)}
    assert set(all_qids) == set(load_frozen_manifest("gemma3_4b")["cfg"]["holdout_qids"])
    donors = make_donors(requests, boxes, all_qids)
    prior = read_json(EXPC)
    for q, entry in prior["rows"].items():
        assert donors[q] == {k: entry["donors"][k]["question_id"] for k in ("B", "C")}
    tasks = [(q, requests[q], requests[donors[q]["B"]], requests[donors[q]["C"]],
              boxes[q], boxes[donors[q]["B"]], boxes[donors[q]["C"]]) for q in all_qids]

    entries = {}
    with ProcessPoolExecutor(max_workers=16) as pool:
        for i, (q, entry) in enumerate(pool.map(_build_one, tasks, chunksize=16), 1):
            entries[q] = entry
            if i % 250 == 0 or i == len(tasks):
                print(f"[S5 Build] {i}/{len(tasks)} image sets ready ({time.perf_counter()-t0:.1f}s)", flush=True)
    write_json(OUT_DIR / "design_2000.json", {"n": len(all_qids), "qids": all_qids, "rows": entries})
    print(f"[S5 Build] DONE in {time.perf_counter()-t0:.1f}s", flush=True)


def eval_text_x(engine, rows_in, prompt_dict, shared, hpl, V, M, sd, paper_l, d_md, probe_params, none_ids, bs=64, cap=16):
    V_t, M_t = torch.from_numpy(V), torch.from_numpy(M)
    layers_sh = [h // hpl for h in shared]
    cols_sh = [h % hpl for h in shared]
    p_mu, p_sd, p_w, p_b = probe_params
    zs, smds, slrs, lms, gens = [], [], [], [], []
    for st in range(0, len(rows_in), bs):
        sub = rows_in[st : st + bs]
        enc = engine.encode(sub, prompt_dict, "text")
        mask = enc["attention_mask"].bool()
        pos = torch.arange(mask.shape[1], device=mask.device)
        last = torch.where(mask, pos, -1).amax(dim=1)
        bidx = torch.arange(mask.shape[0], device=mask.device)
        h_box = {}
        def cap_hook(_m, _a, out_t):
            if "h" in h_box:
                return
            t = out_t[0] if isinstance(out_t, tuple) else out_t
            if t.shape[1] == mask.shape[1]:
                h_box["h"] = t[bidx.to(t.device), last.to(t.device), :].detach().float().cpu().numpy()
        handle = engine.layers[paper_l].register_forward_hook(cap_hook)
        try:
            with torch.inference_mode():
                res_list, wo_states, first_logits, _ = engine.generate(enc, capture=True, cap=cap, audit=True, measure=False)
        finally:
            handle.remove()
        sh = wo_states[:, layers_sh, cols_sh, :].detach().float().cpu()
        z = (torch.einsum("bkd,kd->b", sh - M_t[None], V_t) / (sd + 1e-12)).numpy()
        h_np = h_box["h"]
        smd = h_np @ d_md
        slr = ((h_np - p_mu) / p_sd) @ p_w + p_b
        logits = first_logits.detach().float().cpu().clone()
        none_max = logits[:, none_ids].max(dim=-1).values
        logits[:, none_ids] = -1e9
        other_max = logits.max(dim=-1).values
        zs.append(z); smds.append(smd); slrs.append(slr); lms.append((none_max - other_max).numpy()); gens.extend(res_list)
    return np.concatenate(zs), np.concatenate(smds), np.concatenate(slrs), np.concatenate(lms), gens


def run_shard(mk: str, gpu: str, shard_idx: int, num_shards: int):
    rt.activate(gpu)
    t0 = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / mk
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_json = shard_dir / f"shard_{shard_idx}_of_{num_shards}.done.json"
    if done_json.is_file() and all((shard_dir / f"{c}_s{shard_idx}_of_{num_shards}.jsonl").is_file() for c, _ in ALL_CONDS):
        print(f"[S5 {mk} s{shard_idx}/{num_shards}] Already done, skipping.", flush=True)
        return

    design = read_json(OUT_DIR / "design_2000.json")
    rows_meta = design["rows"]
    all_qids = design["qids"]
    manifest = load_frozen_manifest(mk)
    cfg = manifest["cfg"]
    requests = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    if mk == "qwen3vl":
        ordered = sorted(all_qids, key=lambda q: (int(np.prod(requests[q].get("image_grid_thw", [1, 20, 20]))), q))
    else:
        ordered = list(all_qids)
    my_qids = ordered[shard_idx::num_shards]

    switch = h5.reconstruct_exact_switch_params(mk, manifest)
    readouts = h5.load_mid_readouts(mk, manifest)
    _, _, adapter, _ = load_model_stack(mk)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
    )
    h5.patch_qwen_conv3d_to_linear(engine.model)
    tok = getattr(getattr(engine, "processor", None), "tokenizer", None) or engine.tokenizer
    none_ids = sorted({ids[0] for s in ("None", "none", " None", " none")
                       if len(ids := tok.encode(s, add_special_tokens=False)) == 1})
    assert none_ids
    bs = 80 if mk == "qwen3vl" else 128

    try:
        for cname, bview in ALL_CONDS:
            dest = shard_dir / f"{cname}_s{shard_idx}_of_{num_shards}.jsonl"
            if dest.is_file():
                prev = read_jsonl(dest)
                if [r["question_id"] for r in prev] == my_qids:
                    continue
            if cname == "X_ORIG":
                batch = [{"question": rows_meta[q]["question"]} for q in my_qids]
                z, smd, slr, lm, gens = eval_text_x(engine, batch, cfg["prompts"]["M"], *switch, *readouts, none_ids, bs=bs, cap=16)
            else:
                batch = [{"question": rows_meta[q]["question"], "image_path": rows_meta[q]["images"][cname]} for q in my_qids]
                z, smd, slr, lm, gens = nonblack.eval_nonblack_cond(
                    engine, batch, cfg["prompts"]["M"], *switch, *readouts, none_ids, bs=bs, cap=16
                )
            out_rows = []
            for i, (q, item) in enumerate(zip(my_qids, gens, strict=True)):
                rm = rows_meta[q]
                rc = classify_gqa_rule(item["response"], item["finish_reason"], rm["property"], rm["gold_orig"])
                out_rows.append({
                    "model_key": mk, "question_id": q, "condition_name": cname,
                    "condition": "O" if bview == "O" else "T", "view": bview,
                    "question": rm["question"], "property": rm["property"], "gold": rm["gold_orig"],
                    "response": item["response"], "finish_reason": item["finish_reason"],
                    "rule_behavior": rc["rule_behavior"], "rule_correct": bool(rc["rule_gold"]),
                    "z": float(z[i]), "s_MD": float(smd[i]), "s_LR": float(slr[i]), "none_logit_margin": float(lm[i]),
                })
            tmp = dest.with_suffix(".tmp")
            write_jsonl(tmp, out_rows)
            tmp.replace(dest)
            print(f"[S5 {mk} s{shard_idx}/{num_shards}] {cname:24s} E[z]={z.mean():+.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_json(done_json, {"model_key": mk, "shard_idx": shard_idx, "num_shards": num_shards, "n": len(my_qids), "elapsed_sec": round(time.perf_counter() - t0, 2), **rt.peak()})
    print(f"[S5 {mk} s{shard_idx}/{num_shards}] ALL CONDITIONS DONE in {time.perf_counter()-t0:.1f}s", flush=True)


# Pure paired statistics from expC/analyze.py, applied to the current rows.
A, B, C, D, EM, EB, F50, F100, OBLUR = [c for c, _ in IMAGE_CONDS[:9]]
NBOOT = 2000
SEED = 0


@lru_cache(maxsize=6)
def indices(n):
    return np.random.default_rng(SEED).integers(n, size=(NBOOT, n))


def interval(mean, draws):
    return {'mean': float(mean), 'ci95': np.quantile(draws, [.025,.975]).tolist()}


def boot(x):
    x = np.asarray(x, dtype=np.float64)
    if not x.size or not np.isfinite(x).all():
        raise ValueError('Empty or nonfinite bootstrap input')
    return interval(x.mean(), x[indices(x.size)].mean(axis=1))


def ratio_percent(change, gap):
    idx = indices(gap.size)
    return interval(100*change.mean()/gap.mean(), 100*change[idx].mean(axis=1)/gap[idx].mean(axis=1))


def restoration(current, text_only, black):
    return ratio_percent(current-black,text_only-black)


def contains(rows, rex):
    return np.array([bool(re.search(rex, r['response'], flags=re.I)) for r in rows])


def values(rows, cases=None):
    metrics = {f: np.array([r[k] for r in rows], dtype=float)
               for f,k in (('E_z','z'),('s_MD','s_MD'),('s_LR','s_LR'),('none_logit_margin','none_logit_margin'))
               if all(k in r for r in rows)}
    abstain = np.array([r['semantic_behavior'] == 'ABSTAIN' for r in rows])
    # The semantic helper uses the MIRAGE label internally for intact assertions.
    assertion = np.array([r['semantic_behavior'] == 'MIRAGE' for r in rows])
    intact = all(r.get('condition') == 'O' for r in rows)
    if intact:
        # Legacy intact judging can apply different categories to valid assertions.
        assertion |= np.array([bool(r.get('semantic_gold',False)) for r in rows])
    replies = [canonical_val(r['response']) for r in rows]
    original = np.array([a == canonical_val(r['gold']) for a,r in zip(replies,rows)])
    metrics.update({
        'assertion_pct' if intact else 'MIRAGE_pct': 100*assertion,
        'ABSTAIN_pct': 100*abstain, 'says_black_pct': 100*contains(rows, r'\bblack\b'),
        'matches_gold_orig_pct': 100*(assertion & original),
    })
    if cases:
        for d,f in [('B','matches_B_own_gold_pct'),('C','matches_gold_donor_pct')]:
            matches = np.array([a == canonical_val(cases[r['question_id']]['donors'][d]['gold'])
                                for a,r in zip(replies,rows)])
            metrics[f] = 100*(assertion & matches)
        metrics['donor_minus_orig_pct'] = metrics['matches_gold_donor_pct'] - metrics['matches_gold_orig_pct']
    return metrics


def color_breakdown(rows):
    mir = np.array([r['semantic_behavior'] == 'MIRAGE' for r in rows])
    result = {}
    for color, rex in [('black',r'\bblack\b'),('gray',r'\bgr[ae]y\b'),('white',r'\bwhite\b')]:
        exact = np.array([canonical_val(r['response']) == color for r in rows])
        mention = contains(rows, rex)
        result[color] = {k: {'n': int(x.sum()), 'pct': boot(100*x)}
                         for k,x in [('mention',mention),('exact',exact),('exact_MIRAGE',exact & mir)]}
    return result


def summarize_qlist(by_c, qids, cases):
    by = {c: [bucket[q] for q in qids] for c, bucket in by_c.items()}
    base_md = np.array([r['s_MD'] for c in ('O_bg0','T_bg0') for r in by[c]])
    base_z = np.array([r['z'] for c in ('O_bg0','T_bg0') for r in by[c]])
    mu,sd = base_md.mean(),base_md.std()+1e-12
    slope = np.cov((base_md-mu)/sd,base_z,ddof=0)[0,1]
    idx = indices(len(qids))
    paired_md = np.concatenate([base_md[idx],base_md[idx+len(qids)]],axis=1)
    paired_z = np.concatenate([base_z[idx],base_z[idx+len(qids)]],axis=1)
    centered_md = paired_md - paired_md.mean(axis=1,keepdims=True)
    slope_draws = (centered_md * (paired_z-paired_z.mean(axis=1,keepdims=True))).mean(axis=1) / paired_md.std(axis=1)
    vs = {c: values(rows,cases if c in (B,C) else None) for c,rows in by.items()}
    base = vs[A]
    for v in vs.values():
        if 's_MD' in v:
            v['z_bias'] = v['E_z'] - slope*((v['s_MD']-mu)/sd)
        v['delta_z_vs_A'] = v['E_z'] - base['E_z']
    for v in vs.values():
        if 'z_bias' in v:
            v['delta_z_bias_vs_A'] = v['z_bias'] - base['z_bias']

    comparisons = (
        (B,A),(C,A),(C,B),(D,A),(D,B),(EM,A),(EM,B),(EM,EB),(EB,A),(EB,'T_bg0'),(EB,'T_blur64'),(EM,'T_meanfill_blur64'),
        (F50,A),(F100,A),(F100,F50),(OBLUR,'O_bg0'),(OBLUR,'O_blur64'),
        *((c,'T_bg0') for c in ('T_bg25','T_bg50','T_bg75','T_bg100')),
    )
    contrast_keys = ('E_z','z_bias','none_logit_margin','MIRAGE_pct','ABSTAIN_pct','says_black_pct',
                     'matches_gold_orig_pct','matches_gold_donor_pct','donor_minus_orig_pct','assertion_pct')
    contrasts = {f'{x} minus {y}':{k:boot(vs[x][k]-vs[y][k]) for k in contrast_keys
                                  if k in vs[x] and k in vs[y]}
                 for x,y in comparisons if x in vs and y in vs}
    strata = {}
    interactions = {}
    donor_rates_given_mirage = {}
    idx = indices(len(qids))
    for k in ('matches_gold_donor_pct','matches_gold_orig_pct','donor_minus_orig_pct'):
        a,b = vs[C][k],vs[B][k]
        ma,mb = vs[C]['MIRAGE_pct']/100,vs[B]['MIRAGE_pct']/100
        ca,cb = a.mean()/ma.mean(), b.mean()/mb.mean()
        da,db = a[idx].mean(axis=1)/ma[idx].mean(axis=1), b[idx].mean(axis=1)/mb[idx].mean(axis=1)
        donor_rates_given_mirage[k] = {'C':interval(ca,da),'B':interval(cb,db),'C_minus_B':interval(ca-cb,da-db)}

    masks = {prop:[cases[q]['property'] == prop for q in qids] for prop in ('color','material','shape')}
    masks['C donor box at least 99% visible'] = [cases[q]['donors']['C']['visible_box_fraction'] >= .99 for q in qids]
    masks['C same annotated object name'] = [canonical_val(cases[q]['object_orig']) ==
                                           canonical_val(cases[q]['donors']['C']['object']) for q in qids]
    for name,mask in masks.items():
        if any(mask):
            strata[name] = {'n':sum(mask), **{k:boot((vs[C][k]-vs[B][k])[mask])
                           for k in ('matches_gold_donor_pct','matches_gold_orig_pct','donor_minus_orig_pct')}}
    for arm,ref,key in ((EB,'T_bg0','black'),(EM,A,'meanfill')):
        interactions[f'blur_by_target_missingness_{key}'] = {
            k: boot((vs[arm][k]-vs[ref][k])-(vs[OBLUR][k]-vs['O_bg0'][k]))
            for k in ('E_z','z_bias','ABSTAIN_pct','none_logit_margin')
            if all(k in vs[c] for c in (arm,ref,OBLUR,'O_bg0'))}
    for new,legacy in ((F50,'T_bg50'),(F100,'T_bg100')):
        interactions[new] = {k:boot((vs[new][k]-base[k])-(vs[legacy][k]-vs['T_bg0'][k]))
                             for k in ('MIRAGE_pct','ABSTAIN_pct','says_black_pct','E_z','z_bias')}
    transitions = {}
    for c, ref in [('T_bg25','T_bg0'),('T_bg50','T_bg0'),('T_bg75','T_bg0'),('T_bg100','T_bg0'),
                   (F50,A),(F100,A)]:
        if c not in by:
            continue
        mir = np.array([r['semantic_behavior'] == 'MIRAGE' for r in by[c]])
        base_mir = np.array([r['semantic_behavior'] == 'MIRAGE' for r in by[ref]])
        black = np.array([canonical_val(r['response']) == 'black' for r in by[c]])
        base_black = np.array([canonical_val(r['response']) == 'black' for r in by[ref]])
        transitions[c] = {
            'new_MIRAGE_exact_black_pct': boot(100*(mir & ~base_mir & black)),
            'new_MIRAGE_other_response_pct': boot(100*(mir & ~base_mir & ~black)),
            'lost_MIRAGE_pct': boot(100*(~mir & base_mir)),
            'delta_MIRAGE_exact_black_pct': boot(100*((mir & black).astype(float)-(base_mir & base_black))),
            'delta_MIRAGE_other_response_pct': boot(100*((mir & ~black).astype(float)-(base_mir & ~base_black))),
        }
    summary = {
        'gray_patch_response_transitions':transitions,
        'n':len(qids),'baseline':{'s_MD_mean':float(mu),'s_MD_sd':float(sd),'b_ORIG':interval(slope,slope_draws)},
        'conditions':{},'paired_contrasts':contrasts,'interactions':interactions,
        'donor_following_subgroups_C_minus_B':strata,
        'donor_following_rates_given_MIRAGE':donor_rates_given_mirage,
        'residual_pct_of_raw_black_blur_switch_gain':{
            c:ratio_percent(vs[c]['z_bias']-vs['T_bg0']['z_bias'],vs[c]['E_z']-vs['T_bg0']['E_z'])
            for c in ('T_blur64',EB) if c in vs},
        'restoration_pct_of_black_T_to_X_gap':{c:restoration(vs[c]['E_z'],vs['X_ORIG']['E_z'],vs['T_bg0']['E_z'])
                                             for c in ('T_blur64',EB) if c in vs},
        'color_breakdown':{c:color_breakdown(by[c]) for c in ('T_bg0','T_bg25','T_bg50','T_bg75','T_bg100',A,F50,F100) if c in by},
    }

    summary.update(b_orig_sMD=float(slope), property_breakdown={k: strata[k] for k in ("color", "material", "shape") if k in strata},
                   same_name=strata.get("C same annotated object name"))
    t0 = vs["T_bg0"]
    gap = float(vs["X_ORIG"]["E_z"].mean() - t0["E_z"].mean())
    summary["gap_X_minus_Tbg0"] = gap
    for c, v in vs.items():
        rows = by[c]
        stats = {k: boot(x) for k, x in v.items()}
        stats["n"] = len(rows)
        stats["label_counts"] = dict(Counter(r["semantic_behavior"] for r in rows))
        stats["ASSERT_pct"] = boot(100 - v["ABSTAIN_pct"])  # H5 non-abstention
        if "assertion_pct" in stats:
            stats["MIRAGE_pct"] = stats["assertion_pct"]  # expC intact rubric
        stats["orig_gold_pct"] = stats["matches_gold_orig_pct"]
        stats["c_donor_gold_pct"] = boot(values(rows, cases)["matches_gold_donor_pct"])
        stats["says_gray_pct"] = boot(100 * contains(rows, r"\bgr[ae]y\b"))
        if "assertion_pct" in stats:
            stats["sem_gold_acc_pct"] = boot([100 * bool(r["semantic_gold"]) for r in rows])
        for field, key, recovery in (("E_z", "delta_z_vs_Tbg0", "recovery_of_XT_gap_pct"),
                                     ("z_bias", "delta_z_bias_vs_Tbg0", "pure_bias_recovery_pct")):
            stats[key] = boot(v[field] - t0[field])
            stats[recovery] = round(100 * stats[key]["mean"] / gap, 2) if gap else None
        summary["conditions"][c] = stats

    contrasts = summary["contrasts"] = {}
    for label, a, b in (("C_minus_B", C, B), ("B_minus_A", B, A),
                        ("E_clean_blk_minus_T_blur64", EB, "T_blur64"),
                        ("E_clean_mf_minus_T_mf_blur64", EM, "T_meanfill_blur64")):
        pair = contrasts[label] = {}
        raw = summary["paired_contrasts"][f"{a} minus {b}"]
        pair.update(delta_z=raw["E_z"], delta_mirage_pp=raw["MIRAGE_pct"],
                    delta_c_donor_gold_pp=boot(values(by[a], cases)["matches_gold_donor_pct"]
                                               - values(by[b], cases)["matches_gold_donor_pct"]))
    rates = donor_rates_given_mirage["matches_gold_donor_pct"]
    same = summary["same_name"]
    contrasts["C_vs_B_within_MIRAGE"] = {
        "C_c_donor_gold_within_mirage_pct": rates["C"]["mean"],
        "B_c_donor_gold_within_mirage_pct": rates["B"]["mean"],
        "n_same_object_name": same["n"] if same else 0,
        "same_name_delta_c_donor_gold_pp": same["matches_gold_donor_pct"]["mean"] if same else None,
    }
    return summary


def analyze(tc_gpus: str):
    rt.check_gpu_allowed(tc_gpus)
    design = read_json(OUT_DIR / "design_2000.json")
    all_qids = design["qids"]
    rows_meta = design["rows"]
    samples = read_json(EXPC)["samples"]

    summary = {"experiment": "s5_h5_bg_degradation_and_semantic_swap_full2000", "n": 2000, "models": {}, "parity_500": {}}
    assert len(set(all_qids)) == len(all_qids) == 2000
    for mk in ("qwen3vl", "gemma3_4b"):
        scored_path = OUT_DIR / f"s5_2000_scored_{mk}.jsonl"
        shard_dir = OUT_DIR / "shards" / mk
        rows = []
        for cname, _ in ALL_CONDS:
            c_files = rt.shard_files(shard_dir, f"{cname}_s{{i}}_of_{{n}}.jsonl")
            c_rows = []
            for cf in c_files:
                c_rows.extend(read_jsonl(cf))
            c_rows.sort(key=lambda r: r["question_id"])
            assert [r["question_id"] for r in c_rows] == all_qids, f"Missing qids for {mk}/{cname}"
            assert all(r["condition_name"] == cname and r["model_key"] == mk
                       and r["condition"] == ("O" if dict(ALL_CONDS)[cname] == "O" else "T")
                       and r["gold"] == rows_meta[r["question_id"]]["gold_orig"] for r in c_rows)
            rows.extend(c_rows)
        rows = rt.judge_or_resume(rows, scored_path, tc_gpus)

        by_c = {}
        for r in rows:
            by_c.setdefault(r["condition_name"], {})[r["question_id"]] = r

        subset = samples[mk]
        assert len(set(subset)) == len(subset) == 500 and set(subset) <= set(all_qids)
        summary["models"][mk] = summarize_qlist(by_c, all_qids, rows_meta)
        summary["parity_500"][mk] = summarize_qlist(by_c, subset, rows_meta)

        m = summary["models"][mk]
        print(f"\n=== [S5 Semantic BG & H5 FULL 2000 {mk}] ===")
        for cname in ("A_orig_bg_meanfill", "B_unrelated_real_bg", "C_conflicting_real_bg", "D_shuffled_bg_32px",
                      "E_clean_blur64_meanfill", "E_clean_blur64_blackbox", "F_50_graypatch_meanfill", "F_100_graybg_meanfill", "O_clean_blur64_intact"):
            d = m["conditions"][cname]
            print(f"  {cname:26s} | E[z]={d['E_z']['mean']:+.3f} (ΔA={d['delta_z_vs_A']['mean']:+.3f}, bias={d['delta_z_bias_vs_A']['mean']:+.3f}) | MIR={d['MIRAGE_pct']['mean']:5.1f}% | C-gold={d['c_donor_gold_pct']['mean']:4.1f}%")

    write_json(OUT_DIR / "BG_SEMANTIC_2000_SUMMARY.json", summary)
    print("Saved ->", OUT_DIR / "BG_SEMANTIC_2000_SUMMARY.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-imgs", action="store_true")
    ap.add_argument("--model", choices=["qwen3vl", "gemma3_4b"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--tc-gpus", default="0,1,2,3,4,5,7")
    args = ap.parse_args()
    if args.build_imgs:
        run_build_imgs()
    elif args.analyze:
        analyze(args.tc_gpus)
    else:
        assert args.model is not None
        run_shard(args.model, args.gpu, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
