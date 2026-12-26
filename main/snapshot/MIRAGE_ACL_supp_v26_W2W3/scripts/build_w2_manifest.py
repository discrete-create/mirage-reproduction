#!/usr/bin/env python3
"""Build W2 deconfounding manifest:
  1) W2-1: Same-Image Question-Swap pairs (n~837) + symmetric held-out-only subset
  2) W2-2: Salient-Object-Matched Sham (S_salient) PNG images on same 837 held-out items
  3) W2-3: Box-geometry features & exact-area flags for all 8k train + 2k held-out items.
"""
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT_ROOT = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3")
W2_DIR = OUT_ROOT / "W2_deconfound"
IMG_DIR = W2_DIR / "images_salient"
REQ_PATH = Path("@ROOT@/MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl")
VAL_ALL_PATH = Path("@ROOT@/MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125/val/gqa_val_color_material_shape_boxes.jsonl")


def inter_area(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def rects_feats(rects, dims):
    w_img, h_img = dims
    tot_a = 0.0
    cx_s, cy_s = 0.0, 0.0
    x1m, y1m, x2m, y2m = 1e9, 1e9, -1e9, -1e9
    for x1, y1, x2, y2 in rects:
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        a = bw * bh
        tot_a += a
        cx_s += a * 0.5 * (x1 + x2) / w_img
        cy_s += a * 0.5 * (y1 + y2) / h_img
        x1m = min(x1m, x1)
        y1m = min(y1m, y1)
        x2m = max(x2m, x2)
        y2m = max(y2m, y2)
    if tot_a <= 0:
        return [0.5, 0.5, 0.0, -10.0, 0.0]
    cx = cx_s / tot_a
    cy = cy_s / tot_a
    dist = float(np.hypot(cx - 0.5, cy - 0.5))
    area = tot_a / (w_img * h_img)
    ar = float(np.log(max(1.0, x2m - x1m) / max(1.0, y2m - y1m)))
    return [float(cx), float(cy), dist, float(np.log(area + 1e-6)), ar]


def paint_black_box(orig_path: str, box_xyxy: list[int], out_path: Path):
    if out_path.exists():
        return
    im = Image.open(orig_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    # Half-open upper bounds matching GQA box convention (PIL rectangle is inclusive)
    draw.rectangle([x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)], fill=(0, 0, 0))
    im.save(out_path)


def main():
    W2_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    reqs = [json.loads(l) for l in open(REQ_PATH)]
    val_all = [json.loads(l) for l in open(VAL_ALL_PATH)]
    val_2k = [r for r in reqs if r["split"] == "val"]
    val_2k_by_qid = {r["question_id"]: r for r in val_2k}

    by_img = collections.defaultdict(list)
    for r in val_all:
        if r.get("box_xyxy"):
            by_img[str(r["image_id"])].append(r)

    # 1) Build W2-1 (Question-Swap) & W2-2 (Salient-Object Sham) for all eligible held-out items
    w2_items = []
    for r in sorted(val_2k, key=lambda x: x["question_id"]):
        qid = r["question_id"]
        tb = r["target_box_xyxy"]
        dims = r["source_dimensions"]
        refs = [ref["box_xyxy"] for ref in r.get("question_referents", []) if ref.get("box_xyxy")]
        cands = [
            o for o in by_img[r["source_image_id"]]
            if str(o["question_id"]) != qid
            and inter_area(tb, o["box_xyxy"]) == 0
            and all(inter_area(rb, o["box_xyxy"]) == 0 for rb in refs)
        ]
        if not cands:
            continue
        tf = rects_feats([tb], dims)
        best = min(
            cands,
            key=lambda o: (
                abs(rects_feats([o["box_xyxy"]], dims)[2] - tf[2])
                + 0.3 * abs(rects_feats([o["box_xyxy"]], dims)[3] - tf[3])
            ),
        )
        bf = rects_feats([best["box_xyxy"]], dims)
        sal_img_path = IMG_DIR / f"{qid}_salient.png"
        paint_black_box(r["paths"]["O"], best["box_xyxy"], sal_img_path)

        w2_items.append({
            "question_id": qid,
            "source_image_id": r["source_image_id"],
            "question": r["question"],
            "property": r["property"],
            "target_box_xyxy": tb,
            "target_feats": tf,
            "path_T": r["paths"]["T"],
            "path_O": r["paths"]["O"],
            "path_S": r["paths"]["S"],
            "swap_question_id": str(best["question_id"]),
            "swap_question": best["question"],
            "swap_answer": best.get("answer", ""),
            "swap_object_name": best.get("object_name", ""),
            "swap_box_xyxy": best["box_xyxy"],
            "swap_feats": bf,
            "path_S_salient": str(sal_img_path),
            "swap_in_val2k": str(best["question_id"]) in val_2k_by_qid,
        })

    # 2) Build perfectly symmetric held-out-only pairs (A, B) on same image with disjoint boxes
    val_by_img = collections.defaultdict(list)
    for r in val_2k:
        val_by_img[r["source_image_id"]].append(r)
    sym_pairs = []
    for img_id, rs in sorted(val_by_img.items()):
        if len(rs) < 2:
            continue
        rs = sorted(rs, key=lambda x: x["question_id"])
        used = set()
        for i in range(len(rs)):
            if rs[i]["question_id"] in used:
                continue
            for j in range(i + 1, len(rs)):
                if rs[j]["question_id"] in used:
                    continue
                if inter_area(rs[i]["target_box_xyxy"], rs[j]["target_box_xyxy"]) == 0:
                    # Also ensure each box doesn't hit the other's question referents
                    refs_i = [ref["box_xyxy"] for ref in rs[i].get("question_referents", []) if ref.get("box_xyxy")]
                    refs_j = [ref["box_xyxy"] for ref in rs[j].get("question_referents", []) if ref.get("box_xyxy")]
                    if all(inter_area(rb, rs[j]["target_box_xyxy"]) == 0 for rb in refs_i) and all(
                        inter_area(rb, rs[i]["target_box_xyxy"]) == 0 for rb in refs_j
                    ):
                        used.add(rs[i]["question_id"])
                        used.add(rs[j]["question_id"])
                        sym_pairs.append({
                            "image_id": img_id,
                            "qid_a": rs[i]["question_id"],
                            "q_a": rs[i]["question"],
                            "path_T_a": rs[i]["paths"]["T"],
                            "qid_b": rs[j]["question_id"],
                            "q_b": rs[j]["question"],
                            "path_T_b": rs[j]["paths"]["T"],
                        })
                        break

    # 3) Geometry features for all 10k items
    geom = {}
    for r in reqs:
        rs_s = r["sham_geometry"].get("rectangles_xyxy") or []
        geom[r["question_id"]] = {
            "split": r["split"],
            "T_feats": rects_feats([r["target_box_xyxy"]], r["source_dimensions"]),
            "S_feats": rects_feats(rs_s, r["source_dimensions"]) if rs_s else None,
            "sham_kind": r["sham_geometry"]["kind"],
            "area_ratio": float(r["sham_geometry"]["area_ratio_S_over_T"]),
            "exact_area": abs(float(r["sham_geometry"]["area_ratio_S_over_T"]) - 1.0) < 1e-6,
        }

    manifest = {
        "n_w2_items": len(w2_items),
        "n_sym_pairs": len(sym_pairs),
        "n_sym_directed": 2 * len(sym_pairs),
        "w2_stats": {
            "T_mean_dist_center": float(np.mean([x["target_feats"][2] for x in w2_items])),
            "S_salient_mean_dist_center": float(np.mean([x["swap_feats"][2] for x in w2_items])),
            "T_mean_log_area": float(np.mean([x["target_feats"][3] for x in w2_items])),
            "S_salient_mean_log_area": float(np.mean([x["swap_feats"][3] for x in w2_items])),
        },
        "w2_items": w2_items,
        "sym_pairs": sym_pairs,
    }
    (W2_DIR / "w2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (W2_DIR / "box_geometry_10k.json").write_text(json.dumps(geom), encoding="utf-8")
    print(f"W2 manifest built: n_w2_items={len(w2_items)}, n_sym_pairs={len(sym_pairs)} ({2*len(sym_pairs)} directed)")
    print("W2 stats:", manifest["w2_stats"])


if __name__ == "__main__":
    main()
