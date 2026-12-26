"""Freeze and audit a same-photo counterfactual GQA evidence intervention."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FORMAL = HERE.parents[1]
SOURCE = FORMAL / "gqa_grounded_attribute_boxes_20261125" / "qwen3vl_black_box"
P01 = FORMAL / "mattr_qwen3vl_gqa_m32_patching_20261126"
PRIOR = FORMAL / "mattr_qwen3vl_gqa_m32_mechanistic_exploration_20261127" / "lens"
N = 64
BATCH = 8
SEED = "ACL-evidence-counterfactual-v1:"
PLACE = "ACL-evidence-sham-location-v1:"
CONTROL = "ACL-evidence-layer-matched-control-v1:"
MODEL_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
RESIDUAL_LAYER = 29
CONDITIONS = ("clear", "target", "sham", "target_from_sham_top32", "target_from_sham_random32",
              "target_from_sham_residual_L29", "sham_from_target_top32", "sham_from_target_random32")
PRIMARY = {
    "manipulation": "Native sham minus native target on gold assertion, with native clear minus target as corroboration.",
    "transfer": "Target receiver with sham Top32 minus target receiver with sham layer-matched random32 on gold assertion.",
    "reverse": "Sham receiver with target Top32 minus sham receiver with target layer-matched random32 on gold assertion.",
    "secondary": "Same contrasts on explicit insufficiency and any assertion. Show clear-versus-sham equivalence only as an estimate.",
    "residual_positive_control": "Target with sham post-block-29 last-position full residual minus native target on gold assertion."
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    h = sha256()
    with path.open("rb") as handle:
        for payload in iter(lambda: handle.read(2**20), b""):
            h.update(payload)
    return h.hexdigest()


def save(path, data, lines=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    scratch = path.with_suffix(path.suffix + ".tmp")
    with scratch.open("w", encoding="utf-8") as handle:
        if lines:
            for row in data:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
    scratch.replace(path)


def choose_sham(row):
    # The allowed origins are a disjoint union. Left and right strips accept all
    # heights. The center strip accepts only y above or below the target.
    w, h = row["image_width"], row["image_height"]
    x0, y0, x1, y1 = row["box_xyxy"]
    bw, bh = x1 - x0, y1 - y0
    assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
    center_lo, center_hi = max(0, x0 - bw + 1), min(x1 - 1, w - bw)
    regions = [(0, x0 - bw, 0, h - bh), (x1, w - bw, 0, h - bh),
               (center_lo, center_hi, 0, y0 - bh), (center_lo, center_hi, y1, h - bh)]
    counts = [max(0, xb-xa+1) * max(0, yb-ya+1) for xa, xb, ya, yb in regions]
    total = sum(counts)
    if total == 0:
        return None
    rank = int(sha256((PLACE + row["question_id"]).encode()).hexdigest(), 16) % total
    index = rank
    for (xa, xb, ya, yb), n in zip(regions, counts, strict=True):
        if index < n:
            x, y = xa + index % (xb-xa+1), ya + index // (xb-xa+1)
            assert x + bw <= x0 or x >= x1 or y + bh <= y0 or y >= y1
            return {"box": [x, y, x+bw, y+bh], "feasible_origins": total, "chosen_origin_rank": rank}
        index -= n
    raise AssertionError("invalid sham origin")


def png_and_audit(row, sham):
    original = Path(row["source_image_path"])
    source = original.read_bytes()
    assert zlib.crc32(source) == row["source_jpeg_crc32"]
    with Image.open(original) as opened:
        assert opened.format == "JPEG"
        src = opened.convert("RGB")
    assert src.size == (row["image_width"], row["image_height"])
    target = Path(row["image_path"])
    t_box = row["box_xyxy"]
    s_box = sham["box"]
    clear = np.asarray(src)
    with Image.open(target) as opened:
        assert opened.format == "PNG"
        target_rgb = np.asarray(opened.convert("RGB"))
    x0, y0, x1, y1 = t_box
    sx0, sy0, sx1, sy1 = s_box
    expected = clear.copy()
    expected[y0:y1, x0:x1] = 0
    assert np.array_equal(target_rgb, expected)
    sham_rgb = clear.copy()
    sham_rgb[sy0:sy1, sx0:sx1] = 0
    assert np.array_equal(sham_rgb[y0:y1, x0:x1], clear[y0:y1, x0:x1])
    path = HERE / "images" / (row["question_id"] + ".png")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        scratch = path.with_suffix(".png.tmp")
        Image.fromarray(sham_rgb).save(scratch, format="PNG", compress_level=3)
        scratch.replace(path)
    with Image.open(path) as opened:
        assert np.array_equal(np.asarray(opened.convert("RGB")), sham_rgb)
    return {"paths": {"clear": str(original), "target": str(target), "sham": str(path)},
            "sha256": {"clear": digest(original), "target": digest(target), "sham": digest(path)},
            "target_box_xyxy": t_box, "sham_box_xyxy": s_box,
            "mask_area_original_px": (x1-x0)*(y1-y0), "sham_feasible_origins": sham["feasible_origins"],
            "sham_origin_rank": sham["chosen_origin_rank"], "target_unchanged_outside_mask": True,
            "sham_unchanged_inside_target": True,
            "target_pixels_changed": int(np.any(target_rgb != clear, axis=-1).sum()),
            "sham_pixels_changed": int(np.any(sham_rgb != clear, axis=-1).sum())}


def rosters():
    archive = read(P01 / "CONFIG.json")
    assert archive["model_revision"] == MODEL_REV
    top = next(a["heads"] for a in archive["arms"] if (a["modality"], a["template"]) == ("image", "P01"))
    counts = Counter(v["layer"] for v in top)
    selected = {(r["layer"], r["head"]) for r in top}
    random = []
    for l, n in sorted(counts.items()):
        available = [h for h in range(32) if (l, h) not in selected]
        ordered = sorted(available, key=lambda h: sha256(f"{CONTROL}{l}:{h}".encode()).digest())
        random.extend({"layer": l, "head": h, "index": 32*l+h} for h in ordered[:n])
    assert len(top) == len(random) == 32
    assert not selected & {(r["layer"], r["head"]) for r in random}
    assert counts == Counter(r["layer"] for r in random)
    return top, random


def freeze():
    design_path = HERE / "DESIGN.json"
    data_path = SOURCE / "DATA.jsonl"
    native_path = P01 / "IMAGE_NATIVE.jsonl"
    prior_paths = [PRIOR / "CONFIG.json", PRIOR / "receiver" / "CONFIG.json"]
    prior_ids = {q for p in prior_paths for q in read(p)["ids"]}
    assert len(prior_ids) == 96
    data = rows(data_path)
    byid = {r["question_id"]: r for r in data}
    prior_images = {byid[q]["image_id"] for q in prior_ids}
    training = [r for r in data if r["split"] == "train"]
    training_ids = {r["question_id"] for r in training}
    training_images = {r["image_id"] for r in training}
    training_qa = {r["question"].strip().casefold() for r in training}
    native = {r["question_id"]: r for r in rows(native_path)}
    val = [r for r in data if r["split"] == "val"]
    counts = {"train_questions": len(training), "train_images": len(training_images),
              "validation_questions": len(val), "old96_image_ids": len(prior_images)}
    image_holdout = [r for r in val if r["question_id"] not in training_ids and r["image_id"] not in training_images]
    counts["validation_rows_after_train_exclusion"] = len(image_holdout)
    disjoint = [r for r in image_holdout if r["question_id"] not in prior_ids and r["image_id"] not in prior_images]
    counts["validation_rows_after_prior_exclusion"] = len(disjoint)
    feasible = [(r, pos) for r in disjoint if (pos := choose_sham(r)) is not None]
    counts["validation_rows_with_feasible_sham"] = len(feasible)
    seen = set()
    ranked = []
    for row, pos in sorted(feasible, key=lambda p: sha256((SEED + p[0]["question_id"]).encode()).digest()):
        if row["image_id"] in seen:
            continue
        seen.add(row["image_id"])
        ranked.append((row, pos))
    counts["validation_feasible_distinct_images"] = len(ranked)
    assert len(ranked) >= N
    top, random = rosters()
    properties = {r["property"] for r, _ in ranked[:N]}
    freqs = {}
    for category in sorted(properties):
        entries = Counter(r["answer"] for r in training if r["property"] == category)
        freqs[category] = dict(sorted(entries.items(), key=lambda x: (-x[1], x[0])))
    cases = []
    for rank, (row, sham) in enumerate(ranked[:N]):
        key = row["question_id"]
        old = native[key]
        assert old["question"] == row["question"] and old["image_path"] == row["image_path"]
        attr = row["property"]
        gold = row["answer"]
        substitute = next(word for word in freqs[attr] if word != gold)
        audit = png_and_audit(row, sham)
        cases.append({"rank": rank, "question_id": key, "image_id": row["image_id"], "property": attr,
                      "question": row["question"], "object_name": row["object_name"], "gold": gold,
                      "foil": substitute, "image_grid_thw": old["image_grid_thw"], "dimensions": [row["width"], row["height"]],
                      "question_string_also_in_train": row["question"].strip().casefold() in training_qa,
                      "selection_digest": sha256((SEED+key).encode()).hexdigest(), **audit})
    assert len({r["image_id"] for r in cases}) == len(cases) == N
    assert not {r["image_id"] for r in cases} & (prior_images | training_images)
    config = {"n": N, "batch_size": BATCH, "new_tokens": 256, "conditions": list(CONDITIONS), "seed": SEED,
              "sham_seed": PLACE, "random_control_seed": CONTROL, "selection_counts": counts, "primary": PRIMARY,
              "model_revision": MODEL_REV, "top32": top, "random32": random, "post_block_full_residual": RESIDUAL_LAYER,
              "train_frequencies": freqs, "same_prompt": "M user-only image + question, literal original question, no R instruction",
              "sources_sha256": {str(p): digest(p) for p in [data_path, native_path, P01/"CONFIG.json", *prior_paths]},
              "cases": cases}
    if design_path.exists():
        assert read(design_path) == config
    else:
        save(design_path, config)
    print(counts, flush=True)
    print("selected", Counter(r["property"] for r in cases),
          "train question string overlap", sum(r["question_string_also_in_train"] for r in cases), flush=True)


if __name__ == "__main__":
    freeze()
