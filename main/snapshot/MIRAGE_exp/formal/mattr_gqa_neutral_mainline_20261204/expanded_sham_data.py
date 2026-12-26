"""Extend S with an exact pixel budget outside each annotated target box."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


FORMAL = Path(__file__).resolve().parents[1]
SOURCE = FORMAL / "mattr_qwen3vl_gqa_pairs_20261125/acl_todo/G1/REQUESTS.jsonl"
DATA = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204"
MANIFEST = DATA / "REQUESTS.jsonl"
RECEIPT = DATA / "COMPLETE.json"


def area(box):
    x0, y0, x1, y1 = box
    return (x1-x0) * (y1-y0)


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def fill(band, budget, rows_first):
    x0, y0, x1, y1 = band
    if budget >= area(band):
        return [band]
    if not rows_first:
        transposed = fill((y0, x0, y1, x1), budget, True)
        return [(y, x, yy, xx) for x, y, xx, yy in transposed]
    width = x1 - x0
    height, remainder = divmod(budget, width)
    return [r for r in ((x0, y0, x1, y0+height), (x0, y0+height, x0+remainder, y0+height+1)) if area(r)]


def expanded_rectangles(target, size, referents):
    x0, y0, x1, y1 = target
    width, height = size
    target_pixels = area(target)
    budget = min(target_pixels, width * height - target_pixels)
    if budget == 0:
        return []
    partitions = [
        [(0,0,width,y0), (0,y1,width,height), (0,y0,x0,y1), (x1,y0,width,y1)],
        [(0,0,x0,height), (x1,0,width,height), (x0,0,x1,y0), (x0,y1,x1,height)],
    ]
    candidates = []
    for partition in partitions:
        for rows_first in (True, False):
            rects, remaining = [], budget
            for band in sorted((b for b in partition if area(b)), key=area, reverse=True):
                if remaining == 0:
                    break
                take = min(remaining, area(band))
                rects.extend(fill(band, take, rows_first))
                remaining -= take
            assert remaining == 0
            candidates.append(rects)
    chosen = min(candidates, key=lambda xs: (sum(overlap(x,r) for x in xs for r in referents), len(xs), xs))
    assert sum(map(area, chosen)) == budget
    assert all(0 <= a < c <= width and 0 <= b < d <= height for a,b,c,d in chosen)
    assert all(overlap(r,target) == 0 for r in chosen)
    assert all(overlap(r,s) == 0 for i,r in enumerate(chosen) for s in chosen[i+1:])
    return chosen


def render(row, rects):
    import numpy as np
    from PIL import Image
    from run_queue import digest

    source = Path(row["paths"]["O"])
    assert digest(source) == row["image_sha256"]["O"]
    if not rects:
        return source, row["image_sha256"]["O"]
    with Image.open(source) as im:
        assert im.size == tuple(row["source_dimensions"])
        original = np.array(im.convert("RGB"))
    masked = original.copy()
    pixels = np.zeros(original.shape[:2], dtype=np.bool_)
    for a,b,c,d in rects:
        pixels[b:d,a:c] = True
    assert int(pixels.sum()) == sum(map(area, rects))
    masked[pixels] = 0
    output = DATA / "images" / f'{row["question_id"]}.png'
    temp = output.with_suffix(".tmp")
    Image.fromarray(masked).save(temp, format="PNG", compress_level=3)
    with Image.open(temp) as replay:
        actual = np.asarray(replay.convert("RGB"))
        assert actual.shape == original.shape
        assert np.array_equal(actual[~pixels], original[~pixels]) and not actual[pixels].any()
    temp.replace(output)
    return output, digest(output)


def prepare_row(row):
    target = row["target_box_xyxy"]
    refs = [r["box_xyxy"] for r in row["question_referents"]]
    target_pixels = area(target)
    if row["paths"]["S"]:
        rects = [row["sham_box_xyxy"]]
        assert area(rects[0]) == target_pixels and overlap(rects[0],target) == 0
        kind = "existing_same_size"
    else:
        rects = expanded_rectangles(target, row["source_dimensions"], refs)
        pixels = sum(map(area, rects))
        kind = "expanded_equal_area" if pixels == target_pixels else (
            "expanded_all_background" if pixels else "no_background_original_image")
        path, digest = render(row, rects)
        row = {**row, "paths": {**row["paths"], "S": str(path)},
               "image_sha256": {**row["image_sha256"], "S": digest},
               "sham_box_xyxy": list(rects[0]) if len(rects) == 1 else None,
               "sham_hits_referent": any(overlap(r,ref) for r in rects for ref in refs)}
    selected = sum(map(area, rects))
    return {**row, "sham_geometry": {"kind": kind, "rectangles_xyxy": [list(r) for r in rects],
            "mask_pixels": selected, "target_pixels": target_pixels, "area_ratio_S_over_T": selected/target_pixels}}


def prepare():
    from onevision_protocol import atomic, digest, lines, read

    if RECEIPT.exists():
        proof = read(RECEIPT)
        assert digest(SOURCE) == proof["source_sha256"] and digest(MANIFEST) == proof["manifest_sha256"]
        return proof
    (DATA / "images").mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(prepare_row, lines(SOURCE)))
    assert len({r["question_id"] for r in rows}) == 10000 and all(r["paths"]["S"] for r in rows)
    counts = {s: Counter(r["sham_geometry"]["kind"] for r in rows if r["split"]==s) for s in ("train","val")}
    assert counts["train"] == {"existing_same_size":7194,"expanded_equal_area":365,
                               "expanded_all_background":428,"no_background_original_image":13}
    assert counts["val"] == {"existing_same_size":1768,"expanded_equal_area":99,
                             "expanded_all_background":130,"no_background_original_image":3}
    atomic(MANIFEST, rows, jsonl=True)
    return atomic(RECEIPT, {"version":"max_background_20261204", "source":str(SOURCE),
        "source_sha256":digest(SOURCE), "manifest":str(MANIFEST), "manifest_sha256":digest(MANIFEST),
        "rows":len(rows), "by_split":counts})


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(FORMAL / "mattr_qwen3vl_gqa_pairs_neutral_20261201_mainline_20261204"))
    print(prepare())
