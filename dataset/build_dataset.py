#!/usr/bin/env python3
"""Reconstruct the frozen dataset from public GQA JPEGs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
import zipfile
import zlib

from PIL import Image, ImageFilter

DATA = Path(__file__).resolve().parent / "data"
ZIP_HEADER = struct.Struct("<4s5H3I2H")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_photo(data):
    with Image.open(BytesIO(data)) as image:
        if image.format != "JPEG":
            raise ValueError("Expected an original GQA JPEG")
        return image.convert("RGB")


def black_mask(original, rectangles):
    image = original.copy()
    for box in rectangles:
        left, top, right, bottom = box
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
            raise ValueError(f"Rectangle is outside the source image: {box}")
        image.paste((0, 0, 0), tuple(box))
    return image


def render_scene(original, other, box, mean_rgb):
    box = tuple(box)
    mean_rgb = tuple(mean_rgb)
    filled = original.copy()
    filled.paste(mean_rgb, box)
    replacement = other.resize(original.size, Image.Resampling.BICUBIC)
    replacement.paste(mean_rgb, box)
    return {
        "T_blur64": black_mask(original.filter(ImageFilter.GaussianBlur(64)), [box]),
        "E_clean_blur64_blackbox": black_mask(
            filled.filter(ImageFilter.GaussianBlur(64)), [box]
        ),
        "A_orig_bg_meanfill": filled,
        "B_unrelated_real_bg": replacement,
    }


def fetch_member(url, size, source):
    start = source["offset"]
    stop = min(size, start + source["packed"] + 512)
    length = stop - start
    request = Request(url, headers={
        "Range": f"bytes={start}-{stop - 1}",
        "Accept-Encoding": "identity",
        "User-Agent": "GQA-dataset-reconstruction/1.0",
    })
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                expected = f"bytes {start}-{stop - 1}/{size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Archive server did not return the requested ZIP byte range")
                raw = response.read(length + 1)
            if len(raw) != length:
                raise OSError("Incomplete ZIP range response")
            break
        except (URLError, TimeoutError, OSError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not obtain {source['name']} ({type(error).__name__})") from None
            time.sleep(2 ** attempt)
    magic, _, flags, method, *_, name_len, extra_len = ZIP_HEADER.unpack_from(raw)
    end_name = ZIP_HEADER.size + name_len
    start_data = end_name + extra_len
    end_data = start_data + source["packed"]
    if (magic != b"PK\x03\x04" or flags & 1 or method != source["method"]
            or raw[ZIP_HEADER.size:end_name].decode("utf-8") != source["name"]
            or end_data > len(raw)):
        raise ValueError(f"ZIP layout does not match the index for {source['name']}")
    packed = raw[start_data:end_data]
    if method == zipfile.ZIP_DEFLATED:
        return zlib.decompress(packed, -15)
    if method == zipfile.ZIP_STORED:
        return packed
    raise ValueError(f"Unsupported ZIP method: {method}")


def get_original(image_id, index, output, source_dir, archive, url):
    source = index["members"][image_id]
    destination = output / "images" / "O" / f"{image_id}.jpg"
    if destination.is_file():
        data = destination.read_bytes()
    elif source_dir is not None:
        relative = Path(source["name"])
        path = source_dir / relative
        if not path.is_file():
            path = source_dir / relative.name
        data = path.read_bytes()
    elif archive is not None:
        data = archive.read(source["name"])
    else:
        data = fetch_member(url, index["archive_size"], source)
    if (len(data) != source["unpacked"] or zlib.crc32(data) != source["crc32"]
            or sha(data) != source["sha256"]):
        raise ValueError(f"GQA JPEG checksum mismatch for {image_id}")
    if not destination.is_file():
        tmp = destination.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(destination)


def verify_pixels(image, expected, label):
    if sha(image.tobytes()) != expected:
        raise ValueError(f"RGB checksum mismatch for {label}; check Pillow/JPEG decoder versions")


def save_png(image, output, relative, expected):
    verify_pixels(image, expected, relative.as_posix())
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    image.save(tmp, format="PNG", compress_level=3)
    tmp.replace(destination)
    return relative.as_posix()


def build_question(row, output):
    question_id, image_id = row["question_id"], row["source_image_id"]
    relative = Path("images") / "O" / f"{image_id}.jpg"
    original = source_photo((output / relative).read_bytes())
    if list(original.size) != row["source_dimensions"]:
        raise ValueError(f"Image dimensions changed for {question_id}")
    box = row["target_box_xyxy"]
    expected = row["rgb_sha256"]
    paths = {"O": relative.as_posix(), "X": None}
    paths["T"] = save_png(black_mask(original, [box]), output,
                          Path("images/T") / f"{question_id}.png", expected["T"])
    rectangles = row["sham_geometry"]["rectangles_xyxy"]
    if rectangles:
        paths["S"] = save_png(black_mask(original, rectangles), output,
                              Path("images/S") / f"{question_id}.png", expected["S"])
    else:
        verify_pixels(original, expected["S"], f"{question_id}/S")
        paths["S"] = paths["O"]
    return {**row, "paths": paths}


def build_scene(row, scene, output):
    question_id = row["question_id"]
    original = source_photo((output / "images/O" / f"{row['source_image_id']}.jpg").read_bytes())
    donor = source_photo((output / "images/O" / f"{scene['donor_image_id']}.jpg").read_bytes())
    images = render_scene(original, donor, row["target_box_xyxy"], scene["mean_rgb"])
    paths = {
        arm: save_png(image, output, Path("images") / arm / f"{question_id}.png",
                      scene["rgb_sha256"][arm])
        for arm, image in images.items()
    }
    return {**scene, "source_image_id": row["source_image_id"], "paths": paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source-dir", type=Path, help="Extracted GQA root or its images directory")
    sources.add_argument("--gqa-zip", type=Path, help="Local official GQA images.zip")
    sources.add_argument("--download", action="store_true", help="Fetch selected ZIP members via HTTPS ranges")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"))
    parser.add_argument("--question-id", action="append", help="Repeat to select several questions")
    parser.add_argument("--limit", type=int, help="Build only the first N selected questions")
    parser.add_argument("--scene-only", action="store_true", help="Build the four held-out scene variants using the scene environment")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    rows = read_jsonl(DATA / "questions.jsonl")
    scenes = {r["question_id"]: r for r in read_jsonl(DATA / "scene.jsonl")} if args.scene_only else {}
    rows = [r for r in rows if (args.split is None or r["split"] == args.split)
            and (not args.scene_only or r["question_id"] in scenes)]
    if args.question_id:
        selected = set(args.question_id)
        missing = selected - {r["question_id"] for r in rows}
        if missing:
            parser.error(f"Unknown or out-of-split question IDs: {', '.join(sorted(missing))}")
        rows = [r for r in rows if r["question_id"] in selected]
    rows = rows[:args.limit]
    if not rows:
        parser.error("The requested selection is empty")
    scenes = {r["question_id"]: scenes[r["question_id"]] for r in rows} if args.scene_only else {}
    ids = {r["source_image_id"] for r in rows} | {r["donor_image_id"] for r in scenes.values()}
    index = json.loads((DATA / "gqa_index.json").read_text(encoding="utf-8"))
    url = index["archive_url"]
    output = args.output
    (output / "images/O").mkdir(parents=True, exist_ok=True)
    local_archive = zipfile.ZipFile(args.gqa_zip) if args.gqa_zip else nullcontext()
    with local_archive as archive, ThreadPoolExecutor(max_workers=args.workers) as pool:
        ordered = sorted(ids, key=lambda image_id: index["members"][image_id]["offset"])
        def acquire(image_id):
            get_original(image_id, index, output, args.source_dir, archive, url)
        for _ in pool.map(acquire, ordered):
            pass
        def render(row):
            if args.scene_only:
                return build_scene(row, scenes[row["question_id"]], output)
            return build_question(row, output)
        results = list(pool.map(render, rows))
    write_jsonl(output / ("scene.jsonl" if args.scene_only else "questions.jsonl"), results)
    (output / "prompts.json").write_bytes((DATA / "prompts.json").read_bytes())
    print(f"Verified {len(rows)} questions {dict(Counter(r['split'] for r in rows))}, "
          f"{len(ids)} source JPEGs, and {len(scenes)} scene sets.")


if __name__ == "__main__":
    main()
