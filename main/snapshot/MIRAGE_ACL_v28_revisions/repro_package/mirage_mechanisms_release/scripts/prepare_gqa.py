"""Build target and sham views from GQA images and the frozen rectangles."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from common import read_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def draw(image, rectangles, destination):
    result = image.copy()
    canvas = ImageDraw.Draw(result)
    for x0, y0, x1, y1 in rectangles:
        canvas.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(0, 0, 0))
    result.save(destination)


def prepare(manifest, images, output, selected):
    for row in manifest:
        q = row["question_id"]
        if q not in selected:
            continue
        source = images / (row["source_image_id"] + ".jpg")
        target, sham = (output / view / f"{q}.png" for view in ("T", "S"))
        with Image.open(source) as native:
            image = native.convert("RGB")
            if list(image.size) != row["source_dimensions"]:
                raise ValueError(f"Unexpected source dimensions for {q}")
            draw(image, [row["target_box_xyxy"]], target)
            draw(image, row["sham_geometry"]["rectangles_xyxy"], sham)
        yield {**row, "paths": {"T": str(target), "O": str(source), "S": str(sham)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    selected = {r["question_id"] for r in read_json(args.ids)}
    for side in ("T", "S"):
        (args.out / side).mkdir(parents=True, exist_ok=True)
    rows = list(prepare(read_json(ROOT / "data_ids/gqa_views.json"), args.images.resolve(), args.out.resolve(), selected))
    if {r["question_id"] for r in rows} != selected:
        raise ValueError("Requested IDs outside the frozen GQA manifest")
    write_jsonl(args.out / "requests.jsonl", rows)
