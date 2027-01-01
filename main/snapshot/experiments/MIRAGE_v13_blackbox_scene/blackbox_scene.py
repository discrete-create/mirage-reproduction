"""Add the two missing black-mask arms of the frozen S5 design."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
WAVE = BASE / "MIRAGE_ACL_v29_full2000"
REFERENCE = WAVE / "s5_bg_semantic"
ARMS = {
    "B_unrelated_real_bg_blackbox": "B_unrelated_real_bg",
    "D_shuffled_bg_32px_blackbox": "D_shuffled_bg_32px",
}
MODELS = ("qwen3vl", "gemma3_4b")

def prepare():
    design = json.loads((REFERENCE / "design_2000.json").read_text())
    qids, rows = design["qids"], design["rows"]
    assert len(set(qids)) == len(rows) == 2000
    for name in ARMS:
        (OUT / "images" / name).mkdir(parents=True, exist_ok=True)
    for idx, qid in enumerate(qids, start=1):
        picture = rows[qid]["images"]
        with Image.open(picture["T_bg0"]) as img:
            size = img.size
        # The design records the clipped target mask used in the original scenes.
        x1, y1, x2, y2 = rows[qid]["target_box_xyxy"]
        width, height = size
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        for name, source in ARMS.items():
            with Image.open(picture[source]) as img:
                assert img.size == size
                pixels = np.array(img.convert("RGB"))
            pixels[y1:y2, x1:x2] = 0
            dest = OUT / "images" / name / f"{qid}.png"
            if not dest.exists():
                tmp = dest.with_suffix(".tmp")
                Image.fromarray(pixels).save(tmp, format="PNG")
                tmp.replace(dest)
            else:
                with Image.open(dest) as img:
                    assert np.array_equal(np.array(img.convert("RGB")), pixels)
            picture[name] = str(dest)
        if idx % 250 == 0:
            print(f"Built/checked images for {idx}/{len(qids)} questions", flush=True)
    design["added_arms"] = ARMS
    atomic_json(OUT / "design_2000.json", design)

def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)

def load_runner():
    sys.path.insert(0, str(WAVE / "scripts"))
    sys.path.insert(0, str(OUT))
    import wave1_runtime as runtime
    runtime.ROOT = OUT
    runtime.ALLOWED = frozenset("01234567")
    spec = importlib.util.spec_from_file_location("s5_reference", WAVE / "scripts/s5_bg_semantic_2000.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.OUT_DIR = OUT
    worker.ALL_CONDS = [(name, "T") for name in ARMS]
    return worker, runtime

def summarize(gpu):
    worker, runtime = load_runner()
    design = worker.read_json(OUT / "design_2000.json")
    qids = design["qids"]
    ref = worker.read_json(REFERENCE / "BG_SEMANTIC_2000_SUMMARY.json")["models"]
    summary = []
    for model in MODELS:
        generations = []
        for arm in ARMS:
            files = runtime.shard_files(OUT / "shards" / model, f"{arm}_s{{i}}_of_{{n}}.jsonl")
            rows = sorted((r for f in files for r in worker.read_jsonl(f)), key=lambda r:r["question_id"])
            assert [r["question_id"] for r in rows] == qids
            generations.extend(rows)
        scored = runtime.judge_or_resume(generations, OUT / f"scored_{model}.jsonl", gpu)
        baseline = ref[model]["conditions"]["T_bg0"]["MIRAGE_pct"]["mean"]
        for name, counterpart in ARMS.items():
            rows = [r for r in scored if r["condition_name"] == name]
            n = len(rows)
            mirage = sum(r["semantic_behavior"] == "MIRAGE" for r in rows)
            abstain = sum(r["semantic_behavior"] == "ABSTAIN" for r in rows)
            meanfill = ref[model]["conditions"][counterpart]["MIRAGE_pct"]["mean"]
            summary.append(dict(model=model, arm=name, n=n, mirage=mirage, abstain=abstain,
                                other=n-mirage-abstain, mirage_pct=100*mirage/n, abstain_pct=100*abstain/n,
                                z_mean=float(np.mean([r["z"] for r in rows])),
                                original_blackbox_mirage_pct=baseline,
                                mirage_delta_vs_original_blackbox_pp=100*mirage/n-baseline,
                                paired_scene_meanfill_mirage_pct=meanfill))
    atomic_json(OUT / "summary.json", summary)
    with (OUT / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("prepare", "generate", "score"))
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--gpu")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    if a.phase == "prepare":
        prepare()
    elif a.phase == "generate":
        worker, _ = load_runner()
        worker.run_shard(a.model, a.gpu, a.shard, a.shards)
    else:
        summarize(a.gpu)

if __name__ == "__main__":
    main()
