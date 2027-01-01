"""Preserve published full-cohort arms and redistribute them to the new shards."""
from pathlib import Path
import json

from blackbox_scene import OUT, ARMS

QIDS = set(json.loads((OUT / "design_2000.json").read_text())["qids"])

for model, shards in (("qwen3vl", 4), ("gemma3_4b", 3)):
    old = OUT / "shards" / model
    backup = OUT / "unsharded_archive" / model
    for arm in ARMS:
        src = old / f"{arm}_s0_of_1.jsonl"
        if not src.is_file():
            continue
        lines = src.read_text().splitlines()
        ids = [json.loads(line)["question_id"] for line in lines]
        if len(ids) != len(QIDS) or set(ids) != QIDS:
            raise ValueError(f"Incomplete published arm: {src.name}")
        for shard in range(shards):
            dest = old / f"{arm}_s{shard}_of_{shards}.jsonl"
            contents = "\n".join(lines[shard::shards]) + "\n"
            if dest.exists():
                if dest.read_text() != contents:
                    raise ValueError(f"Conflicting existing shard {dest.name}")
            else:
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(contents)
                tmp.replace(dest)
        backup.mkdir(parents=True, exist_ok=True)
        src.rename(backup / src.name)
        print(f"Reused {model} {arm}: {len(ids)} answers", flush=True)
    done = old / "shard_0_of_1.done.json"
    if done.exists():
        backup.mkdir(parents=True, exist_ok=True)
        done.rename(backup / done.name)
