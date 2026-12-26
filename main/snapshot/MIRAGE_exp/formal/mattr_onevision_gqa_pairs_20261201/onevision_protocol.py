"""Frozen model, data and comparison protocol for the OneVision GQA replication."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "mattr_qwen3vl_gqa_pairs_20261125" / "acl_todo"
MODEL = ROOT.parents[2] / "models" / "LLaVA-OneVision-2-8B-Instruct"
DEPLOY = ROOT.parents[2] / "torchcast_decision_deploy"
CONFIG = ROOT / "CONFIG.json"
REQUESTS = SOURCE / "G1" / "REQUESTS.jsonl"
SPLIT = SOURCE / "G1" / "FIT_CALIBRATION.json"
MANUAL = SOURCE / "PAPER" / "跨模型复现执行手册.md"
GOLD = ROOT.parent / "gqa_grounded_attribute_boxes_20261125" / "gqa_10000_boxes.jsonl"
TRAIN_SOURCE = SOURCE.parent / "p01_short_full_answer_mattr" / "groups" / "full" / "image" / "protocol" / "TRAIN_CONFIG.json"
DISJOINT_SOURCE = ROOT.parent / "mattr_qwen3vl_gqa_disjoint_20261126" / "PLAN.json"
JUDGE_REVISION = "004acea2e23056bc79415cfa69b9f3ea4254e6d0"
MODEL_REVISION = "a173d0429fd1e4b42d40f6da4310cb7f29032af7"
LIMIT = 80_000_000_000
RANDOM_GROUPS = 5


def digest(path):
    with Path(path).open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def indexed(path, key="question_id"):
    rows = {}
    for row in lines(path):
        identifier = row[key]
        if identifier in rows:
            raise ValueError(f"Duplicate {key} {identifier} in {path}")
        rows[identifier] = row
    return rows


def atomic(path, value, *, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as out:
        temporary = Path(out.name)
        try:
            if jsonl:
                for row in value:
                    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            elif isinstance(value, str):
                out.write(value)
            else:
                json.dump(value, out, ensure_ascii=False, allow_nan=False, indent=2)
                out.write("\n")
            out.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return value


def results(stage):
    return ROOT / "results" / stage


def complete(stage, **details):
    return atomic(results(stage) / "COMPLETE.json", {
        **details, "stage": stage, "state": "complete", "config_sha256": digest(CONFIG),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })


def checkpoint():
    files = {name: digest(MODEL / name) for name in (
        "config.json", "generation_config.json", "model.safetensors.index.json",
        "chat_template.jinja", "added_tokens.json", "tokenizer_config.json", "tokenizer.json",
        "preprocessor_config.json", "configuration_llava_onevision2.py",
        "modeling_llava_onevision2.py", "processing_llava_onevision2.py",
        "video_preprocessor_config.json", "video_processing_llava_onevision2.py",
        "codec_video_processing_llava_onevision2.py",
    )}
    weights = {}
    index = read(MODEL / "model.safetensors.index.json")["weight_map"]
    for name in sorted(set(index.values())):
        revision, etag, *_ = (MODEL / ".cache" / "huggingface" / "download" / f"{name}.metadata").read_text().splitlines()
        assert revision == MODEL_REVISION and re.fullmatch(r"[0-9a-f]{64}", etag), (name, revision, etag)
        path = MODEL / name
        size = path.stat().st_size
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            assert 0 < length <= 100_000_000
            header = json.loads(stream.read(length))
        tensors = {k for k, v in index.items() if v == name}
        assert tensors == set(header) - {"__metadata__"}
        assert 8 + length + max(header[k]["data_offsets"][1] for k in tensors) == size
        weights[name] = {"size": size, "hf_lfs_sha256": etag}
    assert len(weights) == 4
    return {"metadata_sha256": files, "weight_shards": weights}


def freeze():
    if CONFIG.exists():
        cfg = read(CONFIG)
        for path, expected in cfg["source_sha256"].items():
            assert digest(path) == expected, path
        assert cfg["checkpoint"] == checkpoint()
        return cfg

    qwen = read(SOURCE / "G1" / "CONFIG.json")
    source_split = read(SPLIT)
    g0 = read(SOURCE / "G0" / "CONFIG.json")
    assert digest(REQUESTS) == qwen["requests_sha256"]
    assert digest(SOURCE / "G1" / "CONFIG.json") == source_split["config_sha256"]
    assert g0["prompts"]["M"] == qwen["prompts"]["M"] and g0["prompts"]["R"] == qwen["prompts"]["R1"]
    requests, gold = indexed(REQUESTS), indexed(GOLD)
    qids = qwen["gqa_qids"]
    assert len(qids) == len(set(qids)) == 10_000 and requests.keys() == gold.keys() == set(qids)
    for q in qids:
        row, ref = requests[q], gold[q]
        assert tuple(row[k] for k in ("question", "property", "split")) == tuple(ref[k] for k in ("question", "property", "split")), q
        assert row["source_image_id"] == str(ref["image_id"]), q
        assert set(row["paths"]) == {"T", "S", "O"} and row["paths"]["T"] and row["paths"]["O"]
        assert bool(row["paths"]["S"]) == bool(row["sham_box_xyxy"]), q
    split = {part: [q for q in qids if requests[q]["split"] == part] for part in ("train", "val")}
    assert {part: len(ids) for part, ids in split.items()} == {"train": 8000, "val": 2000}
    source_images = lambda ids: {requests[q]["source_image_id"] for q in ids}
    assert not source_images(split["train"]) & source_images(split["val"])
    fit, cal = source_split["fit_qids"], source_split["calibration_qids"]
    sham = [q for q in qids if requests[q]["sham_box_xyxy"]]
    assert (len(fit), len(cal), len(sham)) == (5725, 1469, 8962)
    assert not set(fit) & set(cal) and set(fit) | set(cal) == set(split["train"]) & set(sham)
    assert source_images(fit) == set(source_split["fit_source_image_ids"])
    assert source_images(cal) == set(source_split["calibration_source_image_ids"])
    assert not source_images(fit) & source_images(cal)

    original_train = read(TRAIN_SOURCE)
    disjoint = read(DISJOINT_SOURCE)
    model_cfg = read(MODEL / "config.json")
    text = model_cfg["text_config"]
    geometry = {"layers": text["num_hidden_layers"], "heads": text["num_attention_heads"],
                "kv_heads": text["num_key_value_heads"], "head_dim": text["head_dim"], "hidden_size": text["hidden_size"]}
    assert geometry == {"layers": 36, "heads": 32, "kv_heads": 8, "head_dim": 128, "hidden_size": 4096}
    training = {"steps": original_train["mattr"]["steps_per_direction"],
                "effective_batch": original_train["optimization"]["gradient_accumulation_steps"],
                "seed": original_train["optimization"]["primary_seed"], "top_k": 32,
                "mattr": original_train["mattr"], "optimization": original_train["optimization"],
                "disjoint_seeds": disjoint["seeds"], "disjoint_fraction": 0.5,
                "disjoint_normalization": disjoint["normalization"],
                "disjoint_assignment": disjoint["assignment"],
                "target": "native M generated answer token IDs including its observed EOS"}
    assert (training["steps"], training["effective_batch"], training["seed"], training["disjoint_seeds"]) == (2000, 4, 42, [1701, 1702, 1703])

    e2, e3 = (read(SOURCE / f"{name}/CONFIG.json") for name in ("E2", "E3"))
    prompts = {**g0["prompts"], **e2["prompts"], **e3["prompts"]}
    source_files = [
        MANUAL, SOURCE / "G1/PROTOCOL_ZH.md", SOURCE / "G4/PROTOCOL_G4_ZH.md",
        SOURCE / "G3/SCOPE_CHANGE.json", SOURCE / "G1/SCOPE_AMENDMENT.json",
        SOURCE / "G4/CONFIG.json", SOURCE / "G1/CONFIG.json", SOURCE / "G0/CONFIG.json",
        *(SOURCE / f"{name}/CONFIG.json" for name in ("E1", "E2", "E3", "E4", "E5", "M1")),
        SOURCE / "E6/SOURCES.json", SOURCE / "E6/sol_blind_review/GOLD_SUMMARY.json",
        DEPLOY / "README.md", DEPLOY / "batch_config.json", REQUESTS, SPLIT, GOLD,
        TRAIN_SOURCE, DISJOINT_SOURCE, SOURCE / "G1/gray.png",
    ]
    decoder = {**g0["decoder"], "dtype": "bfloat16", "attention_backend": "sdpa",
               "image_max_padded_tokens": g0["decoder"]["image_max_estimated_padded_tokens"],
               "whole_gpu_limit_bytes": LIMIT}
    policy = {
        "gqa_conditions": list("TSOX"),
        "secondary_uniform_gray": {"name": "G", "image": str(SOURCE / "G1/gray.png"), "stages": ["G1", "G4"]},
        "excluded": ["VizWiz", "G5", "local_grey_fill"],
        "random_groups_e": RANDOM_GROUPS, "random_groups_g2": RANDOM_GROUPS,
        "random_groups_g3_per_family": RANDOM_GROUPS,
        "baseline_read_layer": "first_selected_image_head_layer_minus_one",
        "main_estimation": "question-weighted with source-image cluster inference",
        "holdout_used_for_selection": False,
    }
    return atomic(CONFIG, {"model": str(MODEL), "revision": MODEL_REVISION, "checkpoint": checkpoint(),
                            "geometry": geometry, "decoder": decoder, "prompts": prompts,
                            "training": training, "qids": qids, "train_qids": split["train"],
                            "holdout_qids": split["val"], "fit_qids": fit, "calibration_qids": cal,
                            "condition_qids": {**dict.fromkeys("TOXG", qids), "S": sham},
                            "split_counts": dict(Counter(row["split"] for row in requests.values())),
                            "requests": str(REQUESTS), "gold_manifest": str(GOLD),
                            "gray_image": str(SOURCE / "G1/gray.png"), "policy": policy, "judge": {
                                "model": "torchcast-decision-4b-v1.3", "revision": JUDGE_REVISION,
                                "deployment": str(DEPLOY),
                            }, "source_sha256": {str(path): digest(path) for path in source_files}})


if __name__ == "__main__":
    config = freeze()
    print(CONFIG, config["revision"], config["split_counts"], digest(CONFIG), flush=True)
