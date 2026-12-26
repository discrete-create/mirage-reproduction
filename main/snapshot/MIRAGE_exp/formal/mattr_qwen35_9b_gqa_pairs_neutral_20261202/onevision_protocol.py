"""Model-specific configuration for the Qwen3.5-9B GQA replication."""

from collections import Counter
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "mattr_qwen3vl_gqa_pairs_neutral_20261201"
KEY = "qwen35_9b"
MODEL = ROOT.parents[2] / "models/Qwen3.5-9B"
WEIGHT_MANIFEST = MODEL / "download_provenance.json"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL_REVISION = REVISION
FULL_ATTN_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
EXPERIMENTS = {KEY: (MODEL.name, "qwen3_5", REVISION, (32, 16, 4, 256, 4096))}
NATIVE_CONFIG = ROOT / "NATIVE_CONFIG.json"
EXPERIMENT_CONFIG = ROOT / "CONFIG.json"
CONFIG = NATIVE_CONFIG if os.environ.get("MIRAGE_ONEVISION_NEUTRAL_NATIVE") == "1" else EXPERIMENT_CONFIG
PYTHON = ROOT.parents[2] / "torchcast_decision_deploy/.venv/bin/python"
DEPLOY = ROOT.parents[2] / "torchcast_decision_deploy"
SOURCE = ROOT.parent / "mattr_qwen3vl_gqa_pairs_20261125/acl_todo"
LIMIT = 80_000_000_000
STAGED_MODEL = Path("/dev/shm/mirage-qwen35-9b-neutral-20261202") / MODEL.name


def load_source(name, script, folder=SHARED):
    spec = spec_from_file_location(name, folder / script)
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_shared = load_source("_onevision_neutral_shared_protocol", "onevision_protocol.py")
atomic, digest, indexed, lines, read = (_shared.atomic, _shared.digest, _shared.indexed, _shared.lines, _shared.read)
RANDOM_GROUPS = _shared.RANDOM_GROUPS
G1_RANDOM_GROUPS = _shared.G1_RANDOM_GROUPS
G2_RANDOM_GROUPS = _shared.G2_RANDOM_GROUPS
G3_RANDOM_GROUPS = _shared.G3_RANDOM_GROUPS


def registry():
    _, model_type, revision, sizes = EXPERIMENTS[KEY]
    return KEY, MODEL, model_type, revision, sizes


def geometry():
    sizes = dict(zip(("layers", "heads", "kv_heads", "head_dim", "hidden_size"), registry()[-1], strict=True))
    return {**sizes, "full_attention_layers": list(FULL_ATTN_LAYERS),
            "components": len(FULL_ATTN_LAYERS) * sizes["heads"]}


def component_location(index):
    slot, head = divmod(index, EXPERIMENTS[KEY][3][1])
    if not 0 <= slot < len(FULL_ATTN_LAYERS):
        raise ValueError(f"Invalid Qwen3.5 head index: {index}")
    return FULL_ATTN_LAYERS[slot], head


def component_index(layer, head):
    heads = EXPERIMENTS[KEY][3][1]
    if not 0 <= head < heads:
        raise ValueError(f"Invalid head number: {head}")
    return FULL_ATTN_LAYERS.index(layer) * heads + head


def results(stage):
    return ROOT / "results" / stage


def complete(stage, **details):
    return atomic(results(stage) / "COMPLETE.json", {
        **details, "stage": stage, "state": "complete", "config_sha256": digest(CONFIG),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })


def base_config():
    protocol = read(SHARED / "CONFIG.json")
    source = indexed(protocol["requests"])
    fit = read(SOURCE / "G1/FIT_CALIBRATION.json")
    qids = sorted(source)
    return {
        "requests": protocol["requests"], "gold_manifest": protocol["gold_manifest"],
        "qids": qids, "split_counts": dict(Counter(row["split"] for row in source.values())),
        "condition_qids": {c: [q for q in qids if c == "X" or source[q]["paths"].get(c)] for c in "TSOX"},
        "fit_qids": fit["fit_qids"], "calibration_qids": fit["calibration_qids"],
        **{key: protocol[key] for key in ("policy", "prompts", "training", "judge")},
        "model": str(MODEL), "model_key": KEY, "model_type": registry()[2], "revision": REVISION,
        "geometry": geometry(),
        "decoder": {key: value for key, value in protocol["decoder"].items() if key != "batch_limits"},
    }


def checkpoint():
    provenance = read(WEIGHT_MANIFEST)
    if provenance["revision"] != REVISION:
        raise ValueError("Checkpoint download does not match the pinned revision")
    metadata, shards = {}, {}
    for name, item in provenance["files"].items():
        path = MODEL / name
        if not path.exists() and name == ".gitattributes":
            continue
        if path.stat().st_size != item["size_bytes"]:
            raise ValueError(f"Checkpoint size differs for {name}")
        if name in provenance["shards"]:
            shards[name] = {"size": item["size_bytes"], "hf_lfs_sha256": item["sha256"]}
        else:
            if digest(path) != item["sha256"]:
                raise ValueError(f"Checkpoint metadata hash differs for {name}")
            metadata[name] = item["sha256"]
    metadata["download_provenance.json"] = digest(WEIGHT_MANIFEST)

    index = read(MODEL / "model.safetensors.index.json")
    if set(index["weight_map"].values()) != set(shards):
        raise ValueError("Checkpoint index and official shards differ")
    return {"metadata_sha256": metadata, "weight_shards": shards}


def load_path():
    receipt = STAGED_MODEL / "STAGING_RECEIPT.json"
    if receipt.is_file():
        proof = read(receipt)
        if (proof.get("revision"), proof.get("source")) == (REVISION, str(MODEL)):
            if all((STAGED_MODEL / name).is_file() and (STAGED_MODEL / name).stat().st_size == details["size"]
                   for name, details in proof["weight_shards"].items()):
                return STAGED_MODEL
    return MODEL


def freeze():
    cfg = read(EXPERIMENT_CONFIG)
    assert (cfg["model"], cfg["revision"]) == (str(MODEL), REVISION)
    assert all(digest(path) == expected for path, expected in cfg["source_sha256"].items())
    return cfg
