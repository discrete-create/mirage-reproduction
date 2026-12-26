"""Model-specific configuration for the Gemma 3 GQA replication."""

from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "mattr_gemma3_4b_gqa_pairs_20261201"
SHARED = ROOT.parent / "mattr_qwen3vl_gqa_pairs_neutral_20261201"
KEY = "gemma3_4b"
MODEL = ROOT.parents[2] / "models/gemma-3-4b-it"
REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
MODEL_REVISION = REVISION
EXPERIMENTS = {KEY: (MODEL.name, "gemma3", REVISION, (34, 8, 4, 256, 2560))}
NATIVE_CONFIG = ROOT / "NATIVE_CONFIG.json"
EXPERIMENT_CONFIG = ROOT / "CONFIG.json"
CONFIG = NATIVE_CONFIG if os.environ.get("MIRAGE_ONEVISION_NEUTRAL_NATIVE") == "1" else EXPERIMENT_CONFIG
PYTHON = ROOT.parents[2] / "torchcast_decision_deploy/.venv/bin/python"
DEPLOY = ROOT.parents[2] / "torchcast_decision_deploy"
PARENT_CONFIG = ROOT.parent / "mattr_gemma3_4b_gqa_pairs_20261201/CONFIG.json"
SOURCE = ROOT.parent / "mattr_qwen3vl_gqa_pairs_20261125/acl_todo"
LIMIT = 80_000_000_000
STAGED_MODEL = Path("/dev/shm/mirage-gemma3-4b-neutral-20261201") / MODEL.name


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
    return dict(zip(("layers", "heads", "kv_heads", "head_dim", "hidden_size"), registry()[-1], strict=True))


def results(stage):
    return ROOT / "results" / stage


def complete(stage, **details):
    return atomic(results(stage) / "COMPLETE.json", {
        **details, "stage": stage, "state": "complete", "config_sha256": digest(CONFIG),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })


def base_config():
    parent = read(PARENT_CONFIG)
    protocol = read(SHARED / "CONFIG.json")
    return {
        **{key: parent[key] for key in ("requests", "gold_manifest", "qids", "condition_qids",
                                        "fit_qids", "calibration_qids", "split_counts")},
        **{key: protocol[key] for key in ("policy", "prompts", "training", "judge")},
        "model": str(MODEL), "model_key": KEY, "model_type": registry()[2], "revision": REVISION,
        "geometry": geometry(),
        "decoder": {key: value for key, value in protocol["decoder"].items() if key != "batch_limits"},
    }


def checkpoint():
    return read(PARENT_CONFIG)["checkpoint"]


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
