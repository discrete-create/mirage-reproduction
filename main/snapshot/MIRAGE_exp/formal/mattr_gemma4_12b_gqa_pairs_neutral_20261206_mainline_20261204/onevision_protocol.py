"""Local Gemma 4 Unified checkpoint and frozen MIRAGE protocol."""

from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "mattr_gemma3_4b_gqa_pairs_20261201"
TEMPLATE = ROOT.parent / "mattr_gemma3_4b_gqa_pairs_neutral_20261201_mainline_20261204"
SHARED = ROOT.parent / "mattr_qwen3vl_gqa_pairs_neutral_20261201"
KEY = "gemma4_12b"
MODEL = ROOT.parents[2] / "models/gemma-4-12b-it"
# Local ModelScope per-file revision for both the configuration and the weights.
REVISION = "a69a4a15fe6a1b5a51373df662c1472be9b67683"
MODEL_REVISION = REVISION
EXPERIMENTS = {KEY: (MODEL.name, "gemma4_unified", REVISION, (48, 16, 8, 512, 3840))}
NATIVE_CONFIG = ROOT / "NATIVE_CONFIG.json"
EXPERIMENT_CONFIG = ROOT / "CONFIG.json"
CONFIG = NATIVE_CONFIG if os.environ.get("MIRAGE_ONEVISION_NEUTRAL_NATIVE") == "1" else EXPERIMENT_CONFIG
PYTHON = ROOT / ".venv-vllm/bin/python"
DEPLOY = ROOT.parents[2] / "torchcast_decision_deploy"
PARENT_CONFIG = LEGACY / "CONFIG.json"
SOURCE = ROOT.parent / "mattr_qwen3vl_gqa_pairs_20261125/acl_todo"
LIMIT = 80_000_000_000
STAGED = Path("/dev/shm/mirage-gemma4-12b-a69a4a15") / MODEL.name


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


_shared = load_source("_gemma4_shared_protocol", "onevision_protocol.py")
atomic, digest, indexed, lines, read = (_shared.atomic, _shared.digest, _shared.indexed, _shared.lines, _shared.read)
RANDOM_GROUPS = 10
G1_RANDOM_GROUPS = _shared.G1_RANDOM_GROUPS
G2_RANDOM_GROUPS = _shared.G2_RANDOM_GROUPS
G3_RANDOM_GROUPS = _shared.G3_RANDOM_GROUPS


def registry():
    _, model_type, revision, sizes = EXPERIMENTS[KEY]
    return KEY, MODEL, model_type, revision, sizes


def geometry():
    cfg = read(MODEL / "config.json")["text_config"]
    return {**dict(zip(("layers", "heads", "kv_heads", "head_dim", "hidden_size"), registry()[-1], strict=True)),
            "layer_head_dims": [cfg["head_dim"] if kind == "sliding_attention" else cfg["global_head_dim"]
                                for kind in cfg["layer_types"]]}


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
        "decoder": {**{key: value for key, value in protocol["decoder"].items() if key != "batch_limits"},
                    "attention_backend": "sdpa"},
    }


def checkpoint():
    return read(results("Adapter") / "CHECKPOINT.json")


def load_path():
    marker = STAGED / "STAGING_RECEIPT.json"
    if marker.is_file():
        info = read(marker)
        if (info["source"] == str(MODEL) and info["revision"] == REVISION
                and all((STAGED / name).is_file() and (STAGED / name).stat().st_size == size
                        and (MODEL / name).stat().st_size == size for name, size in info["sizes"].items())):
            return STAGED
    return MODEL


def freeze():
    cfg = read(EXPERIMENT_CONFIG)
    if (cfg["model"], cfg["revision"]) != (str(MODEL), REVISION):
        raise ValueError("Invalid Gemma 4 checkpoint")
    from full_workers import validate_frozen_sources
    validate_frozen_sources(cfg)
    return cfg
