"""Shared frozen-artifact registry, SHA-256 provenance, Torchcast runner, and plotting helpers."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

FORMAL = Path("@ROOT@/MIRAGE_exp/formal")
OUT_ROOT = Path("@ROOT@/MIRAGE_ACL_main_push_supplements")
TORCHCAST_DIR = Path("@ROOT@/torchcast_decision_deploy")
TORCHCAST_PYTHON = TORCHCAST_DIR / ".venv/bin/python"
TORCHCAST_DECIDE = TORCHCAST_DIR / "decide.py"
TORCHCAST_MODEL = "torchcast-decision-4b-v1.3"
TORCHCAST_REVISION = "004acea2e23056bc79415cfa69b9f3ea4254e6d0"

# Unified ACL paper color palette
PALETTE = {
    "blue": "#244c73",
    "teal": "#187a70",
    "red": "#c95b3c",
    "gray": "#95a5b1",
    "dark": "#1f2933",
    "light_bg": "#f7f9fb",
}

MODELS = {
    "qwen3vl": {
        "display": "Qwen3-VL-8B-Instruct",
        "short": "Qwen3-VL-8B",
        "dir": FORMAL / "mattr_qwen3vl_gqa_pairs_neutral_20261201_mainline_20261204",
        "python": Path("@ROOT@/edit/bin/python"),
        "expected_layer": 21,
        "model_path": Path("@ROOT@/models/Qwen3-VL-8B-Instruct"),
    },
    "gemma3_4b": {
        "display": "Gemma-3-4B-IT",
        "short": "Gemma-3-4B",
        "dir": FORMAL / "mattr_gemma3_4b_gqa_pairs_neutral_20261201_mainline_20261204",
        "python": Path("@ROOT@/torchcast_decision_deploy/.venv/bin/python"),
        "expected_layer": 17,
        "model_path": Path("@ROOT@/models/gemma-3-4b-it"),
    },
    "qwen35_9b": {
        "display": "Qwen3.5-9B",
        "short": "Qwen3.5-9B",
        "dir": FORMAL / "mattr_qwen35_9b_gqa_pairs_neutral_20261202_mainline_20261204",
        "python": Path("@ROOT@/torchcast_decision_deploy/.venv/bin/python"),
        "expected_layer": 19,
        "model_path": Path("@ROOT@/models/Qwen3.5-9B"),
    },
    "gemma4_12b": {
        "display": "Gemma-4-12B-IT",
        "short": "Gemma-4-12B",
        "dir": FORMAL / "mattr_gemma4_12b_gqa_pairs_neutral_20261206_mainline_20261204",
        "python": FORMAL / "mattr_gemma4_12b_gqa_pairs_neutral_20261206_mainline_20261204/.venv-vllm/bin/python",
        "expected_layer": 37,
        "model_path": Path("@ROOT@/models/gemma-4-12b-it"),
    },
}

MODEL_ORDER = ("qwen3vl", "gemma3_4b", "qwen35_9b", "gemma4_12b")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path | str, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, p)


def write_csv(path: Path | str, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            return
        fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)


def load_frozen_manifest(model_key: str) -> dict[str, Any]:
    """Load and SHA-256 verify all frozen formal artifacts for a model."""
    meta = MODELS[model_key]
    root = meta["dir"]
    res = root / "results"
    cfg = read_json(root / "CONFIG.json")

    # Frozen X top32 + shared heads
    x_top32_path = res / "MAttr/X/TOP32.json"
    t_top32_path = res / "MAttr/T/TOP32.json"
    mattr_summary_path = res / "MAttr/SUMMARY.json"
    x_top32 = read_json(x_top32_path)
    t_top32 = read_json(t_top32_path)
    mattr_summary = read_json(mattr_summary_path)

    # Frozen Rank-4 X basis
    arms_always_path = res / "Rank4XAlwaysHarm/ARMS.json"
    arms_always = read_json(arms_always_path)["arms"]
    x_arm = next(a for a in arms_always if a["condition"] in ("O", "S"))
    basis_spec = x_arm["basis_spec"]
    basis_path = Path(basis_spec["path"])
    if basis_spec["key"] != "X_axes":
        raise ValueError(f"{model_key}: expected X_axes basis, got {basis_spec['key']}")
    if sha256_file(basis_path) != basis_spec["sha256"]:
        raise ValueError(f"{model_key}: BASES.safetensors SHA-256 mismatch")

    # Frozen L2 probe and 80% recall threshold
    probe_dir = res / "ACLResidualProbe"
    sel_path = probe_dir / "SELECTED_TRAIN_AUROC.json"
    eval_path = probe_dir / "TRAIN_AUROC_THRESHOLD_EVAL.json"
    gates_path = res / "Rank4XSoftGate/GATES.json"
    sel = read_json(sel_path)
    ev = read_json(eval_path)
    gates = read_json(gates_path)

    layer = int(sel["decoder_layer"])
    if layer != meta["expected_layer"]:
        raise ValueError(f"{model_key}: expected layer {meta['expected_layer']}, got {layer}")
    probe_npz = Path(sel["model_path"])
    probe_sha = sha256_file(probe_npz)
    if probe_sha != sel["model_sha256"]:
        raise ValueError(f"{model_key}: probe model SHA-256 mismatch")
    tau = float(ev["operating_points"]["0.8"]["threshold"])
    if abs(tau - float(gates["threshold"])) > 1e-12:
        raise ValueError(f"{model_key}: threshold mismatch between eval ({tau}) and GATES.json ({gates['threshold']})")

    x_indices = sorted(int(r["index"]) for r in x_top32)
    if sorted(int(i) for i in x_arm["indices"]) != x_indices:
        raise ValueError(f"{model_key}: X_top32 indices differ from Rank4XAlwaysHarm ARMS.json")

    return {
        "model_key": model_key,
        "display": meta["display"],
        "short": meta["short"],
        "root": root,
        "python": meta["python"],
        "cfg": cfg,
        "model_path": Path(cfg["model"]),
        "revision": cfg["revision"],
        "decoder_layer": layer,
        "completed_blocks": int(sel["completed_blocks"]),
        "probe_npz": probe_npz,
        "threshold": tau,
        "x_top32_rows": x_top32,
        "t_top32_rows": t_top32,
        "x_indices": x_indices,
        "shared_indices": [int(i) for i in mattr_summary["head_overlap"]["indices"]],
        "basis_path": basis_path,
        "basis_key": basis_spec["key"],
        "gates_path": gates_path,
        "sha256": {
            str(root / "CONFIG.json"): sha256_file(root / "CONFIG.json"),
            str(x_top32_path): sha256_file(x_top32_path),
            str(t_top32_path): sha256_file(t_top32_path),
            str(basis_path): basis_spec["sha256"],
            str(sel_path): sha256_file(sel_path),
            str(eval_path): sha256_file(eval_path),
            str(probe_npz): probe_sha,
            str(gates_path): sha256_file(gates_path),
        },
    }


def load_model_stack(model_key: str):
    """Import model-specific adapter and protocol modules in a dedicated worker process."""
    root = MODELS[model_key]["dir"]
    shared = FORMAL / "mattr_gqa_neutral_mainline_20261204"
    for p in (shared, root):
        sp = str(p)
        if sp in sys.path:
            sys.path.remove(sp)
    sys.path[:0] = [str(root), str(shared)]
    import onevision_protocol as protocol
    import adapter as adapter_mod
    import rank4 as rank4_mod
    return root, protocol, adapter_mod, rank4_mod


def run_torchcast(cases_path: Path, decisions_path: Path, gpus: str = "0,1,2,3") -> Path:
    """Invoke local Torchcast Decision 4B v1.3 on cases_path -> decisions_path."""
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(TORCHCAST_PYTHON),
        str(TORCHCAST_DECIDE),
        "--input", str(cases_path),
        "--output", str(decisions_path),
        "--gpus", gpus,
        "--overwrite",
    ]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(cmd, cwd=str(TORCHCAST_DIR), env=env, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Torchcast failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    # Verify revision on first and last rows
    rows = read_jsonl(decisions_path)
    for row in rows:
        tc = row.get("_torchcast", {})
        if tc.get("model") != TORCHCAST_MODEL or tc.get("revision") != TORCHCAST_REVISION:
            raise ValueError(f"Unexpected Torchcast metadata: {tc}")
    return decisions_path


def strict_none_eos(response: str, finish_reason: str) -> bool:
    """Case-insensitive exact match 'none' with EOS termination."""
    return finish_reason == "eos" and response.strip().casefold() == "none"


def fmt_ratio(num: int, den: int) -> str:
    if den == 0:
        return "0/0 (N/A)"
    return f"{100.0 * num / den:.2f}% ({num}/{den})"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return plt
