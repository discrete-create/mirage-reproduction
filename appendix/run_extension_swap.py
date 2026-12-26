"""Replay the exact two 300-item extension cohorts using frozen inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODULE = Path("MIRAGE_ACL_v28_revisions/expB_swap_decomp")
MODELS = ("qwen35_9b", "gemma4_12b")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--gpus", default="2,5")
    args = parser.parse_args()
    root = args.project_root.resolve()
    devices = args.gpus.split(",")
    if len(devices) != len(MODELS) or len(set(devices)) != len(MODELS) or not all(x.isdecimal() for x in devices):
        parser.error("--gpus must contain two distinct GPU indices")
    original = root / MODULE
    source = HERE / "gpu_sources" / MODULE
    if not source.is_dir():
        source = original
    out = HERE / "gpu_run" / "extension_swap"
    out.mkdir(parents=True, exist_ok=True)
    for path in (HERE / "status", HERE / "logs"):
        path.mkdir(exist_ok=True)
    code = (source / "run_swaps.py").read_text().replace("@PROJECT_ROOT@", str(root))
    code = re.sub(r"^BASE = .+$", f"BASE = Path({str(root)!r})", code, count=1, flags=re.M)
    for model, gpu in zip(MODELS, devices):
        code, n = re.subn(rf'("{model}": \(")\d+(",)', rf'\g<1>{gpu}\2', code)
        if n != 1:
            raise RuntimeError(f"Missing GPU assignment for {model}")
        for kind, suffix in (("prepared", "json"), ("directions", "npz"), ("switch", "npz")):
            name = f"{kind}_{model}.{suffix}"
            p = out / name
            if not p.exists():
                p.symlink_to(original / name)
    (out / "run_swaps.py").write_text(code)
    (out / "summarize.py").write_text((source / "summarize.py").read_text().replace("@PROJECT_ROOT@", str(root)))

    def run(model, gpu):
        name = f"extension_swap_{model}"
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1")
        with (HERE / "logs" / f"{name}.log").open("a") as f:
            proc = subprocess.run([sys.executable, str(out / "run_swaps.py"), model], env=env, stdout=f, stderr=subprocess.STDOUT)
        (HERE / "status" / f"{name}.json").write_text(json.dumps({"exit": proc.returncode, "gpu": gpu}) + "\n")
        return proc.returncode

    with ThreadPoolExecutor(max_workers=2) as pool:
        status = list(pool.map(run, MODELS, devices))
    if any(status):
        raise SystemExit(1)
    with (HERE / "logs" / "extension_swap_analyze.log").open("a") as f:
        subprocess.run([sys.executable, str(out / "summarize.py")], stdout=f, stderr=subprocess.STDOUT, check=True)

if __name__ == "__main__":
    main()
