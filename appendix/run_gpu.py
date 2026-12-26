"""Run the appendix entrypoints on a shared pool of eight GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from queue import Queue
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MODELS = ("qwen3vl", "gemma3_4b")

def record(name, state):
    path = HERE / "status" / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)

def succeeded(name):
    path = HERE / "status" / f"{name}.json"
    return path.exists() and json.loads(path.read_text()).get("exit") == 0

def run(name, argv, gpu=None):
    if succeeded(name):
        return True
    record(name, {"state": "running", "at": time.time(), "gpu": gpu})
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OPENBLAS_NUM_THREADS="3", OMP_NUM_THREADS="3", PYTHONUNBUFFERED="1")
    try:
        with (HERE / "logs" / f"{name}.log").open("a") as log:
            result = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    except OSError:
        result = 127
    record(name, {"state": "finished", "exit": result, "at": time.time(), "gpu": gpu})
    return result == 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, default=HERE / "gpu_jobs.tsv")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args()
    gpus = args.gpus.split(",")
    if len(set(gpus)) != len(gpus) or any(not gpu.isdecimal() for gpu in gpus):
        parser.error("--gpus must name distinct physical GPU IDs")
    for folder in ("logs", "status"):
        (HERE / folder).mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "prepare_gpu.py"), "--project-root", str(args.project_root), "--jobs", str(args.jobs)], check=True)
    jobs = {}
    for row in args.jobs.read_text().splitlines():
        if row and not row.startswith("#"):
            name, _, script, _, _, _, worker, analysis = row.split("\t")
            jobs[name] = (str(HERE / "gpu_run" / "scripts" / f"{name}__{script}"), worker, analysis)

    available = Queue()
    for gpu in gpus:
        available.put(gpu)

    def worker(job, model):
        gpu = available.get()
        try:
            name = f"{job}_{model}"
            if succeeded(name):
                return job, True
            while True:
                probe = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used",
                                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
                if probe.returncode:
                    raise RuntimeError(f"GPU {gpu} unavailable: {probe.stderr}")
                if int(probe.stdout.strip()) < 2500:
                    break
                time.sleep(30)
            script, flags, _ = jobs[job]
            argv = [sys.executable, script, "--model", model, "--gpu", gpu, *shlex.split(flags)]
            return job, run(name, argv, gpu)
        finally:
            available.put(gpu)

    passed = {}
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, job, model) for job in jobs for model in MODELS]
        for f in as_completed(futures):
            job, ok = f.result()
            passed.setdefault(job, []).append(ok)
    for job, (script, _, flags) in jobs.items():
        if flags and all(passed[job]):
            argv = [sys.executable, script, *shlex.split(flags.format(gpus=",".join(gpus), gpu=gpus[0]))]
            run(f"{job}_analyze", argv)
    if "localization_control" in passed and all(passed["localization_control"]):
        script = HERE / "gpu_run/scripts/run_e2_analyze.py"
        run("localization_control_analyze", [sys.executable, str(script), "--tc-gpus", ",".join(gpus)])
    record("gpu_queue" if args.jobs.stem == "gpu_jobs" else args.jobs.stem, {"state": "finished", "worker_stages": passed})

if __name__ == "__main__":
    main()
