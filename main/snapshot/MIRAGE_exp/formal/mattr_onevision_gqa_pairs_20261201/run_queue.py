"""Run the OneVision GPU stages and CPU review in separate lanes."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

from gpu_admission import available_inventory
from onevision_protocol import CONFIG, DEPLOY, LIMIT, RANDOM_GROUPS, ROOT, SOURCE, atomic, digest, freeze, read, results


PLAN = ROOT / "QUEUE.json"
STATUS = ROOT / "QUEUE_STATUS.json"
CPU_STATUS = ROOT / "QUEUE_CPU_STATUS.json"
PYTHON = DEPLOY / ".venv/bin/python"
WAIT_SECONDS = 30
STAGES = (
    ("Adapter", "adapter_smoke.py", True),
    ("Native", "e_pipeline.py", True),
    ("MAttr", "e_pipeline.py", True),
    ("Disjoint", "e_pipeline.py", True),
    ("E1", "e_pipeline.py", True),
    ("E5", "e_pipeline.py", True),
    ("E2", "e_pipeline.py", True),
    ("E3", "e_pipeline.py", True),
    ("E4", "e_pipeline.py", True),
    ("E6_packets", "e_pipeline.py", False),
    ("E6", "review_e6.py", False),
    ("G0", "g_pipeline.py", True),
    ("M1", "g_pipeline.py", True),
    ("G1", "g_pipeline.py", True),
    ("G2", "g_pipeline.py", True),
    ("G3", "g_pipeline.py", True),
    ("G4", "g_pipeline.py", True),
)
CPU_INPUTS = ("E1", "E2", "E4")


def specification():
    predecessor = SOURCE / "G4"
    return {
        "experiment": "LLaVA-OneVision-2-8B-Instruct native GQA replication",
        "config_sha256": digest(CONFIG),
        "predecessor": {
            "path": str(predecessor),
            "experiment": "Qwen3-VL G4",
            "config_sha256": digest(predecessor / "CONFIG.json"),
        },
        "stages": [{"name": name, "entrypoint": script, "gpu": gpu,
                    "requires": "E4" if name == "G0" else previous}
                   for (name, script, gpu), previous in zip(STAGES, [None, *(r[0] for r in STAGES[:-1])], strict=True)],
        "max_gpus": 8,
        "random_groups_per_family": RANDOM_GROUPS,
        "max_whole_card_bytes": LIMIT,
        "judging": read(CONFIG)["judge"],
    }


def register():
    freeze()
    plan = specification()
    if PLAN.exists():
        if read(PLAN) != plan:
            raise ValueError("Existing OneVision queue has a different frozen plan")
    else:
        atomic(PLAN, plan)
    return plan


def state(current, phase, *, status_file=STATUS, **metadata):
    atomic(status_file, {
        "model": "LLaVA-OneVision-2-8B-Instruct", "state": phase,
        "updated_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
        "queue_sha256": digest(PLAN), "current_stage": current, **metadata,
    })


def predecessor_status(plan):
    item = plan["predecessor"]
    source = Path(item["path"])
    status = read(source / "STATUS.json")
    if digest(source / "CONFIG.json") != item["config_sha256"]:
        raise ValueError("The preceding Qwen G4 configuration changed")
    if status["state"] != "complete":
        return status
    proof = source / "SUMMARY.json"
    if status.get("summary_sha256") != digest(proof) or not (source / "REPORT_ZH.md").is_file():
        raise ValueError("The preceding Qwen G4 completion receipt is invalid")
    return status


def verified_stage(stage, config_sha):
    proof = results(stage) / "COMPLETE.json"
    if not proof.exists():
        return None
    receipt = read(proof)
    if (receipt.get("stage"), receipt.get("state"), receipt.get("config_sha256")) != (stage, "complete", config_sha):
        raise ValueError(f"Stage {stage} does not have a complete receipt for this configuration")
    artifacts = receipt["artifacts_sha256"]
    if not artifacts:
        raise ValueError(f"Stage {stage} completion receipt has no artifacts")
    for path, expected in artifacts.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Stage {stage} artifact has changed: {path}")
    return digest(proof)


def readiness(stage):
    name = stage["name"]
    path = ROOT / "ready" / f"{name}.json"
    if not path.exists():
        return None
    receipt = read(path)
    entrypoint = ROOT / stage["entrypoint"]
    if receipt["stage"] != name or receipt["config_sha256"] != digest(CONFIG) or not entrypoint.is_file():
        raise ValueError(f"Invalid readiness receipt for {name}")
    files = receipt["code_sha256"]
    if str(entrypoint) not in files or any(digest(p) != expected for p, expected in files.items()):
        raise ValueError(f"Readiness code checksums changed for {name}")
    return receipt


def seal_stages(plan, names, code_files):
    files = {str(Path(path).resolve()): digest(path) for path in code_files}
    for entry in plan["stages"]:
        name = entry["name"]
        if name in names:
            source = ROOT / entry["entrypoint"]
            if str(source) not in files:
                raise ValueError(f"The declared code files omit {source}")
            atomic(ROOT / "ready" / f"{name}.json", {"stage": name, "config_sha256": plan["config_sha256"],
                    "code_sha256": files, "entrypoint": entry["entrypoint"]})


def run_stage(stage, gpus, config_sha, completed, *, status_file=STATUS):
    name = stage["name"]
    python = str(PYTHON)
    argv = [python, "-Bu", str(ROOT / stage["entrypoint"]), name]
    if stage["gpu"]:
        argv.extend(["--gpus", ",".join(map(str, gpus))])
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "HF_MODULES_CACHE": str(ROOT / "runtime/hf_modules"),
           "ONEVISION_RUN_ROOT": str(ROOT), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1"}
    if not stage["gpu"]:
        env["CUDA_VISIBLE_DEVICES"] = ""
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"{name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.log"
    with (results(name) / "STAGE.lock").open("a") as lock, path.open("ab") as log:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True, pass_fds=(lock.fileno(),))
        state(name, "running", status_file=status_file, completed=completed,
              physical_gpus=gpus, stage_pid=child.pid, log=str(path))
        try:
            code = child.wait()
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=45)
            raise
    if code:
        raise RuntimeError(f"OneVision {name} exited {code}. See {path}")
    return verified_stage(name, config_sha)


def run_cpu_lane(plan):
    config_sha = plan["config_sha256"]
    completed = {}
    current = "E6_packets"
    try:
        if not all(verified_stage(name, config_sha) for name in CPU_INPUTS):
            raise RuntimeError("CPU review requires completed E1, E2 and E4 receipts")
        for stage in plan["stages"]:
            if stage["gpu"]:
                continue
            current = stage["name"]
            proof = verified_stage(current, config_sha)
            if not proof:
                if readiness(stage) is None:
                    raise RuntimeError(f"Missing CPU review preflight for {current}")
                results(current).mkdir(parents=True, exist_ok=True)
                proof = run_stage(stage, [], config_sha, completed, status_file=CPU_STATUS)
                if not proof:
                    raise RuntimeError(f"Missing CPU stage completion receipt for {current}")
            completed[current] = proof
        state(None, "complete", status_file=CPU_STATUS, completed=completed)
    except BaseException as exc:
        state(current, "failed", status_file=CPU_STATUS, completed=completed,
              error=f"{type(exc).__name__}: {exc}")
        raise


def start_cpu_lane():
    path = ROOT / "logs" / f"CPU_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.log"
    path.parent.mkdir(exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    with path.open("ab") as log:
        return subprocess.Popen([str(PYTHON), "-Bu", __file__, "run-cpu"], cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def supervise_gpu(plan, cpu_workers):
    config_sha = plan["config_sha256"]
    if digest(CONFIG) != config_sha:
        raise ValueError("OneVision configuration does not match this queue")
    while (previous := predecessor_status(plan))["state"] != "complete":
        phase = "blocked_by_qwen_g4" if previous["state"] == "failed" else "waiting_for_qwen_g4"
        state("Adapter", phase, prerequisite_stage=previous.get("stage"),
              prerequisite_state=previous["state"], queued_stages=[p["name"] for p in plan["stages"]])
        time.sleep(WAIT_SECONDS)
    completed = {}
    for stage in plan["stages"]:
        if not stage["gpu"]:
            continue
        name = stage["name"]
        proof = verified_stage(name, config_sha)
        try:
            if not proof:
                while readiness(stage) is None:
                    state(name, "waiting_for_stage_preflight", completed=completed, entrypoint=stage["entrypoint"])
                    time.sleep(WAIT_SECONDS)
                gpus = []
                while not gpus:
                    issue = {}
                    try:
                        gpus = list(available_inventory())[:plan["max_gpus"]]
                    except (OSError, subprocess.SubprocessError, ValueError) as exc:
                        issue["reason"] = str(exc)
                    if not gpus:
                        state(name, "waiting_for_gpu", completed=completed, **issue)
                        time.sleep(WAIT_SECONDS)
                results(name).mkdir(parents=True, exist_ok=True)
                proof = run_stage(stage, gpus, config_sha, completed)
                if not proof:
                    raise RuntimeError(f"Stage {name} finished without the expected completion receipt")
            completed[name] = proof
            if name == "E4":
                cpu_workers.append(start_cpu_lane())
        except BaseException as exc:
            state(name, "failed", completed=completed, error=f"{type(exc).__name__}: {exc}")
            raise
    return completed


def supervise(plan):
    workers = []
    try:
        completed = supervise_gpu(plan, workers)
        if len(workers) != 1:
            raise RuntimeError("Expected one CPU review process after E4")
        if workers[0].poll() is None:
            state("E6", "waiting_for_cpu", completed=completed, cpu_pid=workers[0].pid)
        if workers[0].wait() != 0:
            state("E6", "failed", completed=completed, error=f"See {CPU_STATUS} for the CPU review failure")
            return 1
        for stage in plan["stages"]:
            if not stage["gpu"]:
                name = stage["name"]
                proof = verified_stage(name, plan["config_sha256"])
                if not proof:
                    raise RuntimeError(f"Missing CPU stage completion receipt for {name}")
                completed[name] = proof
        state(None, "complete", completed=completed)
        return 0
    finally:
        for worker in workers:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGTERM)
                worker.wait(timeout=55)


def interrupted(*_):
    raise KeyboardInterrupt


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    sub.add_parser("register")
    sub.add_parser("run")
    sub.add_parser("run-cpu")
    command = sub.add_parser("seal")
    command.add_argument("--stages", required=True)
    command.add_argument("files", nargs="+")
    args = parser.parse_args()
    plan = register() if args.operation == "register" else read(PLAN)
    if args.operation == "seal":
        names = set(args.stages.split(","))
        if not names <= {entry["name"] for entry in plan["stages"]}:
            parser.error("Unknown queue stage")
        seal_stages(plan, names, args.files)
    elif args.operation == "run":
        signal.signal(signal.SIGTERM, interrupted)
        with (ROOT / "QUEUE.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise SystemExit(supervise(plan))
    elif args.operation == "run-cpu":
        signal.signal(signal.SIGTERM, interrupted)
        with (ROOT / "QUEUE_CPU.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_cpu_lane(plan)
    else:
        print(f"Registered {len(plan['stages'])} stages in {PLAN}", flush=True)


if __name__ == "__main__":
    main()
