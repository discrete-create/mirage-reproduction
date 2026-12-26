"""Continue with Gemma 4 after the four-model soft-gate run completes."""

from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
from shutil import copy2, disk_usage
import subprocess
from tempfile import TemporaryDirectory
import time

import run_queue as q


WORK = q.FORMAL / "mattr_gemma4_12b_gqa_pairs_neutral_20261206_mainline_20261204"
MODEL = q.FORMAL.parents[1] / "models/gemma-4-12b-it"
PYTHON = WORK / ".venv-vllm/bin/python"
ADAPTER = WORK / "results/Adapter"
REVISION = "a69a4a15fe6a1b5a51373df662c1472be9b67683"
STAGED = Path("/dev/shm/mirage-gemma4-12b-a69a4a15") / MODEL.name
DEVICES = (0, 1, 2, 3, 4, 7)
STATUS = WORK / "GEMMA4_QUEUE_STATUS.json"
ENTRY = {"key": "gemma4_12b", "directory": MODEL.name, "workspace": str(WORK),
         "revision": REVISION, "python": str(PYTHON), "source_receipt": str(ADAPTER / "VLLM_SMOKE.json")}


def state(phase, **fields):
    q.atomic(STATUS, {"phase": phase, **fields})
    print(phase, fields, flush=True)


def launch(script, args, phase, *, settings=None, lease=None):
    log = WORK / "logs" / f"{phase}.log"
    state(phase, log=str(log))
    env = q.settings(ENTRY, phase, DEVICES)
    env.update(settings or {})
    with log.open("ab") as output:
        child = subprocess.run([str(PYTHON), "-Bu", str(script), *args], env=env, cwd=WORK,
                               stdout=output, stderr=subprocess.STDOUT,
                               pass_fds=(lease.fileno(),) if lease else ())
    if child.returncode:
        raise RuntimeError(f"{phase} exited {child.returncode}. See {log}")


def wait_for_soft_gate():
    progress = q.ROOT / "RANK4_X_SOFT_GATE_STATUS.json"
    state("waiting_for_four_model_soft_gate", dependency=str(progress))
    while True:
        current = q.read(progress)
        if all(v["state"] == "complete" for v in current.values()):
            return
        if all(v["state"] in ("complete", "failed", "waiting_for_gpus") for v in current.values()):
            raise RuntimeError(f"The four-model soft-gate run is incomplete: {progress}")
        time.sleep(20)


def pinned_checkpoint():
    path = ADAPTER / "CHECKPOINT.json"
    if path.is_file():
        return
    weight = MODEL / "model.safetensors"
    with weight.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = stream.read(size)
    staged_receipt = STAGED / "STAGING_RECEIPT.json"
    weight_hash = q.read(staged_receipt)["weight_sha256"] if staged_receipt.is_file() else q.digest(weight)
    manifest = {"source": str(MODEL), "revision": REVISION,
                "metadata_sha256": {p.name: q.digest(p) for p in MODEL.iterdir()
                                    if p.is_file() and p.suffix in (".json", ".jinja")},
                "weight_shards": {weight.name: {"size": weight.stat().st_size,
                                                "sha256": weight_hash,
                                                "header_sha256": sha256(header).hexdigest()}}}
    q.atomic(path, manifest)


def stage_checkpoint():
    marker = STAGED / "STAGING_RECEIPT.json"
    if marker.is_file():
        return
    files = {p.name: p.stat().st_size for p in MODEL.iterdir()
             if p.is_file() and p.suffix in (".json", ".jinja", ".safetensors")}
    if disk_usage("/dev/shm").free < sum(files.values()) + 3 * 1024**3:
        return
    state("staging_checkpoint_locally", bytes=sum(files.values()))
    STAGED.mkdir(parents=True, exist_ok=True)
    for name, size in files.items():
        local = STAGED / name
        source = MODEL / name
        partial = local.with_suffix(local.suffix + ".tmp")
        copy2(source, partial)
        if partial.stat().st_size != size:
            raise RuntimeError(f"Truncated local checkpoint file: {source}")
        partial.replace(local)
    weight_hash = q.digest(STAGED / "model.safetensors")
    q.atomic(marker, {"source": str(MODEL), "revision": REVISION, "sizes": files, "weight_sha256": weight_hash})


def wait_for_environment():
    state("waiting_for_cuda12_vllm_environment")
    installed = WORK / "VLLM_CU129_INSTALL_COMPLETE.json"
    while not installed.is_file():
        time.sleep(20)
    if q.read(installed)["exit_code"] != 0:
        raise RuntimeError(f"CUDA 12 vLLM installation failed. See {WORK / 'logs/VLLM_CU129_INSTALL.log'}")
    check = subprocess.run([str(PYTHON), "-c", "import accelerate, sklearn, threadpoolctl"], capture_output=True)
    if check.returncode:
        logfile = WORK / "logs/PROBE_DEPENDENCIES.log"
        with logfile.open("ab") as output:
            install = subprocess.run([str(PYTHON), "-m", "pip", "install", "--no-cache-dir",
                                      "--index-url", "https://pypi.org/simple",
                                      "accelerate==1.12.0", "scikit-learn==1.8.0", "threadpoolctl==3.6.0"],
                                     stdout=output, stderr=subprocess.STDOUT)
        if install.returncode:
            raise RuntimeError(f"Probe dependencies failed to install. See {logfile}")


def with_gpu(callback):
    while not (lease := q.claim_gpu_lane()):
        time.sleep(15)
    with lease:
        callback(lease)


def preflight():
    def check(lease):
        devices = q.admitted_cards(DEVICES, "Gemma4Preflight", ENTRY)
        if not devices:
            raise RuntimeError("No admitted GPU for Gemma 4 preflight")
        env = {"CUDA_VISIBLE_DEVICES": str(devices[0]), "MIRAGE_MATTR_ALLOCATOR_BYTES": "40000000000",
               "PYTORCH_ALLOC_CONF": "expandable_segments:True", "USE_HUB_KERNELS": "NO",
               "VLLM_USE_FLASHINFER_SAMPLER": "0",
               "PATH": os.pathsep.join((str(PYTHON.parent), os.environ["PATH"]))}
        errors = []
        if not (ADAPTER / "VLLM_SMOKE.json").is_file():
            try:
                with TemporaryDirectory(prefix="mirage-g4-", dir="/tmp") as rpc:
                    launch(WORK / "preflight_gemma4.py", ["vllm"], "vllm_smoke",
                           settings={**env, "VLLM_RPC_BASE_PATH": rpc}, lease=lease)
            except RuntimeError as error:
                errors.append(str(error))
        if not (ADAPTER / "BATCH_PROFILE.json").is_file():
            try:
                launch(WORK / "preflight_gemma4.py", ["profile"], "formal_batch_profile", settings=env, lease=lease)
            except RuntimeError as error:
                errors.append(str(error))
        if errors:
            raise RuntimeError(" | ".join(errors))
    with_gpu(check)


def run():
    for name, directory in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache"), ("TRITON_CACHE_DIR", "cache/triton")):
        path = WORK / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    with (WORK / "GEMMA4_QUEUE.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            wait_for_soft_gate()
            wait_for_environment()
            stage_checkpoint()
            preflight()
            pinned_checkpoint()
            state("registering")
            with (q.ROOT / "QUEUE.lock").open("a") as registry_lock:
                fcntl.flock(registry_lock, fcntl.LOCK_EX)
                cmd = [str(PYTHON), "-Bu", str(WORK / "model_stage.py"), "prepare"]
                proc = subprocess.run(cmd, env=q.settings(ENTRY, "prepare", DEVICES), cwd=WORK,
                                      text=True, capture_output=True)
                if proc.returncode:
                    raise RuntimeError(f"Model plan failed: {proc.stderr}")
                proof = json.loads(proc.stdout)
                proof.update(revision=REVISION, state="cpu_preflight_complete", model_key=ENTRY["key"],
                             original_registration_sha256={ENTRY["source_receipt"]: q.digest(ENTRY["source_receipt"])},
                             batch_profile_sha256=q.digest(ADAPTER / "BATCH_PROFILE.json"),
                             code_sha256={str(p): q.digest(p) for p in WORK.glob("*.py")})
                q.atomic(WORK / "FULL_PREFLIGHT.json", proof)
                registry = q.read(q.REGISTRY)
                registry["models"] = [row for row in registry["models"] if row["key"] != ENTRY["key"]] + [ENTRY]
                q.atomic(q.REGISTRY, registry)
                state("steps_1_to_6", log=str(q.STATUS))
                original = q.stage_command

                def stage_command(model, stage, devices):
                    if model["key"] == ENTRY["key"] and stage == "Rank4ModalityAlignment":
                        return [str(PYTHON), "-Bu", str(WORK / "gemma4_alignment.py")]
                    return original(model, stage, devices)

                q.stage_command = stage_command
                if q.command_run(registry, [ENTRY], DEVICES, "ACLResidualProbe"):
                    raise RuntimeError(f"One or more Gemma 4 mainline stages failed: {WORK / 'RUN_STATE.json'}")
            def gate(lease):
                cards = q.admitted_cards(DEVICES, "Rank4XSoftGate", ENTRY)
                for script, phase in (("rank4_x_always_harm.py", "rank4_always"), ("rank4_x_soft_gate.py", "rank4_soft")):
                    launch(q.ROOT / script, ["run", "--gpus", ",".join(map(str, cards))], phase, lease=lease)
            with_gpu(gate)
            state("complete")
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            previous = q.read(STATUS)
            state("failed", previous=previous, error=str(error))
            raise


if __name__ == "__main__":
    run()
