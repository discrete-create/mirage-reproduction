"""Measure H20 headroom and supervise local Torchcast without excluding peer workloads."""

from contextlib import suppress
import fcntl
from full_workers import configured_devices
import json
import os
from pathlib import Path
import signal
import subprocess
import time

LIMIT = 80_000_000_000
HEADROOM = 4_000_000_000
MIN_ALLOCATOR = 20_000_000_000


def inventory():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=8).splitlines()
    parsed = [tuple(value.strip() for value in row.split(",")) for row in rows]
    return {int(index): (uuid, name, int(memory) * 2**20) for index, uuid, name, memory in parsed if int(index) in configured_devices()}


def devices_used(devices):
    present = inventory()
    return {device: present[int(device)][2] for device in devices}


def allocator_bytes(baseline, requested=LIMIT):
    return min(requested, LIMIT - baseline - HEADROOM)


def available_inventory():
    ordered = sorted(inventory().items(), key=lambda card: (card[1][2], card[0]))
    return {gpu: (uuid, used, frozenset()) for gpu, (uuid, name, used) in ordered
            if 0 <= gpu < 8 and "H20" in name and allocator_bytes(used) >= MIN_ALLOCATOR}


def stop_group(child):
    if child.poll() is not None:
        return
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def invoke_torchcast(judge, out, gpus):
    with (out / "RUN.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "DECISIONS.jsonl").is_file():
            assert judge.read(out / "GPU_RECEIPT.json")["exit_code"] == 0
            return
        assert (out / "CASES.jsonl").is_file()
        start = time.monotonic()
        present = devices_used(gpus)
        caps = {gpu: allocator_bytes(used, judge.CAP) for gpu, used in present.items()}
        if any(cap < MIN_ALLOCATOR for cap in caps.values()):
            raise RuntimeError(f"Torchcast GPUs have insufficient headroom: {present}")
        command = [str(judge.DEPLOY / ".venv/bin/python"), "-Bu", str(judge.ADAPTER),
                   "--input", str(out / "CASES.jsonl"), "--output", str(out / "DECISIONS.jsonl"),
                   "--gpus", ",".join(map(str, gpus)), "--batch-config", str(judge.DEPLOY / "batch_config.json")]
        stage = judge.FORMAL / "mattr_qwen3vl_gqa_r_paraphrases_20261126/TORCHCAST_LOCAL_STAGE_PATH"
        if stage.is_file():
            staged = Path(stage.read_text().strip())
            if (staged / "READY").is_file():
                command += ["--model", str(staged)]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MIRAGE_DOCHALLU_ALLOCATORS": json.dumps(caps), "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
        env.pop("CUDA_VISIBLE_DEVICES", None)
        child = subprocess.Popen(command, env=env, start_new_session=True)
        print(f"Official Torchcast PID {child.pid}, caps {caps}", flush=True)
        peak = present.copy()
        error = None
        try:
            while True:
                for gpu, used in devices_used(gpus).items():
                    peak[gpu] = max(peak[gpu], used)
                if max(peak.values()) > LIMIT:
                    raise RuntimeError(f"Torchcast whole-card memory exceeded the limit: {peak}")
                if child.poll() is not None:
                    break
                time.sleep(.5)
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            stop_group(child)
            judge.save(out / "GPU_RECEIPT.json", {
                "workflow": "official Torchcast CLI through allocator setup wrapper",
                "model": judge.JUDGE_MODEL, "model_revision": judge.JUDGE_REV,
                "device_limit_bytes": LIMIT, "caps_bytes_before_load": caps,
                "whole_card_start_bytes": present, "whole_card_peak_bytes": peak,
                "whole_card_after_exit_bytes": devices_used(gpus), "exit_code": child.returncode,
                "error": error, "elapsed_seconds": time.monotonic() - start, "command": command,
            })
        if child.returncode:
            raise SystemExit(child.returncode)
