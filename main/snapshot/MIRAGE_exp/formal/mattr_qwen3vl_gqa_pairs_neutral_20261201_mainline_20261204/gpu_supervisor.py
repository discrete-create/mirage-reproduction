"""Launch owned resident workers on H20 cards with adequate whole-card headroom."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
from subprocess import Popen
import sys
import time

from gpu_shared import LIMIT, MIN_ALLOCATOR, allocator_bytes, devices_used, stop_group
from onevision_protocol import atomic as save

HERE = Path.cwd()


def supervise(stage, devices, tag, worker_args, progress, model_path=None):
    out = HERE / "telemetry" / tag / stage
    out.mkdir(parents=True, exist_ok=True)
    starting_limit = 44_000_000_000 if stage == "donor" else 40_000_000_000
    initial = devices_used(devices)
    peak = initial.copy()
    caps = {gpu: allocator_bytes(used, starting_limit) for gpu, used in initial.items()}
    if min(caps.values()) < MIN_ALLOCATOR:
        raise RuntimeError(f"Insufficient whole-card memory headroom for {stage}: {initial}")
    shared = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "PYTORCH_ALLOC_CONF": "expandable_segments:True", "PYTHONDONTWRITEBYTECODE": "1"}
    if model_path is not None:
        shared["MIRAGE_MATTR_MODEL_PATH"] = str(model_path)
    rendezvous = str(out / f"DIST_STORE_{os.getpid()}_{time.time_ns()}")
    workers, status = {}, {}
    error = None
    started = time.monotonic()
    receipt_path = out / "GPU_RECEIPT.json"

    def stop(sig, _frame):
        raise InterruptedError(f"Received signal {sig}")

    signal.signal(signal.SIGTERM, stop)
    with ExitStack() as cleanup:
        telemetry = cleanup.enter_context((out / "GPU_USAGE.jsonl").open("a", encoding="utf-8", buffering=1))
        try:
            for rank, gpu in enumerate(devices):
                env = {**shared, "CUDA_VISIBLE_DEVICES": gpu, "MIRAGE_DOCHALLU_ALLOCATOR": str(caps[gpu]),
                       "MIRAGE_MATTR_ALLOCATOR_BYTES": str(caps[gpu]), "RANK": str(rank),
                       "WORLD_SIZE": str(len(devices)), "MATTR_RENDEZVOUS": rendezvous}
                log = cleanup.enter_context((out / f"GPU_{gpu}.log").open("a", encoding="utf-8"))
                command = [sys.executable, "-Bu", *worker_args[gpu]]
                workers[gpu] = Popen(command, env=env, stdout=log, stderr=log, start_new_session=True)
            save(out / "WORKERS.json", {"driver": os.getpid(), "workers": {g: p.pid for g, p in workers.items()}})
            last = -7.0
            while True:
                live = devices_used(devices)
                for gpu, used in live.items():
                    peak[gpu] = max(peak[gpu], used)
                assert max(peak.values()) <= LIMIT, (stage, peak)
                elapsed = time.monotonic() - started
                telemetry.write(json.dumps({"elapsed_seconds": round(elapsed, 3), "whole_device_bytes": live}) + "\n")
                codes = {g: p.poll() for g, p in workers.items()}
                if any(v not in (None, 0) for v in codes.values()):
                    raise RuntimeError(f"{stage} worker exit {codes}; logs in {out}")
                current = progress()
                done = all(v == 0 for v in codes.values())
                if elapsed - last >= 7 or done:
                    status = {"stage": stage, "tag": tag, "elapsed_seconds": round(elapsed, 3), "codes": codes,
                              "whole_device_bytes": live, "peak_device_bytes": peak, **current}
                    save(out / "STATUS.json", status)
                    save(HERE / f"{stage.upper()}_STATUS.json", status)
                    last = elapsed
                if done:
                    break
                time.sleep(0.8)
        except BaseException as exc:
            error = repr(exc)
            raise
        finally:
            for p in workers.values():
                stop_group(p)
            save(receipt_path, {"stage": stage, "status": status, "whole_device_limit": LIMIT,
                                "before_device_bytes": initial, "peak_device_bytes": peak, "after_device_bytes": devices_used(devices),
                                "allocator_caps": caps, "codes": {g: p.returncode for g, p in workers.items()},
                                "worker_pids": {g: p.pid for g, p in workers.items()},
                                "elapsed_seconds": time.monotonic() - started, "error": error})
    return receipt_path
