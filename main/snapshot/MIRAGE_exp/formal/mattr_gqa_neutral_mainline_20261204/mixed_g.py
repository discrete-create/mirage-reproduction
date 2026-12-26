"""Release the heavy GPU lane between GPU phases of a model's G stage."""

from contextlib import contextmanager
import fcntl
from functools import wraps
import os
from pathlib import Path
import sys
import time

from full_workers import configured_devices, physical_devices

QUEUE = Path(__file__).resolve().parent
GPU_LANE = QUEUE / "gpu_lane.lock"
CPU_PROBE_LANE = QUEUE / "cpu_probe_lane.lock"


def requested_devices():
    flag = sys.argv.index("--gpus")
    permitted = physical_devices(sys.argv[flag + 1])
    if not set(permitted).issubset(configured_devices()):
        raise ValueError(f"Stage devices {permitted} exceed the configured physical GPU IDs")
    return permitted


def resource(folder, kind, phase):
    from onevision_protocol import atomic

    atomic(folder / "dispatch" / "RESOURCE.json", {"pid": os.getpid(), "resource": kind, "phase": phase})


@contextmanager
def gpu_phase(folder, phase, devices):
    from gpu_shared import available_inventory

    resource(folder, "waiting_gpu", phase)
    try:
        while True:
            with GPU_LANE.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                inventory = available_inventory()
                admitted = tuple(gpu for gpu in devices if gpu in inventory)
                if admitted:
                    resource(folder, "gpu", phase)
                    yield admitted
                    break
            time.sleep(4)
    finally:
        resource(folder, "cpu", phase)


def configure_pipeline():
    import g_pipeline

    pipeline = getattr(g_pipeline, "_core", g_pipeline)
    stage = pipeline.Stage
    if getattr(stage.run_jobs, "mirage_gpu_lane", False):
        return pipeline.main
    original_jobs, original_score, original_status = stage.run_jobs, stage.score, stage.status

    @wraps(original_jobs)
    def run_jobs(ctx, phase, jobs):
        if (ctx.folder / "dispatch" / phase / "COMPLETE.json").is_file():
            return original_jobs(ctx, phase, jobs)
        before = ctx.devices
        with gpu_phase(ctx.folder, phase, before) as admitted:
            ctx.devices = admitted
            try:
                return original_jobs(ctx, phase, jobs)
            finally:
                ctx.devices = before

    @wraps(original_score)
    def score(ctx, phase, raw):
        if (ctx.folder / "judging" / phase / "COMPLETE.json").is_file():
            return original_score(ctx, phase, raw)
        before = ctx.devices
        with gpu_phase(ctx.folder, f"torchcast/{phase}", before) as admitted:
            ctx.devices = admitted
            try:
                return original_score(ctx, phase, raw)
            finally:
                ctx.devices = before

    @wraps(original_status)
    def status(ctx, phase, *args, **kwargs):
        resource(ctx.folder, "cpu", phase)
        return original_status(ctx, phase, *args, **kwargs)

    run_jobs.mirage_gpu_lane = True
    stage.run_jobs, stage.score, stage.status = run_jobs, score, status
    return pipeline.main


def limit_probe_fit(analysis, folder):
    original = analysis.fitted_linear

    @wraps(original)
    def fitted_linear(*args, **kwargs):
        # One long CV fit may use up to 24 cores while extractors continue on the GPU lane.
        resource(folder, "waiting_cpu", "probe_fit")
        with CPU_PROBE_LANE.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            resource(folder, "cpu", "probe_fit")
            return original(*args, **kwargs)

    analysis.fitted_linear = fitted_linear


def main():
    launch(configure_pipeline())


def launch(run):
    from onevision_protocol import results

    if sys.argv[1:2] != ["--help"] and "--help" not in sys.argv:
        requested_devices()
        resource(results(sys.argv[1]), "cpu", "stage_start")
    run()


if __name__ == "__main__":
    main()
