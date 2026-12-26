"""Apply a per-device allocator cap, then run the official Torchcast CLI."""

import json
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"torchcast_decision_deploy"))
import decide
import runtime

official_worker = runtime._worker


def capped_worker(gpu, model, jobs, results):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    try:
        import torch

        limit = json.loads(os.environ["MIRAGE_DOCHALLU_ALLOCATORS"])[str(gpu)]
        fraction = limit / torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, fraction), 0)
    except Exception:
        results.put(("fatal", gpu, traceback.format_exc()))
        return
    official_worker(gpu, model, jobs, results)


if __name__ == "__main__":
    runtime._worker = capped_worker
    decide.main()
