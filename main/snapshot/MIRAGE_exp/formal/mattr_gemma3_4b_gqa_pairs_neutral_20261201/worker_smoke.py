"""Run one real GQA row through the reused E and G worker entry points."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import os
from time import monotonic

from batch_sweep import card_bytes, telemetry
from gpu_shared import MIN_ALLOCATOR, allocator_bytes
from onevision_protocol import LIMIT, MODEL, REVISION, ROOT, atomic, base_config, digest, results


def probe():
    import numpy as np
    import torch

    from e_controls import patch_arm
    from e_jobs import generate_batch
    import g_worker

    cfg = base_config()
    worker = g_worker.Worker(cfg, int(os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"]))
    qid = next(q for q in ("19981483", "02169948", "181009784", "001002258")
               if worker.data[q]["paths"].get("S"))
    qids = [qid]
    geometry = cfg["geometry"]
    last = geometry["layers"] - 1
    layers = [last - 1, last]
    roster = [layer * geometry["heads"] for layer in layers]

    def task(kind, pairs, **kwargs):
        return worker.execute({"kind": kind, "qids": qids, "encodings": pairs, "prefill_budget": 6000, **kwargs})

    traces = {}
    with torch.inference_mode():
        patched = generate_batch(cfg, worker.data, worker.model, {"condition": "T", "qids": qids, "arms": [
            patch_arm("forward", roster, "T", prompt="M", donor="R", direction="forward"),
            patch_arm("reverse", roster, "T", prompt="R", donor="M", direction="reverse"),
        ]})
        assert all(row["output_token_ids"] and row["swap_l2"] > 0 for row in patched)
        traces["E_generation"] = {row["arm"]: row["swap_l2"] for row in patched}
        captured = task("capture", [("T", "M")], roster=roster, top=roster, retain_out=True,
                        include_residual=True, rin_layers=layers, rotated=True)
        assert captured["q"].shape == captured["out"].shape == (1, 2, geometry["head_dim"])
        assert all(np.isfinite(captured[key]).all() for key in ("q", "out", "rin", "residual", "qread", "logit"))
        traces["G1_capture"] = {key: list(value.shape) for key, value in captured.items()}
        traces["G1_residual_dtype"] = str(captured["residual"].dtype)
        m1 = task("m1", [("O", "R"), ("T", "R")], roster=roster, strong=roster)
        assert m1["T_top32"].shape == (1, 4, 3) and m1["O_residual"].shape == (1, geometry["layers"], 3)
        traces["M1"] = {"q_k_v_kv": list(m1["T_top32"].shape), "residual": list(m1["O_residual"].shape)}
        bank = results("Adapter") / "WORKER_BASIS.npz"
        g_worker.save_np(bank, basis=np.eye(len(roster) * geometry["head_dim"], 1, dtype=np.float32))
        g2 = task("g2", [("S", "R"), ("T", "R")], prompt="R", union=roster, top=roster,
                  basis_bank=str(bank), choices={
                      "native": {"condition": "S", "operation": "native", "generate": True},
                      "swap": {"condition": "S", "operation": "full", "donor": "T", "generate": True},
                      "projected": {"condition": "S", "operation": "project", "donor": "T",
                                    "basis": "basis", "generate": True},
                  })
        assert len(g2) == 3 and all(np.isfinite(row["p_none"]) and len(row["output_token_ids"]) for row in g2)
        traces["G2_query_swap"] = {v["arm"]: v["p_none"] for v in g2}
    worker.model.close()
    return qid, traces


def run(gpu):
    start = monotonic()
    baseline = card_bytes(gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise RuntimeError(f"GPU {gpu} is incorrectly assigned")
    allocator = allocator_bytes(baseline)
    if allocator < MIN_ALLOCATOR:
        raise RuntimeError(f"GPU {gpu} lacks memory headroom at a baseline of {baseline} bytes")
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(allocator)
    stop, peak = Event(), [baseline]
    with ThreadPoolExecutor(max_workers=1) as pool:
        monitor = pool.submit(telemetry, gpu, stop, peak)
        try:
            question, traces = probe()
        finally:
            stop.set()
            monitor.result()
    return atomic(results("Adapter") / "GPU_WORKER.json", {
        "complete": True, "model": str(MODEL), "revision": REVISION, "gpu": gpu, "qid": question,
        "whole_card_start_bytes": baseline, "whole_card_peak_bytes": peak[0], "whole_card_limit_bytes": LIMIT, "allocator_cap_bytes": allocator,
        "checks": traces, "elapsed_seconds": monotonic() - start,
        "source_sha256": {str(p): digest(p) for p in (
            ROOT / "worker_smoke.py", ROOT / "e_jobs.py", ROOT / "g_worker.py", ROOT / "adapter.py",
        )},
    })


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=int, required=True)
    print(run(ap.parse_args().gpu), flush=True)
