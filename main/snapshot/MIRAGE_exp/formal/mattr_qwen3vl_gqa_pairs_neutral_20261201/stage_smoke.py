"""Exercise the Qwen E and G workers on one eligible training question."""

from argparse import ArgumentParser
import os
import time

import numpy as np
import torch

from e_controls import patch_arm
from e_jobs import generate_batch, source_tools
from g_worker import Worker, save_np
from onevision_protocol import CONFIG, LIMIT, ROOT, atomic, digest, read, results

OUT = ROOT / "preflight" / "stages"


def probe():
    cfg = read(CONFIG)
    worker = Worker(cfg, int(os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"]))
    qid = next(q for q in cfg["text_mattr_qids"] if q in set(cfg["fit_qids"]))
    qids = [qid]
    roster = [34 * 32, 35 * 32]

    def task(kind, pairs, **kwargs):
        return worker.execute({"kind": kind, "qids": qids, "encodings": pairs, "prefill_budget": 6000, **kwargs})

    checks = {}
    with torch.inference_mode():
        e1 = generate_batch(cfg, worker.data, worker.model, {"condition": "T", "qids": qids, "arms": [
            patch_arm("forward", roster, "T", prompt="M", donor="R", direction="forward"),
            patch_arm("reverse", roster, "T", prompt="R", donor="M", direction="reverse")]})
        e4 = generate_batch(cfg, worker.data, worker.model, {"condition": "O", "qids": qids, "arms": [
            patch_arm("original", roster, "O"), patch_arm("target_donor", roster, "O", donor_condition="T")]})
        assert all(row["finish_reason"] == "eos" and row["swap_l2"] > 0 for row in e1 + e4)
        checks["E1_E4_E5_shared_patch"] = [(r["arm"], r["swap_l2"]) for r in e1 + e4]
        cap = task("capture", [("T", "M")], roster=roster, top=roster, retain_out=True,
                   include_residual=True, rin_layers=[34, 35], rotated=True)
        assert cap["q"].shape == cap["out"].shape == (1, 2, 128)
        checks["G1_capture"] = {key: list(value.shape) for key, value in cap.items()}
        m1 = task("m1", [("O", "R"), ("T", "R")], roster=roster, strong=roster)
        assert m1["T_top32"].shape == (1, 4, 3) and m1["O_residual"].shape == (1, 36, 3)
        checks["M1"] = {"Q_K_V_KV": list(m1["T_top32"].shape), "residual": list(m1["O_residual"].shape)}
        bank = OUT / "BASIS.npz"
        save_np(bank, basis=np.eye(256, 1, dtype=np.float32))
        g2 = task("g2", [("S", "R"), ("T", "R")], prompt="R", union=roster, top=roster,
                  basis_bank=str(bank), choices={
                      "native": {"condition": "S", "operation": "native", "generate": True},
                      "swap": {"condition": "S", "operation": "full", "donor": "T", "generate": True},
                      "projected": {"condition": "S", "operation": "project", "donor": "T",
                                    "basis": "basis", "generate": True}})
        assert len(g2) == 3 and all(np.isfinite(row["p_none"]) for row in g2)
        checks["G2_query_swap"] = {row["arm"]: row["p_none"] for row in g2}
        vectors = OUT / "DIRECTION.npz"
        save_np(vectors, direction=np.full((2, 128), .1, dtype=np.float32))
        g3 = task("g3", [("T", "M"), ("T", "R")], direction_bank=str(vectors), condition="T",
                  donors=["R"], top=roster, choices={
                      "R/cache": {"operation": "cache", "donor": "R"},
                      "R/v_ev/1": {"operation": "add", "roster": roster, "vector": "direction", "dose": 1}})
        assert len(g3) == 2 and all(row["output_token_ids"] for row in g3)
        checks["G3_cache_and_direction"] = {row["arm"]: row["finish_reason"] for row in g3}
        readouts = OUT / "READOUT.npz"
        save_np(readouts, query_w=np.zeros(256, np.float32), query_b=np.array(0, np.float32))
        g4 = task("g4", [("T", "M"), ("T", "R")], readouts=str(readouts), condition="T",
                  signal_prompt="M", residual_layer=33, top=roster, union=roster,
                  directions=str(vectors), vector="direction", alpha=1., primary_write="fixed", donor="R",
                  signals={"query": {"kind": "query", "heads": roster}},
                  gates={"query": {"forms": ["soft"], "b": 0., "tau": 1., "thresholds": {"hard": 0.}}})
        index = {row["arm"]: row for row in g4}
        assert index["native"]["native_ref_arm"] == "M"
        assert index["prompt_neutral"]["native_ref_arm"] == "R1_neutral"
        assert index["query_soft"]["gate_strength"] == .5
        checks["G4_native_reuse_and_gated_write"] = {"arms": list(index), "gate": index["query_soft"]["gate_strength"]}
    worker.model.close()
    peak = torch.cuda.max_memory_reserved()
    assert peak <= LIMIT
    atomic(OUT / "GPU_WORKER.json", {"complete": True, "qid": qid, "config_sha256": digest(CONFIG),
                                    "checks": checks, "peak_cuda_reserved_bytes": peak,
                                    "code_sha256": {name: digest(ROOT / name) for name in (
                                        "e_jobs.py", "g_worker.py", "g_native.py", "stage_smoke.py")}})


def supervise(gpu):
    supervisor, _, _, _ = source_tools()
    supervisor.HERE = OUT
    cfg = read(CONFIG)
    proof = supervisor.supervise("worker_preflight", [gpu], str(time.time_ns()),
        {gpu: [str(ROOT / "stage_smoke.py"), "--worker"]},
        lambda: {"proof_written": (OUT / "GPU_WORKER.json").is_file()}, model_path=cfg["model"])
    telemetry = read(proof)
    assert telemetry["error"] is None and telemetry["codes"] == {gpu: 0}
    atomic(OUT / "GPU_MEMORY.json", {"receipt": str(proof), "sha256": digest(proof),
        "whole_card_peak_bytes": telemetry["peak_device_bytes"][gpu]})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", default="2")
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    if args.worker:
        probe()
    else:
        supervise(args.gpu)
