"""Run one real GQA row through the reused E and G worker entry points."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import os
from time import monotonic

from batch_sweep import card_bytes, telemetry
from gpu_shared import MIN_ALLOCATOR, allocator_bytes
from onevision_protocol import LIMIT, MODEL, REVISION, ROOT, atomic, base_config, digest, read, results


def probe(qid=None):
    import numpy as np
    import torch

    from e_controls import patch_arm
    from e_jobs import generate_batch
    import g_worker
    from g_native import bank
    from onevision_protocol import lines

    cfg = base_config()
    worker = g_worker.Worker(cfg, int(os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"]))
    if qid is None:
        screening = read(results("Adapter") / "TORCHCAST_PREFLIGHT.json")
        qid = next(q for q in screening["sample_selected_qids"]["train"] if worker.data[q]["paths"].get("S"))
    if not worker.data[qid]["paths"].get("S"):
        raise ValueError(f"Real sham control unavailable for preflight question {qid}")
    print(f"Checking E and G worker operations on GQA {qid}", flush=True)
    qids = [qid]
    geometry = cfg["geometry"]
    last = len(geometry["full_attention_layers"]) - 1
    slots = (last - 1, last)
    layers = [geometry["full_attention_layers"][i] for i in slots]
    roster = [i * geometry["heads"] for i in slots]

    def task(kind, pairs, **kwargs):
        return worker.execute({"kind": kind, "qids": qids, "encodings": pairs, "prefill_budget": 6000, **kwargs})

    traces = {}
    with torch.inference_mode():
        for condition in ("T", "X"):
            patched = generate_batch(cfg, worker.data, worker.model, {
                "condition": condition, "qids": qids, "arms": [
                    patch_arm("forward", roster, condition, prompt="M", donor="R", direction="forward"),
                    patch_arm("reverse", roster, condition, prompt="R", donor="M", direction="reverse"),
                ],
            })
            assert all(row["output_token_ids"] and row["swap_l2"] > 0 and row["finish_reason"] == "eos"
                       for row in patched)
            traces[f"E_generation_{condition}_technical_check"] = {
                row["arm"]: row["swap_l2"] for row in patched
            }
        captured = task("capture", [("T", "M")], roster=roster, top=roster, retain_out=True,
                        include_residual=True, rin_layers=layers, rotated=True)
        assert captured["q"].shape == captured["out"].shape == (1, 2, geometry["head_dim"])
        assert all(np.isfinite(captured[key]).all() for key in ("q", "out", "rin", "residual", "qread", "logit"))
        traces["G1_capture"] = {key: list(value.shape) for key, value in captured.items()}
        traces["G1_residual_dtype"] = str(captured["residual"].dtype)
        m1 = task("m1", [("O", "R"), ("T", "R")], roster=roster, strong=roster)
        assert m1["T_top32"].shape == (1, 4, 3) and m1["O_residual"].shape == (1, geometry["layers"], 3)
        traces["M1"] = {"q_k_v_kv": list(m1["T_top32"].shape), "residual": list(m1["O_residual"].shape)}
        basis = results("Adapter") / "WORKER_BASIS.npz"
        g_worker.save_np(basis, basis=np.eye(len(roster) * geometry["head_dim"], 1, dtype=np.float32))
        g2 = task("g2", [("S", "R"), ("T", "R")], prompt="R", union=roster, top=roster,
                  basis_bank=str(basis), choices={
                      "native": {"condition": "S", "operation": "native", "generate": True},
                      "swap": {"condition": "S", "operation": "full", "donor": "T", "generate": True},
                      "projected": {"condition": "S", "operation": "project", "donor": "T",
                                    "basis": "basis", "generate": True},
                  })
        assert len(g2) == 3 and all(np.isfinite(row["p_none"]) and len(row["output_token_ids"]) for row in g2)
        traces["G2_query_swap"] = {v["arm"]: v["p_none"] for v in g2}
        native_encodings = {role: worker.encode(qids, "T", role) for role in ("M", "R")}
        read_out = {role: worker.prefill(encoding, observe=("out",), layers=layers)[1]
                    for role, encoding in native_encodings.items()}
        difference = bank(read_out["R"].values, roster, "out") - bank(read_out["M"].values, roster, "out")
        directions = results("Adapter") / "WORKER_DIRECTIONS.npz"
        g_worker.save_np(directions, same_question_difference=g_worker.cpu(difference[0]))
        g3 = task("g3", [("T", "M"), ("T", "R")], condition="T", top=roster, donors=["R"],
                  direction_bank=str(directions), choices={
                      "paired": {"operation": "cache", "donor": "R"},
                      "fixed": {"operation": "add", "roster": roster, "vector": "same_question_difference", "dose": .5},
                  })
        assert len(g3) == 2 and all(np.isfinite(row["p_none"]) and row["output_token_ids"] for row in g3)
        traces["G3_output_end_writes"] = {row["arm"]: row["p_none"] for row in g3}
        raw_path = results("Adapter") / "native_smoke/T_candidates/generations.jsonl"
        rows_for_native = ({row["arm"]: row for row in lines(raw_path) if row["question_id"] == qid}
                           if raw_path.is_file() else {})
        worker.native_rows = {}
        for arm, role in (("M", "M"), ("R1_neutral", "R")):
            native = rows_for_native.get(arm)
            if native is None:
                native = worker.model.generate(native_encodings[role], cap=256)[0][0]
            worker.native_rows["T", arm, qid] = {**{k: v for k, v in native.items() if k != "input_ids"},
                                                "condition": "T", "arm": arm, "question_id": qid}
        readouts = results("Adapter") / "WORKER_READOUTS.npz"
        g_worker.save_np(readouts, query_w=np.zeros(len(roster) * geometry["head_dim"], np.float32),
                         query_b=np.float32(0), residual_w=np.zeros(geometry["hidden_size"], np.float32),
                         residual_b=np.float32(1))
        residual_layer = layers[0] - 1
        g4 = task("g4", [("T", "M"), ("T", "R")], condition="T", top=roster, union=roster,
                  signal_prompt="M", residual_layer=residual_layer, readouts=str(readouts),
                  directions=str(directions), vector="same_question_difference", donor="R", alpha=.5,
                  primary_write="fixed", signals={"query": {"kind": "query", "heads": roster},
                  "residual": {"kind": "residual"}}, gates={"query": {"b": 0, "tau": 1, "forms": ["soft"]}})
        gated = next(row for row in g4 if row["arm"] == "query_soft")
        assert gated["gate_strength"] == .5 and gated["output_token_ids"] and np.isfinite(gated["p_none"])
        traces["G4_two_pass_write"] = {"prefill_residual_absolute_decoder_layer": residual_layer,
                                       "gate": gated["gate_strength"], "p_none": gated["p_none"]}
    worker.model.close()
    return qid, traces


def run(gpu, qid=None):
    output = results("Adapter") / "GPU_WORKER.json"
    sources = {str(p): digest(p) for p in (
        ROOT / "worker_smoke.py", ROOT / "e_jobs.py", ROOT / "g_worker.py", ROOT / "adapter.py", ROOT / "g_native.py",
    )}
    if output.is_file():
        existing = read(output)
        if (existing["complete"] and existing["source_sha256"] == sources
                and (qid is None or existing["qid"] == qid)):
            return existing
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
            question, traces = probe(qid)
        finally:
            stop.set()
            monitor.result()
    return atomic(output, {
        "complete": True, "model": str(MODEL), "revision": REVISION, "gpu": gpu, "qid": question,
        "whole_card_start_bytes": baseline, "whole_card_peak_bytes": peak[0], "whole_card_limit_bytes": LIMIT, "allocator_cap_bytes": allocator,
        "checks": traces, "elapsed_seconds": monotonic() - start,
        "source_sha256": sources,
    })


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--qid")
    args = ap.parse_args()
    print(run(args.gpu, args.qid), flush=True)
