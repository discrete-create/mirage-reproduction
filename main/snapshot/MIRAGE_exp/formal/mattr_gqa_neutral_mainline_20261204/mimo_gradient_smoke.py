"""Replay the earlier MiMo step-zero failure without updating model or gate weights."""

from argparse import ArgumentParser
from contextlib import nullcontext
import os
from pathlib import Path
import signal
import sys
from threading import Event, Thread

from run_queue import FORMAL, ROOT, atomic, digest, read


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "MIMO_GRADIENT_SMOKE.json")
    parser.add_argument("--diagnostic", action="store_true", help="Use explicit numerical settings instead of the training worker policy")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--sdpa", choices=("default", "math", "no-flash"), default="default")
    parser.add_argument("--compare", type=Path, nargs="*", default=(), help="Include earlier diagnostic receipts")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "7":
        parser.error("Run with CUDA_VISIBLE_DEVICES=7 while holding the queue's GPU lane lock")
    if not args.diagnostic and (args.deterministic or args.sdpa != "default"):
        parser.error("Explicit numerical settings require --diagnostic")
    previous = FORMAL / "mattr_mimo_vl7b_gqa_pairs_neutral_20261202_full_20261203/results/MAttr/T"
    workspace = FORMAL / "mattr_mimo_vl7b_gqa_pairs_neutral_20261202_mainline_20261204"
    sys.path[:0] = [str(workspace), str(FORMAL / "mirage_circuits_v22_20261116")]

    import pynvml
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from adapter import DonorStore, InterventionSpec, OneVisionAdapter
    from e_train import configure_deterministic_training
    from onevision_protocol import MODEL, REVISION
    from src.discovery.mattr.sigmoid_topk import sigmoid_topk
    from src.discovery.training.common import QuestionStream
    from src.discovery.training.train import load_target_pairs

    cfg_path = previous / "protocol/TRAIN_CONFIG.json"
    cfg = read(cfg_path)
    targets = previous / "data/TRAIN_TARGETS_J16.jsonl"
    assert digest(targets) == cfg["data"]["targets_sha256"]
    assert cfg["model"]["revision"] == REVISION
    groups, records = load_target_pairs(targets)
    indices = QuestionStream(len(groups), 10000 + cfg["optimization"]["primary_seed"]).take(4)
    ids = [groups[i] for i in indices]
    assert ids == ["0112189", "13494489", "13460727", "12839353"]
    torch.set_num_threads(1)
    if args.diagnostic:
        torch.use_deterministic_algorithms(args.deterministic)
    else:
        configure_deterministic_training()
    torch.manual_seed(cfg["optimization"]["primary_seed"])
    pynvml.nvmlInit()
    card = pynvml.nvmlDeviceGetHandleByIndex(7)
    initial_used = pynvml.nvmlDeviceGetMemoryInfo(card).used
    limit_bytes = 80_000_000_000
    allocator = min(40_000_000_000, limit_bytes - 4_000_000_000 - initial_used)
    if allocator < 20_000_000_000:
        raise ValueError("GPU 7 has insufficient room for the numerical replay")
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(allocator)
    stopped = Event()
    peak = initial_used

    def sample_memory():
        nonlocal peak
        while not stopped.is_set():
            peak = max(peak, pynvml.nvmlDeviceGetMemoryInfo(card).used)
            if peak > limit_bytes:
                print(f"GPU 7 exceeded the whole-device limit: {peak} bytes", file=sys.stderr, flush=True)
                os.kill(os.getpid(), signal.SIGTERM)
            stopped.wait(0.1)

    monitor = Thread(target=sample_memory, daemon=True)
    monitor.start()
    try:
        torch.cuda.set_device(0)
        engine = OneVisionAdapter.from_pretrained(MODEL, "cuda:0", torch.bfloat16, cfg["model"]["attention_backend"])
        donor_cache = DonorStore()
        scores = torch.nn.Parameter(torch.zeros(engine.n_heads, device=engine.device, dtype=torch.float32))
        modes = {
            "math": [SDPBackend.MATH],
            "no-flash": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH],
        }
        backend = sdpa_kernel(modes[args.sdpa]) if args.sdpa in modes else nullcontext()
        traces = []

        def forward(qid, donor):
            gates = sigmoid_topk(scores, 637, temperature=cfg["mattr"]["temperature"],
                                 iterations=cfg["mattr"]["bisection_iterations"])
            return engine.teacher_forced_loss([records[qid, "M"]], InterventionSpec("soft_interchange", gates, donor, [qid]))

        try:
            with backend:
                for qid in ids:
                    donor = donor_cache.get(records[qid, "R"])
                    result = forward(qid, donor)
                    loss = result["loss"]
                    gradient, = torch.autograd.grad(loss, scores, retain_graph=True)
                    same_graph, = torch.autograd.grad(loss, scores, retain_graph=True)
                    same_graph_again, = torch.autograd.grad(loss, scores, retain_graph=True)
                    scaled, = torch.autograd.grad(loss / 4, scores)

                    scores.grad = None
                    replayed = forward(qid, donor)
                    replayed["loss"].backward()
                    traces.append({
                        "qid": qid, "gradient": gradient.cpu(), "same_graph": same_graph.cpu(),
                        "same_graph_again": same_graph_again.cpu(), "unscaled_replay": scores.grad.cpu(),
                        "scaled_comparison": 4 * scaled.cpu(), "mean_nll": float(loss.detach()),
                        "replayed_mean_nll": float(replayed["loss"].detach()),
                        "token_nll_max_abs_error": float((result["token_nll"][0] - replayed["token_nll"][0]).abs().max().detach()),
                    })
                    print(f"Measured {qid}", flush=True)
        finally:
            engine.close()
    finally:
        stopped.set()
        monitor.join()
        peak = max(peak, pynvml.nvmlDeviceGetMemoryInfo(card).used)
        pynvml.nvmlShutdown()

    def error(observed, expected):
        delta = observed - expected
        return {"max_abs": float(delta.abs().max()),
                "relative_l2": float(delta.norm() / expected.norm().clamp_min(1e-12))}

    limit = torch.finfo(torch.bfloat16).eps / 2
    checks = ("same_graph", "same_graph_again", "unscaled_replay", "scaled_comparison")
    means = {key: torch.stack([row[key] for row in traces]).mean(dim=0) for key in ("gradient", *checks)}
    aggregate = {key: error(means[key], means["gradient"]) for key in checks}
    loss_error = abs(sum(row["mean_nll"] - row["replayed_mean_nll"] for row in traces) / len(traces))
    finite = all(torch.isfinite(row[key]).all().item() for row in traces for key in means)
    passed = finite and loss_error < limit and peak <= limit_bytes and all(
        aggregate[key]["max_abs"] < 1e-6 or aggregate[key]["relative_l2"] < limit for key in checks[:-1]
    )
    report = {"passed": passed, "scope": "historical four-example numerical replay, no parameter update",
              "physical_gpu": 7, "ids": ids, "k": 637, "relative_limit": limit, "mean_nll_error": loss_error,
              "model_revision": REVISION, "targets_sha256": cfg["data"]["targets_sha256"],
              "train_config_sha256": digest(cfg_path), "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
              "probe_sha256": digest(__file__), "worker_sha256": digest(workspace / "e_train.py"),
              "adapter_sha256": digest(workspace / "adapter.py"), "sdpa": args.sdpa,
              "mode": "diagnostic" if args.diagnostic else "training_worker_policy",
              "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
              "allocator_cap_bytes": allocator, "whole_device_limit_bytes": limit_bytes,
              "whole_device_initial_bytes": initial_used, "whole_device_peak_bytes": peak,
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(), **aggregate,
              "per_example": [
                  {**{key: value for key, value in row.items() if key not in means},
                   **{key: error(row[key], row["gradient"]) for key in checks}}
                  for row in traces
              ]}
    if args.compare:
        report["diagnostics"] = {path.stem: {"receipt_sha256": digest(path), **read(path)} for path in args.compare}
    atomic(args.output, report)
    if not passed:
        raise RuntimeError(f"MiMo gradient replay failed: {args.output}")


if __name__ == "__main__":
    main()
