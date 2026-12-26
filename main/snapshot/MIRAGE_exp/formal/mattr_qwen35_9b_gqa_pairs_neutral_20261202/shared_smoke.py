"""Verify resident native generation and local Torchcast while a peer holds GPU memory."""

from argparse import ArgumentParser
import os
import select
import subprocess
import sys

from e_jobs import batches, generate, source_tools
from gpu_shared import LIMIT, devices_used, stop_group
from native_pipeline import key_rows
from onevision_protocol import CONFIG, REVISION, atomic, digest, indexed, read, results

PEER_BYTES = 1_500_000_000
PEER_CODE = """
import signal
import torch
reserved = torch.ones(1500000000, device="cuda:0", dtype=torch.uint8)
torch.cuda.synchronize()
print("READY", flush=True)
signal.pause()
"""


def run(gpu):
    output = results("Adapter") / "SHARED_GPU_PREFLIGHT.json"
    if output.is_file():
        existing = read(output)
        if (existing["complete"] and existing["revision"] == REVISION
                and all(digest(path) == checksum for path, checksum in existing["artifacts_sha256"].items())):
            return existing
    cfg = read(CONFIG)
    requests, gold = (indexed(cfg[key]) for key in ("requests", "gold_manifest"))
    source_tools()
    from g_common import score

    folder = results("Adapter") / "shared_smoke"
    before = devices_used([gpu])[gpu]
    peer = subprocess.Popen([sys.executable, "-Bu", "-c", PEER_CODE], start_new_session=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                            stdout=subprocess.PIPE, text=True)
    try:
        if not select.select([peer.stdout], [], [], 90)[0] or peer.stdout.readline().strip() != "READY":
            raise RuntimeError(f"Shared GPU smoke peer did not reserve memory on GPU {gpu}")
        peer_baseline = devices_used([gpu])[gpu]
        assert peer_baseline - before >= PEER_BYTES
        qids = [next(q for q, row in requests.items() if row["split"] == split) for split in ("train", "val")]
        raw = generate(cfg, requests, folder, batches(cfg, requests, ("T",), qids), [
            {"arm": "M", "prompt": "M", "variant": "p01"},
            {"arm": "R1_neutral", "prompt": "R", "variant": "p01"},
        ], [gpu])
        index = key_rows(raw)
        assert len(index) == 4 and peer.poll() is None
        scored = score(folder, "native", index.values(), gold, [int(gpu)])
        assert len(key_rows(scored)) == len(index) and peer.poll() is None
        generation_receipts = list(folder.glob("telemetry/*/*/GPU_RECEIPT.json"))
        judge_receipts = list(folder.glob("judging/native/*/GPU_RECEIPT.json"))
        assert len(generation_receipts) == len(judge_receipts) == 1
        gen, judge = read(generation_receipts[0]), read(judge_receipts[0])
        assert gen["before_device_bytes"][gpu] >= PEER_BYTES and judge["whole_card_start_bytes"][gpu] >= PEER_BYTES
        peak = max(gen["peak_device_bytes"][gpu], judge["whole_card_peak_bytes"][gpu])
        assert peak <= LIMIT
    finally:
        stop_group(peer)
        peer.stdout.close()
    return atomic(output, {
        "complete": True, "revision": REVISION, "gpu": gpu, "peer_baseline_bytes": peer_baseline,
        "whole_card_peak_bytes": peak, "peer_alive_after_workers": True, "before_peer_bytes": before,
        "after_releasing_peer_bytes": devices_used([gpu])[gpu],
        "artifacts_sha256": {str(p): digest(p) for p in [*generation_receipts, *judge_receipts, raw, scored]},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True)
    print(run(parser.parse_args().gpu), flush=True)
