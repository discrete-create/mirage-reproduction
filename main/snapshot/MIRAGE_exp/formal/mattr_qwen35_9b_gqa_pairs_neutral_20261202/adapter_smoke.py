"""Check native logits, image slots, and causal hooks against the full local checkpoint."""

import argparse
import math
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import torch
import transformers

from adapter import InterventionSpec, NativeAdapter
from onevision_protocol import ROOT, LIMIT, SHARED, atomic, base_config, digest, indexed, results


def assert_logits(left, right):
    left, right = left.float().cpu(), right.float().cpu()
    torch.testing.assert_close(left, right, rtol=.025, atol=.0625)
    assert torch.equal(left.argmax(-1), right.argmax(-1))


def run(device):
    from g_native import PrefillHooks, local_swaps, masks, query_by_layer

    cfg = base_config()
    adapter = NativeAdapter.from_pretrained(cfg["model"], device=device)
    if adapter.device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("MIRAGE_PREFLIGHT_CPU_THREADS", "4")))
    catalogue = indexed(cfg["requests"])
    ids = ["001002258", "001002929"]
    requests = [catalogue[q] for q in ids]
    prompts = cfg["prompts"]
    checked = {}
    slots = (0, 1, len(adapter.attention_layers) - 1)
    recorded = [adapter.attention_layers[slot] for slot in slots]
    roster = [slot * adapter.heads_per_layer for slot in slots]
    for mode, condition in (("text", "X"), ("image", "T")):
        print(f"Checking {condition} with full {cfg['model_key']} checkpoint on {adapter.device}", flush=True)
        rows = [{**r, "image_path": r["paths"]["T"] if mode == "image" else None} for r in requests]
        m = adapter.encode(rows, prompts["M"], mode)
        r = adapter.encode(rows, prompts["R"], mode)
        source_mass, pos = masks(adapter, m, rows, condition, "M")
        masks(adapter, r, rows, condition, "R")
        rotary_axes = pos["position_ids"][1:]
        if mode == "image":
            offsets = rotary_axes[:, 0, pos["image"][0]]
            assert len(torch.unique(offsets[0])) == 1
            assert len(torch.unique(offsets[1])) > 1 and len(torch.unique(offsets[2])) > 1
        else:
            assert torch.equal(rotary_axes[0], rotary_axes[1]) and torch.equal(rotary_axes[0], rotary_axes[2])
        with torch.inference_mode(), adapter.image_cache() as cache:
            native, capture, generated_logits, _ = adapter.generate(m, capture=True, cap=256, audit=True)
            identity, _, identity_logits, norms = adapter.generate(m, donor=capture, indices=roster, cap=256, audit=True)
            assert native == identity and norms == [0.0] * len(rows)
            assert_logits(generated_logits, identity_logits)
            donor, _ = adapter.collect_wo(r)
            _, _, _, write_norms = adapter.generate(m, donor=donor, indices=roster, cap=256, audit=True)
            assert all(math.isfinite(v) and v > 0 for v in write_norms), write_norms
            with PrefillHooks(adapter, m, observe=("out", "rotary"), layers=recorded) as receiver:
                uncached = adapter.prefill_logits(m)
            assert_logits(generated_logits, uncached)
            query = receiver.rotated_bank(roster)
            mass = receiver.source_masses(roster, source_mass, pos["valid"])
            assert bool(torch.isfinite(mass).all())
            assert query.shape == (len(rows), len(roster), adapter.head_dim)
            q = torch.stack([receiver.values["q"][layer][:, 0] for layer in recorded], 1)
            with PrefillHooks(adapter, m, layers=recorded, query=query_by_layer(roster, q)):
                assert_logits(uncached, adapter.prefill_logits(m))
            if condition == "T":
                local_swaps(receiver, receiver, roster, source_mass, pos, pos)
        assert cache["hits"] >= 1 if mode == "image" else cache["hits"] == 0
        rendered = adapter.render(adapter.processor, rows[0]["question"], prompts["M"], mode, adapter.integration)
        answer_ids = adapter.answer_token_ids(rendered, "None", single=True)
        assert answer_ids
        checked[condition] = {"input_shape": list(m["input_ids"].shape), "patch_norms": write_norms,
                              "native_none_token_ids": list(answer_ids), "native_self_patch": True,
                              "native_attention_reconstruction": condition == "T", "image_cache": cache,
                              "mrope_shape": list(pos["position_ids"].shape),
                              "visual_slots_per_row": [len(slots) for slots in pos["image"]],
                              "greedy_first_token_ids": [item["first_token_id"] for item in native]}
        idx = next(i for i, item in enumerate(native) if item["finish_reason"] == "eos")
        target = native[idx]
        group = ids[idx]
        transfer = donor[idx:idx + 1].detach().clone()
        base = {**rows[idx], "group_id": group, "prompt": prompts["M"], "modality": mode,
                "input_ids": target["input_ids"], "target_ids": target["output_token_ids"],
                "condition": condition}
        donor_row = {**base, "prompt": prompts["R"],
                     "input_ids": adapter.encode([rows[idx]], prompts["R"], mode)["input_ids"][0].tolist()}
        actual_donor, _ = adapter.collect_wo(adapter.encode([rows[idx]], prompts["R"], mode))
        proof = adapter.validate_native(base, donor_row, actual_donor)
        gate = torch.full((adapter.n_heads,), .5, device=adapter.device, requires_grad=True)
        loss = adapter.teacher_forced_loss([base], InterventionSpec("soft_interchange", gate, transfer, [group]))["loss"]
        grad, = torch.autograd.grad(loss, gate)
        assert bool(torch.isfinite(grad).all()) and grad.norm() > 0
        checked[condition].update(
            hard_self_patch_and_zero_write_exact=True,
            training={**proof, "nonzero_finite_gate_gradient": True, "gate_grad_norm": float(grad.norm())},
        )
        print(f"Passed {condition} tests", flush=True)
    record = {"complete": True, "full_checkpoint_weights": True, "model": cfg["model"],
              "revision": cfg["revision"], "device": str(adapter.device), "qids": ids,
              "geometry": list(adapter.geometry), "identity": adapter.identity, "checks": checked,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "source_sha256": {str(path): digest(path) for path in (
                  ROOT / "onevision_protocol.py", ROOT / "adapter.py", ROOT / "adapter_smoke.py",
                  ROOT / "model_qwen35_9b.py", ROOT / "g_native.py", SHARED / "CONFIG.json",
              )}}
    if adapter.device.type == "cuda":
        record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(adapter.device)
        assert record["peak_reserved_bytes"] <= LIMIT
    adapter.close()
    return record


def gpu_stage(gpu):
    from batch_sweep import card_bytes, telemetry
    from gpu_shared import MIN_ALLOCATOR, allocator_bytes

    baseline = card_bytes(gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise RuntimeError(f"GPU {gpu} is incorrectly assigned")
    allocator = allocator_bytes(baseline)
    if allocator < MIN_ALLOCATOR:
        raise RuntimeError(f"GPU {gpu} lacks memory headroom at a baseline of {baseline} bytes")
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(allocator)
    peak, stop = [baseline], Event()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        monitor = pool.submit(telemetry, gpu, stop, peak)
        try:
            record = run("cuda:0")
        finally:
            stop.set()
            monitor.result()
    return atomic(results("Adapter") / "GPU_PREFLIGHT.json", {
        **record, "physical_gpu": gpu, "allocator_cap_bytes": allocator, "whole_card_limit_bytes": LIMIT,
        "whole_card_start_bytes": baseline, "whole_card_peak_bytes": peak[0], "elapsed_seconds": time.monotonic() - start,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, required=True)
    print(gpu_stage(cli.parse_args().gpu), flush=True)
