"""Check native logits, image slots, and causal hooks against the full local checkpoint."""

import argparse
import math
import os
from pathlib import Path
import time

import torch
import transformers

from adapter import InterventionSpec, NativeAdapter
from onevision_protocol import CONFIG, ROOT, LIMIT, atomic, base_config, digest, indexed, lines, read, results, SOURCE


def assert_logits(left, right):
    left, right = left.float().cpu(), right.float().cpu()
    torch.testing.assert_close(left, right, rtol=.025, atol=.0625)
    assert torch.equal(left.argmax(-1), right.argmax(-1))


def run(device, output):
    from g_native import PrefillHooks, local_swaps, masks, query_by_layer

    cfg = base_config()
    adapter = NativeAdapter.from_pretrained(cfg["model"], device=device)
    if adapter.device.type == "cpu":
        torch.set_num_threads(int(os.environ.get("MIRAGE_PREFLIGHT_CPU_THREADS", "4")))
    catalogue = indexed(cfg["requests"])
    ids = ["02169948", "181009784"]
    requests = [catalogue[q] for q in ids]
    prompts = cfg["prompts"]
    archived = {(r["condition"], r["arm"], r["question_id"]): r
                for r in lines(results("Native") / "generations.jsonl") if r["question_id"] in ids}
    checked = {}
    recorded = [0, min(5, adapter.n_layers - 1), adapter.n_layers - 1]
    roster = [layer * adapter.heads_per_layer for layer in recorded]
    for mode, condition in (("text", "X"), ("image", "T")):
        print(f"Checking {condition} with full {cfg['model_key']} checkpoint on {adapter.device}", flush=True)
        rows = [{**r, "image_path": r["paths"]["T"] if mode == "image" else None} for r in requests]
        m = adapter.encode(rows, prompts["M"], mode)
        r = adapter.encode(rows, prompts["R"], mode)
        source_mass, pos = masks(adapter, m, rows, condition, "M")
        masks(adapter, r, rows, condition, "R")
        with torch.inference_mode(), adapter.image_cache() as cache:
            native, capture, generated_logits, _ = adapter.generate(m, capture=True, cap=256, audit=True)
            identity, _, identity_logits, norms = adapter.generate(m, donor=capture, indices=roster, cap=256, audit=True)
            assert native == identity and norms == [0.0] * len(rows)
            assert_logits(generated_logits, identity_logits)
            donor_native, donor, _, _ = adapter.generate(r, capture=True, cap=256)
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
                original_rows = [{**v, "image_path": v["paths"]["O"]} for v in rows]
                original = adapter.encode(original_rows, prompts["M"], mode)
                with PrefillHooks(adapter, original, observe=("out", "rotary"), layers=recorded) as clean:
                    adapter.prefill_logits(original)
                local_swaps(receiver, clean, roster, source_mass, pos, adapter.positions(original))
        assert cache["hits"] >= 1 if mode == "image" else cache["hits"] == 0
        rendered = adapter.render(adapter.processor, rows[0]["question"], prompts["M"], mode, adapter.integration)
        answer_ids = adapter.answer_token_ids(rendered, "None", single=True)
        assert answer_ids
        archive_match = {}
        for arm, answers in (("M", native), ("R1_neutral", donor_native)):
            archive_match[arm] = [all(a[k] == archived[condition, arm, q][k] for k in (
                                  "input_ids", "output_token_ids", "finish_reason"))
                                  for q, a in zip(ids, answers, strict=True)]
            assert all(archive_match[arm]), (condition, arm, [(q, a["response"], archived[condition, arm, q]["response"])
                                                               for q, a in zip(ids, answers, strict=True)])
        checked[condition] = {"archive_round_trip_token_match": archive_match, "input_shape": list(m["input_ids"].shape), "patch_norms": write_norms,
                              "native_none_token_ids": list(answer_ids), "native_self_patch": True,
                              "native_attention_reconstruction": condition == "T", "image_cache": cache,
                              "greedy_first_token_ids": [item["first_token_id"] for item in native]}
        if native[0]["finish_reason"] == "eos":
            one = adapter.encode(rows[:1], prompts["M"], mode)
            transfer = donor[:1].detach().clone()
            gate = torch.full((adapter.n_heads,), .5, device=adapter.device, requires_grad=True)
            teacher = {**rows[0], "group_id": ids[0], "prompt": prompts["M"], "modality": mode,
                       "input_ids": one["input_ids"][0].tolist(), "target_ids": native[0]["output_token_ids"]}
            loss = adapter.teacher_forced_loss([teacher], InterventionSpec("soft_interchange", gate, transfer, ids[:1]))["loss"]
            grad, = torch.autograd.grad(loss, gate)
            assert bool(torch.isfinite(grad).all()) and grad.norm() > 0
            checked[condition]["teacher_forcing_gate_grad_norm"] = float(grad.norm())
        print(f"Passed {condition} tests", flush=True)
    record = {"complete": True, "full_checkpoint_weights": True, "model": cfg["model"],
              "revision": cfg["revision"], "device": str(adapter.device), "qids": ids,
              "geometry": list(adapter.geometry), "identity": adapter.identity, "checks": checked,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "native_archive_configuration_sha256": digest(SOURCE / "G0/CONFIG.json"),
              "adapter_sha256": digest(ROOT / "adapter.py"),
              "model_integration_sha256": digest(ROOT / f"model_{cfg['model_key']}.py"),
              "smoke_sha256": digest(ROOT / "adapter_smoke.py")}
    if adapter.device.type == "cuda":
        record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(adapter.device)
        assert record["peak_reserved_bytes"] <= LIMIT
    atomic(output, record)
    adapter.close()


def gpu_stage(cards):
    from e_jobs import source_tools

    gpu = cards.split(",")[0]
    cfg = base_config()
    folder = results("Adapter")
    output = folder / "GPU_PREFLIGHT.json"
    supervisor, _, _, _ = source_tools()
    supervisor.HERE = folder
    receipt = supervisor.supervise("adapter", [gpu], str(time.time_ns()),
        {gpu: [str(ROOT / "adapter_smoke.py"), "--device", "cuda:0", "--output", str(output)]},
        lambda: {"proof_written": output.is_file()}, model_path=cfg["model"])
    telemetry = read(receipt)
    proof = read(output)
    assert telemetry["error"] is None and telemetry["codes"] == {gpu: 0} and proof["complete"]
    assert telemetry["peak_device_bytes"][gpu] <= LIMIT and proof["revision"] == cfg["revision"]
    atomic(folder / "GPU_MEMORY.json", {"receipt": str(receipt), "sha256": digest(receipt),
                                        "whole_card_peak_bytes": telemetry["peak_device_bytes"][gpu]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", nargs="?", choices=("Adapter",))
    cli.add_argument("--gpus")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.stage:
        gpu_stage(args.gpus)
    else:
        run(args.device, args.output or results("Adapter") / "CPU_PREFLIGHT.json")
