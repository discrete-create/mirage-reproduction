"""Capture the five omitted short-phrase patch readouts using their original protocols."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
CORE_PATH = BASE / "experiments/intersection_circuit_validation"
sys.path.insert(0, str(CORE_PATH / "scripts"))
MODELS = ("qwen3vl", "gemma3_4b")
HX_ARMS = {"T_nat_patch_XAUDIT_HX": "audit", "T_nat_patch_Xnat_HX": "nat"}
C_ARMS = [
    ("E7_nat", "C_full", "full", "audit"),
    ("E7_nat_textdonor", "C_full", "full", "nat"),
    ("E7_nat", "C_rank4", "r4", "audit"),
]


def publish_json(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def capture(model, gpu):
    import core_runner as core

    core.gpu_setup(gpu)
    import numpy as np
    import torch
    from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear
    from verified_checkpoint import bind_qwen_checkpoint

    manifest = core.load_frozen_manifest(model)
    cfg = manifest["cfg"]
    roster = core.read_json(CORE_PATH / "head_rosters.json")[model]
    assert set(roster["C"]) <= set(manifest["x_indices"])
    assert cfg["revision"] == roster["revision"]
    assert core.sha256_file(manifest["basis_path"]) == roster["basis_sha256"]
    _, _, adapter, _ = core.load_model_stack(model)
    checkpoint = bind_qwen_checkpoint(adapter, cfg) if model == "qwen3vl" else None

    ids = sorted({r["question_id"] for r in core.read_jsonl(
        core.NAT_BASE / f"natprompt_scored_{model}.jsonl") if r["condition_name"] == "T_nat"})
    assert len(ids) == 300 and set(ids) <= set(cfg["holdout_qids"])
    deep_path = core.NAT / f"gens_{model}.jsonl"
    deep_history = {(r["condition_name"], r["question_id"]): r for r in core.read_jsonl(deep_path)
                    if r["condition_name"] in HX_ARMS}
    assert len(deep_history) == 600
    deep_request_path = (core.BASE / "MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125"
                         / "sham_expanded_20261204/REQUESTS.jsonl")
    requests_deep = {r["question_id"]: r for r in core.read_jsonl(deep_request_path)}
    requests_e7 = {r["question_id"]: r for r in core.read_jsonl(cfg["requests"])}
    hx_order = sorted(ids, key=lambda q: int(np.prod(requests_deep[q].get("image_grid_thw", [1, 20, 20])))) if model == "qwen3vl" else ids
    e7_root = CORE_PATH / "per_sample_results" / "core" / model
    e7_history = {}
    for stage in ("E7_nat", "E7_nat_textdonor"):
        saved = sorted((e7_root / stage).glob("[0-9]*.jsonl"))
        e7_history[stage] = [core.read_jsonl(path) for path in saved]
        assert e7_history[stage]
    batch_size = 48 if model == "qwen3vl" else 72
    prompts = {"audit": cfg["prompts"]["R"], "nat": core.NAT_PROMPT}
    output = []
    mismatches = []
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])

    def validate(generated, reference, fields, condition, question):
        for field in fields:
            if generated[field] != reference[field]:
                raise ValueError(f"{model} {condition} {question}: replay mismatch for {field}")

    try:
        patch_qwen_conv3d_to_linear(engine.model)
        live = core.Live(model, manifest, engine, roster)
        for start in range(0, len(hx_order), batch_size):
            batch = hx_order[start:start + batch_size]
            for condition, donor_name in HX_ARMS.items():
                donor = live.capture(live.encode(requests_deep, batch, "X", prompts[donor_name]))
                enc = live.encode(requests_deep, batch, "T", core.NAT_PROMPT)
                # Use the original adapter full-head intervention for generation. All
                # readout heads belong to H_X, so their post-write values equal the
                # BF16 donor exactly. The adapter's own capture is before its write.
                donor = donor.to(device=engine.device, dtype=torch.bfloat16)
                with torch.inference_mode():
                    gen, _, _, _ = engine.generate(enc, indices=manifest["x_indices"],
                                                   donor=donor, cap=20, measure=False)
                z = live.z(donor)
                # Independently capture the actual post-patch coordinates with the
                # equivalent full-head external hook, registered before the observer.
                external, patched, _ = live.generate(enc, 20, donor=donor,
                    heads=manifest["x_indices"], kind="full", capture=True)
                assert torch.equal(live.z(patched), z), (model, condition, start)
                assert all(a["output_token_ids"] == b["output_token_ids"]
                           for a, b in zip(gen, external, strict=True))
                for q, generated, score in zip(batch, gen, z, strict=True):
                    ref = deep_history[condition, q]
                    if any(generated[field] != ref[field] for field in ("response", "finish_reason")):
                        mismatches.append(dict(condition=condition, question_id=q,
                            replay={field: generated[field] for field in ("response", "finish_reason")},
                            historical={field: ref[field] for field in ("response", "finish_reason")}))
                    output.append(dict(model=model, condition=condition, question_id=q,
                                       donor=donor_name, z=float(score), response=generated["response"]))
            print(model, "HX", start + len(batch), "checked; mismatches =", len(mismatches), flush=True)
        publish_json(OUT / f"{model}_replay_diagnostics.jsonl", mismatches)
        for stage, arm, kind, donor_name in C_ARMS:
            condition = f"{stage}/{arm}"
            for historical in e7_history[stage]:
                refs = [r for r in historical if r["condition_name"] == arm]
                batch = [r["question_id"] for r in refs]
                assert batch and set(batch) <= set(ids)
                enc = live.encode(requests_e7, batch, "T", core.NAT_PROMPT)
                with engine.image_cache(max_entries=2):
                    donor = live.capture(live.encode(requests_e7, batch, "X", prompts[donor_name]))
                    gen, states, _ = live.generate(enc, 20, donor=donor, heads=roster["C"],
                                                   kind=kind, capture=True)
                if kind == "full":
                    assert torch.equal(live.z(donor), live.z(states)), condition
                fields = ("input_ids", "output_token_ids", "response", "finish_reason", "none_margin")
                for q, generated, ref in zip(batch, gen, refs, strict=True):
                    bad_fields = [field for field in fields if generated[field] != ref[field]]
                    if bad_fields:
                        mismatches.append(dict(condition=condition, question_id=q, fields=bad_fields,
                            replay={field: generated[field] for field in bad_fields},
                            historical={field: ref[field] for field in bad_fields}))
                    output.append(dict(model=model, condition=condition, question_id=q,
                                       donor=donor_name, z=generated["z"], response=generated["response"]))
            print(model, condition, "300 historical rows checked; mismatches =", len(mismatches), flush=True)
            publish_json(OUT / f"{model}_replay_diagnostics.jsonl", mismatches)
    finally:
        engine.close()
        print(model, "peak allocated", torch.cuda.max_memory_allocated(),
              "peak reserved", torch.cuda.max_memory_reserved(), flush=True)
    keys = {(r["condition"], r["question_id"]) for r in output}
    conditions = {*HX_ARMS, *(f"{stage}/{arm}" for stage, arm, _, _ in C_ARMS)}
    assert len(output) == 1500 and keys == {(condition, q) for condition in conditions for q in ids}
    assert all(math.isfinite(r["z"]) for r in output)
    if mismatches:
        publish_json(OUT / f"{model}_activation_confirmed.jsonl", output)
        raise ValueError(f"{model}: {len(mismatches)} replay differences; candidate readouts and diagnostics saved")
    publish_json(OUT / f"{model}.jsonl", output)
    publish_json(OUT / f"{model}_receipt.jsonl", [dict(model=model, gpu=gpu, revision=cfg["revision"],
        n=len(ids), reference_generation_hash=core.sha256_file(deep_path), checkpoint_replica=checkpoint,
        frozen_basis_sha256=roster["basis_sha256"], shared_heads_equal_donor_under_full_C=True)])


def summarize():
    results = []
    for model in MODELS:
        with (OUT / f"{model}.jsonl").open() as handle:
            rows = [json.loads(line) for line in handle]
        for condition in dict.fromkeys(r["condition"] for r in rows):
            values = [r["z"] for r in rows if r["condition"] == condition]
            assert len(values) == 300
            results.append(dict(model=model, condition=condition, n=len(values), mean_z=fmean(values)))
    assert len(results) == 10
    temporary = OUT / "mean_z.tmp"
    with temporary.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary.replace(OUT / "mean_z.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--gpu")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.model and args.gpu:
        capture(args.model, args.gpu)
    else:
        parser.error("pass --summarize or both --model and --gpu")
