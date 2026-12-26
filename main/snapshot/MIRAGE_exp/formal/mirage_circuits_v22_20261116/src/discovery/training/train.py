"""v2.2 MAttr/CHG short-prefix discovery with durable exact state recovery.

No GPU, model inference, or API work occurs on import. Run only after E0/E1
have been frozen by the primary controller. All generated scores are candidate
rankings for last-prefill-position interventions, not semantic behavior labels.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE))
from src.discovery.training.common import (
    QuestionStream, accumulated_mask_backward, build_optimizer,
    chg_regularization, digest, global_rng_state, load_json, read_jsonl,
    restore_global_rng, roles_from_logits, save_json, save_jsonl, save_torch,
    sha, tensor_tree_cpu,
)


def validate_ready(config_path, targets_path, ready_path, seed):
    config, ready = load_json(config_path), load_json(ready_path)
    for field in ["complete", "cohort_frozen", "e0_adapter_passed",
                  "e1_targets_frozen", "formal_training_allowed"]:
        if ready.get(field) is not True:
            raise RuntimeError(f"E0/E1 readiness field is not true: {field}")
    if ready.get("config_sha256") != sha(config_path) or ready.get("targets_sha256") != sha(targets_path):
        raise RuntimeError("Config or target file differs from the E0/E1 lock")
    cohort = config["data"]["cohort_sha256"]
    if not isinstance(cohort, str) or len(cohort) != 64 or ready.get("cohort_sha256") != cohort:
        raise RuntimeError("Frozen cohort identity does not match the training lock")
    optimization = config["optimization"]
    if seed != optimization["primary_seed"]:
        if seed not in optimization["additional_training_seeds"]:
            raise RuntimeError("Training seed was not prespecified")
        if ready.get("primary_pipeline_verified") is not True:
            raise RuntimeError("Additional seeds await verified primary-seed pipeline")
    if optimization["gradient_checkpointing"] or optimization["use_cache_during_training"]:
        raise RuntimeError("This driver implements the default no-checkpoint/no-cache training profile")
    if optimization["weight_decay"] != 0 or optimization["gate_score_dtype"] != "float32":
        raise RuntimeError("Only the frozen FP32-score, zero-weight-decay profile is supported")
    if config["mattr"]["score_init"] != "zeros" or config["mattr"]["optimizer"] != "Adam":
        raise RuntimeError("Unexpected MAttr initialization or optimizer")
    if config["mattr"]["k_schedule"] != "uniform_integer_1_to_N_minus_1" or config["mattr"]["implicit_threshold_gradient"] is not True:
        raise RuntimeError("Only uniform-budget implicit-gradient MAttr is configured")
    if config["chg"]["optimizer"] != "Adam" or config["chg"]["gate_initial_distribution"] != "uniform_0_1_then_clamp":
        raise RuntimeError("Unexpected CHG optimizer or gate initialization")
    if config["basis"]["training_scope"] != "prompt_last_only":
        raise RuntimeError("Discovery scope must be the last original prompt position")
    return config, ready


def load_target_pairs(path):
    all_rows = read_jsonl(path)
    indexed = {}
    for row in all_rows:
        condition = row["condition"]
        if condition not in {"M", "R"}:
            raise ValueError("Training targets must be the flat frozen M/R schema")
        if str(row.get("target_status", "frozen")).startswith("pending"):
            raise RuntimeError("Pending prefix candidates cannot enter formal training")
        key = (row["group_id"], condition)
        if key in indexed:
            raise ValueError(f"Duplicate frozen training target: {key}")
        if not row["input_ids"] or not all(isinstance(t, int) for t in row["input_ids"]):
            raise ValueError(f"Invalid prompt token IDs: {key}")
        if not all(isinstance(t, int) for t in row["target_ids"]):
            raise ValueError(f"Invalid target token IDs: {key}")
        indexed[key] = row
    groups = sorted({g for g, c in indexed if c == "M"})
    if not groups or set(groups) != {g for g, c in indexed if c == "R"}:
        raise ValueError("The frozen M/R target cohort is empty or unpaired")
    return groups, indexed


def parameter_versions(model):
    return {name: tensor._version for name, tensor in model.named_parameters()}


def assert_frozen(model, versions):
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError("Base-model weights acquired training gradients")
    if parameter_versions(model) != versions:
        raise RuntimeError("A base-model parameter was changed in place")


def collect_donors(adapter, rows, path, identity):
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=False)
        if cached["identity"] != identity:
            raise RuntimeError("Source donor cache identity changed")
    else:
        heads, metadata, audits = [], [], []
        for row in rows:
            source_row = {k: row[k] for k in ["input_ids", "group_id", "condition"]}
            source_row.update({k: row[k] for k in ["cue_id", "r_cue_id"] if k in row})
            result = adapter.collect_clean_donor([source_row], row_layout="training_microbatch_1",
                                                   purpose="training_microbatch")
            if result["heads"].shape != (1, adapter.n_layers, adapter.heads_per_layer, adapter.head_dim):
                raise RuntimeError("Clean donor shape is not the queried head basis")
            # Clone in ordinary mode: inference tensors must not enter the live graph.
            with torch.inference_mode(False):
                heads.append(result["heads"].detach().cpu().clone())
            metadata.extend(result.get("metadata", []))
            audits.append(result.get("audit"))
        cached = {"identity": identity, "group_ids": [r["group_id"] for r in rows],
                  "heads": torch.cat(heads), "metadata": metadata,
                  "audit": audits, "unintervened_prompt_only_source": True}
        save_torch(path, cached)
    if cached["group_ids"] != [r["group_id"] for r in rows]:
        raise RuntimeError("Clean donors are not aligned to recipient questions")
    with torch.inference_mode(False):
        donor = cached["heads"].to(adapter.device).detach().clone()
    if donor.requires_grad or not bool(torch.isfinite(donor).all()):
        raise RuntimeError("Source donor cache is not finite and detached")
    return donor, {"path": str(path), "sha256": sha(path),
                   "identity": identity, "metadata": cached["metadata"]}


def full_prefix_nll(adapter, rows, spec_fn):
    result = []
    with torch.no_grad():
        for index, row in enumerate(rows):
            output = adapter.teacher_forced_loss([row], spec_fn(index))
            value = float(output["loss"])
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite full-cohort prefix NLL")
            result.append({"group_id": row["group_id"], "condition": row["condition"],
                           "target_tokens": len(row["target_ids"]), "mean_NLL": value})
    return result


def train_phase(adapter, spec_class, parameter, rows, *, method, phase, seed,
                steps, lr, end_lr, lam, config, identity, out, donor=None,
                donor_record=None):
    """One phase; warm/plus/minus have independent optimizers and streams."""
    opt_cfg, mattr_cfg = config["optimization"], config["mattr"]
    epsilon = mattr_cfg["adam_epsilon"] if method == "mattr" else 1e-8
    optimizer, scheduler = build_optimizer(parameter, lr, end_lr, steps, epsilon)
    if [id(x) for group in optimizer.param_groups for x in group["params"]] != [id(parameter)]:
        raise RuntimeError("Optimizer contains parameters outside the score vector")
    # Plus and minus deliberately use identical draws from the same initial order.
    data_seed = seed + (20000 if phase == "warm" else 10000)
    stream = QuestionStream(len(rows), data_seed)
    budget_rng = np.random.default_rng(seed + 30000)
    checkpoint_path = out / f"{phase}_CHECKPOINT.pt"
    complete_path = out / f"{phase}_COMPLETE.json"
    phase_identity = {**identity, "phase": phase, "steps": steps,
                      "source_donor_file_sha256": donor_record["sha256"] if donor_record else None,
                      "learning_rate": lr, "end_learning_rate": end_lr, "lambda": lam}
    completed, logs, active_offset = 0, [], 0.0
    if complete_path.exists():
        done = load_json(complete_path)
        if done["phase_identity"] != phase_identity:
            raise RuntimeError("Completed phase belongs to a different configuration")
        with torch.no_grad():
            parameter.copy_(torch.load(out / f"{phase}_FINAL.pt", map_location=parameter.device, weights_only=True))
        return done
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state["phase_identity"] != phase_identity:
            raise RuntimeError("Checkpoint configuration changed; create a versioned run")
        with torch.no_grad():
            parameter.copy_(state["parameter"].to(parameter.device))
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        stream.load_state_dict(state["question_stream"])
        budget_rng.bit_generator.state = state["budget_rng"]
        restore_global_rng(state["global_rng"], parameter.device)
        completed, logs = state["completed_steps"], state["logs"]
        active_offset = state["active_seconds"]
        save_json(out / f"{phase}_RESUMED.json", {"resumed_at": time.time(),
                  "completed_steps": completed, "optimizer_scheduler_rng_order_restored": True,
                  "phase_identity": phase_identity})
    else:
        save_torch(out / f"{phase}_INITIAL.pt", parameter.detach().cpu())
    save_jsonl(out / f"{phase}_LOG.jsonl", logs)
    started = time.monotonic()
    micro_size, accumulation = opt_cfg["micro_batch_size"], opt_cfg["gradient_accumulation_steps"]
    n_heads = adapter.n_heads
    from src.discovery.mattr.sigmoid_topk import sigmoid_topk
    for step in range(completed, steps):
        optimizer.zero_grad(set_to_none=True)
        k = int(budget_rng.integers(1, n_heads)) if method == "mattr" else None
        mask = (sigmoid_topk(parameter, k, temperature=mattr_cfg["temperature"],
                             iterations=mattr_cfg["bisection_iterations"])
                if method == "mattr" else parameter.sigmoid())
        selected = stream.take(micro_size * accumulation)
        batches = [selected[i:i + micro_size] for i in range(0, len(selected), micro_size)]
        micro_audits = []
        def loss_fn(leaf, indices):
            batch = [rows[i] for i in indices]
            if method == "mattr":
                spec = spec_class(kind="soft_interchange", gates=leaf,
                    donor_heads=donor[indices], donor_group_ids=[r["group_id"] for r in batch],
                    donor_cache_keys=[donor_record["metadata"][i]["cache_key"] for i in indices])
            else:
                spec = spec_class(kind="chg", gates=leaf)
            output = adapter.teacher_forced_loss(batch, spec)
            audit = output["audit"]
            if audit["scope"] != "last_prompt_position_only" or not audit["hooks_removed"]:
                raise RuntimeError("Training hook scope or lifecycle is invalid")
            if audit["head_hook_calls"] != [1] * adapter.n_layers or any(audit["MLP_hook_calls"]):
                raise RuntimeError("Teacher forcing did not apply exactly one last-position head hook per layer")
            micro_audits.append(audit)
            return output["loss"]
        metrics = accumulated_mask_backward(mask, batches, loss_fn)
        if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
            raise RuntimeError("Real target loss did not produce a finite score gradient")
        task_gradient = parameter.grad.detach().clone()
        reg = chg_regularization(parameter, lam, config["chg"]["regularizer_logit_clip"]) if method == "chg" else parameter.sum() * 0
        reg.backward()
        regularizer_gradient = parameter.grad.detach() - task_gradient
        norm = float(torch.nn.utils.clip_grad_norm_([parameter], opt_cfg["grad_clip_norm"]))
        if not bool(torch.isfinite(parameter.grad).all()) or not np.isfinite(norm):
            raise RuntimeError("Nonfinite score gradient after adding regularization")
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        record = {"phase": phase, "optimizer_step": step + 1, "method": method,
                  "task": identity["task"], "training_seed": seed, "k": k,
                  **metrics, "regularizer": float(reg.detach()),
                  "mask_sum": float(mask.detach().sum()),
                  "budget_error_abs": None if k is None else abs(float(mask.detach().sum()) - k),
                  "mask_min": float(mask.detach().min()), "mask_max": float(mask.detach().max()),
                  "task_score_gradient_norm": float(task_gradient.norm()),
                  "task_score_gradient_sum": float(task_gradient.sum()),
                  "regularizer_score_gradient_norm": float(regularizer_gradient.norm()),
                  "gradient_norm_before_clip": norm,
                  "gradient_norm_after_clip": float(parameter.grad.norm()),
                  "parameter_min_after_update": float(parameter.detach().min()),
                  "parameter_max_after_update": float(parameter.detach().max()),
                  "parameter_mean_after_update": float(parameter.detach().mean()),
                  "learning_rate_after_update": optimizer.param_groups[0]["lr"],
                  "group_ids": [rows[i]["group_id"] for i in selected],
                  "t_star_by_micro": [x["t_star"] for x in micro_audits],
                  "actual_last_position_hooks_each_layer_once": True,
                  "hooks_removed_after_each_micro_forward": True,
                  "source_cache_keys_by_micro": [x["donor_cache_keys"] for x in micro_audits],
                  "coverage_distinct_groups": sum(x > 0 for x in stream.counts),
                  "training_eligible_groups": len(rows),
                  "active_seconds": active_offset + time.monotonic() - started,
                  "max_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if parameter.is_cuda else 0}
        logs.append(record)
        state = {"phase_identity": phase_identity, "parameter": parameter.detach().cpu().clone(),
                 "optimizer": tensor_tree_cpu(optimizer.state_dict()),
                 "scheduler": None if scheduler is None else scheduler.state_dict(),
                 "question_stream": stream.state_dict(), "budget_rng": budget_rng.bit_generator.state,
                 "global_rng": global_rng_state(parameter.device),
                 "completed_steps": step + 1, "logs": logs.copy(),
                 "active_seconds": record["active_seconds"]}
        # The latest checkpoint is authoritative if interruption lands before log rewrite.
        save_torch(checkpoint_path, state)
        if (step + 1) % 50 == 0:
            save_torch(out / f"{phase}_CHECKPOINT_step{step + 1:04d}.pt", state)
        save_jsonl(out / f"{phase}_LOG.jsonl", logs)
        save_json(out / "PROGRESS.json", record)
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == steps:
            print(json.dumps(record, ensure_ascii=False), flush=True)
    save_torch(out / f"{phase}_FINAL.pt", parameter.detach().cpu())
    if method == "chg":
        values = parameter.detach().sigmoid()
        scored = full_prefix_nll(adapter, rows, lambda i: spec_class(kind="chg", gates=values))
        evaluations = {"soft_gate_prefix_NLL": float(np.mean([r["mean_NLL"] for r in scored]))}
    else:
        primary_k = min(config["evaluation"]["primary_k_requested"], n_heads)
        values = (torch.ones_like(parameter) if primary_k == n_heads else
                  sigmoid_topk(parameter.detach(), primary_k, temperature=mattr_cfg["temperature"],
                               iterations=mattr_cfg["bisection_iterations"]))
        scored = full_prefix_nll(adapter, rows, lambda i: spec_class(kind="soft_interchange", gates=values,
                    donor_heads=donor[i:i + 1], donor_group_ids=[rows[i]["group_id"]]))
        evaluations = {"soft_primary_k": primary_k,
                       "soft_primary_k_prefix_NLL": float(np.mean([r["mean_NLL"] for r in scored]))}
    save_json(out / f"{phase}_PREFIX_NLL.json", scored)
    done = {"complete": True, "phase_identity": phase_identity, "optimizer_updates": steps,
            "processed_examples": sum(stream.counts), "distinct_groups_seen": sum(x > 0 for x in stream.counts),
            "group_exposure_counts": {r["group_id"]: n for r, n in zip(rows, stream.counts)},
            "question_stream_final": stream.state_dict(), "active_seconds": active_offset + time.monotonic() - started,
            "final_parameter_sha256": sha(out / f"{phase}_FINAL.pt"), **evaluations,
            "formal_model_generations": 0, "JEV_calls": 0, "completed_at": time.time()}
    save_json(complete_path, done)
    return done


def run(args):
    config, ready = validate_ready(args.config, args.targets, args.ready_lock, args.seed)
    groups, indexed = load_target_pairs(args.targets)
    expected = config["data"].get("verified_M_expected_groups")
    if expected is not None and len(groups) != expected:
        raise RuntimeError("Logical verified-M cohort count changed")
    source_task = "R" if args.task == "M" else "M"
    exclusions = [{"group_id": g, "condition": args.task, "reason": "empty_frozen_target"}
                  for g in groups if not indexed[g, args.task]["target_ids"]]
    rows = [indexed[g, args.task] for g in groups if indexed[g, args.task]["target_ids"]]
    source_rows = [indexed[r["group_id"], source_task] for r in rows]
    if not rows:
        raise RuntimeError("No eligible frozen target; do not fabricate replacements")
    out = Path(args.out).resolve();out.mkdir(parents=True, exist_ok=True)
    adapter_path = WORKSPACE / "src/adapters/qwen3vl_lastprefill.py"
    topk_path = WORKSPACE / "src/discovery/mattr/sigmoid_topk.py"
    identity = {"schema_version": "mirage_circuit_v2_2", "method": args.method,
                "task": args.task, "source_condition": source_task if args.method == "mattr" else None,
                "ranking_task": f"base_{args.task}_source_{source_task}" if args.method == "mattr" else args.task,
                "training_seed": args.seed, "scope": "prompt_last_only",
                "config_sha256": sha(args.config), "targets_sha256": sha(args.targets),
                "cohort_sha256": config["data"]["cohort_sha256"],
                "ready_lock_sha256": sha(args.ready_lock), "driver_sha256": sha(__file__),
                "utilities_sha256": sha(Path(__file__).with_name("common.py")),
                "adapter_sha256": sha(adapter_path), "sigmoid_topk_sha256": sha(topk_path),
                "logical_verified_M_count": len(groups), "actual_training_target_count": len(rows)}
    identity["experiment_id"] = digest(identity)
    if (out / "RUN_MANIFEST.json").exists():
        if load_json(out / "RUN_MANIFEST.json")["identity"] != identity:
            raise RuntimeError("Output directory already belongs to a different frozen run")
    else:
        save_json(out / "RUN_MANIFEST.json", {"identity": identity, "started_at": time.time(),
                   "semantics": "candidate discovery via prefix NLL; no behavior labels inferred"})
    save_json(out / "TRAINING_EXCLUSIONS.json", exclusions)
    if (out / "COMPLETE.json").exists():
        print("RUN_ALREADY_COMPLETE", str(out), flush=True)
        return
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    from src.adapters.qwen3vl_lastprefill import Qwen3VLLastPrefillAdapter, InterventionSpec
    adapter = Qwen3VLLastPrefillAdapter.from_pretrained(
        config["model"]["id_or_path"], device=args.device,
        dtype=torch.bfloat16, attention_backend=config["model"]["attention_backend"])
    if config["model"]["dtype"] != "bfloat16":
        raise RuntimeError("This training profile expects the locked BF16 base model")
    versions = parameter_versions(adapter.model);assert_frozen(adapter.model, versions)
    if adapter.n_heads != adapter.n_layers * adapter.heads_per_layer:
        raise RuntimeError("This Qwen adapter uses a uniform query-head layout")
    component_index = [{"index": i, "layer": i // adapter.heads_per_layer,
                        "head": i % adapter.heads_per_layer,
                        "component_id": f"L{i // adapter.heads_per_layer:02d}.H{i % adapter.heads_per_layer:02d}",
                        "basis": "attention_query_head_pre_o_proj", "position": "last_valid_prompt_token"}
                       for i in range(adapter.n_heads)]
    save_json(out / "COMPONENT_INDEX.json", component_index)
    baseline_path = out / "BASELINE_PREFIX_NLL.json"
    if not baseline_path.exists():
        save_json(baseline_path, full_prefix_nll(adapter, rows, lambda i: InterventionSpec(kind="identity")))
    donor, donor_record = None, None
    if args.method == "mattr":
        donor_identity = {"model": config["model"], "adapter_sha256": sha(adapter_path),
                          "source_condition": source_task, "scope": "clean_last_prompt_only",
                          "source_layout": "training_microbatch_1", "purpose": "training_microbatch",
                          "input_hashes": [digest(r["input_ids"]) for r in source_rows],
                          "group_ids": [r["group_id"] for r in source_rows]}
        donor_path = Path(args.donor_cache) if args.donor_cache else out / "CLEAN_SOURCE_DONORS.pt"
        provenance_path = out / "DONOR_PROVENANCE.json"
        if provenance_path.exists() and sha(donor_path) != load_json(provenance_path)["sha256"]:
            raise RuntimeError("Previously frozen clean donor bytes changed")
        donor, donor_record = collect_donors(adapter, source_rows, donor_path, donor_identity)
        save_json(out / "DONOR_PROVENANCE.json", donor_record)
        parameter = torch.nn.Parameter(torch.zeros(adapter.n_heads, device=adapter.device, dtype=torch.float32))
        phases = [("mattr", config["mattr"]["steps_per_direction"], config["mattr"]["learning_rate"], None, 0.0)]
    else:
        generator = torch.Generator(device=adapter.device).manual_seed(args.seed)
        epsilon = config["chg"]["initial_gate_epsilon"]
        gates = torch.rand(adapter.n_heads, device=adapter.device, generator=generator).clamp(epsilon, 1 - epsilon)
        parameter = torch.nn.Parameter(gates.logit().float())
        c = config["chg"]
        phases = [("warm", c["warmup_steps"], c["warmup_lr_start"], c["warmup_lr_end"], 0.0),
                  ("plus", c["branch_steps_each"], c["branch_lr_start"], c["branch_lr_end"], c["lambda_absolute"]),
                  ("minus", c["branch_steps_each"], c["branch_lr_start"], c["branch_lr_end"], -c["lambda_absolute"])]
    phase_results = []
    for phase, steps, lr, end_lr, lam in phases:
        if phase in {"plus", "minus"}:
            with torch.no_grad():
                parameter.copy_(torch.load(out / "warm_FINAL.pt", map_location=parameter.device, weights_only=True))
        phase_results.append(train_phase(adapter, InterventionSpec, parameter, rows,
            method=args.method, phase=phase, seed=args.seed, steps=steps, lr=lr, end_lr=end_lr,
            lam=lam, config=config, identity=identity, out=out, donor=donor, donor_record=donor_record))
        assert_frozen(adapter.model, versions)
    scores = []
    if args.method == "chg":
        plus = torch.load(out / "plus_FINAL.pt", map_location="cpu", weights_only=True)
        minus = torch.load(out / "minus_FINAL.pt", map_location="cpu", weights_only=True)
        if not torch.equal(torch.load(out / "plus_INITIAL.pt", map_location="cpu", weights_only=True),
                           torch.load(out / "minus_INITIAL.pt", map_location="cpu", weights_only=True)):
            raise RuntimeError("CHG branches did not share the exact same warm endpoint")
        roles = roles_from_logits(plus, minus);save_torch(out / "ROLE_TENSORS.pt", roles)
        for row in component_index:
            scores.append({**row, **{name: float(value[row["index"]]) for name, value in roles.items()}})
    else:
        values = parameter.detach().cpu()
        scores = [{**row, "score": float(values[row["index"]])} for row in component_index]
    save_jsonl(out / "COMPONENT_SCORES.jsonl", scores)
    assert_frozen(adapter.model, versions)
    save_json(out / "COMPLETE.json", {"complete": True, "identity": identity,
              "phase_results": phase_results, "original_model_frozen": True,
              "base_parameter_versions_unchanged_in_this_process": True,
              "optimizer_contains_only_scores_or_gate_logits": True,
              "logical_verified_M_count": len(groups), "training_eligible_targets": len(rows),
              "training_exclusions": exclusions, "formal_free_generations": 0, "JEV_calls": 0,
              "component_scores_sha256": sha(out / "COMPONENT_SCORES.jsonl"),
              "donor_provenance": donor_record, "finished_at": time.time()})
    print("DISCOVERY_RUN_COMPLETE", str(out), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--ready-lock", required=True)
    parser.add_argument("--method", choices=["mattr", "chg"], required=True)
    parser.add_argument("--task", choices=["M", "R"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--donor-cache")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
