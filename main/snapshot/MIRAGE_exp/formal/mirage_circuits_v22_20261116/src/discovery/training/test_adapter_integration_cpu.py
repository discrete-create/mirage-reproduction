"""Exercise the training driver against an actual tiny Qwen3-VL on CPU.

This is a synthetic correctness fixture, not Qwen3-VL-8B target inference,
data screening, or semantic evaluation.
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.adapters.qwen3vl_lastprefill import InterventionSpec
from src.discovery.training.common import read_jsonl, save_json, sha
from src.discovery.training.train import collect_donors, train_phase, assert_frozen, parameter_versions


def main():
    torch.set_num_threads(1);torch.manual_seed(29)
    fixture_path = ROOT / "tests/adapter_cpu.py"
    spec = importlib.util.spec_from_file_location("tiny_adapter_fixture", fixture_path)
    fixture = importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    adapter = fixture.tiny();versions = parameter_versions(adapter.model)
    rows = [{"group_id": f"synthetic_{i}", "condition": "M",
             "input_ids": [5, 6, 7] + [8] * i, "target_ids": [9, 10]} for i in range(3)]
    source = [{**r, "condition": "R", "input_ids": [11] + r["input_ids"]} for r in rows]
    config = {"optimization": {"micro_batch_size": 1, "gradient_accumulation_steps": 2,
                               "grad_clip_norm": 1.0},
              "mattr": {"adam_epsilon": 1e-8, "temperature": 1., "bisection_iterations": 60},
              "chg": {"regularizer_logit_clip": 4.0},
              "evaluation": {"primary_k_requested": 2}}
    identity = {"task": "M", "synthetic_CPU_fixture": True}
    results = {}
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        donor, record = collect_donors(adapter, source, directory / "CLEAN_DONOR.pt",
                                       {"synthetic_CPU_fixture": True})
        out = directory / "mattr";out.mkdir()
        p = torch.nn.Parameter(torch.zeros(adapter.n_heads))
        result = train_phase(adapter, InterventionSpec, p, rows, method="mattr", phase="mattr",
            seed=42, steps=2, lr=.05, end_lr=None, lam=0., config=config,
            identity=identity, out=out, donor=donor, donor_record=record)
        assert result["complete"] and result["distinct_groups_seen"] == 3
        ml = read_jsonl(out / "mattr_LOG.jsonl")
        assert all(x["task_score_gradient_norm"] > 0 and x["mask_NLL_gradient_norm"] > 0 for x in ml)
        assert all(x["actual_last_position_hooks_each_layer_once"] for x in ml)
        assert all(len(x["source_cache_keys_by_micro"]) == 2 for x in ml)
        results["mattr_actual_tiny_adapter_real_NLL_to_score_VJP"] = True
        out = directory / "chg";out.mkdir();p = torch.nn.Parameter(torch.randn(adapter.n_heads))
        for phase, lam in [("warm", 0.), ("plus", .1), ("minus", -.1)]:
            if phase != "warm":
                with torch.no_grad():p.copy_(torch.load(out / "warm_FINAL.pt", weights_only=True))
            result = train_phase(adapter, InterventionSpec, p, rows, method="chg", phase=phase,
                seed=42, steps=2, lr=.05, end_lr=.01, lam=lam, config=config,
                identity=identity, out=out)
            assert result["complete"] and result["distinct_groups_seen"] == 3
        assert torch.equal(torch.load(out / "plus_INITIAL.pt", weights_only=True),
                           torch.load(out / "minus_INITIAL.pt", weights_only=True))
        plus = read_jsonl(out / "plus_LOG.jsonl");minus = read_jsonl(out / "minus_LOG.jsonl")
        assert [x["group_ids"] for x in plus] == [x["group_ids"] for x in minus]
        assert all(x["task_score_gradient_norm"] > 0 for x in plus + minus)
        results["CHG_actual_tiny_adapter_shared_warm_fork_and_data_order"] = True
    assert_frozen(adapter.model, versions)
    assert adapter.visual_calls == 0;adapter.close()
    result = {"complete": True, "actual_GPU": False, "target_8B_model_or_JEV_calls": 0,
              "model": "random tiny Qwen3VL CPU correctness fixture",
              "fixture_sha256": sha(fixture_path), "checks": results,
              "base_parameter_versions_unchanged": True, "true_text_only_visual_calls": 0}
    save_json(ROOT / "protocol/source_audit/TRAINING_ADAPTER_CPU_CHECKS.json", result)
    print(json.dumps(result))


if __name__ == "__main__":main()
