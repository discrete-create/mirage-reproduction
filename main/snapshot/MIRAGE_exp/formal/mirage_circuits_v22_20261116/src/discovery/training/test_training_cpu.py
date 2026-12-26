"""CPU-only correctness checks; no target-model inference or semantic labels."""
from __future__ import annotations

import copy
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.discovery.training.common import (
    QuestionStream, accumulated_mask_backward, build_optimizer,
    chg_regularization, global_rng_state, restore_global_rng,
    roles_from_logits, save_json, save_torch,
)
from src.discovery.mattr.sigmoid_topk import sigmoid_topk


def gate_loss(mask, datum):
    # Deliberately nonlinear shared states, to test real chained score gradients.
    x = torch.sin(mask * datum[0] + datum[1])
    y = mask * (x + .3 * x.roll(1)) + (1 - mask) * datum[2]
    return torch.logsumexp(y, 0) - y[datum[3]]


def mask_fn(parameter, method, k):
    return parameter.sigmoid() if method == "chg" else sigmoid_topk(parameter, k, temperature=1., iterations=60)


def test_vjp(method):
    torch.manual_seed(17)
    a = torch.randn(19, dtype=torch.float64, requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    data = [(torch.randn(19, dtype=torch.float64), torch.randn(19, dtype=torch.float64),
             torch.randn(19, dtype=torch.float64), i) for i in range(4)]
    reference_mask = mask_fn(a, method, 7)
    loss = torch.stack([gate_loss(reference_mask, d) for d in data]).mean()
    loss.backward()
    accumulated_mask_backward(mask_fn(b, method, 7), data, lambda m, d: gate_loss(m, d))
    delta = float((a.grad - b.grad).abs().max())
    assert torch.allclose(a.grad, b.grad, rtol=1e-11, atol=1e-12), (method, delta)
    return delta


def toy_step(parameter, opt, scheduler, stream, budget, method):
    opt.zero_grad(set_to_none=True)
    indices = stream.take(4)
    k = int(budget.integers(1, parameter.numel()))
    data = [(torch.arange(19, dtype=torch.float64) * .01 + index,
             torch.arange(19, dtype=torch.float64) * .02,
             torch.arange(19, dtype=torch.float64) * .03, index % 19) for index in indices]
    accumulated_mask_backward(mask_fn(parameter, method, k), data, lambda m, d: gate_loss(m, d))
    if method == "chg":
        chg_regularization(parameter, -.1).backward()
    torch.nn.utils.clip_grad_norm_([parameter], 1.)
    opt.step()
    if scheduler is not None:
        scheduler.step()
    return indices, k


def test_recovery(method):
    torch.manual_seed(19);np.random.seed(19);random.seed(19)
    a = torch.nn.Parameter(torch.randn(19, dtype=torch.float64))
    oa, sa = build_optimizer(a, .05, .01 if method == "chg" else None, 17)
    qa, ka = QuestionStream(13, 41), np.random.default_rng(43)
    for _ in range(6):
        toy_step(a, oa, sa, qa, ka, method)
    state = {"parameter": a.detach().clone(), "optimizer": copy.deepcopy(oa.state_dict()),
             "scheduler": None if sa is None else copy.deepcopy(sa.state_dict()),
             "question_stream": qa.state_dict(), "budget_rng": copy.deepcopy(ka.bit_generator.state),
             "global_rng": global_rng_state("cpu")}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pt";save_torch(path, state)
        cp = torch.load(path, map_location="cpu", weights_only=False)
    b = torch.nn.Parameter(cp["parameter"])
    ob, sb = build_optimizer(b, .05, .01 if method == "chg" else None, 17)
    ob.load_state_dict(cp["optimizer"])
    if sb is not None:
        sb.load_state_dict(cp["scheduler"])
    qb, kb = QuestionStream(13, 41), np.random.default_rng(43)
    qb.load_state_dict(cp["question_stream"]);kb.bit_generator.state = cp["budget_rng"]
    restore_global_rng(cp["global_rng"], "cpu")
    draws_a, draws_b = [], []
    for _ in range(6, 17):
        draws_a.append(toy_step(a, oa, sa, qa, ka, method))
        draws_b.append(toy_step(b, ob, sb, qb, kb, method))
    assert draws_a == draws_b and torch.equal(a, b)
    assert qa.state_dict() == qb.state_dict()
    assert oa.param_groups[0]["lr"] == ob.param_groups[0]["lr"]
    return {"parameter_bit_exact": True, "question_order_and_budget_draws_exact": True,
            "scheduler_exact": True, "CPU_only": True}


def main():
    torch.set_num_threads(1)
    errors = {method: test_vjp(method) for method in ["chg", "mattr"]}
    recovery = {method: test_recovery(method) for method in ["chg", "mattr"]}
    for sign in [-.1, .1]:
        z = torch.zeros(11, dtype=torch.float64, requires_grad=True)
        chg_regularization(z, sign).backward()
        assert torch.all(z.grad < 0) if sign > 0 else torch.all(z.grad > 0)
    roles = roles_from_logits(torch.tensor([100., -100.]), torch.tensor([-100., -100.]))
    assert torch.allclose(roles["irrelevant"], torch.tensor([1., 0.]), atol=1e-6)
    assert torch.allclose(roles["I"][1], torch.tensor(1.), atol=1e-6)
    assert torch.allclose(roles["F"], torch.zeros(2), atol=1e-6)
    q1, q2 = QuestionStream(63, 109), QuestionStream(63, 109)
    assert [q1.take(4) for _ in range(100)] == [q2.take(4) for _ in range(100)]
    state = global_rng_state("cpu")
    expected = (random.random(), np.random.random(), torch.rand(7))
    restore_global_rng(state, "cpu")
    actual = (random.random(), np.random.random(), torch.rand(7))
    assert expected[:2] == actual[:2] and torch.equal(expected[2], actual[2])
    result = {"complete": True, "target_model_GPU_or_JEV_calls": 0,
              "temporary_leaf_VJP_vs_single_graph_max_absolute_score_gradient_error": errors,
              "interrupted_vs_uninterrupted_optimizer_rng_schedule_recovery": recovery,
              "CHG_regularizer_sign_and_Table1_irrelevance_checked": True,
              "Python_NumPy_Torch_global_RNG_recovery_checked": True,
              "same_seed_branch_question_order_checked": True}
    path = ROOT / "protocol/source_audit/TRAINING_CPU_CHECKS.json"
    save_json(path, result)
    print(result)


if __name__ == "__main__":
    main()
