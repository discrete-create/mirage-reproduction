"""State and gradient utilities for v2.2 discovery; importing starts no jobs."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def tensor_tree_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: tensor_tree_cpu(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(tensor_tree_cpu(v) for v in value)
    if isinstance(value, list):
        return [tensor_tree_cpu(v) for v in value]
    return value


class QuestionStream:
    """Permutation stream whose state includes the current unconsumed order."""

    def __init__(self, size, seed):
        if size <= 0:
            raise ValueError("Cannot sample an empty target cohort")
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.pending = []
        self.counts = [0] * size
        self.permutations_drawn = 0

    def take(self, number):
        while len(self.pending) < number:
            self.pending.extend(self.rng.permutation(self.size).tolist())
            self.permutations_drawn += 1
        indices, self.pending = self.pending[:number], self.pending[number:]
        for index in indices:
            self.counts[index] += 1
        return indices

    def state_dict(self):
        return {"size": self.size, "rng": self.rng.bit_generator.state,
                "pending": self.pending.copy(), "counts": self.counts.copy(),
                "permutations_drawn": self.permutations_drawn}

    def load_state_dict(self, state):
        if state["size"] != self.size:
            raise ValueError("Target count changed across checkpoint recovery")
        self.rng.bit_generator.state = state["rng"]
        self.pending = state["pending"].copy()
        self.counts = state["counts"].copy()
        self.permutations_drawn = state["permutations_drawn"]


def global_rng_state(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else None}


def restore_global_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.device(device).type == "cuda":
        if state["torch_cuda"] is None:
            raise ValueError("CUDA checkpoint lacks CUDA RNG state")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def accumulated_mask_backward(mask, microbatches, loss_fn):
    """Exact chain rule with one outer mask graph and independent micro graphs.

    loss_fn(leaf_mask, batch) returns an example-mean scalar NLL. Every micro
    has the same configured size. Temporary masks are not optimizer params.
    Their true NLL gradients are accumulated and sent through the actual
    sigmoid/implicit-top-k graph in a final VJP; no straight-through estimator.
    """
    if not mask.requires_grad or not microbatches:
        raise ValueError("A differentiable mask and nonempty microbatches are required")
    aggregate = torch.zeros_like(mask)
    nlls = []
    for batch in microbatches:
        leaf = mask.detach().clone().requires_grad_(True)
        loss = loss_fn(leaf, batch)
        if loss.ndim != 0 or not loss.requires_grad or not bool(torch.isfinite(loss)):
            raise RuntimeError("Invalid or disconnected target NLL")
        (loss / len(microbatches)).backward()
        if leaf.grad is None or not bool(torch.isfinite(leaf.grad).all()):
            raise RuntimeError("No finite target-NLL gradient reached the mask")
        aggregate.add_(leaf.grad)
        nlls.append(float(loss.detach()))
    mask.backward(aggregate)
    return {"raw_prefix_NLL": float(np.mean(nlls)), "microbatch_NLLs": nlls,
            "mask_NLL_gradient_norm": float(aggregate.norm()),
            "mask_NLL_gradient_sum": float(aggregate.sum())}


def chg_regularization(logits, lam, clip=4.0):
    return -float(lam) * logits.clamp(-float(clip), float(clip)).mean()


def roles_from_logits(plus, minus):
    gp, gm = plus.sigmoid(), minus.sigmoid()
    return {"Gplus": gp, "Gminus": gm, "F": gm, "I": 1 - gp,
            "irrelevant": gp * (1 - gm)}


def build_optimizer(parameter, lr, end_lr, steps, epsilon=1e-8):
    opt = torch.optim.Adam([parameter], lr=lr, eps=epsilon, weight_decay=0.0)
    scheduler = None
    if end_lr is not None:
        scheduler = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1.0, end_factor=end_lr / lr, total_iters=steps)
    return opt, scheduler
