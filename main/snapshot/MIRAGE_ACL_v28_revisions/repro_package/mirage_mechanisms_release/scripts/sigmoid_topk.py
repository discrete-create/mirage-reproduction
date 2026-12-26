"""Budget-constrained sigmoid mask with the implicit threshold derivative.

Protocol v2.2, section 6.3.  The threshold is solved without autograd, while
backward differentiates the budget constraint rather than detaching it.
"""
from __future__ import annotations

import torch


class _SigmoidTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, k, temperature, iterations):
        if not scores.dtype.is_floating_point or scores.numel() < 2:
            raise ValueError("scores must be a floating tensor with at least two entries")
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("scores must be finite")
        n = scores.numel()
        if not (0 < float(k) < n) or float(temperature) <= 0:
            raise ValueError("require 0 < k < N and temperature > 0")
        if int(iterations) < 1:
            raise ValueError("iterations must be positive")
        # Float64 accumulation makes endpoint budgets and finite differences
        # reliable even for float32 scores; return the original score dtype.
        x = scores.to(torch.float64)
        t = float(temperature)
        lo = x.min() - 40.0 * t
        hi = x.max() + 40.0 * t
        for _ in range(int(iterations)):
            tau = (lo + hi) / 2
            mass = torch.sigmoid((x - tau) / t).sum()
            lo, hi = (tau, hi) if bool(mass > float(k)) else (lo, tau)
        mask64 = torch.sigmoid((x - (lo + hi) / 2) / t)
        ctx.save_for_backward(mask64)
        ctx.temperature = t
        ctx.score_dtype = scores.dtype
        return mask64.to(scores.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (mask,) = ctx.saved_tensors
        v = mask * (1 - mask)
        denominator = v.sum().clamp_min(torch.finfo(v.dtype).tiny)
        u = grad_output.to(v.dtype)
        grad = (v / ctx.temperature) * (u - (u * v).sum() / denominator)
        return grad.to(ctx.score_dtype), None, None, None


def sigmoid_topk(scores: torch.Tensor, k: int, temperature: float = 1.0,
                 iterations: int = 60) -> torch.Tensor:
    """Return same-shape alpha with sum(alpha)=k and correct score gradients."""
    return _SigmoidTopK.apply(scores, k, temperature, iterations)


def hard_topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Stable flattened index breaks exact-score ties; output is boolean."""
    if not 0 <= int(k) <= scores.numel():
        raise ValueError("k outside [0,N]")
    mask = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
    if k:
        indices = torch.argsort(scores.reshape(-1), descending=True, stable=True)[:int(k)]
        mask[indices] = True
    return mask.reshape_as(scores)
