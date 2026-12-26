"""Standard Visual Contrastive Decoding (VCD; Leng et al., CVPR 2024) utilities.

Implements:
  - Standard forward Gaussian diffusion noise on RGB images (T_noise = 500, linear beta schedule 1e-4 -> 0.02)
  - Exact paired-stream VCDLogitsProcessor (alpha=1.0, beta=0.1 adaptive plausibility constraint)
  - Works seamlessly across Qwen3-VL, Gemma-3, Qwen3.5 (DeltaNet), and Gemma-4 via native HF model.generate
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image
import torch
from transformers import LogitsProcessor, LogitsProcessorList


def _alpha_bar_schedule(num_steps: int = 1000) -> np.ndarray:
    betas = np.linspace(1e-4, 0.02, num_steps, dtype=np.float64)
    alphas = 1.0 - betas
    return np.cumprod(alphas)


_ALPHA_BARS = _alpha_bar_schedule(1000)


def add_diffusion_noise_pil(image: Image.Image, noise_step: int = 500, seed: int = 20261207) -> Image.Image:
    """Apply standard DDPM forward Gaussian diffusion noise at step `noise_step` in [-1, 1] space."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    x0 = arr * 2.0 - 1.0
    ab = float(_ALPHA_BARS[noise_step - 1])
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(size=x0.shape, dtype=np.float32)
    xt = math.sqrt(ab) * x0 + math.sqrt(1.0 - ab) * eps
    out = np.clip((xt + 1.0) * 0.5, 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def concat_encoded_pair(enc_orig: dict[str, torch.Tensor], enc_noisy: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Concatenate two identically-shaped encoded batches [orig, noisy] along batch dimension 0."""
    if enc_orig.keys() != enc_noisy.keys():
        raise ValueError(f"VCD pair key mismatch: {enc_orig.keys()} vs {enc_noisy.keys()}")
    merged = {}
    for k in enc_orig:
        t0, t1 = enc_orig[k], enc_noisy[k]
        if t0.shape != t1.shape:
            raise ValueError(f"VCD pair shape mismatch on {k}: {t0.shape} vs {t1.shape}")
        merged[k] = torch.cat([t0, t1], dim=0)
    return merged


class VCDLogitsProcessor(LogitsProcessor):
    """Adaptive plausibility-constrained Visual Contrastive Decoding processor.

    Expects batch size 2*B where [:B] is original image stream and [B:] is noisy image stream.
    Writes identical VCD logits to both halves so both KV caches stay token-synchronized.
    """
    def __init__(self, alpha: float = 1.0, beta: float = 0.1):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.log_beta = math.log(self.beta)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        b2 = scores.shape[0]
        if b2 % 2 != 0:
            raise ValueError(f"VCDLogitsProcessor requires even batch size, got {b2}")
        b = b2 // 2
        l_orig = scores[:b].float()
        l_noisy = scores[b:].float()

        # Standard VCD plausibility cutoff on original logits
        cutoff = self.log_beta + l_orig.max(dim=-1, keepdim=True).values
        safe_noisy = torch.where(torch.isfinite(l_noisy), l_noisy, l_orig)
        vcd = (1.0 + self.alpha) * l_orig - self.alpha * safe_noisy
        vcd = vcd.masked_fill((l_orig < cutoff) | (~torch.isfinite(l_orig)), float("-inf"))
        vcd = vcd.to(dtype=scores.dtype)
        return torch.cat([vcd, vcd], dim=0)


@torch.inference_mode()
def vcd_generate(
    engine,
    enc_orig: dict[str, torch.Tensor],
    enc_noisy: dict[str, torch.Tensor],
    cap: int = 256,
    alpha: float = 1.0,
    beta: float = 0.1,
) -> list[dict[str, Any]]:
    """Run deterministic greedy BF16 VCD generation on paired encoded inputs."""
    b = enc_orig["input_ids"].shape[0]
    width = enc_orig["input_ids"].shape[1]
    merged = concat_encoded_pair(enc_orig, enc_noisy)
    processors = LogitsProcessorList([VCDLogitsProcessor(alpha=alpha, beta=beta)])
    sequences = engine.model.generate(
        **merged,
        max_new_tokens=cap,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        eos_token_id=list(engine.eos_token_ids),
        pad_token_id=engine.pad,
        logits_processor=processors,
    )
    # Take original-half outputs (both halves have identical generated tokens)
    tails = sequences[:b, width:].tolist()
    output_ids, endings = [], []
    for tail in tails:
        end = next((i for i, tok in enumerate(tail) if tok in engine.eos), None)
        if end is None and len(tail) != cap:
            raise ValueError("VCD generation ended without EOS before token cap")
        output_ids.append(tail if end is None else tail[: end + 1])
        endings.append("length" if end is None else "eos")
    responses = engine.tokenizer.batch_decode(
        output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    lengths = enc_orig["attention_mask"].sum(-1).tolist()
    return [
        {
            "input_tokens": int(n),
            "output_token_ids": tail,
            "response": resp,
            "finish_reason": ending,
            "first_token_id": int(tail[0]),
            "generated_tokens": len(tail),
        }
        for n, tail, resp, ending in zip(lengths, output_ids, responses, endings)
    ]
