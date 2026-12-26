"""Qwen3.5-9B direct-response rendering and native visual grid checks."""

from pathlib import Path

import numpy as np
import torch

from onevision_protocol import FULL_ATTN_LAYERS

ASSISTANT_PREFIX = "<think>\n\n</think>\n\n"
PROTOCOL_SOURCE = "Qwen3.5-9B/pinned chat_template.jinja, enable_thinking=False"
VISUAL_IDS = frozenset(range(248053, 248058))
NATIVE_EOS = (248044, 248046)
NATIVE_PAD = 248044


def render(processor, turns):
    native = processor.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if not native.endswith(ASSISTANT_PREFIX):
        raise ValueError("Qwen3.5 checkpoint no longer preserves the official direct-response suffix")
    return native


def extra_processor_options():
    return {"add_special_tokens": False, "return_mm_token_type_ids": True}


def image_inputs(images):
    return {"images": images}


def configure_processor(processor, config):
    template = (Path(processor.tokenizer.name_or_path) / "chat_template.jinja").read_text()
    vision, image = config.vision_config, processor.image_processor
    if processor.chat_template != template:
        raise ValueError("Processor did not load the Qwen3.5 checkpoint chat template")
    if (processor.image_token_id, image.patch_size, image.temporal_patch_size, image.merge_size) != (
        config.image_token_id, vision.patch_size, vision.temporal_patch_size, vision.spatial_merge_size,
    ):
        raise ValueError("Qwen3.5 processor and visual encoder disagree on image patch geometry")
    if config.text_config.rope_parameters["mrope_section"] != [11, 11, 10]:
        raise ValueError("Unexpected Qwen3.5 multimodal RoPE sections")
    if tuple(i for i, layer in enumerate(config.text_config.layer_types) if layer == "full_attention") != FULL_ATTN_LAYERS:
        raise ValueError("Unexpected decoder placement of Qwen3.5 full attention")


def validate_image(adapter, encoded):
    ids = encoded["input_ids"]
    grid = encoded["image_grid_thw"]
    pixels = encoded["pixel_values"]
    vision = adapter.model.config.vision_config
    merge = vision.spatial_merge_size
    if grid.shape != (len(ids), 3) or not bool((grid[:, 0] == 1).all()):
        raise ValueError("Expected one still-image grid per Qwen3.5 prompt")
    if not bool((grid[:, 1:] > 0).all()) or bool((grid[:, 1:] % merge != 0).any()):
        raise ValueError("Qwen3.5 image grids must be divisible by the spatial merge size")
    patches = grid.prod(dim=1)
    feature_width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    if pixels.shape != (int(patches.sum()), feature_width):
        raise ValueError(f"Qwen3.5 pixel patches do not match the image grids: {pixels.shape}")
    positions = ids == adapter.image_token_id
    if not torch.equal(encoded["mm_token_type_ids"], positions.to(encoded["mm_token_type_ids"].dtype)):
        raise ValueError("Qwen3.5 modality IDs must identify every actual image slot")
    for row, expected in zip(positions, (patches // merge**2).tolist(), strict=True):
        slots = row.nonzero().flatten()
        if len(slots) != expected or int(slots[-1] - slots[0] + 1) != expected:
            raise ValueError(f"Expected {expected} contiguous Qwen3.5 image slots")


def validate_text(encoded):
    if ("image_grid_thw" in encoded or "pixel_values_videos" in encoded
            or bool(encoded["mm_token_type_ids"].any())
            or any(bool((encoded["input_ids"] == token).any()) for token in VISUAL_IDS)):
        raise ValueError("Text-only Qwen3.5 prompts must have no visual tokens or image inputs")


def image_coordinates(adapter, encoded, row_index):
    merge = adapter.model.config.vision_config.spatial_merge_size
    _, height, width = encoded["image_grid_thw"][row_index].tolist()
    height, width = height // merge, width // merge
    x, y = np.meshgrid((np.arange(width) + .5) / width, (np.arange(height) + .5) / height)
    return x.ravel(), y.ravel()
