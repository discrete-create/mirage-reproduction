"""Gemma 4 Unified's variable-resolution inputs."""

import torch


def render_options():
    return {"enable_thinking": False}


def image_inputs(images):
    return {"images": [[image] for image in images]}


def extra_processor_options():
    return {"return_mm_token_type_ids": True}


def validate_image(adapter, encoded):
    cfg = adapter.model.config
    ids = encoded["input_ids"]
    image = ids == cfg.image_token_id
    coords = encoded["image_position_ids"]
    pixels = encoded["pixel_values"]
    if coords.ndim != 3 or coords.shape[:2] != pixels.shape[:2] or coords.shape[0] != len(ids):
        raise ValueError("Expected one padded patch grid per image")
    if not torch.equal(image, encoded["mm_token_type_ids"] == 1):
        raise ValueError("Image placeholders differ from multimodal token types")
    if not torch.equal(image.sum(-1), (coords >= 0).all(-1).sum(-1)):
        raise ValueError("Image placeholder count differs from the valid patch rows")
