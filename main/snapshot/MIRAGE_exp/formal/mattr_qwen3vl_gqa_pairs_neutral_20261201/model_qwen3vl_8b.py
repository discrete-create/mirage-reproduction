"""Native still-image grids, positional encoding and Q/K layout in Qwen3-VL."""

import numpy as np
import torch


def render_options():
    return {}


def image_inputs(images):
    return {"images": images}


def validate_image(adapter, encoded):
    config = adapter.model.config
    vision = config.vision_config
    processor = adapter.processor.image_processor
    merge = vision.spatial_merge_size
    if (processor.merge_size, processor.patch_size, processor.temporal_patch_size) != (
        merge, vision.patch_size, vision.temporal_patch_size
    ):
        raise ValueError("Qwen vision processor and checkpoint disagree on patch geometry")
    ids = encoded["input_ids"]
    grid = encoded["image_grid_thw"]
    if grid.shape != (len(ids), 3) or not bool((grid[:, 0] == 1).all() and
            (grid[:, 1:] > 0).all() and (grid[:, 1:].remainder(merge) == 0).all()):
        raise ValueError("Qwen needs one complete still-image grid per prompt")
    patches = grid.prod(-1)
    width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    if encoded["pixel_values"].shape != (int(patches.sum()), width):
        raise ValueError("Qwen pixel patches disagree with the image grid")
    starts, ends = ids == config.vision_start_token_id, ids == config.vision_end_token_id
    if not bool(((starts.sum(-1) == 1) & (ends.sum(-1) == 1)).all()):
        raise ValueError("Qwen requires exactly one start and end marker per image")
    begin = starts.long().argmax(-1, keepdim=True) + 1
    end = begin + (patches // merge**2)[:, None]
    cols = torch.arange(ids.shape[-1], device=ids.device)
    if not torch.equal(ends, cols == end) or not torch.equal(
        ids == config.image_token_id, (cols >= begin) & (cols < end)
    ):
        raise ValueError("Qwen image token positions disagree with its merged patch grid")


def image_coordinates(adapter, encoded, row_index):
    merge = adapter.model.config.vision_config.spatial_merge_size
    _, grid_height, grid_width = encoded["image_grid_thw"][row_index].tolist()
    height, width = grid_height // merge, grid_width // merge
    return np.tile((np.arange(width) + .5) / width, height), np.repeat((np.arange(height) + .5) / height, width)
