"""Gemma 3 inputs and coordinates for the native square image projector."""

import numpy as np
import torch


def render_options():
    return {}


def image_inputs(images):
    # The processor interprets a flat list as several images for one prompt.
    return {"images": [[image] for image in images], "do_pan_and_scan": False}


def extra_processor_options():
    return {"return_mm_token_type_ids": True}


def validate_image(adapter, encoded):
    config = adapter.model.config
    projector = adapter.decoder.multi_modal_projector
    ids = encoded["input_ids"]
    size = config.vision_config.image_size
    pixels = encoded.get("pixel_values")
    if pixels is None or pixels.shape != (len(ids), 3, size, size):
        raise ValueError("Gemma 3 needs one square RGB image tensor per prompt")

    count = config.mm_tokens_per_image
    if count != adapter.processor.image_seq_length or count != projector.tokens_per_side**2:
        raise ValueError("Gemma 3 processor and projector disagree on the image token count")
    if projector.tokens_per_side * projector.kernel_size != projector.patches_per_image:
        raise ValueError("Gemma 3 projector image blocks do not tile the vision patch grid")

    image_tokens = ids == config.image_token_id
    token_types = encoded.get("token_type_ids")
    if token_types is None or not torch.equal(token_types, image_tokens):
        raise ValueError("Gemma 3 token types must mark exactly the projected image slots")

    starts = ids == config.boi_token_id
    ends = ids == config.eoi_token_id
    if not bool(((starts.sum(-1) == 1) & (ends.sum(-1) == 1)).all()):
        raise ValueError("Gemma 3 needs one begin and end marker for each image")
    columns = torch.arange(ids.shape[-1], device=ids.device)
    first = starts.long().argmax(-1, keepdim=True) + 1
    stop = first + count
    if not torch.equal(ends, columns == stop) or not torch.equal(image_tokens, (columns >= first) & (columns < stop)):
        raise ValueError("Gemma 3 image markers must enclose one contiguous set of projected slots")


def image_coordinates(adapter, encoded, row_index):
    """Return normalized x and y centers in the projector's row-major order."""
    projector = adapter.decoder.multi_modal_projector
    side = projector.tokens_per_side
    centers = (np.arange(side) + 0.5) * projector.kernel_size / projector.patches_per_image
    return np.tile(centers, side), np.repeat(centers, side)
