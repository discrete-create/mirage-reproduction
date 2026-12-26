"""Prefill-only path patch and capture used for scene-blur blocking."""
from collections import Counter
from contextlib import ExitStack
import numpy as np

def patch_heads(engine, encoded, donor, heads, basis, kind):
    """One-shot patch at the final prompt token, before W_O and the adapter capture hook."""
    import torch

    by_layer = engine._roster(heads)
    batch, width = encoded["input_ids"].shape
    if not bool(encoded["attention_mask"][:, -1].all()):
        raise ValueError("Expected left-padding and a live final prompt token")
    calls = set()

    def make_hook(layer, columns, u):
        def hook(_module, args):
            if layer in calls:
                return None
            x = args[0]
            if x.shape != (batch, width, engine.head_width):
                raise ValueError(f"Unexpected prefill shape at layer {layer}: {x.shape}")
            calls.add(layer)
            live = x[:, -1].unflatten(-1, (engine.heads_per_layer, engine.head_dim)).index_select(1, columns)
            source = donor[:, layer].index_select(1, columns)
            if kind == "full":
                changed = source
            else:
                delta = source.float() - live.float()
                projected = torch.einsum("hdr,bhr->bhd", u, torch.einsum("hdr,bhd->bhr", u, delta))
                changed = live.float() + projected if kind == "r4" else source.float() - projected
            result = x.clone()
            result[:, -1].unflatten(-1, (engine.heads_per_layer, engine.head_dim)).index_copy_(1, columns, changed.to(x.dtype))
            return (result, *args[1:])

        return hook

    with ExitStack() as stack:
        for layer, cols in by_layer.items():
            columns = torch.tensor(cols, device=engine.device)
            u = None if basis is None else torch.as_tensor(
                [basis[layer * engine.heads_per_layer + h].tolist() for h in cols], device=engine.device
            )
            handle = engine.layers[layer].self_attn.o_proj.register_forward_pre_hook(make_hook(layer, columns, u))
            stack.callback(handle.remove)
        yield
    if calls != by_layer.keys():
        raise ValueError(f"Expected to patch {list(by_layer)}, actually patched {sorted(calls)}")
