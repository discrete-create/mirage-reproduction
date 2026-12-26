"""Last-prefill-token forward hook and natural one-dimensional swap."""
from contextlib import ExitStack
import numpy as np

def run_forward(engine, encoded, layer, switch, cap, none_id, *,
                save_residual=False, swap=None, steer=None, patch=None):
    """Read shared heads after any write, and edit the decoder output at t* once."""
    import torch

    width = encoded["input_ids"].shape[1]
    assert bool(encoded["attention_mask"][:, -1].all())
    groups, vectors, means, scale = switch
    heads, residual = {}, {}

    def hook_layer(_module, _args, output):
        if residual:
            return
        t = output[0] if isinstance(output, tuple) else output
        assert t.shape[1] == width
        live = t[:, -1].float()
        residual["h"] = live.detach()
        if swap is None and steer is None:
            return
        if swap is not None:
            donor, unit = swap
            updated = live + (((donor - live) @ unit)[:, None] * unit)
        else:
            # Match the archived BF16 steering-vector addition.
            updated = t[:, -1] + steer
        changed = t.clone()
        changed[:, -1] = updated.to(t.dtype)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    def capture_at(slot, columns):
        def hook(_module, args, _output):
            if slot not in heads:
                x = args[0]
                assert x.shape[1] == width
                heads[slot] = x[:, -1].unflatten(-1, (engine.heads_per_layer, engine.head_dim))[:, columns].float()
        return hook

    with torch.inference_mode(), ExitStack() as hooks:
        if save_residual or swap is not None or steer is not None:
            hooks.callback(engine.layers[layer].register_forward_hook(hook_layer).remove)
        for slot, columns in groups.items():
            hook = engine.layers[slot].self_attn.o_proj.register_forward_hook(capture_at(slot, columns))
            hooks.callback(hook.remove)
        if patch is None:
            rows, _, logits, _ = engine.generate(encoded, cap=cap, audit=none_id is not None, measure=False)
        else:
            projected_generate, donor, roster, basis_spec = patch
            rows, _, _, _ = projected_generate(engine, encoded, donor, roster, cap, basis_spec=basis_spec)
            logits = None
        captured = torch.cat([heads[slot] for slot in groups], dim=1)
        z = ((captured - means) * vectors).sum((1, 2)).div(scale).cpu().tolist()
        for row, value in zip(rows, z, strict=True):
            row["z"] = value
        if none_id is not None:
            logit_none = logits[:, none_id].clone()
            logits[:, none_id] = -torch.inf
            top_other, other_ids = logits.max(dim=1)
            for row, ln, lo, oi in zip(rows, logit_none.tolist(), top_other.tolist(), other_ids.tolist(), strict=True):
                row.update(logit_none=ln, logit_max_other=lo, max_other_token_id=oi, none_margin=ln-lo)
    return rows, residual["h"] if save_residual else None
