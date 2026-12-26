"""Upstream steering and pre-output projection blocking."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import numpy as np
from common import read_json
import torch
RANDOM_SEEDS = (0, 1, 2)

def read_axes(path):
    from safetensors.torch import load_file

    data = load_file(str(path))
    return dict(zip(data["head_indices"].tolist(), data["X_axes"].float(), strict=True))


def random_heads(hx, hpl):
    import numpy as np

    counts = Counter(h // hpl for h in hx)
    groups = {}
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng(seed)
        groups[seed] = []
        for layer, count in sorted(counts.items()):
            pool = [h for h in range(layer * hpl, (layer + 1) * hpl) if h not in hx]
            groups[seed].extend(sorted(rng.choice(pool, size=count, replace=False).tolist()))
    return groups


class PathIntervention:
    """Modify only the last prompt position and record the activations entering W_O."""

    def __init__(self, engine, hpl, axes, shared, v, center, sd, layer, steering, none_id, cap):
        import torch

        self.engine = engine
        self.hpl = hpl
        self.axes = axes
        self.shared = shared
        self.v = torch.as_tensor(v, device=engine.device)
        self.center = torch.as_tensor(center, device=engine.device)
        self.sd = sd
        self.layer = layer
        self.steering = steering
        self.none_id = none_id
        self.cap = cap

    def run(self, enc, *, steer=False, patch=(), donor=None, mode=None, record=(), baseline_id=None):
        import torch

        mask = enc["attention_mask"].bool()
        batch, width = mask.shape
        rows = torch.arange(batch, device=mask.device)
        last = torch.where(mask, torch.arange(width, device=mask.device), -1).amax(dim=1)
        by_layer = defaultdict(list)
        patch = set(patch)
        for h in sorted(set(record) | set(self.shared) | patch):
            by_layer[h // self.hpl].append(h)
        captured = {}

        def steer_hook(_module, _args, output):
            x = output[0] if isinstance(output, tuple) else output
            if x.shape[1] == width:
                x = x.clone()
                x[rows, last] += self.steering
                return (x, *output[1:]) if isinstance(output, tuple) else x
            return None

        def head_hook(heads):
            columns = [h % self.hpl for h in heads]
            apply = [i for i, h in enumerate(heads) if h in patch]
            targets = [heads[i] for i in apply]
            src = torch.stack([donor[h] for h in targets], dim=1) if targets else None
            basis = torch.stack([self.axes[h] for h in targets]) if targets and mode != "full" else None

            def hook(_module, args):
                x = args[0]
                if x.shape[1] != width:
                    return None
                current = x[rows, last].reshape(batch, self.hpl, -1)
                if targets:
                    old = current[:, [columns[i] for i in apply]]
                    if mode == "full":
                        update = src
                    else:
                        diff = src.float() - old.float()
                        coordinates = torch.einsum("bhd,hdr->bhr", diff, basis)
                        projection = torch.einsum("bhr,hdr->bhd", coordinates, basis)
                        update = old.float() + (projection if mode == "rank4" else diff - projection)
                    current[:, [columns[i] for i in apply]] = update.to(x.dtype)
                    x = x.clone()
                    x[rows, last] = current.reshape(batch, -1)
                captured.update(zip(heads, current[:, columns].unbind(1), strict=True))
                return (x, *args[1:]) if targets else None

            return hook

        with torch.inference_mode(), ExitStack() as stack:
            if steer:
                stack.callback(self.engine.layers[self.layer].register_forward_hook(steer_hook).remove)
            for layer, heads in by_layer.items():
                handle = self.engine.layers[layer].self_attn.o_proj.register_forward_pre_hook(head_hook(heads))
                stack.callback(handle.remove)
            generated, _, logits, _ = self.engine.generate(enc, audit=True, measure=False, cap=self.cap)
            log_none = logits[:, self.none_id].clone()
            logits[:, self.none_id] = -torch.inf
            log_other, other_id = logits.max(dim=-1)
            if baseline_id is None:
                baseline_id = other_id
            log_baseline = logits[rows.cpu(), baseline_id]
            states = torch.stack([captured[h] for h in self.shared], dim=1).float()
            z = (torch.einsum("bhd,hd->b", states - self.center, self.v) / self.sd).cpu().tolist()
        data = {"z": z, "none_logit": log_none.tolist(), "max_other_logit": log_other.tolist(),
                "none_margin": (log_none - log_other).tolist(), "baseline_token_id": baseline_id.tolist(),
                "none_margin_vs_clean_top_non_none": (log_none - log_baseline).tolist()}
        return generated, data, {h: captured[h] for h in record}, baseline_id


def condition_specs(hx, shared, controls):
    specs = {
        "clean": {},
        "steer_free": {"steer": True},
        "clean_clamp_HX_r4": {"patch": hx, "mode": "rank4"},
        "steer_block_HX_r4": {"steer": True, "patch": hx, "mode": "rank4"},
        "steer_block_shared_r4": {"steer": True, "patch": shared, "mode": "rank4"},
        "steer_block_HX_full": {"steer": True, "patch": hx, "mode": "full"},
        "rescue_HX_r4": {"patch": hx, "mode": "rank4"},
        "rescue_HX_full": {"patch": hx, "mode": "full"},
        "steer_block_orth_HX": {"steer": True, "patch": hx, "mode": "orth"},
    }
    for seed, heads in controls.items():
        for suffix, mode in (("r4", "rank4"), ("full", "full")):
            specs[f"steer_block_rand_heads_{suffix}_s{seed}"] = {"steer": True, "patch": heads, "mode": mode}
    return specs
