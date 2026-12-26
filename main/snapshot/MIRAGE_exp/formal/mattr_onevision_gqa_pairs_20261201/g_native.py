"""OneVision native final-prefill instrumentation used by G0–G4 and M1."""
from collections import defaultdict
from contextlib import ExitStack

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

HEADS = 32
WIDTH = 128


def slots(roster):
    result = defaultdict(list)
    for column, index in enumerate(roster):
        layer, head = divmod(index, HEADS)
        result[layer].append((column, head))
    return result


def bank(stack, roster, names):
    """Return [batch, heads, dim] in the roster's ranked order."""
    return torch.stack([stack[names][layer][:, head] for layer, head in
                        (divmod(index, HEADS) for index in roster)], 1)


def _first_tensor(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _replace_first(args, kwargs, value):
    return ((value, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": value})


class PrefillHooks:
    def __init__(self, model, encoded, *, observe=(), layers=None, out=None, query=None, residual=None, cutoff=None):
        self.model, self.encoded = model, encoded
        self.observe = set(observe)
        self.layers = list(range(len(model.layers))) if layers is None else sorted(set(layers))
        self.out = out
        self.query = query
        self.residual = residual
        self.cutoff = cutoff
        self.values = defaultdict(dict)
        self.rotary = {}
        self.seen = defaultdict(set)
        self.sequence = encoded["input_ids"].shape[1]
        self.stack = ExitStack()

    def once(self, kind, layer, tensor):
        if layer in self.seen[kind]:
            return False
        if tensor.shape[1] != self.sequence:
            raise RuntimeError(f"{kind} L{layer} did not fire during OneVision prefill")
        self.seen[kind].add(layer)
        return True

    def change(self, value, spec):
        columns, incoming, operation, strength = spec
        result = value.clone()
        source = incoming.to(device=value.device, dtype=torch.float32)
        last = value[:, -1, columns].float()
        if operation == "add":
            source = last + strength * source
        elif operation == "mix":
            source = last + strength * (source - last)
        elif operation != "replace":
            raise ValueError(operation)
        result[:, -1, columns] = source.to(value.dtype)
        return result

    def __enter__(self):
        for idx, layer in enumerate(self.model.layers):
            if idx not in self.layers and not any(idx in (x or {}) for x in (self.out, self.query, self.residual)):
                continue
            attn = layer.self_attn
            observed = self.observe if idx in self.layers else set()

            def block(_module, args, kwargs, i=idx, obs=observed):
                x = _first_tensor(args, kwargs)
                if self.once("residual", i, x):
                    if "residual" in obs:
                        self.values["residual"][i] = x[:, -1].detach()
                    if self.residual and i in self.residual:
                        patched = x.clone()
                        patched[:, -1] = self.residual[i]
                        return _replace_first(args, kwargs, patched)
                return None

            def attn_input(_module, args, kwargs, i=idx, obs=observed):
                x = _first_tensor(args, kwargs)
                if self.once("attention_input", i, x):
                    if "rin" in obs:
                        self.values["rin"][i] = x[:, -1].detach()
                    if "rotary" in obs:
                        self.rotary[i] = kwargs["position_embeddings"]
                return None

            def q_hook(_module, _args, output, i=idx, obs=observed):
                if not self.once("q", i, output):
                    return None
                if self.query and i in self.query:
                    output = self.change(output, self.query[i])
                if "q" in obs or "rotary" in obs:
                    self.values["q"][i] = output[:, -1].detach()
                if self.query and i in self.query:
                    return output
                return None

            def k_hook(_module, _args, output, i=idx):
                if self.once("k", i, output):
                    self.values["k"][i] = output.detach()

            def v_hook(_module, _args, output, i=idx):
                if self.once("v", i, output):
                    self.values["v"][i] = output.unflatten(-1, (-1, WIDTH)).detach()

            def out_hook(_module, args, i=idx, obs=observed):
                x = args[0]
                if not self.once("out", i, x):
                    return None
                shaped = x.unflatten(-1, (HEADS, WIDTH))
                if "out" in obs:
                    self.values["out"][i] = shaped[:, -1].detach()
                spec = None if self.out is None else self.out.get(i)
                if spec is not None:
                    if callable(spec):
                        columns, value, operation = spec()
                    else:
                        columns, value, operation = spec
                    strength = 1.
                    if isinstance(operation, tuple):
                        operation, strength = operation
                    shaped = self.change(shaped, (columns, value, operation, strength))
                    return (shaped.flatten(-2), *args[1:])
                return None

            if "residual" in observed or self.residual and idx in self.residual:
                self.stack.callback(layer.register_forward_pre_hook(block, with_kwargs=True).remove)
            if {"rin", "rotary"} & observed:
                self.stack.callback(attn.register_forward_pre_hook(attn_input, with_kwargs=True).remove)
            if {"q", "rotary"} & observed or self.query and idx in self.query:
                self.stack.callback(attn.q_norm.register_forward_hook(q_hook).remove)
            if "rotary" in observed:
                self.stack.callback(attn.k_norm.register_forward_hook(k_hook).remove)
                self.stack.callback(attn.v_proj.register_forward_hook(v_hook).remove)
            if "out" in observed or self.out and idx in self.out:
                self.stack.callback(attn.o_proj.register_forward_pre_hook(out_hook).remove)
        return self

    def __exit__(self, *exc):
        self.stack.close()
        if exc[0] is None:
            for kind, operations in (("q", self.query), ("out", self.out), ("residual", self.residual)):
                if operations and not set(operations) <= self.seen[kind]:
                    raise RuntimeError(f"OneVision intervention skipped prefill {kind} layers")

    def rotated(self, layer):
        q = self.values["q"][layer][:, :, None, :]
        k = self.values["k"][layer].transpose(1, 2)
        v = self.values["v"][layer].transpose(1, 2)
        cos, sin = self.rotary[layer]
        # Native Qwen3 rotary accepts different Q and K sequence lengths
        # through separate calls with their matching position embeddings.
        q = apply_rotary_pos_emb(q, q, cos[:, -1:], sin[:, -1:])[0][:, :, 0]
        k = apply_rotary_pos_emb(k, k, cos, sin)[1]
        return q, k, v

    def source_masses(self, roster, masks, valid):
        result = {}
        for layer, entries in slots(roster).items():
            q, k, _ = self.rotated(layer)
            heads = [h for _, h in entries]
            native = self.model.layers[layer].self_attn
            groups = [h // native.num_key_value_groups for h in heads]
            probs = attention(q[:, heads], k[:, groups], native.scaling, valid)
            result[layer] = torch.einsum("bhs,bsm->bhm", probs, masks.float())
        return torch.stack([result[layer][:, j] for _, layer, j in sorted(
            (column, layer, j) for layer, entries in slots(roster).items()
            for j, (column, _) in enumerate(entries)
        )], dim=1)

    def rotated_bank(self, roster):
        selected = {layer: self.rotated(layer)[0] for layer in slots(roster)}
        return torch.stack([selected[index // HEADS][:, index % HEADS] for index in roster], dim=1)


def attention(q, k, scaling, valid):
    logits = torch.einsum("bhd,bhsd->bhs", q.float(), k.float()) * scaling
    return logits.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)


def by_layer(roster, tensor, operation, strength=1.):
    return {layer: ([h for _, h in entries], tensor[..., [i for i, _ in entries], :], (operation, strength))
            for layer, entries in slots(roster).items()}


def query_by_layer(roster, tensor):
    return {layer: ([h for _, h in entries], tensor[:, [i for i, _ in entries]], "replace", 1.)
            for layer, entries in slots(roster).items()}


def readout(logits, none_token, attribute_ids=None):
    logits = logits.float()
    log_probability = logits.log_softmax(-1)
    entropy = -(log_probability.exp() * log_probability).sum(-1)
    best = logits.argmax(-1)
    highest = log_probability.max(-1).values.exp()
    result = {"p_none": log_probability[:, none_token].exp(), "log_p_none": log_probability[:, none_token],
              "p_first_token": highest, "first_token_id": best, "entropy": entropy,
              "none_logit": logits[:, none_token]}
    if attribute_ids:
        result["attribute_margin"] = logits[:, none_token] - logits[:, attribute_ids].max(dim=-1).values
    return result

SOURCE_MASKS = ("image", "black", "target", "question", "template", "system_none", "suffix_none", "format_none")


def _spans(tokenizer, ids, text):
    for prefix in ("", " ", "\n"):
        tokens = tokenizer.encode(prefix + text, add_special_tokens=False)
        if not tokens:
            continue
        for n in range(len(ids) - len(tokens) + 1):
            if ids[n:n + len(tokens)] == tokens:
                return list(range(n, n + len(tokens)))
    # The trailing question punctuation can be merged with the suffix.
    if text and text[-1] in "?!.":
        return _spans(tokenizer, ids, text[:-1])
    raise ValueError(f"Cannot locate the question token span in native OneVision input: {text!r}")


def _region(grid, box, dimensions):
    import numpy as np

    h, w = grid
    width, height = dimensions
    x, y = np.meshgrid((np.arange(w) + .5) * width / w, (np.arange(h) + .5) * height / h)
    left, top, right, bottom = box
    return (x >= left) & (x < right) & (y >= top) & (y < bottom)


def masks(engine, encoded, rows, condition, prompt):
    pos = engine.positions(encoded)
    ids = encoded["input_ids"]
    n, width = ids.shape
    result = torch.zeros((n, width, len(SOURCE_MASKS)), device=ids.device, dtype=torch.bool)
    grids = encoded.get("image_grid_thw")
    merge = getattr(engine.model.model.visual, "spatial_merge_size", 2)
    none_ids = set()
    for form in ("None", " None"):
        tokenization = engine.tokenizer.encode(form, add_special_tokens=False)
        if len(tokenization) == 1:
            none_ids.add(tokenization[0])
    for i, row in enumerate(rows):
        arr = ids[i].tolist()
        q = _spans(engine.tokenizer, arr, row["question"])
        image = pos["image"][i]
        result[i, image, 0] = True
        if condition in "TSO":
            t, h, w = grids[i].tolist()
            if t != 1 or h % merge or w % merge or h * w // merge**2 != len(image):
                raise ValueError("OneVision projected image tokens do not match its processor grid")
            boxes = [(1, row["target_box_xyxy"] if condition == "T" else row["sham_box_xyxy"]
                      if condition == "S" else None), (2, row["target_box_xyxy"])]
            for column, box in boxes:
                if box is not None:
                    selected = _region((h // merge, w // merge), box, row["source_dimensions"]).reshape(-1)
                    result[i, image[torch.as_tensor(selected, device=ids.device)], column] = True
        result[i, q, 3] = True
        result[i, :, 4] = pos["valid"][i] & ~(result[i, :, 0] | result[i, :, 3])
        before = [j for j in range(q[0]) if arr[j] in none_ids]
        after = [j for j in range(q[-1] + 1, width) if arr[j] in none_ids]
        if prompt == "M":
            if len(after) != 1:
                raise ValueError("Expected one None token in M")
            result[i, after[-1], 7] = True
        else:
            if len(before) != 1 or len(after) != 2:
                raise ValueError("Expected one system None and two suffix None mentions in R1")
            result[i, before[0], 5] = True
            result[i, after[0], 6] = True
            result[i, after[-1], 7] = True
    return result, pos


def _copy_image(destination, source, recv_positions, source_positions):
    output = destination.clone()
    for i, (receiver, donor) in enumerate(zip(recv_positions, source_positions, strict=True)):
        if len(receiver) != len(donor):
            raise ValueError("M1 needs matched image-token grids and counts")
        if not torch.equal(receiver, donor):
            raise ValueError("M1 is a shared-position K/V intervention")
        output[i, :, receiver] = source[i, :, donor]
    return output


def local_swaps(receiver, donor, roster, masks, recv_pos, donor_pos):
    """M1 factorizes last Q vs image K/V using the native GQA groups."""
    swaps = {}
    traces = {}
    for layer, entries in slots(roster).items():
        q, k, v = receiver.rotated(layer)
        dq, dk, dv = donor.rotated(layer)
        heads = [h for _, h in entries]
        attn = receiver.model.layers[layer].self_attn
        groups = [h // attn.num_key_value_groups for h in heads]
        q, dq, k, v, dk, dv = q[:, heads], dq[:, heads], k[:, groups], v[:, groups], dk[:, groups], dv[:, groups]
        dk = _copy_image(k, dk, recv_pos["image"], donor_pos["image"])
        dv = _copy_image(v, dv, recv_pos["image"], donor_pos["image"])
        for name, sq, sk, sv in (("native", q, k, v), ("q", dq, k, v), ("k", q, dk, v),
                                 ("v", q, k, dv), ("kv", q, dk, dv)):
            weights = attention(sq, sk, attn.scaling, recv_pos["valid"])
            head_output = torch.nn.functional.scaled_dot_product_attention(
                sq.unsqueeze(-2), sk, sv, attn_mask=recv_pos["valid"][:, None, None, :],
                dropout_p=0, scale=attn.scaling).squeeze(-2).float()
            if name == "native":
                native = receiver.values["out"][layer][:, heads].float()
                torch.testing.assert_close(head_output, native, rtol=.035, atol=.04)
                reconstructed = head_output
            swaps.setdefault(name, {})[layer] = (heads, native + (head_output - reconstructed), "replace")
            source_mass = torch.einsum("bhs,bsm->bhm", weights, masks.float())
            # Report both token mass and magnitudes of each source's vector contribution
            # before and after this head's slice of the native output projection.
            inputs = torch.einsum("bhs,bhsd,bsm->bhmd", weights, sv.float(), masks.float())
            projection = attn.o_proj.weight.float().unflatten(-1, (HEADS, WIDTH))[:, heads]
            projected = torch.einsum("bhmd,ohd->bhmo", inputs, projection)
            traces.setdefault(name, {})[layer] = torch.stack(
                [source_mass, inputs.norm(dim=-1), projected.norm(dim=-1)], -1)
    return swaps, {k: torch.stack([v[layer][:, j] for _, layer, j in sorted(
        (column, layer, j) for layer, rows in slots(roster).items()
        for j, (column, _) in enumerate(rows)
    )], 1) for k, v in traces.items()}
