"""Reuse the native adapter while preserving both Gemma 4 head widths."""

from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F

from onevision_protocol import TEMPLATE, geometry, load_source


_base = load_source("_gemma4_native_adapter", "adapter.py", TEMPLATE)
InterventionSpec = _base.InterventionSpec
load_processor = _base.load_processor
template_digest = _base.template_digest
DonorStore = _base.DonorStore
conversation = _base.conversation


class HeadWidthBridge(nn.Module):
    """Expose padded head coordinates to MIRAGE hooks; project native slices."""
    def __init__(self, projection, heads, measured_width, native_width):
        super().__init__()
        self.projection = projection
        self.heads = heads
        self.native_width = native_width
        self.in_features = heads * measured_width
        self.out_features = projection.out_features
        self.measured_width = measured_width
        self.register_forward_pre_hook(self.pad_for_hooks)

    def pad_for_hooks(self, _module, args):
        (x,) = args
        return (F.pad(x.unflatten(-1, (self.heads, self.native_width)),
                      (0, self.measured_width - self.native_width)).flatten(-2),)

    def forward(self, x):
        native = x.unflatten(-1, (self.heads, self.measured_width))[..., :self.native_width]
        return self.projection(native.flatten(-2))


class NativeAdapter(_base.NativeAdapter):
    def __init__(self, processor, model, device, cache_identity=None, *, module):
        self.processor, self.model, self.device = processor, model, torch.device(device)
        self.tokenizer = processor.tokenizer
        self.decoder = model.model
        self.language_model = self.decoder.language_model
        self.layers = self.language_model.layers
        self.final_norm = self.language_model.norm
        self.lm_head = model.lm_head
        geo = geometry()
        self.n_layers, self.heads_per_layer, self.kv_heads, self.head_dim = (
            geo[k] for k in ("layers", "heads", "kv_heads", "head_dim")
        )
        self.n_heads = self.n_layers * self.heads_per_layer
        self.head_width = self.heads_per_layer * self.head_dim
        self.geometry = self.n_layers, self.heads_per_layer, self.kv_heads, self.head_dim
        self.integration = module
        self.model_type = model.config.model_type
        self.image_token_id = model.config.image_token_id
        self.eos_token_ids = tuple(model.generation_config.eos_token_id)
        self.eos = set(self.eos_token_ids)
        self.pad = self.tokenizer.pad_token_id
        if self.pad != model.generation_config.pad_token_id:
            raise ValueError("Tokenizer and generation padding differ")

        self.components = []
        for l, (layer, width) in enumerate(zip(self.layers, geo["layer_head_dims"], strict=True)):
            attention = layer.self_attn
            if width != attention.head_dim or attention.o_proj.in_features != self.heads_per_layer * width:
                raise ValueError(f"Native Gemma 4 O projection shape differs at layer {l}")
            if width != self.head_dim:
                attention.o_proj = HeadWidthBridge(attention.o_proj, self.heads_per_layer, self.head_dim, width)
            self.components.extend(
                {"index": l * self.heads_per_layer + h, "layer": l, "head": h, "head_dim": width,
                 "component_id": f"L{l:02d}.H{h:02d}", "basis": "query_head_pre_o_proj",
                 "module_path": f"model.language_model.layers.{l}.self_attn.o_proj",
                 "position_kind": "last_nonpadding_prompt_token"}
                for h in range(self.heads_per_layer)
            )
        self.identity = {
            "chat_template_raw_utf8_sha256": template_digest(processor), "model_type": self.model_type,
            "cache_identity": cache_identity, "eos_token_ids": list(self.eos_token_ids),
            "pad_token_id": self.pad, "language_rope": "native_1d",
            "geometry": list(self.geometry), "layer_head_dims": geo["layer_head_dims"],
        }
        self._training_inputs = lru_cache(maxsize=4)(self._encode_training)

    @torch.inference_mode()
    def generate(self, encoded, *, capture=False, donor=None, indices=(), delta=None,
                 gates=None, cap=256, audit=False, measure=True):
        from transformers import LogitsProcessorList

        if cap < 1:
            raise ValueError("The generation token cap must be positive")
        width = encoded["input_ids"].shape[1]
        first = []

        def observe(_input_ids, scores):
            # Observe the actual greedy scores after built-in token suppression.
            if not first:
                first.append(scores.float().cpu() if audit else scores.argmax(-1).cpu())
            return scores

        processors = LogitsProcessorList([observe]) if audit or capture or indices else None
        with self.intervene_heads(encoded, indices=indices, donor=donor, delta=delta, gates=gates,
                                  capture=capture, detailed=audit, measure=measure) as receipt:
            sequences = self.model.generate(**encoded, max_new_tokens=cap, do_sample=False, num_beams=1,
                                            use_cache=True, eos_token_id=list(self.eos_token_ids),
                                            pad_token_id=self.pad, logits_processor=processors)
        tails = sequences[:, width:].tolist()
        if first:
            observed = first[0].argmax(-1) if audit else first[0]
            if observed.tolist() != [tail[0] for tail in tails]:
                raise ValueError("Processed greedy scores disagree with the first generated token")
        output_ids, endings = [], []
        for tail in tails:
            end = next((i for i, token in enumerate(tail) if token in self.eos), None)
            if end is None and len(tail) != cap:
                raise ValueError("Generation ended without EOS before reaching the token cap")
            output_ids.append(tail if end is None else tail[:end + 1])
            endings.append("length" if end is None else "eos")
        responses = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
        lengths = encoded["attention_mask"].sum(-1).tolist()
        rows = [{"input_ids": ids[-n:], "input_tokens": n, "output_token_ids": tail, "response": response,
                 "finish_reason": ending, "first_token_id": tail[0], "generated_tokens": len(tail)}
                for ids, n, tail, response, ending in zip(
                    encoded["input_ids"].tolist(), lengths, output_ids, responses, endings, strict=True)]
        norms = receipt["squared_norm"]
        measured = torch.stack(norms).sum(0).sqrt().tolist() if norms else None
        heads = torch.stack(list(receipt["states"].values()), dim=1) if capture else None
        return rows, heads, first[0] if audit else None, measured


OneVisionAdapter = NativeAdapter
