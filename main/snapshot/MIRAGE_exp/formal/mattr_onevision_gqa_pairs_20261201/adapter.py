"""Native OneVision GQA prompts, generation, and last-prefill interventions."""

from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import os

from PIL import Image
from safetensors import safe_open
import torch
from torch.nn import functional as F


WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = WORKSPACE / "models/LLaVA-OneVision-2-8B-Instruct"
GEOMETRY = (36, 32, 8, 128)
MODEL_TYPE = "llava_onevision2"


@dataclass
class InterventionSpec:
    kind: str
    gates: torch.Tensor
    donor_heads: torch.Tensor
    donor_group_ids: list


def conversation(question, prompt, mode):
    if mode not in ("image", "text"):
        raise ValueError(f"Invalid modality {mode!r}")
    turns = []
    if prompt["system"] is not None:
        turns.append({"role": "system", "content": prompt["system"]})
    user_text = prompt["prefix"] + question + prompt["suffix"]
    content = [{"type": "image"}, {"type": "text", "text": user_text}] if mode == "image" else user_text
    return turns + [{"role": "user", "content": content}]


def load_processor(path=DEFAULT_MODEL):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    return processor


def template_digest(processor):
    return sha256(processor.chat_template.encode("utf-8")).hexdigest()


class DonorStore:
    """Read a donor row from a native BF16 head capture shard."""

    def __init__(self, keep_open=12):
        self.shard = lru_cache(maxsize=keep_open)(self._shard)

    @staticmethod
    def _shard(path, key, shape):
        with safe_open(path, framework="pt", device="cpu") as cache:
            ids = json.loads(cache.metadata()["question_ids"])
            data = cache.get_tensor(key)
        assert data.dtype == torch.bfloat16 and list(data.shape) == [len(ids), *shape]
        return ids, data

    def get(self, row):
        source = row["donor_cache"]
        shape = source.get("shape", [GEOMETRY[0], GEOMETRY[1], GEOMETRY[3]])
        ids, data = self.shard(source["file"], source["tensor_key"], tuple(shape))
        offset = source["row"]
        assert ids[offset] == row["group_id"]
        return data[offset:offset + 1]


class OneVisionAdapter:
    @classmethod
    def from_pretrained(cls, path=DEFAULT_MODEL, device="cuda:0", dtype=torch.bfloat16,
                        attention_backend="sdpa", cache_identity=None):
        from transformers import AutoModelForImageTextToText

        torch.set_num_threads(1)
        device = torch.device(device)
        if device.type == "cuda":
            cap = int(os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"])
            if cap <= 0:
                raise ValueError("MIRAGE_MATTR_ALLOCATOR_BYTES must be positive")
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1, cap / total), device)
            torch.cuda.reset_peak_memory_stats(device)
        if json.loads((Path(path) / "config.json").read_text())["model_type"] != MODEL_TYPE:
            raise ValueError(f"Expected a local OneVision checkpoint at {path}")
        processor = load_processor(path)
        model = AutoModelForImageTextToText.from_pretrained(
            path, trust_remote_code=True, local_files_only=True, dtype=dtype,
            attn_implementation=attention_backend, device_map={"": str(device)},
        ).eval().requires_grad_(False)
        result = cls(processor, model, device, cache_identity)
        if result.geometry != GEOMETRY:
            raise ValueError(f"Expected OneVision decoder geometry {GEOMETRY}, found {result.geometry}")
        return result

    def __init__(self, processor, model, device, cache_identity=None):
        self.processor, self.model, self.device = processor, model, torch.device(device)
        self.tokenizer = processor.tokenizer
        self.decoder = self.model.model
        self.language_model = self.decoder.language_model
        self.layers = self.language_model.layers
        self.final_norm = self.language_model.norm
        self.lm_head = self.model.lm_head
        self.visual = self.decoder.visual
        cfg = model.config.text_config
        self.n_layers = len(self.layers)
        self.heads_per_layer = int(cfg.num_attention_heads)
        self.kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.n_heads = self.n_layers * self.heads_per_layer
        self.head_width = self.heads_per_layer * self.head_dim
        self.geometry = (self.n_layers, self.heads_per_layer, self.kv_heads, self.head_dim)
        assert model.config.model_type == MODEL_TYPE and cfg.model_type == "qwen3"
        assert self.n_layers == cfg.num_hidden_layers and self.heads_per_layer % self.kv_heads == 0
        for layer in self.layers:
            a = layer.self_attn
            assert a.head_dim == self.head_dim
            assert a.q_proj.out_features == a.o_proj.in_features == self.head_width
            assert a.k_proj.out_features == a.v_proj.out_features == self.kv_heads * self.head_dim
            assert a.num_key_value_groups == self.heads_per_layer // self.kv_heads
            assert a.sliding_window is None
        self.image_token_id = int(model.config.image_token_id)
        self.vision_start_token_id = int(model.config.vision_start_token_id)
        self.vision_end_token_id = int(model.config.vision_end_token_id)
        self.video_token_id = int(model.config.video_token_id)
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.eos_token_ids = tuple(eos) if isinstance(eos, (list, tuple)) else (eos,)
        self.eos = set(self.eos_token_ids)
        self.pad = self.tokenizer.pad_token_id
        assert None not in self.eos and self.pad is not None and self.tokenizer.eos_token_id in self.eos
        assert model.generation_config.pad_token_id in (None, self.pad)
        self.components = [
            {"index": l * self.heads_per_layer + h, "layer": l, "head": h, "head_dim": self.head_dim,
             "component_id": f"L{l:02d}.H{h:02d}", "basis": "query_head_pre_o_proj",
             "module_path": f"model.language_model.layers.{l}.self_attn.o_proj",
             "position_kind": "last_nonpadding_prompt_token"}
            for l in range(self.n_layers) for h in range(self.heads_per_layer)
        ]
        self.identity = {
            "chat_template_raw_utf8_sha256": template_digest(processor),
            "model_type": model.config.model_type, "cache_identity": cache_identity,
            "eos_token_ids": list(self.eos_token_ids), "pad_token_id": self.pad,
            "language_rope": "native_1d", "geometry": list(self.geometry),
        }
        self._training_inputs = lru_cache(maxsize=4)(self._encode_training)

    def close(self):
        self._training_inputs.cache_clear()

    @staticmethod
    def render(processor, question, prompt, mode):
        return processor.apply_chat_template(
            conversation(question, prompt, mode), tokenize=False, add_generation_prompt=True
        )

    @classmethod
    def encode_native(cls, processor, rows, prompt, mode):
        if not rows:
            raise ValueError("An encoding batch must contain at least one question")
        rendered = [cls.render(processor, row["question"], prompt, mode) for row in rows]
        extras = {}
        if mode == "image":
            images = []
            for row in rows:
                with Image.open(row["image_path"]) as image:
                    images.append(image.convert("RGB"))
            extras["images"] = images
        return processor(text=rendered, add_special_tokens=False, padding=True, return_tensors="pt", **extras)

    def encode(self, rows, prompt, mode):
        encoded = self.encode_native(self.processor, rows, prompt, mode)
        ids, mask = encoded["input_ids"], encoded["attention_mask"].bool()
        assert bool(mask[:, -1].all()) and not bool((mask[:, :-1] & ~mask[:, 1:]).any())
        assert bool((ids[~mask] == self.pad).all())
        image_tokens = ids == self.image_token_id
        assert bool((ids != self.video_token_id).all())
        fields = {"pixel_values", "image_grid_thw", "patch_positions"}
        if mode == "image":
            assert fields <= encoded.keys()
            grid = encoded["image_grid_thw"]
            patches = grid.prod(-1)
            n_patches = int(patches.sum())
            merge_area = self.processor.spatial_merge_size ** 2
            assert grid.shape == (len(rows), 3) and int(patches.remainder(merge_area).count_nonzero()) == 0
            assert encoded["pixel_values"].shape[0] == n_patches
            assert encoded["patch_positions"].shape in ((n_patches, 3), (1, n_patches, 3))
            expected = patches // merge_area
            assert torch.equal(image_tokens.sum(-1), expected)
            assert bool((expected > 0).all())
            # Native vision boundaries must bracket exactly the contiguous merge slots.
            for row, count in zip(ids, expected.tolist(), strict=True):
                starts = (row == self.vision_start_token_id).nonzero().flatten().tolist()
                ends = (row == self.vision_end_token_id).nonzero().flatten().tolist()
                assert len(starts) == len(ends) == 1 and ends[0] == starts[0] + count + 1
                assert bool((row[starts[0] + 1:ends[0]] == self.image_token_id).all())
        else:
            assert not fields.intersection(encoded) and not bool(image_tokens.any())
            assert bool((ids != self.vision_start_token_id).all() & (ids != self.vision_end_token_id).all())
        return {key: tensor.to(self.device) for key, tensor in encoded.items()}

    def pack(self, rows, prompt, mode):
        return self.encode(rows, prompt, mode)

    def positions(self, encoded):
        """Return padded columns, image source slots and actual 1D RoPE IDs."""
        ids = encoded["input_ids"]
        valid = encoded["attention_mask"].bool()
        assert valid.shape == ids.shape and bool(valid[:, -1].all())
        position_ids = valid.long().cumsum(-1).sub_(1).masked_fill_(~valid, 1)
        if "position_ids" in encoded:
            assert torch.equal(position_ids, encoded["position_ids"])
        return {
            "last": torch.full((len(ids),), ids.shape[1] - 1, dtype=torch.long, device=ids.device),
            "image": tuple(row.nonzero().flatten() for row in ((ids == self.image_token_id) & valid)),
            "valid": valid,
            "position_ids": position_ids,
        }

    @contextmanager
    def image_cache(self, max_entries=4):
        """Reuse projected image features within one explicitly scoped panel."""
        if max_entries < 1:
            raise ValueError("At least one image cache entry is required")
        original = self.decoder.get_image_features
        sentinel = object()
        previous = self.decoder.__dict__.get("get_image_features", sentinel)
        entries = OrderedDict()
        audit = {"calls": 0, "hits": 0}

        def same(a, b):
            return a is b or (
                torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.device == b.device
                and a.shape == b.shape and (a.data_ptr() == b.data_ptr() or torch.equal(a, b))
            )

        def cached(pixel_values, image_grid_thw=None, patch_positions=None):
            tensors = (pixel_values, image_grid_thw, patch_positions)
            for index, (saved, output) in entries.items():
                if all(same(a, b) for a, b in zip(tensors, saved, strict=True)):
                    entries.move_to_end(index)
                    audit["hits"] += 1
                    return output
            result = original(pixel_values, image_grid_thw, patch_positions=patch_positions)
            audit["calls"] += 1
            entries[audit["calls"]] = (tensors, result)
            if len(entries) > max_entries:
                entries.popitem(last=False)
            return result

        self.decoder.get_image_features = cached
        try:
            yield audit
        finally:
            if previous is sentinel:
                del self.decoder.get_image_features
            else:
                self.decoder.get_image_features = previous

    def fresh_rope(self):
        # The OneVision wrapper derives its 1D positions per call.
        return nullcontext()

    def forward_prefill(self, encoded, *, full_sequence=False):
        return self.model(**encoded, use_cache=False, return_dict=True,
                          logits_to_keep=0 if full_sequence else 1).logits

    def prefill_logits(self, encoded):
        return self.forward_prefill(encoded)[:, -1]

    @staticmethod
    def first_token_probability(logits, token_ids, *, masked=None):
        """Sum first-token softmax mass of a fixed list of answer token IDs."""
        if logits.ndim != 2:
            raise ValueError("Expected first-token logits shaped [batch, vocabulary]")
        token_ids = list(token_ids)
        if not token_ids or len(set(token_ids)) != len(token_ids):
            raise ValueError("Supply unique answer token IDs")
        indices = torch.as_tensor(token_ids, dtype=torch.long, device=logits.device)
        logits = logits.float()
        if masked is not None:
            logits = logits.masked_fill(masked, -torch.inf)
        return (logits.index_select(-1, indices).logsumexp(-1) - logits.logsumexp(-1)).exp()

    def _roster(self, indices):
        if len(indices) != len(set(indices)) or not all(0 <= i < self.n_heads for i in indices):
            raise ValueError("Expected unique valid flattened query-head indices")
        selected = {}
        for index in indices:
            layer, head = divmod(index, self.heads_per_layer)
            selected.setdefault(layer, []).append(head)
        return selected

    def _head_tensor(self, tensor, count, *, broadcast=False):
        tensor = tensor.to(self.device)
        tail = (self.n_layers, self.heads_per_layer, self.head_dim)
        if broadcast and tensor.shape == tail:
            tensor = tensor.unsqueeze(0)
        if tuple(tensor.shape[1:]) != tail or tensor.shape[0] not in ({1, count} if broadcast else {count}):
            raise ValueError(f"Unexpected head tensor shape {tuple(tensor.shape)}")
        return tensor.expand(count, *tail) if tensor.shape[0] != count else tensor

    @contextmanager
    def intervene_heads(self, encoded, *, indices=(), donor=None, delta=None, gates=None,
                        capture=False, receiver_position=None, detailed=False, measure=False):
        """Capture or write W_O inputs at one fixed row position during the first forward.

        With gates, a value of one keeps the live receiver and zero takes the donor.
        Without gates, a donor fully replaces selected heads. A delta adds in FP32.
        All sources use the native [batch, layer, query_head, head_dim] basis.
        """
        count, width = encoded["input_ids"].shape
        if donor is not None and delta is not None:
            raise ValueError("Supply either donor heads or an additive delta")
        if gates is not None and donor is None:
            raise ValueError("A soft interchange requires donor heads")
        if (donor is not None or delta is not None) and not indices:
            raise ValueError("A head write requires selected heads")
        if indices and donor is None and delta is None:
            raise ValueError("Selected heads require a donor or delta")
        selected = self._roster(indices)
        layers = list(range(self.n_layers)) if capture else sorted(selected)
        if donor is not None:
            donor = self._head_tensor(donor, count)
        if delta is not None:
            delta = self._head_tensor(delta, count, broadcast=True)
        if gates is not None:
            if gates.numel() != self.n_heads or gates.dtype != torch.float32:
                raise ValueError("Soft interchange gates must be FP32 with one value per query head")
            gates = gates.to(self.device).reshape(self.n_layers, self.heads_per_layer)
        position = width - 1 if receiver_position is None else receiver_position
        assert 0 <= position < width and bool(encoded["attention_mask"][:, position].all())
        receipt = {"states": {}, "calls": [], "squared_norm": []}
        handles = {}

        def bind(layer):
            heads = selected.get(layer, [])
            columns = torch.as_tensor(heads, dtype=torch.long, device=self.device)

            def hook(_module, args):
                handles[layer].remove()
                x = args[0]
                assert x.shape == (count, width, self.head_width), (layer, x.shape, width)
                anchor = x[:, position].unflatten(-1, (self.heads_per_layer, self.head_dim))
                receipt["calls"].append(layer)
                if capture:
                    receipt["states"][layer] = anchor.detach().clone()
                if not heads:
                    return None
                live = anchor.index_select(1, columns)
                if delta is not None:
                    changed = (live.float() + delta[:, layer].index_select(1, columns).float()).to(x.dtype)
                else:
                    source = donor[:, layer].index_select(1, columns)
                    if gates is None:
                        changed = source.to(x.dtype)
                    else:
                        gate = gates[layer].index_select(0, columns)[None, :, None]
                        changed = (gate * live.float() + (1 - gate) * source.float()).to(x.dtype)
                if measure:
                    receipt["squared_norm"].append((changed.detach().float() - live.detach().float()).square().sum((1, 2)))
                result = x.clone()
                result[:, position].unflatten(-1, (self.heads_per_layer, self.head_dim)).index_copy_(1, columns, changed)
                if detailed:
                    untouched = sorted(set(range(self.heads_per_layer)) - set(heads))
                    altered = result[:, position].unflatten(-1, (self.heads_per_layer, self.head_dim))
                    assert torch.equal(altered[:, untouched], anchor[:, untouched])
                    assert torch.equal(altered.index_select(1, columns), changed)
                    assert torch.equal(result[:, :position], x[:, :position])
                    assert torch.equal(result[:, position + 1:], x[:, position + 1:])
                return (result, *args[1:])

            return hook

        with ExitStack() as stack:
            for layer in layers:
                handle = self.layers[layer].self_attn.o_proj.register_forward_pre_hook(bind(layer))
                handles[layer] = handle
                stack.callback(handle.remove)
            yield receipt
        assert receipt["calls"] == layers, (receipt["calls"], layers)

    @torch.inference_mode()
    def generate(self, encoded, *, capture=False, donor=None, indices=(), delta=None,
                 gates=None, cap=256, audit=False, measure=True):
        if cap < 1:
            raise ValueError("The generation token cap must be positive")
        width = encoded["input_ids"].shape[1]
        first = []

        def observe(_model, _args, output):
            if first:
                return
            logits = output.logits[:, -1]
            first.append(logits.float().cpu() if audit else logits.argmax(-1).cpu())

        with self.intervene_heads(encoded, indices=indices, donor=donor, delta=delta, gates=gates,
                                  capture=capture, detailed=audit, measure=measure) as receipt, ExitStack() as stack:
            if audit or capture or indices:
                stack.callback(self.model.register_forward_hook(observe).remove)
            sequences = self.model.generate(
                **encoded, max_new_tokens=cap, do_sample=False, num_beams=1, use_cache=True,
                eos_token_id=list(self.eos_token_ids), pad_token_id=self.pad,
            )
        tails = sequences[:, width:].tolist()
        if first:
            first_ids = first[0].argmax(-1) if audit else first[0]
            assert first_ids.tolist() == [tail[0] for tail in tails]
        output_ids, endings = [], []
        for tail in tails:
            end = next((i for i, token in enumerate(tail) if token in self.eos), None)
            assert end is not None or len(tail) == cap
            output_ids.append(tail if end is None else tail[:end + 1])
            endings.append("length" if end is None else "eos")
        responses = self.tokenizer.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        lengths = encoded["attention_mask"].sum(-1).tolist()
        rows = [
            {"input_ids": ids[-length:], "input_tokens": length,
             "output_token_ids": tail, "response": response, "finish_reason": ending,
             "first_token_id": tail[0], "generated_tokens": len(tail)}
            for ids, length, tail, response, ending in zip(
                encoded["input_ids"].tolist(), lengths, output_ids, responses, endings, strict=True
            )
        ]
        norms = receipt["squared_norm"]
        measured = torch.stack(norms).sum(0).sqrt().tolist() if norms else None
        heads = torch.stack(list(receipt["states"].values()), dim=1) if capture else None
        return rows, heads, first[0] if audit else None, measured

    @torch.inference_mode()
    def collect_wo(self, encoded):
        with self.intervene_heads(encoded, capture=True) as receipt:
            logits = self.prefill_logits(encoded)
        return torch.stack(list(receipt["states"].values()), dim=1), logits

    def _encode_training(self, question, system, prefix, suffix, mode, image_path):
        row = {"question": question, "image_path": image_path}
        prompt = {"system": system, "prefix": prefix, "suffix": suffix}
        return self.encode([row], prompt, mode)

    def training_inputs(self, row, teacher_forcing=False):
        prompt = row["prompt"]
        encoded = dict(self._training_inputs(
            row["question"], prompt["system"], prompt["prefix"], prompt["suffix"],
            row["modality"], row.get("image_path"),
        ))
        assert encoded["input_ids"][0].tolist() == row["input_ids"]
        extension = row["target_ids"][:-1] if teacher_forcing else []
        if extension:
            tokens = torch.as_tensor([extension], dtype=encoded["input_ids"].dtype, device=self.device)
            encoded["input_ids"] = torch.cat((encoded["input_ids"], tokens), dim=-1)
            encoded["attention_mask"] = F.pad(encoded["attention_mask"], (0, len(extension)), value=1)
        return encoded

    def teacher_forced_loss(self, rows, spec=None):
        row, = rows
        target_ids = row["target_ids"]
        assert target_ids and target_ids[-1] in self.eos and not self.eos.intersection(target_ids[:-1])
        target = torch.as_tensor(target_ids, dtype=torch.long, device=self.device)
        encoded = self.training_inputs(row, teacher_forcing=True)
        position = len(row["input_ids"]) - 1
        options = {}
        if spec is not None:
            assert spec.kind == "soft_interchange" and spec.donor_group_ids == [row["group_id"]]
            options = {"indices": tuple(range(self.n_heads)), "gates": spec.gates,
                       "donor": spec.donor_heads.detach().to(device=self.device, dtype=torch.float32).clone()}
        with self.intervene_heads(encoded, receiver_position=position, **options) as receipt:
            logits = self.model(**encoded, use_cache=False, return_dict=True, logits_to_keep=len(target)).logits
        assert logits.shape[:2] == (1, len(target))
        losses = F.cross_entropy(logits[0].float(), target, reduction="none")
        layer_calls = set(receipt["calls"])
        return {"loss": losses.mean(), "token_nll": [losses],
                "audit": {"head_hook_calls": [int(l in layer_calls) for l in range(self.n_layers)],
                          "hooks_removed": True}}

    @torch.inference_mode()
    def validate_native(self, base, donor, cached_heads):
        checks = []
        for row in (base, donor):
            encoded = self.training_inputs(row)
            native, _, _, _ = self.generate(encoded)
            captured, heads, logits, _ = self.generate(encoded, capture=True, audit=True)
            patched, _, patched_logits, change = self.generate(
                encoded, donor=heads, indices=tuple(range(self.n_heads)), audit=True
            )
            assert native == captured == patched
            assert torch.equal(logits, patched_logits) and change == [0.0]
            checks.append({"condition": row["condition"], "native_full_output_exact": True,
                           "self_patch_full_output_and_logits_exact": True,
                           "only_last_valid_prefill_position_and_selected_heads_changed": True})
        observed = heads.float().cpu()
        relative = float((observed - cached_heads.float().cpu()).norm() / observed.norm().clamp_min(1e-12))
        assert relative < 0.12, (donor["group_id"], relative)
        target = torch.as_tensor(base["target_ids"], dtype=torch.long, device=self.device)
        forced = self.training_inputs(base, teacher_forcing=True)
        assert forced["input_ids"][0].tolist() == base["input_ids"] + base["target_ids"][:-1]
        logits = self.model(**forced, use_cache=False, return_dict=True, logits_to_keep=len(target)).logits[0]
        expected = F.cross_entropy(logits.float(), target, reduction="none")
        torch.testing.assert_close(self.teacher_forced_loss([base])["token_nll"][0], expected, rtol=0, atol=0)
        retained = InterventionSpec("soft_interchange", torch.ones(self.n_heads, device=self.device),
                                    cached_heads, [base["group_id"]])
        torch.testing.assert_close(self.teacher_forced_loss([base], retained)["token_nll"][0],
                                   expected, rtol=0, atol=0)
        return {"complete": True, "group_id": base["group_id"], "per_condition": checks,
                "teacher_forced_token_nll_exact": True, "all_one_gates_retain_m_exact": True,
                "donor_relative_L2": relative}
