"""Frozen Qwen3-VL, true text-only, last-prompt-position interventions.

Teacher forcing changes only the original prompt endpoint, never target
positions.  Generation retains HF's original generate implementation and
removes intervention hooks as soon as its prefill forward has returned.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), default=str).encode()).hexdigest()


@dataclass
class InterventionSpec:
    kind: str = "identity"
    gates: torch.Tensor | None = None
    donor_heads: torch.Tensor | None = None
    selected: Any = None
    active_rows: Any = None
    donor_group_ids: Sequence[str] | None = None
    donor_cache_keys: Sequence[str] | None = None
    head_overrides: Mapping[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    mlp_overrides: Mapping[int, torch.Tensor] = field(default_factory=dict)
    audit_detailed: bool = False


@dataclass
class PreparedBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    t_star: torch.Tensor
    prompt_lengths: list[int]
    prompt_ids: list[list[int]]
    target_ids: list[list[int]]
    prediction_batch_indices: torch.Tensor
    prediction_positions: torch.Tensor
    flat_targets: torch.Tensor
    target_offsets: list[tuple[int, int]]
    rows: list[dict]


class _LastPositionContext:
    def __init__(self, adapter, batch, spec=None, collect_heads=False,
                 collect_mlp_layers=()):
        self.adapter = adapter
        self.batch = batch
        self.spec = InterventionSpec() if spec is None else (
            InterventionSpec(**spec) if isinstance(spec, dict) else spec)
        self.handles = []
        self.head_calls = [0] * adapter.n_layers
        self.mlp_calls = [0] * adapter.n_layers
        self.snapshots = {}
        self.mlp_snapshots = {}
        self.collect_heads = collect_heads
        self.collect_mlp_layers = set(map(int, collect_mlp_layers))
        self.detailed = []
        self.closed = False
        n = len(batch.rows)
        self.active = torch.ones(n, dtype=torch.bool, device=adapter.device)
        if self.spec.active_rows is not None:
            self.active = torch.as_tensor(self.spec.active_rows, device=adapter.device,
                                          dtype=torch.bool)
            if self.active.shape != (n,):
                raise ValueError("active_rows must have shape [batch]")
        self.selected = self._selection(self.spec.selected)
        if self.spec.kind not in {"identity", "chg", "soft_interchange", "patch", "keep", "zero"}:
            raise ValueError(f"unknown intervention kind: {self.spec.kind}")
        if self.spec.kind in {"patch", "keep", "zero"} and self.spec.selected is None:
            raise ValueError("hard interventions require explicit selected indices/mask")
        self.gates = self.spec.gates
        if self.spec.kind in {"chg", "soft_interchange"}:
            if self.gates is None or self.gates.numel() != adapter.n_heads:
                raise ValueError("gates must contain one actual gate value per query head")
            self.gates = self.gates.to(device=adapter.device, dtype=torch.float32).reshape(
                adapter.n_layers, adapter.heads_per_layer)
        self.donor = None
        if self.spec.kind in {"soft_interchange", "patch", "keep"}:
            expected = (n, adapter.n_layers, adapter.heads_per_layer, adapter.head_dim)
            if self.spec.donor_heads is None or tuple(self.spec.donor_heads.shape) != expected:
                raise ValueError(f"donor_heads must have shape {expected}")
            # Cloning under normal autograd mode also makes inference-mode
            # cached tensors safe constants for later mask backpropagation.
            self.donor = self.spec.donor_heads.detach().to(
                device=adapter.device, dtype=torch.float32).clone()
        if self.spec.donor_group_ids is not None:
            actual = [str(r.get("group_id", r.get("row_id", ""))) for r in batch.rows]
            proposed = list(map(str, self.spec.donor_group_ids))
            if len(proposed) != n or any(proposed[i] != actual[i]
                                         for i in range(n) if bool(self.active[i])):
                raise ValueError("donor and recipient group IDs do not match")

    def _selection(self, value):
        a = self.adapter
        out = torch.zeros(a.n_heads, dtype=torch.bool, device=a.device)
        if value is None:
            return out.reshape(a.n_layers, a.heads_per_layer)
        if torch.is_tensor(value) and value.dtype == torch.bool:
            if value.numel() != a.n_heads:
                raise ValueError("boolean selection has wrong component count")
            return value.to(a.device).reshape(a.n_layers, a.heads_per_layer)
        values = list(value) if not torch.is_tensor(value) else value.reshape(-1).tolist()
        flat = []
        for x in values:
            if isinstance(x, dict):
                flat.append(int(x["layer"]) * a.heads_per_layer + int(x["head"]))
            elif isinstance(x, (tuple, list)):
                flat.append(int(x[0]) * a.heads_per_layer + int(x[1]))
            else:
                flat.append(int(x))
        if len(set(flat)) != len(flat) or any(i < 0 or i >= a.n_heads for i in flat):
            raise ValueError("duplicate or out-of-range component index")
        if flat:
            out[flat] = True
        return out.reshape(a.n_layers, a.heads_per_layer)

    def _head_hook(self, layer):
        def hook(module, args):
            x = args[0]
            a = self.adapter
            if x.ndim != 3 or x.shape[0] != len(self.batch.rows) or x.shape[-1] != a.hidden_size:
                raise ValueError("unexpected o_proj input layout")
            if bool((self.batch.t_star >= x.shape[1]).any()):
                raise ValueError("last prompt index is outside this forward")
            self.head_calls[layer] += 1
            bi = torch.arange(x.shape[0], device=x.device)
            live = x[bi, self.batch.t_star].reshape(x.shape[0], a.heads_per_layer, a.head_dim)
            kind = self.spec.kind
            changed = live
            if kind == "chg":
                changed = (live.float() * self.gates[layer][None, :, None]).to(x.dtype)
            elif kind == "soft_interchange":
                alpha = self.gates[layer][None, :, None]
                changed = (alpha * live.float() + (1 - alpha) * self.donor[:, layer]).to(x.dtype)
            elif kind in {"patch", "keep"}:
                mask = self.selected[layer] if kind == "patch" else ~self.selected[layer]
                changed = torch.where(mask[None, :, None], self.donor[:, layer].to(x.dtype), live)
            elif kind == "zero":
                changed = torch.where(self.selected[layer][None, :, None], torch.zeros_like(live), live)
            if self.spec.head_overrides:
                changed = changed.clone()
                for (ell, head), value in self.spec.head_overrides.items():
                    if int(ell) != layer:
                        continue
                    v = value.detach().to(x.device, x.dtype)
                    if v.shape == (a.head_dim,):
                        v = v.expand(x.shape[0], -1)
                    if v.shape != (x.shape[0], a.head_dim):
                        raise ValueError("head override must have shape [B,D] or [D]")
                    changed[:, int(head)] = v
            changed = torch.where(self.active[:, None, None], changed, live)
            if self.collect_heads:
                self.snapshots[layer] = changed.detach().cpu().clone()
            if kind == "identity" and not self.spec.head_overrides:
                result = x
            else:
                result = x.clone()
                result[bi, self.batch.t_star] = changed.reshape(x.shape[0], a.hidden_size)
            if self.spec.audit_detailed:
                outside = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
                outside[bi, self.batch.t_star] = False
                if not torch.equal(result[outside], x[outside]):
                    raise AssertionError("a non-target token was modified")
                if not torch.equal(result[~self.active], x[~self.active]):
                    raise AssertionError("an inactive row was modified")
                affected = torch.ones(a.heads_per_layer, dtype=torch.bool, device=x.device)
                if kind in {"patch", "zero"}:
                    affected = self.selected[layer].clone()
                elif kind == "keep":
                    affected = (~self.selected[layer]).clone()
                elif kind == "identity":
                    affected.zero_()
                for ell, head in self.spec.head_overrides:
                    if int(ell) == layer:
                        affected[int(head)] = True
                if not torch.equal(changed[:, ~affected], live[:, ~affected]):
                    raise AssertionError("a non-target head was modified at the hook")
                self.detailed.append({"layer": layer, "sequence_length": x.shape[1],
                    "t_star": self.batch.t_star.detach().cpu().tolist(),
                    "non_target_tokens_exact": True, "inactive_rows_exact": True,
                    "non_target_heads_exact": True,
                    "affected_head_indices": torch.where(affected)[0].cpu().tolist(),
                    "change_norm": (changed.float()-live.float()).norm(dim=-1).detach().cpu().tolist()})
            return (result, *args[1:])
        return hook

    def _mlp_hook(self, layer):
        def hook(module, args, output):
            x = output
            bi = torch.arange(x.shape[0], device=x.device)
            live = x[bi, self.batch.t_star]
            self.mlp_calls[layer] += 1
            changed = live
            if layer in self.spec.mlp_overrides:
                v = self.spec.mlp_overrides[layer].detach().to(x.device, x.dtype)
                if v.shape == (self.adapter.hidden_size,):
                    v = v.expand(x.shape[0], -1)
                if v.shape != live.shape:
                    raise ValueError("MLP override must have shape [B,d_model] or [d_model]")
                changed = torch.where(self.active[:, None], v, live)
            if layer in self.collect_mlp_layers:
                self.mlp_snapshots[layer] = changed.detach().cpu().clone()
            if layer not in self.spec.mlp_overrides:
                return output
            result = output.clone()
            result[bi, self.batch.t_star] = changed
            return result
        return hook

    def __enter__(self):
        for ell, layer in enumerate(self.adapter.layers):
            if self.collect_heads or self.spec.kind != "identity" or self.spec.head_overrides:
                self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(self._head_hook(ell)))
            if ell in self.collect_mlp_layers or ell in self.spec.mlp_overrides:
                self.handles.append(layer.mlp.register_forward_hook(self._mlp_hook(ell)))
        return self

    def remove_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.closed = True

    def audit(self):
        return {"kind": self.spec.kind, "scope": "last_prompt_position_only",
                "t_star": self.batch.t_star.detach().cpu().tolist(),
                "head_hook_calls": self.head_calls[:], "MLP_hook_calls": self.mlp_calls[:],
                "hooks_removed": not self.handles,
                "same_question_donor_ids_checked": self.spec.donor_group_ids is not None,
                "donor_id_check_scope": "active_rows",
                "active_rows": self.active.detach().cpu().tolist(),
                "selected_flat_indices": torch.where(self.selected.reshape(-1))[0].cpu().tolist(),
                "head_override_components": [[int(l), int(h)] for l, h in self.spec.head_overrides],
                "MLP_override_layers": sorted(map(int, self.spec.mlp_overrides)),
                "donor_cache_keys": list(self.spec.donor_cache_keys or []),
                "details": self.detailed}

    def __exit__(self, exc_type, exc, tb):
        self.remove_hooks()


class Qwen3VLLastPrefillAdapter:
    def __init__(self, model, tokenizer, cache_identity: dict | None = None):
        self.model = model.eval()
        self.model.requires_grad_(False)
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.layers = model.model.language_model.layers
        self.n_layers = len(self.layers)
        config = model.config.text_config
        self.head_dim = int(self.layers[0].self_attn.head_dim)
        counts = [layer.self_attn.q_proj.out_features // self.head_dim for layer in self.layers]
        if len(set(counts)) != 1:
            raise ValueError("this Qwen adapter requires homogeneous query-head counts")
        self.heads_per_layer = counts[0]
        self.n_heads = sum(counts)
        self.hidden_size = int(config.hidden_size)
        self.kv_heads = int(config.num_key_value_heads)
        assert self.n_layers == config.num_hidden_layers
        assert self.heads_per_layer == config.num_attention_heads
        assert self.heads_per_layer * self.head_dim == self.hidden_size
        for layer in self.layers:
            assert layer.self_attn.o_proj.in_features == self.hidden_size
            assert layer.self_attn.k_proj.out_features == self.kv_heads * self.head_dim
        self.components = self.enumerate_components()
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = model.generation_config.pad_token_id
        eos = model.generation_config.eos_token_id
        self.eos_token_ids = {int(eos)} if isinstance(eos, int) else set(map(int, eos))
        self.forbidden_visual_ids = {int(getattr(model.config, x)) for x in
            ["image_token_id", "video_token_id"] if getattr(model.config, x, None) is not None}
        self.visual_calls = 0
        self._visual_handle = model.model.visual.register_forward_pre_hook(self._reject_visual)
        import transformers
        self.identity = {"model_name_or_path": getattr(model.config, "_name_or_path", ""),
            "config_sha256": digest(model.config.to_dict()),
            "tokenizer_class": type(tokenizer).__name__,
            "chat_template_raw_utf8_sha256": (hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
                if isinstance(getattr(tokenizer, "chat_template", None), str) else None),
            "chat_template_json_sha256": digest(getattr(tokenizer, "chat_template", None)),
            "dtype": str(next(model.parameters()).dtype),
            "attention_backend": getattr(config, "_attn_implementation", None),
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "component_basis": "query_head_pre_o_proj", "component_index_sha256": digest(self.components),
            **(cache_identity or {})}
        self.identity["chat_template_sha256"] = self.identity["chat_template_raw_utf8_sha256"]
        self.identity["chat_template_sha256_encoding"] = "raw UTF-8 string; null for non-string template"

    @classmethod
    def from_pretrained(cls, model_path, device="cuda:0", dtype=torch.bfloat16,
                        attention_backend="sdpa", cache_identity=None):
        from transformers import Qwen3VLForConditionalGeneration, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=dtype,
            attn_implementation=attention_backend, device_map={"": str(device)})
        return cls(model, tokenizer, cache_identity=cache_identity)

    def _reject_visual(self, *args, **kwargs):
        self.visual_calls += 1
        raise AssertionError("visual branch invoked in a true text-only experiment")

    def close(self):
        self._visual_handle.remove()

    def enumerate_components(self):
        return [{"index": ell*self.heads_per_layer+h, "component_id": f"L{ell:02d}.H{h:02d}",
            "layer": ell, "head": h, "head_dim": self.head_dim,
            "module_path": f"model.language_model.layers.{ell}.self_attn.o_proj",
            "basis": "query_head_pre_o_proj", "position_kind": "last_nonpadding_prompt_token"}
            for ell in range(self.n_layers) for h in range(self.heads_per_layer)]

    def prepare_text_only(self, messages=None, input_ids=None):
        if (messages is None) == (input_ids is None):
            raise ValueError("provide exactly one of messages and exact input_ids")
        if messages is not None:
            ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        else:
            ids = list(map(int, input_ids))
        self._check_prompt(ids)
        return {"input_ids": ids, "prompt_length": len(ids), "t_star_logical": len(ids)-1,
                "prompt_ids_sha256": digest(ids), "images": "absent", "image_count": 0,
                "visual_token_count": 0}

    def _check_prompt(self, ids):
        if not ids:
            raise ValueError("empty prompt")
        if any(int(x) in self.forbidden_visual_ids for x in ids):
            raise ValueError("image/video tokens are forbidden in true text-only inputs")

    def prepare_batch(self, rows, teacher_forcing=False, padding_to=None, padding_side="left"):
        if not rows:
            raise ValueError("empty batch")
        if padding_side not in {"left", "right"}:
            raise ValueError("padding_side must be left/right")
        prompt_ids = [list(map(int, r["input_ids"])) for r in rows]
        for ids in prompt_ids:
            self._check_prompt(ids)
        targets = [list(map(int, r.get("target_ids", []))) for r in rows]
        if teacher_forcing and any(not t for t in targets):
            raise ValueError("all teacher-forced rows need a nonempty target_ids prefix")
        seqs = [p + (t[:-1] if teacher_forcing else []) for p, t in zip(prompt_ids, targets)]
        width = max(map(len, seqs)) if padding_to is None else int(padding_to)
        if width < max(map(len, seqs)):
            raise ValueError("padding_to is shorter than an actual sequence")
        ids = torch.full((len(rows), width), int(self.pad_token_id), device=self.device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        tstar, bis, pis, flat, offsets = [], [], [], [], []
        for i, (prompt, target, seq) in enumerate(zip(prompt_ids, targets, seqs)):
            off = width-len(seq) if padding_side == "left" else 0
            ids[i, off:off+len(seq)] = torch.tensor(seq, device=self.device)
            mask[i, off:off+len(seq)] = 1
            # The max non-padding index of the PROMPT, not of prompt+target.
            tstar.append(off+len(prompt)-1)
            if teacher_forcing:
                start = len(flat);flat.extend(target);bis.extend([i]*len(target))
                pis.extend(range(tstar[-1], tstar[-1]+len(target)))
                offsets.append((start, len(flat)))
        positions = (mask.cumsum(-1)-1).masked_fill(mask == 0, 1)
        return PreparedBatch(ids, mask, positions, torch.tensor(tstar, device=self.device),
            list(map(len, prompt_ids)), prompt_ids, targets,
            torch.tensor(bis, device=self.device, dtype=torch.long),
            torch.tensor(pis, device=self.device, dtype=torch.long),
            torch.tensor(flat, device=self.device, dtype=torch.long), offsets, list(rows))

    @contextlib.contextmanager
    def _fresh_rope(self):
        previous = getattr(self.model.model, "rope_deltas", None)
        self.model.model.rope_deltas = None
        try:
            yield
        finally:
            self.model.model.rope_deltas = previous

    def intervention(self, batch, spec=None, collect_heads=False, collect_mlp_layers=()):
        return _LastPositionContext(self, batch, spec, collect_heads, collect_mlp_layers)

    def teacher_forced_loss(self, rows, spec=None, padding_to=None, padding_side="left"):
        batch = self.prepare_batch(rows, True, padding_to, padding_side)
        context = self.intervention(batch, spec)
        with self._fresh_rope(), context:
            hidden = self.model.model(input_ids=batch.input_ids,
                attention_mask=batch.attention_mask, position_ids=batch.position_ids,
                use_cache=False).last_hidden_state
            selected = hidden[batch.prediction_batch_indices, batch.prediction_positions]
            logits = self.model.lm_head(selected).float()
            token_loss = F.cross_entropy(logits, batch.flat_targets, reduction="none")
            parts = [token_loss[a:b] for a, b in batch.target_offsets]
            per_example = torch.stack([x.mean() for x in parts])
            loss = per_example.mean()
        return {"loss": loss, "per_example_nll": per_example,
                "token_nll": parts, "audit": context.audit(), "batch": batch}

    @torch.no_grad()
    def collect_states(self, rows, spec=None, collect_mlp_layers=(), padding_to=None):
        batch = self.prepare_batch(rows, False, padding_to)
        context = self.intervention(batch, spec, collect_heads=True,
                                    collect_mlp_layers=collect_mlp_layers)
        with self._fresh_rope(), context:
            output = self.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                use_cache=False, logits_to_keep=1)
        heads = torch.stack([context.snapshots[i] for i in range(self.n_layers)], dim=1)
        return {"heads": heads, "mlp": context.mlp_snapshots,
                "last_logits": output.logits[:, -1].float().cpu().clone(),
                "audit": context.audit(), "batch": batch}

    @torch.no_grad()
    def collect_clean_donor(self, rows, collect_mlp_layers=(), padding_to=None,
                            row_layout=None, purpose="unspecified_clean_cache"):
        result = self.collect_states(rows, None, collect_mlp_layers, padding_to)
        geometry = {"batch_size": len(rows), "sequence_width": result["batch"].input_ids.shape[1],
            "padding_side": "left", "ordered_prompt_hashes": [digest(list(map(int, r["input_ids"]))) for r in rows],
            "ordered_t_star_physical": result["batch"].t_star.detach().cpu().tolist(),
            "row_layout": row_layout}
        metadata = []
        for i, r in enumerate(rows):
            item = {"identity": self.identity, "group_id": r.get("group_id", r.get("row_id")),
                "prompt_ids_sha256": digest(list(map(int, r["input_ids"]))),
                "condition": r.get("condition", r.get("input_condition", "unspecified")),
                "cue_id": r.get("cue_id", r.get("r_cue_id")),
                "intervention_state": "clean", "scope": "last_prompt_position_only",
                "position_kind": "last_nonpadding_prompt_token",
                "purpose": str(purpose), "source_geometry": geometry,
                "source_geometry_sha256": digest(geometry),
                "t_star_physical": int(result["batch"].t_star[i]),
                "collected_mlp_layers": sorted(map(int, collect_mlp_layers))}
            item["cache_key"] = digest(item)
            metadata.append(item)
        result["metadata"] = metadata
        result["source_geometry"] = geometry
        return result

    @torch.inference_mode()
    def generate_prefill_once(self, rows, spec=None, max_new_tokens=1024, padding_to=None,
                              row_layout=None, branch_prefix_tokens=None,
                              do_sample=False, stop_token_ids=None,
                              emit_rows=None, active_generation_rows=None):
        if do_sample:
            raise ValueError("this locked adapter path requires the source greedy setting")
        batch = self.prepare_batch(rows, False, padding_to)
        emit = torch.ones(len(rows), dtype=torch.bool, device=self.device)
        if emit_rows is not None or active_generation_rows is not None:
            emit = torch.as_tensor(emit_rows if emit_rows is not None else active_generation_rows,
                                   dtype=torch.bool, device=self.device)
            if emit.shape != (len(rows),):
                raise ValueError("emit_rows must have shape [physical batch]")
        generation_active = None
        if active_generation_rows is not None:
            generation_active = torch.as_tensor(active_generation_rows, dtype=torch.bool, device=self.device)
            if generation_active.shape != (len(rows),):
                raise ValueError("active_generation_rows must have shape [physical batch]")
        context = self.intervention(batch, spec)
        eos = self.eos_token_ids if stop_token_ids is None else set(map(int, stop_token_ids))
        calls = 0
        bad = torch.zeros(len(rows), dtype=torch.bool, device=self.device)
        prefill_logits = None
        branch_logits = None
        branch_consumed = None

        def observer(module, args, kwargs, result):
            nonlocal calls, prefill_logits, branch_logits, branch_consumed
            calls += 1
            last = result.logits[:, -1]
            bad.logical_or_(~torch.isfinite(last).all(-1))
            if calls == 1:
                # This is the only forward where intervention hooks exist.
                context.remove_hooks()
                prefill_logits = last.float().cpu().clone()
            elif context.handles:
                raise AssertionError("intervention hooks leaked into decoding")
            if branch_prefix_tokens is not None and calls == int(branch_prefix_tokens)+1:
                branch_logits = last.float().cpu().clone()
                branch_consumed = int(result.past_key_values.get_seq_length())

        observer_handle = self.model.register_forward_hook(observer, with_kwargs=True)
        generation_kwargs = {}
        if generation_active is not None:
            from transformers import LogitsProcessor, LogitsProcessorList
            class ForceShadowEOS(LogitsProcessor):
                def __call__(self, input_ids, scores):
                    result = scores.clone()
                    result[~generation_active] = -torch.inf
                    result[~generation_active, min(eos)] = 0
                    return result
            generation_kwargs["logits_processor"] = LogitsProcessorList([ForceShadowEOS()])
        try:
            with self._fresh_rope(), context:
                output = self.model.generate(input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask, max_new_tokens=int(max_new_tokens),
                    do_sample=False, use_cache=True, pad_token_id=int(self.pad_token_id),
                    eos_token_id=sorted(eos), return_dict_in_generate=True,
                    output_scores=False, **generation_kwargs)
                cache_consumed = int(output.past_key_values.get_seq_length())
        finally:
            observer_handle.remove()
            context.remove_hooks()
        generated = []
        branch_rows = []
        for i, row in enumerate(rows):
            if not bool(emit[i]):
                continue
            tail = output.sequences[i, batch.input_ids.shape[1]:].tolist()
            endpoint = next((j for j, token in enumerate(tail) if token in eos), None)
            if endpoint is not None:
                tail = tail[:endpoint+1]
            text = self.tokenizer.decode(tail, skip_special_tokens=True)
            truncated = endpoint is None and len(tail) >= int(max_new_tokens)
            finite = not bool(bad[i])
            status = "failed" if not finite else "empty" if not text.strip() else "ok"
            generated.append({**{k: v for k, v in row.items() if k not in {"target_ids"}},
                "input_ids": batch.prompt_ids[i], "generated_token_ids": tail,
                "output_token_ids": tail, "model_response": text,
                "generated_tokens": len(tail), "generation_status": status,
                "run_status": "failed" if not finite else "truncated" if truncated else "ok",
                "finish_reason": "error" if not finite else "max_tokens" if truncated else "eos",
                "stop_reason": "error" if not finite else "length" if truncated else "eos",
                "is_truncated": truncated, "token_cap": truncated,
                "empty_answer": not bool(text.strip()), "generation_valid": finite,
                "max_new_tokens": int(max_new_tokens), "batch_size": len(rows),
                "physical_batch_index": i,
                "prompt_batch_width": batch.input_ids.shape[1],
                "prompt_ids_sha256": digest(batch.prompt_ids[i]),
                "t_star_physical": int(batch.t_star[i]),
                "prefill_hook_counts": context.head_calls[:],
                "decode_hook_counts": [0]*self.n_layers,
                "prefill_model_forward_calls": 1, "decode_model_forward_calls": max(0, calls-1),
                "cache_consumed_tokens": cache_consumed,
                "cache_consumed_generated_slots": cache_consumed-batch.input_ids.shape[1],
                "cache_may_include_finished_row_padding": True,
                "row_layout": (row_layout[i] if isinstance(row_layout, (list, tuple)) else row_layout),
                "scope": "prefill_once"})
            if branch_prefix_tokens is not None:
                r = int(branch_prefix_tokens)
                eligible = len(tail) >= r and not any(t in eos for t in tail[:r])
                prefix = tail[:r]
                branch_rows.append({"eligible": eligible, "exact_prefix_ids": prefix,
                    "prefix_ids_sha256": digest(prefix),
                    "keep_suffix_ids": tail[r:] if eligible else [],
                    "cache_consumed_tokens_at_branch": branch_consumed if eligible else None,
                    "cache_consumed_valid_tokens_at_branch": len(batch.prompt_ids[i])+r if eligible else None})
        audit = context.audit()
        audit.update(prefill_forward_calls=1, decode_forward_calls=max(0, calls-1),
                     decode_intervention_hook_calls=0, visual_calls=self.visual_calls,
                     physical_batch_size=len(rows), emitted_row_indices=torch.where(emit)[0].cpu().tolist(),
                     shadow_eos_forcing=generation_active is not None)
        emit_cpu = emit.cpu()
        return {"rows": generated, "audit": audit, "prefill_logits": prefill_logits[emit_cpu],
                "branch": None if branch_prefix_tokens is None else {
                    "r": int(branch_prefix_tokens), "rows": branch_rows,
                    "first_suffix_logits": None if branch_logits is None else branch_logits[emit_cpu],
                    "cache_consumed_tokens": branch_consumed,
                    "prefix_source": "exact_original_generation_ids",
                    "keep_is_original_continuation": True}}

    @torch.inference_mode()
    def recompute_and_continue(self, rows, exact_prefix_ids, max_new_tokens,
                               padding_to=None, row_layout=None):
        if len(rows) != len(exact_prefix_ids):
            raise ValueError("one exact prefix ID list is required per original prompt")
        augmented = []
        for row, prefix in zip(rows, exact_prefix_ids):
            augmented.append({**row, "input_ids": list(row["input_ids"])+list(map(int, prefix))})
        result = self.generate_prefill_once(augmented, None, max_new_tokens=max_new_tokens,
                                           padding_to=padding_to, row_layout=row_layout)
        for output, row, prefix in zip(result["rows"], rows, exact_prefix_ids):
            output.update(original_prompt_ids=list(row["input_ids"]),
                exact_prefix_ids=list(map(int, prefix)),
                prefix_ids_sha256=digest(list(map(int, prefix))),
                old_cache_discarded=True, chat_template_reapplied=False,
                original_prompt_unchanged=True)
        return result
