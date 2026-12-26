"""Persistent OneVision workers for the preregistered GQA stage jobs."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from contextlib import ExitStack, nullcontext
import os
import tempfile

import numpy as np
import torch

from adapter import OneVisionAdapter
from g_native import (PrefillHooks, WIDTH, bank, by_layer, local_swaps, masks, query_by_layer,
                      readout, slots)
from onevision_protocol import CONFIG, atomic, indexed, read


def save_np(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as out:
        tmp = Path(out.name)
    try:
        np.savez(tmp, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@lru_cache(maxsize=32)
def vectors(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def cpu(t):
    return t.detach().float().cpu().numpy()


def ensure_prefill(encoding, budget):
    b, length = encoding["input_ids"].shape
    if b * length > budget and b > 1:
        return False
    if length > budget:
        raise RuntimeError(f"Single OneVision request uses {length} prefill tokens, over the {budget} budget")
    return True


class Worker:
    def __init__(self, cfg, alloc):
        self.cfg = cfg
        self.max_total = int(alloc)
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(self.max_total / capacity, 1), 0)
        self.model = OneVisionAdapter.from_pretrained(cfg["model"], device="cuda:0",
            dtype=torch.bfloat16, attention_backend="sdpa")
        self.model.model.requires_grad_(False)
        self.model.model.eval()
        self.data = indexed(Path(cfg["requests"]))
        self.gold = indexed(Path(cfg["gold_manifest"]))
        tokenizer = self.model.tokenizer
        ids = tokenizer.encode("None", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"OneVision's actual first None token could not be determined: {ids}")
        self.none_token = ids[0]
        self.qread = {}
        self.attr = {prop: sorted({tokenizer.encode(row["answer"], add_special_tokens=False)[0]
                             for row in self.gold.values() if row["property"] == prop and row["answer"]})
                     for prop in {row["property"] for row in self.gold.values()}}

    def encode(self, qids, condition, prompt):
        rows = [self.data[q] for q in qids]
        paths = (None if condition == "X" else self.cfg["gray_image"] if condition == "G" else None)
        if paths is not None and isinstance(paths, dict):
            paths = paths["path"]
        prepared = [{"question": row["question"], **({"image_path": paths or row["paths"][condition]}
                     if condition != "X" else {})} for row in rows]
        return self.model.encode(prepared, self.cfg["prompts"][prompt], "text" if condition == "X" else "image")

    def prefill(self, enc, **kwargs):
        with PrefillHooks(self.model, enc, **kwargs) as tracer:
            logits = self.model.prefill_logits(enc)
        return logits, tracer

    def generation(self, enc, qids, condition, arm, *, out=None, query=None, logits=None, extra=None,
                   source_trace=False, roster=None):
        observed = []
        if source_trace:
            mask, pos = masks(self.model, enc, [self.data[q] for q in qids], condition, "M")
        def take_logits(_model, _args, value):
            if not observed:
                observed.append(self.measure(value.logits[:, -1], qids))
        with ExitStack() as contexts:
            observer = ("rotary",) if source_trace else ()
            tracer = contexts.enter_context(PrefillHooks(self.model, enc, out=out, query=query, observe=observer,
                                            layers=sorted(slots(roster)) if source_trace else ()))
            contexts.callback(self.model.model.register_forward_hook(take_logits).remove)
            result = self.model.generate(enc, cap=256)[0]
        trace = cpu(tracer.source_masses(roster, mask, pos["valid"])[:, :, 5:]).tolist() if source_trace else None
        readouts = observed[0]
        if logits is not None and not torch.equal(readouts["first_token_id"], logits.argmax(-1)):
            raise ValueError(f"OneVision native cached generation and diagnostic prefill first token differ: {arm}")
        for i, (q, row) in enumerate(zip(qids, result, strict=True)):
            payload = {k: v for k, v in row.items() if k != "input_ids"}
            if row["first_token_id"] != int(readouts["first_token_id"][i]):
                raise ValueError(f"Greedy OneVision output mismatches actual first generation logits on {q}")
            yield {**payload, "condition": condition, "arm": arm, "question_id": q,
                   **{k: float(v[i]) for k, v in readouts.items() if k != "first_token_id"},
                   **({"attention_none": trace[i]} if trace is not None else {}),
                   **({k: float(v[i]) for k, v in extra.items()} if extra else {})}

    def measure(self, logits, qids):
        for prop in self.attr:
            if not self.attr[prop]:
                raise ValueError(f"No OneVision attribute tokens for {prop}")
        result = readout(logits, self.none_token)
        result["attribute_margin"] = torch.stack([
            logits[i, self.none_token].float() - logits[i, self.attr[self.data[q]["property"]]].float().max()
            for i, q in enumerate(qids)])
        return result

    def execute(self, task):
        qids = task["qids"]
        requests = [tuple(k) for k in task["encodings"]]
        encodings = {key: self.encode(qids, *key) for key in requests}
        if any(not ensure_prefill(enc, task["prefill_budget"]) for enc in encodings.values()):
            midpoint = len(qids) // 2
            del encodings
            left = self.execute({**task, "qids": qids[:midpoint]})
            right = self.execute({**task, "qids": qids[midpoint:]})
            if isinstance(left, dict):
                return {k: np.concatenate((v, right[k]), axis=0) for k, v in left.items()}
            return left + right
        return getattr(self, task["kind"])(qids, encodings, task)

    def prompt_proof(self, qids, enc, task):
        sentence = " The black rectangle covers a region of the image."
        rows = []
        for condition in task["conditions"]:
            a, b = [enc[condition, p] for p in ("R", "R1_neutral")]
            for i, q in enumerate(qids):
                ids = [e["input_ids"][i, e["attention_mask"][i].bool()].tolist() for e in (a, b)]
                shrink = len(ids[0]) - len(ids[1])
                start = [j for j in range(len(ids[1]) + 1)
                         if ids[0][:j] + ids[0][j + shrink:] == ids[1]]
                decoded = [self.model.tokenizer.decode(ids[0][j:j + shrink]) for j in start]
                if shrink <= 0 or sentence.strip() not in {r.strip() for r in decoded}:
                    raise ValueError(f"Deleting the black-box instruction changes other OneVision tokens: {q}")
                rows.append({"question_id": q, "condition": condition,
                             "arm": "prompt_deletion_proof", "deleted_token_count": shrink, "verbatim_deletion": sentence.strip()})
        return rows

    def g0(self, qids, enc, task):
        condition = task["condition"]
        m = enc[condition, "M"]
        output = []
        rosters = task["rosters"]
        layers = sorted(slots(sorted(set().union(*rosters.values()))))
        for prompt, prefix in (("R1_neutral", "neutral"), ("R", "full")):
            if prompt == "R" and not task["full"]:
                continue
            donor = enc[condition, prompt]
            native_logits, trace = self.prefill(donor, observe=("out",), layers=layers)
            if (prompt == "R1_neutral" and not task.get("extra_only")) or task["native_reference_missing"]:
                output += list(self.generation(donor, qids, condition, prompt if prompt != "R" else "R1_full",
                                               logits=native_logits))
            for suffix, roster in rosters.items():
                if prompt == "R" and suffix not in ("top32", "image_top32"):
                    continue
                out = by_layer(roster, bank(trace.values, roster, "out"), "replace")
                output += list(self.generation(m, qids, condition, f"{prefix}_{suffix}", out=out))
        return output

    def capture(self, qids, enc, task):
        condition, prompt = task["encodings"][0]
        encoding = enc[condition, prompt]
        roster = task["roster"]
        layers = sorted(slots(roster))
        if task.get("include_residual"):
            layers = sorted(set(layers) | set(range(len(self.model.layers))))
        capture = ["q", "rin"] if task.get("q_only") else ["q", "out", "rin", "rotary", "residual"]
        logits, hooks = self.prefill(encoding, observe=capture, layers=layers)
        is_q_only = task.get("q_only")
        result = {"qids": np.asarray(qids), "q": cpu(bank(hooks.values, roster, "q")).astype(np.float16)}
        if task.get("rin_layers"):
            result["rin"] = cpu(torch.stack([hooks.values["rin"][i] for i in task["rin_layers"]], dim=1)).astype(np.float16)
        if is_q_only:
            return result
        if task.get("retain_out"):
            result["out"] = cpu(bank(hooks.values, roster, "out")).astype(np.float16)
        if task.get("rotated"):
            result["rotated"] = cpu(hooks.rotated_bank(task["top"])).astype(np.float16)
            mask, pos = masks(self.model, encoding, [self.data[q] for q in qids], condition, prompt)
            result["attention"] = cpu(hooks.source_masses(task["top"], mask, pos["valid"])).astype(np.float16)
        if task.get("include_residual"):
            result["residual"] = cpu(torch.stack([hooks.values["residual"][i] for i in layers], dim=1)).astype(np.float16)
            if prompt == "M" and condition in "TSO" and task.get("rin_layers"):
                readout_values = []
                for head in task["top"]:
                    layer, position = divmod(head, 32)
                    x = hooks.values["rin"][layer].float()
                    if head not in self.qread:
                        proj = self.model.layers[layer].self_attn.q_proj.weight
                        weights = proj[position * WIDTH:(position + 1) * WIDTH].float().T
                        self.qread[head] = torch.linalg.qr(weights, mode="reduced")[0]
                    readout_values.append(x @ self.qread[head])
                result["qread"] = cpu(torch.stack(readout_values, dim=1)).astype(np.float16)
        measures = self.measure(logits, qids)
        result["logit"] = np.concatenate([cpu(logits.float().topk(256, dim=-1).values),
                              *(cpu(measures[key])[:, None] for key in ("none_logit", "entropy", "p_first_token"))], axis=1)
        result["first_token_id"] = measures["first_token_id"].cpu().numpy()
        result["p_none"] = cpu(measures["p_none"])
        if task.get("logits_path"):
            result["logits"] = cpu(logits).astype(np.float16)
        return result

    def m1(self, qids, enc, task):
        top, strong = task["roster"], set(task["strong"])
        traces, mp, native = {}, {}, {}
        pairs = [self.data[q] for q in qids]
        layers = range(len(self.model.layers))
        for side in "OT":
            x = enc[side, "R"]
            logits, trace = self.prefill(x, observe=("q", "rotary", "out", "residual"), layers=layers)
            mp[side] = masks(self.model, x, pairs, side, "R")
            traces[side] = trace
            native[side] = self.measure(logits, qids)
        names = ("p_none", "attribute_margin", "p_first_token")
        output = {"qids": np.asarray(qids)}
        for rec, don in ("OT", "TO"):
            x = enc[rec, "R"]
            recv_mask, recv_pos = mp[rec]
            swapped, local = local_swaps(traces[rec], traces[don], top, recv_mask, recv_pos, mp[don][1])
            output[f"{rec}_native"] = np.stack([cpu(native[rec][k]) for k in names], -1)
            output[f"{rec}_local_sources"] = np.stack([cpu(local[mode]) for mode in ("native", "q", "k", "v", "kv")], 1)
            output[f"{rec}_q_difference"] = cpu(traces[don].rotated_bank(top) - traces[rec].rotated_bank(top))
            for scope, roster in [(f"head_{h}", [h]) for h in top] + [("strong10", sorted(strong)), ("top32", top)]:
                selected = set(roster)
                arms = []
                for mode in ("q", "k", "v", "kv"):
                    writes = {}
                    for layer, (allowed, values, operation) in swapped[mode].items():
                        cols = [i for i, h in enumerate(allowed) if layer * 32 + h in selected]
                        if cols:
                            writes[layer] = ([allowed[i] for i in cols], values[:, cols], operation)
                    logits, _ = self.prefill(x, out=writes)
                    read = self.measure(logits, qids)
                    arms.append(np.stack([cpu(read[k]) for k in names], -1))
                output[f"{rec}_{scope}"] = np.stack(arms, 1)
            values = []
            attention = []
            for layer in layers:
                future = [index for index in top if index // 32 >= layer]
                logits, trace = self.prefill(x, residual={layer: traces[don].values["residual"][layer]},
                                             observe=("rotary",), layers=sorted(slots(future)))
                measured = self.measure(logits, qids)
                values.append(np.stack([cpu(measured[k]) for k in names], -1))
                mass = np.full((len(qids), len(top), recv_mask.shape[-1]), np.nan, np.float32)
                if future:
                    mass[:, [top.index(i) for i in future]] = cpu(trace.source_masses(future, recv_mask, recv_pos["valid"]))
                attention.append(mass)
            output[f"{rec}_residual"] = np.stack(values, 1)
            output[f"{rec}_residual_attention"] = np.stack(attention, 1)
        return output

    def g3(self, qids, enc, task):
        condition = task["condition"]
        m = enc[condition, "M"]
        choices = task["choices"]
        source = {p: self.prefill(enc[condition, p], observe=("out",),
                    layers=sorted(slots(task["top"])))[1] for p in task["donors"]}
        libs = vectors(task["direction_bank"])
        output = []
        for name, spec in choices.items():
            op = spec["operation"]
            if op == "cache":
                roster = task["top"]
                write = by_layer(roster, bank(source[spec["donor"]].values, roster, "out"), "replace")
            else:
                roster = spec["roster"]
                stored = torch.as_tensor(libs[spec["vector"]], device=m["input_ids"].device)
                write = by_layer(roster, stored, op, spec.get("dose", 1.))
            output.extend(self.generation(m, qids, condition, name, out=write))
        return output

    def g2(self, qids, enc, task):
        prompt = task["prompt"]
        choices = task["choices"]
        union = task["union"]
        index = {h: j for j, h in enumerate(union)}
        clean = {}
        for (condition, p), value in enc.items():
            _, trace = self.prefill(value, observe=("q",), layers=sorted(slots(union)))
            clean[condition, p] = bank(trace.values, union, "q")
        vs = vectors(task["basis_bank"])
        rows = []
        for name, spec in choices.items():
            c, p = spec["condition"], spec.get("prompt", prompt)
            roster = spec.get("roster", task["top"])
            columns = [index[h] for h in roster]
            x = enc[c, p]
            recv = clean[c, p][:, columns].float()
            operation = spec["operation"]
            query = None
            if operation != "native":
                donor = clean[spec["donor"], p][:, columns].float() if "donor" in spec else None
                if operation == "full":
                    new = donor
                else:
                    basis = torch.as_tensor(vs[spec["basis"]], dtype=torch.float32, device=recv.device)
                    if operation == "ablate":
                        donor = torch.as_tensor(vs[spec["mean"]], dtype=torch.float32, device=recv.device).expand_as(recv)
                    if operation == "push":
                        delta = torch.as_tensor(vs[spec["delta"]], dtype=torch.float32, device=recv.device).expand_as(recv)
                        delta = delta * spec["dose"]
                    else:
                        delta = donor - recv
                    flat = delta.reshape(len(recv), -1)
                    new = recv + ((flat @ basis) @ basis.T).reshape_as(recv)
                query = query_by_layer(roster, new)
            if spec.get("generate"):
                logits, trace = self.prefill(x, query=query, observe=("rotary",), layers=sorted(slots(roster)))
                mask, pos = masks(self.model, x, [self.data[q] for q in qids], c, p)
                mass = cpu(trace.source_masses(roster, mask, pos["valid"])[:, :, 5:]).tolist()
                gen = list(self.generation(x, qids, c, name, query=query, logits=logits))
                rows.extend({**row, "attention_none": m} for row, m in zip(gen, mass, strict=True))
            else:
                logits, _ = self.prefill(x, query=query)
                values = {k: cpu(v).tolist() for k, v in self.measure(logits, qids).items()}
                rows.extend({"question_id": q, "condition": c, "arm": name,
                             **{k: vals[i] for k, vals in values.items()}} for i, q in enumerate(qids))
        return rows

    def g4(self, qids, enc, task):
        condition = task["condition"]
        m = enc[condition, "M"]
        path = task["readouts"]
        data = vectors(path)
        top, union = task["top"], task["union"]
        idx = {h: i for i, h in enumerate(union)}
        signal_prompt = task["signal_prompt"]
        read_encoding = enc[condition, signal_prompt]
        if task.get("early_only"):
            gate = task["gates"]
            stored = torch.as_tensor(vectors(task["directions"])[task["vector"]], device=m["input_ids"].device)
            alpha = task["alpha"]
            cache = task["primary_write"] == "cache"
            if cache:
                _, donor_trace = self.prefill(enc[condition,task["donor"]], observe=("out",),layers=sorted(slots(top)))
                stored = bank(donor_trace.values,top,"out")
            rows = []
            for name, subset in gate.items():
                cutoff = subset["cutoff"]
                for operation in ("soft",):
                    active = {}

                    def build(layer):
                        def operation_at_layer():
                            prefix = [h for h in top if h // 32 <= cutoff]
                            if not active:
                                z = bank(hooks.values, prefix, "q").flatten(1).float()
                                w = torch.as_tensor(data[name + "_w"], device=z.device)
                                s = z @ w + float(data[name + "_b"])
                                active["s"] = s
                                active["g"] = ((s - subset["b"]) / subset["tau"]).sigmoid()
                            entries = slots(top)[layer]
                            idx = [i for i, _ in entries]
                            return ([h for _, h in entries], stored[...,idx,:],
                                    ("mix" if cache else "add", (1. if cache else alpha) * active["g"][:, None, None]))
                        return operation_at_layer

                    write = {layer: build(layer) for layer in slots(top) if layer > cutoff}
                    with PrefillHooks(self.model, m, observe=("q",),
                                      layers=sorted({h // 32 for h in top if h // 32 <= cutoff}), out=write) as hooks:
                        gen, _, first, _ = self.model.generate(m, cap=256, audit=True)
                    measures = self.measure(first, qids)
                    rows.extend({**{k: v for k, v in row.items() if k != "input_ids"},
                                 **{k: float(v[i]) for k, v in measures.items() if k != "first_token_id"},
                                 "condition": condition, "arm": name, "question_id": q,
                                 "gate_score": float(active["s"][i]), "gate_strength": float(active["g"][i])}
                                for i, (q, row) in enumerate(zip(qids, gen, strict=True)))
            return rows
        observed_layers = sorted(set(slots(union)) | {task["residual_layer"]})
        obs = ("q", "residual")
        logits, trace = self.prefill(read_encoding, observe=obs, layers=observed_layers)
        final = trace.values["residual"][task["residual_layer"]].float()
        q_bank = bank(trace.values, union, "q").float()
        native_logits = logits if signal_prompt == "M" else self.prefill(m)[0]
        metric = self.measure(native_logits, qids)
        scores = {}
        for name, spec in task["signals"].items():
            kind = spec["kind"]
            if kind == "query":
                z = q_bank[:, [idx[h] for h in spec["heads"]]].flatten(1)
            elif kind in ("residual", "cast"):
                z = final
                if kind == "cast":
                    z = torch.nn.functional.normalize(z)
            elif kind == "logits":
                z = native_logits.float()
                z = torch.nn.functional.normalize(z - z.mean(1, keepdim=True))
            elif kind in ("entropy", "maxprob"):
                scores[name] = metric["entropy"] if kind == "entropy" else -metric["p_first_token"]
                continue
            else:
                raise ValueError(kind)
            weight = torch.as_tensor(data[name + "_w"], device=z.device)
            scores[name] = z @ weight + float(data[name + "_b"])
        if task.get("score_only"):
            return [{"question_id": q, "condition": condition, "arm": "signals",
                     "scores": {key: float(v[i]) for key, v in scores.items()}} for i, q in enumerate(qids)]
        paths = task["directions"]
        direction = torch.as_tensor(vectors(paths)[task["vector"]], device=m["input_ids"].device)
        neutral, full = enc[condition, "R1_neutral"], enc[condition, "R"]
        donor = enc[condition, task["donor"]]
        _, donor_trace = self.prefill(donor, observe=("out",), layers=sorted(slots(top)))
        cached = bank(donor_trace.values, top, "out")
        ones = torch.ones(len(qids), device=direction.device)
        outputs = []
        generated = {}
        for name, (encoding, gate, strength, writing) in {
            "native": (m, None, None, "native"),
            "cache": (m, None, ones, "cache"),
            "fixed": (m, None, ones, "fixed"),
            **({} if task.get("calibration_generate") else {
                "prompt_neutral": (neutral, None, None, "native"), "prompt_full": (full, None, None, "native"),
                "oracle": (m, None, ones if condition in "TXG" else ones * 0., task["primary_write"]),
            }),
            **{arm: (m, scores[name], ((scores[name] - spec["b"]) / spec["tau"]).sigmoid() if form == "soft"
                  else (scores[name].double() > spec["thresholds"][form]).float(), task["primary_write"])
               for name, spec in task.get("gates", {}).items()
               for form in spec["forms"] for arm in (name + "_" + form,)},
        }.items():
            out = None
            if writing == "cache":
                out = by_layer(top, cached, "mix", strength[:, None, None])
            elif writing == "fixed":
                out = by_layer(top, direction, "add", task["alpha"] * strength[:, None, None])
            trace_names = ("native", "query_soft", "query_beta0_soft", "query_beta1_soft")
            needs_trace = name in trace_names and not task.get("calibration_generate")
            key = (id(encoding), writing, None if strength is None else tuple(strength.tolist()))
            if key not in generated or needs_trace and "attention_none" not in generated[key][0]:
                generated[key] = list(self.generation(encoding, qids, condition, name, out=out,
                                                   source_trace=needs_trace, roster=top))
            for i,row in enumerate(generated[key]):
                result = {**row,"arm":name}
                if not needs_trace:
                    result.pop("attention_none",None)
                if strength is not None:
                    result["gate_strength"] = float(strength[i])
                if gate is not None:
                    result["gate_score"] = float(gate[i])
                if writing == "cache":
                    result["donor_source"] = "native_OneVision_prefill_same_question_condition_" + task["donor"]
                outputs.append(result)
        return outputs


def train_das(worker, task, path):
    """Fit only an orthonormal projection against the full native Q swap."""
    rng = np.random.default_rng(task["seed"])
    base = vectors(task["basis_bank"])[task["initial"]]
    roster = task["roster"]
    candidate = torch.nn.Parameter(torch.as_tensor(base, dtype=torch.float32, device="cuda").clone())
    optimizer = torch.optim.Adam([candidate], lr=1e-3)
    rank = candidate.shape[1]
    iterations = task["steps"]
    step_val = sorted(set(range(250, iterations + 1, 250)) | {iterations})
    history = []
    best = None
    prompt = task["prompt"]
    fit = task["fit"]
    s_capture, t_capture = (vectors(task[key]) for key in ("s_capture", "t_capture"))
    reference = dict(zip(task["reference_qids"], task["full_swap_logp"], strict=True))
    captures = {q: (s_capture["q"][i], t_capture["q"][i]) for i, q in enumerate(task["reference_qids"])}
    for step in range(1, iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        selected = rng.choice(fit, size=16, replace=False)
        for group in np.array_split(selected, task.get("microbatches", 4)):
            s = worker.encode(group, "S", prompt)
            target = torch.tensor([reference[q] for q in group], dtype=torch.float32, device="cuda")
            sv, tv = (torch.as_tensor(np.stack([captures[q][i] for q in group]), device="cuda").float()
                      for i in (0, 1))
            u = torch.linalg.qr(candidate, mode="reduced")[0]
            flat = (tv - sv).flatten(1)
            swapped = sv + ((flat @ u) @ u.T).reshape_as(sv)
            preds, _ = worker.prefill(s, query=query_by_layer(roster, swapped))
            difference = preds.float().log_softmax(-1)[:, worker.none_token] - target
            (difference.square().sum() / len(selected)).backward()
        optimizer.step()
        if step in step_val:
            calibration = task["cal"]
            with torch.no_grad():
                u = torch.linalg.qr(candidate, mode="reduced")[0]
                losses = []
                for i in range(0, len(calibration), 4):
                    group = calibration[i:i + 4]
                    enc = worker.encode(group, "S", prompt)
                    target = torch.tensor([reference[q] for q in group], device="cuda")
                    sv, tv = (torch.as_tensor(np.stack([captures[q][j] for q in group]), device="cuda").float()
                              for j in (0, 1))
                    value = sv + (((tv - sv).flatten(1) @ u) @ u.T).reshape_as(sv)
                    preds, _ = worker.prefill(enc, query=query_by_layer(roster, value))
                    losses.extend((preds.float().log_softmax(-1)[:, worker.none_token] - target).square().tolist())
                loss = float(np.mean(losses))
                history.append([step, loss])
                if best is None or loss < best[0]:
                    best = (loss, step, cpu(u))
                print(f"DAS {task['initial']} rank={rank} step={step} calibration_mse={loss:.6g}", flush=True)
    save_np(path, basis=best[2], history=np.asarray(history), selected_step=np.asarray([best[1]]))


def main():
    parser = ArgumentParser()
    parser.add_argument("taskfile", type=Path)
    parser.add_argument("--allocator-bytes", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    jobs = read(args.taskfile)
    worker = Worker(read(CONFIG), args.allocator_bytes)
    try:
        for task in jobs["tasks"]:
            path = Path(task["destination"])
            if task["kind"] == "das":
                train_das(worker, task, path)
                continue
            with torch.no_grad(), worker.model.image_cache(max_entries=8):
                result = worker.execute(task)
            if isinstance(result, dict):
                save_np(path, **result)
            else:
                atomic(path, result, jsonl=True)
            print(f"{task['kind']} {task['destination']} complete", flush=True)
    finally:
        stats = {"allocator_limit_bytes_before_load": args.allocator_bytes,
                 "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                 "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                 "visible_device": os.environ["CUDA_VISIBLE_DEVICES"]}
        atomic(Path(jobs["allocation_receipt"]), stats)
        worker.model.close()


if __name__ == "__main__":
    main()
