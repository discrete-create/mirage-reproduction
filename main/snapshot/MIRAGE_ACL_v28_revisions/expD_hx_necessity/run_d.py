#!/usr/bin/env python3
"""Generate the D1–D3 interventions on the two assigned GPUs."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import os
from pathlib import Path
import sys
import time

import numpy as np

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
V27 = BASE / "MIRAGE_ACL_v27_causal"
E1 = V27 / "results/exp1_necessity"
E2 = V27 / "results/exp2_mediation"
E46 = V27 / "results/exp4_6_gaps"
V25 = BASE / "MIRAGE_ACL_supp_v25"
GPUS = {"qwen3vl": "5", "gemma3_4b": "7"}
UPSTREAM = {"qwen3vl": 18, "gemma3_4b": 14}
ADAPTER_LIMIT = 91268055040
DEVICE_LIMIT = 80_000_000_000

for path in (V27 / "scripts", BASE / "MIRAGE_ACL_v26_ARR_revisions/scripts",
             BASE / "MIRAGE_ACL_rebuttal_W123", V25 / "scripts",
             BASE / "MIRAGE_ACL_supp_v26_W2W3/scripts",
             BASE / "MIRAGE_ACL_main_push_supplements/scripts"):
    sys.path.insert(0, str(path))

from common import load_frozen_manifest, load_model_stack, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from run_exp1_necessity import ARMS, load_pairs, monitor_memory, patch_specs, prepare_hooks
from run_exp2_mediation import read_axes
from run_exp4_6_gaps import UNC, load_cohorts
from v25_rules import canonical_val, norm_text

SEEDS = range(5)


def cache_environment():
    for key, folder in (("TRITON_CACHE_DIR", "triton"), ("HF_HOME", "hf"),
                        ("XDG_CACHE_HOME", "xdg"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                        ("CUDA_CACHE_PATH", "cuda"), ("TMPDIR", "tmp"), ("MPLCONFIGDIR", "mpl")):
        path = OUT / "cache" / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      PYTHONDONTWRITEBYTECODE="1", MIRAGE_MATTR_ALLOCATOR_BYTES=str(ADAPTER_LIMIT))


def expand_random(specs, hx, hpl, dim):
    """Extend v27's layer and QR matching procedure from three initial seeds to five."""
    counts = Counter(h // hpl for h in hx)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        picked = []
        for layer, n in sorted(counts.items()):
            outside = [h for h in range(layer * hpl, (layer + 1) * hpl) if h not in hx]
            inside = [h for h in hx if h // hpl == layer]
            m = min(n, len(outside))
            picked.extend(rng.choice(outside, m, replace=False).tolist())
            picked.extend(rng.choice(inside, n - m, replace=False).tolist())
        heads = tuple(sorted(picked))
        basis, _ = np.linalg.qr(np.random.default_rng([seed, 1]).standard_normal((len(heads), dim, 4)))
        key = f"rand_heads_rank4_seed{seed}"
        if key in specs:
            assert heads == specs[key][0]
            np.testing.assert_array_equal(basis.astype(np.float32), specs[key][1])
        specs[key] = heads, basis.astype(np.float32), False


def attribute_overlap(recipient_gold, donor_text):
    """Catch whole-phrase overlap plus the protocol's exact canonical aliases."""
    attr = canonical_val(recipient_gold)
    text = canonical_val(donor_text)
    return bool(attr and (attr == text or f" {attr} " in f" {text} "))


def unrelated_map(receivers, candidates, requests, gold, forbidden, seed=0, answers=None):
    """Sample a distinct donor from the same property, with different image, stem and gold."""
    rng = np.random.default_rng(seed)
    assigned = {}
    used = set()
    for q in sorted(receivers):
        current = requests[q]
        pool = [d for d in candidates if d not in forbidden and d != q
                and requests[d]["source_image_id"] != current["source_image_id"]
                and requests[d]["image_sha256"]["O"] != current["image_sha256"]["O"]
                and requests[d]["property"] == current["property"]
                and norm_text(requests[d]["question"]) != norm_text(current["question"])
                and canonical_val(gold[d]) and canonical_val(gold[d]) != canonical_val(gold[q])
                and (answers is None or (not attribute_overlap(gold[q], gold[d])
                                         and not attribute_overlap(gold[q], answers[d])))]
        if not pool:
            raise ValueError(f"Empty unrelated donor pool for {q}")
        unused = [d for d in pool if d not in used]
        donor = str(rng.choice(unused or pool))
        assigned[q] = donor
        used.add(donor)
    return assigned


class Experiment:
    def __init__(self, engine, switch, none_id):
        import torch

        self.engine = engine
        self.hpl = engine.heads_per_layer
        self.dim = engine.head_dim
        self.shared, _, v, center, self.sd = switch
        self.v = torch.as_tensor(v, device=engine.device)
        self.center = torch.as_tensor(center, device=engine.device)
        self.none_id = none_id

    def encode(self, requests, ids, view, prompt):
        return self.engine.encode([{"question": requests[q]["question"], "image_path": requests[q]["paths"][view]}
                                   for q in ids], prompt, "image")

    def run(self, encoded, cap, *, patch=None, donor=None, capture=(), layers=(), swap=None):
        """Capture pre-W_O states after edits and edit each position on prefill only."""
        import torch

        b, width = encoded["input_ids"].shape
        assert bool(encoded["attention_mask"][:, -1].all())
        patch = patch or {}
        needed = sorted(set(patch) | set(capture) | {h // self.hpl for h in self.shared})
        recorded, residuals, handles = {}, {}, {}

        def bind_head(layer):
            def hook(_module, args):
                handles[layer].remove()
                x = args[0]
                assert x.shape == (b, width, self.hpl * self.dim)
                head = x[:, -1].unflatten(-1, (self.hpl, self.dim))
                if layer in patch:
                    columns, axes, orth = patch[layer]
                    if donor[layer].ndim == 2:
                        src = donor[layer].index_select(0, columns).unsqueeze(0).expand(b, -1, -1)
                    else:
                        src = donor[layer].index_select(1, columns)
                    if axes is not None:
                        live = head.index_select(1, columns).float()
                        diff = src.float() - live
                        coord = torch.einsum("bhd,hdr->bhr", diff, axes)
                        projection = torch.einsum("bhr,hdr->bhd", coord, axes)
                        src = src.float() - projection if orth else live + projection
                    x = x.clone()
                    head = x[:, -1].unflatten(-1, (self.hpl, self.dim))
                    head.index_copy_(1, columns, src.to(x.dtype))
                recorded[layer] = head.detach().clone()
                if layer in patch:
                    return (x, *args[1:])
            return hook

        def bind_residual(layer):
            def hook(_module, _args, output):
                if layer in residuals:
                    return
                x = output[0] if isinstance(output, tuple) else output
                assert x.shape[:2] == (b, width)
                live = x[:, -1].float()
                residuals[layer] = live
                if swap is None or swap[0] != layer:
                    return
                _, donor_residual, unit = swap
                changed = x.clone()
                changed[:, -1] = (live + (((donor_residual - live) @ unit)[:, None] * unit)).to(x.dtype)
                return (changed, *output[1:]) if isinstance(output, tuple) else changed
            return hook

        with torch.inference_mode(), ExitStack() as stack:
            for layer in needed:
                handle = self.engine.layers[layer].self_attn.o_proj.register_forward_pre_hook(bind_head(layer))
                handles[layer] = handle
                stack.callback(handle.remove)
            for layer in set(layers) | ({swap[0]} if swap else set()):
                handle = self.engine.layers[layer].register_forward_hook(bind_residual(layer))
                stack.callback(handle.remove)
            rows, _, logits, _ = self.engine.generate(encoded, audit=True, measure=False, cap=cap)
            assert set(recorded) == set(needed)
            states = torch.stack([recorded[h // self.hpl][:, h % self.hpl] for h in self.shared], dim=1).float()
            z = (torch.einsum("bhd,hd->b", states - self.center, self.v) / self.sd).cpu()
            none = logits[:, self.none_id].clone()
            logits[:, self.none_id] = -torch.inf
            margin = none - logits.max(dim=1).values
            for row, zi, mi in zip(rows, z.tolist(), margin.tolist(), strict=True):
                row.update(z=zi, none_logit_margin=mi)
        return rows, {layer: recorded[layer] for layer in capture}, residuals


def by_size(req, ids):
    return sorted(ids, key=lambda q: (int(np.prod(req[q]["image_grid_thw"])), q))


def chunks(ids, batch):
    for start in range(0, len(ids), batch):
        yield start, ids[start:start + batch]


def save_batch(target, generated, model, task, panel, name, view, requests, ids, gold, **extra):
    for q, row in zip(ids, generated, strict=True):
        request = requests[q]
        target.append(dict(row, model_key=model, task=task, panel=panel, condition_name=name, condition=view,
                           question_id=q, question=request["question"], property=request["property"],
                           gold=gold[q], **extra))


def capture_bank(exp, requests, ids, view, prompt, batch, layers, label):
    import torch

    states = defaultdict(list)
    ids = by_size(requests, set(ids))
    for start, sub in chunks(ids, batch):
        with exp.engine.image_cache(max_entries=1):
            _, live, _ = exp.run(exp.encode(requests, sub, view, prompt), 1, capture=layers)
        for layer, value in live.items():
            states[layer].append(value.cpu())
        if start == 0 or (start // batch) % 10 == 0 or start + len(sub) == len(ids):
            print(f"{label} {start + len(sub)}/{len(ids)}", flush=True)
    return {q: i for i, q in enumerate(ids)}, {layer: torch.cat(parts) for layer, parts in states.items()}


def bank_slice(exp, bank, ids, layers):
    index, values = bank
    return {layer: values[layer][[index[q] for q in ids]].to(exp.engine.device) for layer in layers}


def bank_mean(exp, bank):
    return {layer: values.double().mean(0).float().to(exp.engine.device)
            for layer, values in bank[1].items()}


def stages(exp, model, manifest, specs, batch, stage, smoke, extras=None):
    import torch

    cfg = manifest["cfg"]
    pairs, cohort_meta = load_pairs(manifest)
    ref_gen = read_json(E1 / f"generation_{model}.json")
    assert cohort_meta == ref_gen["selection"]
    native = {}
    train_ids = set(cfg["protocol"]["candidate_qids"])
    holdout = set(cfg["holdout_qids"])
    for row in read_jsonl(cohort_meta["native_scores"]):
        if row["question_id"] in holdout | train_ids and row["arm"] == "M":
            native[row["question_id"], row["condition"]] = row
    gold = {q: native[q, "O"]["gold"] for q in holdout}
    formal = {r["question_id"]: r for r in read_jsonl(cfg["requests"])}
    requests, _, unc_ids, paired_ids = load_cohorts(model, cfg)
    unc_reference = {r["question_id"]: r for r in read_jsonl(E46 / f"scored_{model}_C.jsonl")
                     if r["condition_name"] == "T/unc"}
    assert set(unc_reference) == set(unc_ids)
    unc_archive_abst = [q for q in unc_ids if unc_reference[q]["semantic_behavior"] == "ABSTAIN"
                       and norm_text(unc_reference[q]["response"]) != "none"]
    unc_assert = [q for q in unc_ids if unc_reference[q]["semantic_behavior"] == "MIRAGE"]
    patches, _ = prepare_hooks(exp.engine, specs, exp.shared)
    random = [f"rand_heads_rank4_seed{s}" for s in SEEDS]
    controls = ["rank4_HX", "orth_HX", "full_head_HX", *random]
    patch_layers = sorted(set().union(*(patches[s] for s in controls)))
    if extras is not None:
        assert stage == "D2" and set(extras) <= set(unc_ids) - set(unc_archive_abst)
        unc_archive_abst = extras
    if smoke:
        unc_archive_abst, unc_assert, paired_ids = unc_archive_abst[:smoke], unc_assert[:smoke], paired_ids[:smoke]
    d1_recipients = {p: [item[0]["question_id"] for item in items] for p, items in pairs.items()}
    denied = set().union(*d1_recipients.values())
    orig_assert = sorted(q for q in holdout - denied if native[q, "T"]["semantic_behavior"] == "MIRAGE")
    d1_pool = sorted(q for q in holdout - denied if native[q, "O"]["semantic_behavior"] == "MIRAGE")
    d2_pool = sorted(q for q in holdout - set(unc_ids) if native[q, "O"]["semantic_behavior"] == "MIRAGE")
    if smoke:
        d1_recipients = {p: ids[:smoke] for p, ids in d1_recipients.items()}
        orig_assert = orig_assert[:smoke]
    result = {}
    active = (("D1", "D2", "D3") if stage == "all" else
              ("D1_repair", "D2_native") if stage == "D1_repair" else (stage,))
    for task in active:
        result[task] = {"files": {}}
        task_out = OUT / ("smoke" if smoke else "batches") / model / (task if extras is None else "D2_extra")
        task_out.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()

        def checkpoint(panel, start, ids, names):
            path = task_out / f"{panel}_{start:04d}.jsonl"
            if path.is_file():
                rows = read_jsonl(path)
                assert Counter((r["condition_name"], r["question_id"]) for r in rows) == Counter(
                    (name, q) for name in names for q in ids)
            result[task]["files"][path.name] = len(ids) * len(names)
            return path

        if task == "D1_repair":
            prior = read_json(OUT / "batches" / model / "D1" / "complete.json")
            assert d1_recipients == prior["cohorts"]
            old_map = prior["unrelated_donors"]
            archived_answers = {q: native[q, "O"]["response"] for q in holdout}
            affected = sorted(q for q, d in old_map.items() if attribute_overlap(gold[q], gold[d])
                              or attribute_overlap(gold[q], archived_answers[d]))
            new_map = unrelated_map(affected, d1_pool, formal, gold, denied, seed=1, answers=archived_answers)
            names = [f"unrelated_{s}" for s in controls]
            result[task].update(replacements=new_map, replaced_donors={q: old_map[q] for q in affected},
                                conditions=names, cohort_counts={p: len(set(ids) & set(affected))
                                                                 for p, ids in d1_recipients.items()})
            write_json(task_out / "design.json", result[task])
            merged = {**old_map, **new_map}
            assert all(not attribute_overlap(gold[q], gold[d]) and not attribute_overlap(gold[q], archived_answers[d])
                       for q, d in merged.items())
            if new_map:
                bank = capture_bank(exp, formal, new_map.values(), "O", cfg["prompts"]["M"], batch,
                                    patch_layers, f"{model} D1 replacement donors")
                for panel, cohort in d1_recipients.items():
                    prompt = cfg["prompts"][ARMS[panel][1]]
                    baseline = {p[0]["question_id"]: p[2] for p in pairs[panel]}
                    ids_to_repair = by_size(formal, set(cohort) & set(affected))
                    for start, ids in chunks(ids_to_repair, batch):
                        file = checkpoint(panel, start, ids, names)
                        if file.exists():
                            continue
                        rows = []
                        with exp.engine.image_cache(max_entries=1):
                            encoded = exp.encode(formal, ids, "T", prompt)
                            source = bank_slice(exp, bank, [new_map[q] for q in ids], patch_layers)
                            for name, spec in zip(names, controls, strict=True):
                                gen, _, _ = exp.run(encoded, cfg["decoder"]["max_new_tokens"],
                                                    patch=patches[spec], donor=source)
                                for row, q in zip(gen, ids, strict=True):
                                    assert row["input_ids"] == baseline[q]["input_ids"]
                                    row["donor_question_id"] = new_map[q]
                                save_batch(rows, gen, model, "D1", panel, name, "T", formal, ids, gold)
                        write_jsonl(file, rows)
                        print(f"{model} {task} {panel} {start + len(ids)}/{len(ids_to_repair)}", flush=True)
        elif task == "D1":
            donor_ids = unrelated_map(set().union(*d1_recipients.values()), d1_pool, formal, gold, denied)
            result[task].update(cohorts=d1_recipients, unrelated_donors=donor_ids, mean_source_qids=orig_assert,
                                mean_source="Frozen holdout T/ORIG Torchcast MIRAGE rows outside both recipient panels",
                                conditions=["clean"] + [f"{kind}_{s}" for kind in ("unrelated", "mean")
                                                        for s in controls] + ["mean_switch_1d"])
            write_json(task_out / "design.json", result[task])
            avg = bank_mean(exp, capture_bank(exp, formal, orig_assert, "T", cfg["prompts"]["M"], batch,
                                             patch_layers, f"{model} D1 assertion mean"))
            o_bank = capture_bank(exp, formal, donor_ids.values(), "O", cfg["prompts"]["M"], batch,
                                  patch_layers, f"{model} D1 unrelated donors")
            for panel, cohort in d1_recipients.items():
                baseline = {p[0]["question_id"]: p[2] for p in pairs[panel]}
                prompt = cfg["prompts"][ARMS[panel][1]]
                for start, ids in chunks(by_size(formal, cohort), batch):
                    file = checkpoint(panel, start, ids, result[task]["conditions"])
                    if file.exists():
                        continue
                    rows = []
                    with exp.engine.image_cache(max_entries=1):
                        encoded = exp.encode(formal, ids, "T", prompt)
                        unrelated = bank_slice(exp, o_bank, [donor_ids[q] for q in ids], patch_layers)
                        plan = [("clean", None, None)]
                        plan.extend((f"unrelated_{s}", s, unrelated) for s in controls)
                        plan.extend((f"mean_{s}", s, avg) for s in controls)
                        plan.append(("mean_switch_1d", "switch_1d", avg))
                        for name, spec, donor in plan:
                            gen, _, _ = exp.run(encoded, cfg["decoder"]["max_new_tokens"],
                                                patch=patches.get(spec), donor=donor)
                            for row, q in zip(gen, ids, strict=True):
                                assert row["input_ids"] == baseline[q]["input_ids"]
                                if name.startswith("unrelated"):
                                    row["donor_question_id"] = donor_ids[q]
                            save_batch(rows, gen, model, task, panel, name, "T", formal, ids, gold)
                    write_jsonl(file, rows)
                    print(f"{model} {task} {panel} {start + len(ids)}/{len(cohort)}", flush=True)
        elif task == "D2_native":
            names = ["full_native"]
            native_batch = 32 if model == "qwen3vl" else 48
            result[task].update(qids=unc_ids, prompt=UNC, conditions=names, batch=native_batch)
            for start, ids in chunks(unc_ids, native_batch):
                file = checkpoint("unc", start, ids, names)
                if file.exists():
                    continue
                with exp.engine.image_cache(max_entries=1):
                    encoded = exp.encode(requests, ids, "T", UNC)
                    gen, _, _ = exp.run(encoded, 256)
                for r, q in zip(gen, ids, strict=True):
                    assert r["input_ids"] == unc_reference[q]["input_ids"]
                rows = []
                save_batch(rows, gen, model, task, "unc", names[0], "T", requests, ids, gold)
                write_jsonl(file, rows)
                print(f"{model} {task} {start + len(ids)}/{len(unc_ids)}", flush=True)
        elif task == "D2":
            # Archive retains exact clean generations and independent rule + Torchcast scores are verified later.
            donor_ids = unrelated_map(unc_archive_abst, d2_pool, requests, gold, set(unc_ids))
            alt = ["rank4_HX", *random]
            conditions = ["clean"] + [f"paired_{s}" for s in controls]
            conditions += [f"unrelated_{s}" for s in alt] + ["mean_rank4_HX"]
            result[task].update(cohort=unc_ids, archived_abstentions=unc_archive_abst, conditions=conditions,
                                unlike_donors=donor_ids, mean_source_qids=unc_assert, prompt=UNC,
                                cap=256, archive=str(E46 / f"scored_{model}_C.jsonl"))
            write_json(task_out / "design.json", result[task])
            avg = bank_mean(exp, capture_bank(exp, requests, unc_assert, "T", UNC, batch,
                                             sorted(patches["rank4_HX"]), f"{model} D2 assertion mean"))
            o_bank = capture_bank(exp, requests, [*unc_archive_abst, *donor_ids.values()], "O", UNC, batch,
                                  patch_layers, f"{model} D2 intact donors")
            for start, ids in chunks(by_size(requests, unc_archive_abst), batch):
                file = checkpoint("unc", start, ids, conditions)
                if file.exists():
                    continue
                rows = []
                with exp.engine.image_cache(max_entries=1):
                    encoded = exp.encode(requests, ids, "T", UNC)
                    paired = bank_slice(exp, o_bank, ids, patch_layers)
                    unrelated = bank_slice(exp, o_bank, [donor_ids[q] for q in ids], patch_layers)
                    plan = [("clean", None, None)]
                    plan.extend((f"paired_{s}", s, paired) for s in controls)
                    plan.extend((f"unrelated_{s}", s, unrelated) for s in alt)
                    plan.append(("mean_rank4_HX", "rank4_HX", avg))
                    for name, spec, donor in plan:
                        gen, _, _ = exp.run(encoded, 256, patch=patches.get(spec), donor=donor)
                        for row, q in zip(gen, ids, strict=True):
                            assert row["input_ids"] == unc_reference[q]["input_ids"]
                            if name.startswith("unrelated"):
                                row["donor_question_id"] = donor_ids[q]
                        save_batch(rows, gen, model, task, "unc", name, "T", requests, ids, gold)
                write_jsonl(file, rows)
                print(f"{model} {task} {start + len(ids)}/{len(unc_archive_abst)}", flush=True)
        else:
            from run_h5_scene_counterfactual import load_mid_readouts

            layer_paper, d_md, _ = load_mid_readouts(model, manifest)
            layer_up = UPSTREAM[model]
            direction_path = E2 / f"directions_{model}.npz"
            with np.load(direction_path) as frozen:
                upstream_d_md = frozen[f"md_L{layer_up}"]
            paper_residual_path = E46 / f"residuals_{model}.npz"
            with np.load(paper_residual_path) as frozen:
                np.testing.assert_allclose(d_md, frozen["d_md"], atol=2e-8, rtol=1e-6)
                assert set(paired_ids) <= set(frozen["question_ids"].tolist())
                d_md = frozen["d_md"]
            units = {k: torch.as_tensor(v, device=exp.engine.device) for k, v in
                     ((layer_up, upstream_d_md), (layer_paper, d_md))}
            replay_controls = random[:3]
            basis_path = V25 / f"E2_random_head_control/all_head_X_rank4_{model}.safetensors"
            control_axes = read_axes(basis_path)
            path_specs = {"rank4_HX": specs["rank4_HX"]}
            for name in replay_controls:
                heads = specs[name][0]
                path_specs[name] = (heads, np.stack([control_axes[h].numpy() for h in heads]), False)
            path_hooks, _ = prepare_hooks(exp.engine, path_specs, exp.shared)
            all_path_layers = set().union(*(path_hooks[name] for name in path_specs))
            path_plans = {str(layer): {name: [h for h in path_specs[name][0] if h // exp.hpl > layer]
                                       for name in path_specs} for layer in units}
            conds = ["T_clean", "S_clean"]
            for layer in units:
                conds += [f"{v}_L{layer}_{n}" for v in ("T", "S")
                          for n in ("swap", "clamp_HX", "replay_HX", *(f"clamp_random{s}" for s in range(3)))]
            result[task].update(qids=paired_ids, layers=path_plans, conditions=conds, cap=12,
                                upstream_direction=str(direction_path), table27_direction=str(paper_residual_path),
                                random_basis=str(basis_path), random_basis_sha256=sha256_file(basis_path))
            write_json(task_out / "design.json", result[task])
            order = by_size(requests, paired_ids)
            for start, ids in chunks(order, batch):
                file = checkpoint("swap", start, ids, conds)
                if file.exists():
                    continue
                rows, clean, residual = [], {}, {}
                with exp.engine.image_cache(max_entries=2):
                    encs = {view: exp.encode(requests, ids, view, cfg["prompts"]["M"]) for view in ("T", "S")}
                    for view, encoded in encs.items():
                        gen, clean[view], residual[view] = exp.run(encoded, 12, capture=all_path_layers, layers=units)
                        save_batch(rows, gen, model, task, "swap", f"{view}_clean", view, requests, ids, gold)
                    for layer, unit in units.items():
                        downstream = {name: {k: v for k, v in p.items() if k > layer}
                                      for name, p in path_hooks.items()}
                        hx = downstream["rank4_HX"]
                        for view, other in (("T", "S"), ("S", "T")):
                            encoded = encs[view]
                            swap = (layer, residual[other][layer], unit)
                            gen, swapped, _ = exp.run(encoded, 12, capture=hx, swap=swap)
                            save_batch(rows, gen, model, task, "swap", f"{view}_L{layer}_swap",
                                       view, requests, ids, gold)
                            interventions = [("clamp_HX", hx, clean[view], swap),
                                             ("replay_HX", hx, swapped, None)]
                            interventions.extend((f"clamp_random{s}", downstream[name], clean[view], swap)
                                                 for s, name in enumerate(replay_controls))
                            for name, patch, donor, edit in interventions:
                                gen, _, _ = exp.run(encoded, 12, patch=patch, donor=donor, swap=edit)
                                save_batch(rows, gen, model, task, "swap", f"{view}_L{layer}_{name}",
                                           view, requests, ids, gold)
                write_jsonl(file, rows)
                print(f"{model} {task} {start + len(ids)}/{len(order)}", flush=True)
        result[task]["elapsed_seconds"] = time.monotonic() - started
        write_json(task_out / "complete.json", result[task])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=GPUS, required=True)
    parser.add_argument("--stage", choices=("all", "D1", "D1_repair", "D2", "D3"), default="all")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--d2-extra", type=Path, help="JSON mapping of model keys to additional question IDs")
    args = parser.parse_args()
    model, gpu = args.model, GPUS[args.model]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == gpu
    cache_environment()
    import torch
    from exp2_gemma_qwen_disconnect_diag import get_none_token_id
    from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params

    manifest = load_frozen_manifest(model)
    cfg = manifest["cfg"]
    specs, _ = patch_specs(manifest)
    switch = reconstruct_exact_switch_params(model, manifest)
    shared, hpl, vectors, _, _ = switch
    assert set(shared) == set(manifest["shared_indices"])
    expand_random(specs, manifest["x_indices"], hpl, cfg["geometry"]["head_dim"])
    specs["switch_1d"] = (tuple(shared), vectors[:, :, None], False)
    _, _, adapter, _ = load_model_stack(model)
    batch = args.batch or (24 if model == "qwen3vl" else 36)
    extras = read_json(args.d2_extra)[model] if args.d2_extra else None
    torch_peak = {}
    with monitor_memory(gpu) as peaks:
        engine = adapter.OneVisionAdapter.from_pretrained(
            cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
        try:
            # The adapter sets the requested cap at construction. Use the stricter budget during inference.
            torch.cuda.set_per_process_memory_fraction(
                min(1., 76_000_000_000 / torch.cuda.get_device_properties(0).total_memory), 0)
            if model == "qwen3vl":
                patch_qwen_conv3d_to_linear(engine.model)
            exp = Experiment(engine, switch, get_none_token_id(engine.tokenizer))
            assert exp.hpl == hpl
            results = stages(exp, model, manifest, specs, min(batch, args.smoke or batch),
                             args.stage, args.smoke, extras)
            torch_peak = dict(peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved())
        finally:
            engine.close()
    if peaks[gpu] * 2**20 > DEVICE_LIMIT:
        raise RuntimeError(f"GPU {gpu} exceeded the whole-device budget: {peaks[gpu]} MiB")
    prefix = "extra_" if extras is not None else "smoke_" if args.smoke else ""
    write_json(OUT / f"{prefix}generation_{model}_{args.stage}.json",
               dict(model=model, model_revision=cfg["revision"], gpu=int(gpu), batch=batch,
                    sampled_peak_device_mib=peaks[gpu], torch_peaks_bytes=torch_peak,
                    adapter_allocator_limit_bytes=ADAPTER_LIMIT, inference_allocator_limit_bytes=76_000_000_000,
                    head_sets={k: list(v[0]) for k, v in specs.items()}, none_token_id=exp.none_id,
                    frozen_sha256=manifest["sha256"], tasks=results))


if __name__ == "__main__":
    main()
