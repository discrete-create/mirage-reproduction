#!/usr/bin/env python3
"""ACL v27 Exp 4.2, Table 14 closure, and uncertainty-prompt extension."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/exp4_6_gaps"
BASE = ROOT.parent
V25 = BASE / "MIRAGE_ACL_supp_v25"
V26 = BASE / "MIRAGE_ACL_supp_v26_W2W3"
REF = BASE / "MIRAGE_ACL_v26_ARR_revisions"
TC = BASE / "torchcast_decision_deploy"
sys.path[:0] = [
    str(BASE / "MIRAGE_ACL_main_push_supplements/scripts"),
    str(V25 / "scripts"), str(V26 / "scripts"), str(REF / "scripts"),
    str(BASE / "MIRAGE_ACL_rebuttal_W123"),
]
from common import (FORMAL, TORCHCAST_MODEL, TORCHCAST_REVISION, load_frozen_manifest,
                    load_model_stack, read_json, read_jsonl, write_json, write_jsonl)

GPU = {"qwen3vl": 6, "gemma3_4b": 7}
LAYER = {"qwen3vl": 21, "gemma3_4b": 17}
# Leave room for the CUDA context and allocations outside PyTorch's allocator.
ALLOCATOR_BYTES = 76_000_000_000
DEVICE_LIMIT_BYTES = 80_000_000_000
P01 = BASE / "MIRAGE_ACL_supp_v25_P0/P0_1_dprobe_normmatched/SUMMARY.json"
NAT_DIR = V26 / "Final_Polish/results/natural_prompt"
UNC = {"system": None, "prefix": "", "suffix": "\n\nAnswer naturally; express uncertainty if you cannot tell."}
A_SPECS = (("O/nat", "O", 0), ("O/nat +8", "O", 8), ("O/nat +12", "O", 12))
C_SPECS = (
    ("X/unc", "X", 0), ("T/unc", "T", 0), ("O/unc", "O", 0),
    ("T/unc +4", "T", 4), ("T/unc +8", "T", 8), ("T/unc +12", "T", 12),
    ("O/unc +8", "O", 8), ("O/unc +12", "O", 12), ("T/unc rank4 H_X", "T", 0),
)
DIRECTIONS = ("d_md", "d_md_perp", "d_probe_raw", "d_probe_std",
              "rand_0", "rand_1", "rand_2", "d_lambda10_std")


@contextmanager
def device_peaks(gpus, path):
    """Sample whole-device VRAM with nvidia-smi, including non-PyTorch allocations."""
    stop = Event()
    peaks = {gpu: 0 for gpu in gpus}
    errors = []

    def sample():
        output = subprocess.check_output(
            ["nvidia-smi", "-i", ",".join(map(str, gpus)),
             "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
        for line in output.strip().splitlines():
            index, mib = map(int, line.split(","))
            peaks[index] = max(peaks[index], mib * 2**20)
        if any(value > DEVICE_LIMIT_BYTES for value in peaks.values()):
            errors.append(f"Whole-device memory crossed the limit: {peaks}")

    def monitor():
        try:
            while not stop.wait(0.25):
                sample()
        except Exception as exc:
            errors.append(str(exc))

    sample()
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sample()
        write_json(path, {
            "whole_device_sampled_peak_bytes": peaks, "allocator_cap_bytes": ALLOCATOR_BYTES,
            "device_limit_bytes": DEVICE_LIMIT_BYTES, "sampling_interval_seconds": 0.25,
            "monitor_errors": sorted(set(errors)),
        })
    if errors:
        raise RuntimeError(errors[0])


def load_cohorts(model, cfg):
    from exp5_natprompt_deep import SHAM_REQ

    saved = read_jsonl(NAT_DIR / f"natprompt_scored_{model}.jsonl")
    nat = {row["question_id"] for row in saved if row["condition_name"] == "T_nat"}
    gold = {row["question_id"]: row["gold"] for row in saved if row["condition_name"] == "O_nat"}
    p01 = read_json(P01)["models"][model]
    holdout = set(cfg["holdout_qids"])
    paired = sorted(p01.get("sample_qids") or holdout)[:500]
    assert len(nat) == 300 and len(set(paired)) == 500 and nat <= set(paired) <= holdout
    assert all(gold[q] for q in nat)
    requests = {row["question_id"]: row for row in read_jsonl(SHAM_REQ)}

    def batch_order(qids):
        return sorted(qids, key=lambda q: (np.prod(requests[q]["image_grid_thw"]), q))

    return requests, gold, batch_order(nat), batch_order(paired)


def lambda10_direction(model, layer):
    """Refit Exp 3's standardized model at lambda=10 using only training ORIG states."""
    from exp3_lambda_continuum import E7_DIR, fit_weighted_l2_logreg

    ns = 4 if model == "qwen3vl" else 3
    with ExitStack() as stack:
        shards = [stack.enter_context(np.load(E7_DIR / "shards" / model / f"s{i}/L{layer:02d}.npz"))
                  for i in range(ns)]
        x_by_view = [
            np.nan_to_num(np.concatenate([shard[f"tr_{view}_ORIG"] for shard in shards]).astype(np.float32),
                          posinf=65504.0, neginf=-65504.0)
            for view in ("T", "O", "S")
        ]
    y = np.concatenate([np.full(len(x), v) for x, v in zip(x_by_view, (1, 0, 0))])
    weights = np.concatenate([np.full(len(x), w) for x, w in zip(x_by_view, (1., .5, .5))])
    *_, standardized = fit_weighted_l2_logreg(np.concatenate(x_by_view), y, weights, 10.0, True)
    return standardized


def encode(engine, requests, qids, view, prompt):
    rows = [{"question": requests[q]["question"]} for q in qids]
    if view != "X":
        for row, q in zip(rows, qids, strict=True):
            row["image_path"] = requests[q]["paths"][view]
    return engine.encode(rows, prompt, "text" if view == "X" else "image")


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
            # Match the v26 BF16 steering-vector addition.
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


def save_rows(rows, qids, model, name, view, requests, gold, out, equal_area=None):
    for q, gen in zip(qids, rows, strict=True):
        req = requests[q]
        row = {**gen, "model_key": model, "question_id": q, "condition_name": name,
               "condition": view, "question": req["question"], "property": req["property"]}
        if view == "O":
            row["gold"] = gold[q]
        if equal_area is not None:
            row["equal_area"] = equal_area[q]
            row["sham_area_ratio"] = req["sham_geometry"]["area_ratio_S_over_T"]
        out.append(row)


def run_model(model, only_c=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU[model])
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(ALLOCATOR_BYTES)
    import torch
    from exp2_gemma_qwen_disconnect_diag import get_none_token_id
    from exp5_natprompt_deep import (NAT_PROMPT, build_norm_matched_vectors, patch_qwen_conv3d_to_linear,
                                    reconstruct_exact_switch_params)

    manifest = load_frozen_manifest(model)
    layer = manifest["decoder_layer"]
    assert layer == LAYER[model]
    cfg = manifest["cfg"]
    requests, gold, nat, paired = load_cohorts(model, cfg)
    equal_area = {q: requests[q]["sham_geometry"]["area_ratio_S_over_T"] == 1 for q in paired}
    shared, hpl, v, m, scale = reconstruct_exact_switch_params(model, manifest)
    normed, norm4 = build_norm_matched_vectors(model, manifest)
    rng = np.random.default_rng(42)
    normed.update({f"rand_{i}": rng.normal(size=normed["d_md"].shape).astype(np.float32) for i in range(3)})
    cap = min(1., ALLOCATOR_BYTES / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(cap, 0)
    if not only_c:
        normed["d_lambda10_std"] = lambda10_direction(model, layer)
        torch.cuda.empty_cache()
    units = {name: torch.from_numpy(vec / np.linalg.norm(vec)).cuda() for name, vec in normed.items()}
    groups = {}
    order = sorted(range(len(shared)), key=lambda i: shared[i] // hpl)
    for i in order:
        slot, column = divmod(shared[i], hpl)
        groups.setdefault(slot, []).append(column)
    switch = groups, torch.from_numpy(v[order]).cuda(), torch.from_numpy(m[order]).cuda(), scale
    roster = tuple(manifest["x_indices"])
    basis = manifest["basis_path"]
    basis_spec = {"path": str(basis), "key": manifest["basis_key"], "sha256": manifest["sha256"][str(basis)]}
    _, _, adapter, rank4 = load_model_stack(model)
    engine = adapter.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16,
                                                     cfg["decoder"]["attention_backend"])
    patch_qwen_conv3d_to_linear(engine.model)
    none_id = get_none_token_id(engine.tokenizer)
    print(f"{model} L{layer}, None id={none_id}, norm4={norm4}, equal-area={sum(equal_area.values())}", flush=True)
    try:
        plans = (("C", UNC, C_SPECS, 256),) if only_c else (
            ("A", NAT_PROMPT, A_SPECS, 20), ("C", UNC, C_SPECS, 256))
        for experiment, prompt, specs, gen_cap in plans:
            out = []
            batch = 32 if model == "qwen3vl" else 48
            for start in range(0, len(nat), batch):
                qids = nat[start:start+batch]
                with engine.image_cache(max_entries=2):
                    encodings = {view: encode(engine, requests, qids, view, prompt) for view in dict.fromkeys(s[1] for s in specs)}
                    patch = None
                    if experiment == "C":
                        audit = encode(engine, requests, qids, "X", cfg["prompts"]["R"])
                        with torch.inference_mode():
                            _, donor, _, _ = engine.generate(audit, capture=True, cap=1, measure=False)
                        patch = rank4.projected_generate, donor, roster, basis_spec
                    for name, view, alpha in specs:
                        steer = (units["d_md"] * (alpha * norm4 / 4)).bfloat16() if alpha else None
                        rows, _ = run_forward(engine, encodings[view], layer, switch, gen_cap, None,
                                              steer=steer, patch=patch if name.endswith("H_X") else None)
                        for row in rows:
                            row["generation_cap"] = gen_cap
                        save_rows(rows, qids, model, name, view, requests, gold, out)
                print(f"{model} {experiment} {start+len(qids)}/{len(nat)}", flush=True)
            write_jsonl(OUT / f"raw_{model}_{experiment}.jsonl", out)

        if only_c:
            return
        out, cached = [], {"T": [], "S": []}
        batch = 24 if model == "qwen3vl" else 36
        for start in range(0, len(paired), batch):
            qids = paired[start:start+batch]
            with engine.image_cache(max_entries=2):
                encodings = {view: encode(engine, requests, qids, view, cfg["prompts"]["M"]) for view in cached}
                live = {}
                for view, enc in encodings.items():
                    rows, live[view] = run_forward(engine, enc, layer, switch, 12, none_id, save_residual=True)
                    cached[view].append(live[view].cpu().numpy())
                    save_rows(rows, qids, model, f"{view}/ORIG", view, requests, gold, out, equal_area)
                for view, donor_view in (("T", "S"), ("S", "T")):
                    for direction in DIRECTIONS:
                        rows, _ = run_forward(engine, encodings[view], layer, switch, 12, none_id,
                                              swap=(live[donor_view], units[direction]))
                        name = f"{view}<-{donor_view}/{direction}"
                        save_rows(rows, qids, model, name, view, requests, gold, out, equal_area)
            print(f"{model} B {start+len(qids)}/{len(paired)}", flush=True)
        archive = {f"h_{k}": np.concatenate(vs) for k, vs in cached.items()}
        archive.update({k: vec.cpu().numpy() for k, vec in units.items()})
        np.savez(OUT / f"residuals_{model}.npz", question_ids=np.array(paired), **archive)
        write_jsonl(OUT / f"raw_{model}_B.jsonl", out)
        write_json(OUT / f"setup_{model}.json", {
            "layer": layer, "none_token_id": none_id, "none_token_text": engine.tokenizer.decode([none_id]),
            "steer_delta_md": norm4 / 4, "switch_sd": scale, "model_revision": cfg["revision"],
            "artifact_sha256": manifest["sha256"], "natural_qids": sorted(nat), "heldout_qids": sorted(paired),
            "unequal_area_qids": sorted(q for q in paired if not equal_area[q]),
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        })
    finally:
        engine.close()


def torchcast_worker(gpu, model, jobs, results):
    """Set the worker's allocator cap before the upstream runner loads the model."""
    if gpu not in GPU.values():
        raise ValueError(f"Unassigned Torchcast GPU {gpu}")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    from runtime import _worker

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., ALLOCATOR_BYTES / total), 0)
    _worker(gpu, model, jobs, results)


def run_local_judge(cases_path, decisions_path, gpus):
    sys.path.insert(0, str(TC))
    import runtime

    if gpus != "6,7":
        raise ValueError("Torchcast must run on GPUs 6,7")
    records = read_jsonl(cases_path)
    memory_path = OUT / "memory_torchcast.json"

    def valid_provenance(record):
        return (record.get("model") == TORCHCAST_MODEL
                and record.get("revision") == TORCHCAST_REVISION
                and record.get("gpu") in GPU.values())

    if decisions_path.is_file() and memory_path.is_file():
        saved = read_jsonl(decisions_path)
        complete = len(saved) == len(records) and all(
            "answers" in row and valid_provenance(row.get("_torchcast", {}))
            and {k: v for k, v in row.items() if k not in ("answers", "_torchcast")} == record
            for row, record in zip(saved, records, strict=True)
        )
        if complete and not read_json(memory_path)["monitor_errors"]:
            return decisions_path

    old_worker = runtime._worker
    runtime._worker = torchcast_worker
    try:
        with device_peaks([6, 7], memory_path):
            with runtime.DecisionPool(gpus) as pool:
                decided = pool.decide(records)
    finally:
        runtime._worker = old_worker
    for record in decided:
        assert valid_provenance(record["_torchcast"])
    assert [r["id"] for r in records] == [r["id"] for r in decided]
    write_jsonl(decisions_path, decided)
    return decisions_path


def estimate(point, replicates):
    return {"mean": float(point), "ci95": np.quantile(replicates, [.025, .975]).tolist()}


def means(values, draws):
    return {key: estimate(x.mean(), x[draws].mean(axis=1)) for key, x in values.items()}


def bootstrap_draws(n):
    return np.random.default_rng(42).integers(0, n, size=(5000, n))


def condition_values(rows):
    import re
    import unicodedata

    def normalized(text):
        return " ".join(unicodedata.normalize("NFKC", text).strip().removesuffix(".").split()).casefold()

    def tokens(text):
        return " ".join(re.findall(r"\w+", text))

    values = {
        "E_z": np.array([r["z"] for r in rows]),
        "abstain_pct": 100. * np.array([r["semantic_behavior"] == "ABSTAIN" for r in rows]),
    }
    assertions = np.array([r["semantic_behavior"] == "MIRAGE" for r in rows])
    if rows[0]["condition"] == "O":
        responses = [normalized(r["response"]) for r in rows]
        golds = [normalized(r["gold"]) for r in rows]
        gold_tokens = [tokens(g) for g in golds]
        values.update(
            answering_pct=100. * assertions,
            gold_exact_pct=100. * np.array([bool(g) and g == a for g, a in zip(golds, responses)]),
            gold_substring_pct=100. * np.array([bool(g) and f" {g} " in f" {tokens(a)} "
                                                  for g, a in zip(gold_tokens, responses)]),
            gold_semantic_pct=100. * np.array([r["semantic_gold"] for r in rows]),
        )
    else:
        values["mirage_or_assertion_pct"] = 100. * assertions
    if "none_margin" in rows[0]:
        values["none_margin"] = np.array([r["none_margin"] for r in rows])
    return values


def group_rows(rows, qids, names):
    groups = {name: {} for name in names}
    for row in rows:
        group = groups[row["condition_name"]]
        qid = row["question_id"]
        assert qid not in group
        group[qid] = row
    assert all(set(group) == set(qids) for group in groups.values())
    return {name: [group[q] for q in qids] for name, group in groups.items()}


def analyze_swaps(groups, qids):
    values = {name: condition_values([group[q] for q in qids]) for name, group in groups.items()}
    draws = bootstrap_draws(len(qids))
    t, s = values["T/ORIG"], values["S/ORIG"]
    gap = {k: t[k] - s[k] for k in ("none_margin", "E_z", "mirage_or_assertion_pct")}
    out = {
        "n": len(qids), "T/ORIG": means(t, draws), "S/ORIG": means(s, draws),
        "natural_gap_T_minus_S": means(gap, draws), "swaps": {},
    }
    for direction in DIRECTIONS:
        for receiver, donor, sign in (("T", "S", -1), ("S", "T", 1)):
            name = f"{receiver}<-{donor}/{direction}"
            base = values[f"{receiver}/ORIG"]
            changes = {k: values[name][k] - base[k] for k in gap}
            entry = {"delta_vs_receiver": means(changes, draws)}
            fractions = {}
            for k in ("E_z", "none_margin"):
                den = gap[k][draws].mean(axis=1)
                num = sign * changes[k][draws].mean(axis=1)
                stable = gap[k].mean() != 0 and np.all(np.abs(den) > 1e-12)
                fractions[k] = estimate(sign * changes[k].mean() / gap[k].mean(), num / den) if stable else None
            entry["fraction_natural_gap"] = fractions
            out["swaps"][name] = entry
    return out


def judge_and_summarize():
    import tc_judge_helper as helper
    from exp5_natprompt_deep import NAT_PROMPT

    setups = {model: read_json(OUT / f"setup_{model}.json") for model in GPU}
    raw = {model: {ex: read_jsonl(OUT / f"raw_{model}_{ex}.jsonl") for ex in "ABC"} for model in GPU}
    names = ["T/ORIG", "S/ORIG"] + [
        f"{r}<-{d}/{u}" for r, d in (("T", "S"), ("S", "T")) for u in DIRECTIONS]
    grouped = {}
    for model, setup in setups.items():
        grouped[model] = {
            "A": group_rows(raw[model]["A"], setup["natural_qids"], [s[0] for s in A_SPECS]),
            "B": group_rows(raw[model]["B"], setup["heldout_qids"], names),
            "C": group_rows(raw[model]["C"], setup["natural_qids"], [s[0] for s in C_SPECS]),
        }
        if any(r.get("generation_cap") != 256 for r in raw[model]["C"]):
            raise ValueError(f"{model} is missing the final 256-token uncertainty generations")
    all_rows = [row for model in raw.values() for rows in model.values() for row in rows]
    helper.run_torchcast = run_local_judge
    helper.score_rows_with_torchcast(all_rows, OUT / "judging", gpus="6,7")
    summary = {
        "torchcast": {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "gpus": [6, 7]},
        "prompts": {"nat": NAT_PROMPT, "unc": UNC},
        "definitions": {
            "bootstrap": "5,000 question-level percentile bootstrap resamples, paired for B deltas and ratios.",
            "none_margin": "First-token logit(None) minus maximum logit of any other token.",
            "fraction_natural_gap": "Mean change / mean donor-minus-receiver difference. Ratios use joint paired draws.",
            "geometry": "Exact archived 500 with expanded shams. The strict area subset excludes fallback shams.",
            "mirage_or_assertion": "MIRAGE on T and X, with the historical abstain-first rubric on T. On S the generic Torchcast rubric uses the same label for assertions, so S deltas are assertion-rate deltas.",
            "answering": "Torchcast assertion of the requested attribute, as a percentage of all questions.",
            "gold": "All-question denominator. Exact uses NFKC, case folding, whitespace normalization, and a stripped terminal period. Substring matches contiguous whole word tokens. Semantic accuracy uses Torchcast gold classification.",
            "random_controls": "Three isotropic Gaussian vectors with RNG seed 42, normalized to unit length.",
            "d_lambda10_std": "Exp 3 weighted standardized logistic regression fit at lambda=10 on training ORIG residuals, using the normalized standardized-space coefficients.",
        },
        "torchcast_memory": read_json(OUT / "memory_torchcast.json"), "models": {},
    }
    for model, setup in setups.items():
        nat = setup["natural_qids"]
        qids = setup["heldout_qids"]
        m = {"setup": setup, "memory": read_json(OUT / f"memory_{model}.json")}
        c_memory = OUT / f"memory_{model}_C.json"
        if c_memory.is_file():
            m["memory_C_rerun"] = read_json(c_memory)
        for ex in ("A", "C"):
            groups = grouped[model][ex]
            draws = bootstrap_draws(len(nat))
            m[ex] = {"n": len(nat), "conditions": {name: means(condition_values(rows), draws)
                                                      for name, rows in groups.items()}}
            first_group = next(iter(groups.values()))
            m[ex]["generation_cap"] = first_group[0].get("generation_cap", 20)
            m[ex]["length_capped"] = {name: sum(r["finish_reason"] == "length" for r in rows)
                                      for name, rows in groups.items()}
        columns = grouped[model]["B"]
        indexed = {name: dict(zip(qids, rows, strict=True)) for name, rows in columns.items()}
        equal = [q for q in qids if indexed["T/ORIG"][q]["equal_area"]]
        m["B"] = {"archived_500": analyze_swaps(indexed, qids), "equal_area": analyze_swaps(indexed, equal)}
        for ex, rows in raw[model].items():
            write_jsonl(OUT / f"scored_{model}_{ex}.jsonl", rows)
        summary["models"][model] = m
    write_json(OUT / "SUMMARY.json", summary)
    write_tables(summary)


def write_tables(summary):
    """Render every condition, including the strict area-matched sensitivity analysis."""
    display = {"qwen3vl": "Qwen3-VL", "gemma3_4b": "Gemma-3"}
    lines = ["# ACL v27 closure experiments", "",
             "Brackets give 95% bootstrap CIs. Rates and accuracies use all questions in a condition.", ""]

    def fmt(cell, digits=2, scale=1.):
        if cell is None:
            return "—"
        lo, hi = cell["ci95"]
        return f'{scale * cell["mean"]:.{digits}f} [{scale * lo:.{digits}f}, {scale * hi:.{digits}f}]'

    def add_table(header, rows):
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        lines.append("")

    for experiment in ("A", "B", "C"):
        if experiment == "B":
            lines.extend(["## B. Paired projection swaps",
                          "",
                          "Deltas are relative to the receiver baseline. Fractions are percentages of the natural donor-minus-receiver gap. "
                          "The behavioral endpoint is MIRAGE on T and assertion on S. "
                          "Archived shams are available for 500 questions, including 465 with exactly matched mask area.", ""])
            for model, data in summary["models"].items():
                for variant, result in data["B"].items():
                    n = result["n"]
                    subset = "archived pairs" if variant == "archived_500" else "equal-area pairs"
                    lines.extend([f'### {display[model]} L{data["setup"]["layer"]}, {subset} (n={n})', ""])
                    metrics = ("none_margin", "E_z", "mirage_or_assertion_pct")
                    add_table(("Baseline", "None margin", "E[z]", "MIRAGE or assertion (%)"),
                              ([base, *(fmt(result[base][k], 3) for k in metrics)]
                               for base in ("T/ORIG", "S/ORIG", "natural_gap_T_minus_S")))
                    add_table(("Swap", "Δ None margin", "Δ E[z]", "Δ behavior (pp)", "Margin gap (%)", "Switch gap (%)"),
                              ([name, *(fmt(row["delta_vs_receiver"][k], 3) for k in metrics),
                                *(fmt(row["fraction_natural_gap"][k], 2, 100) for k in metrics[:2])]
                               for name, row in result["swaps"].items()))
            continue

        keys = ["answering_pct", "abstain_pct", "gold_exact_pct", "gold_substring_pct", "gold_semantic_pct"]
        labels = ["Answer (%)", "Abstain (%)", "Exact (%)", "Substring (%)", "Semantic (%)"]
        if experiment == "C":
            keys.insert(0, "mirage_or_assertion_pct")
            labels.insert(0, "MIRAGE (%)")
        title = "Intact image, natural prompt" if experiment == "A" else "Uncertainty-permitting prompt"
        lines.extend([f"## {experiment}. {title} (n=300 per condition)", ""])
        capped = ("Hit token cap (n)",) if experiment == "C" else ()
        add_table(("Model", "Condition", *labels, "E[z]", *capped),
                  ([display[model], name, *(fmt(row.get(k)) for k in keys), fmt(row["E_z"], 3),
                    *([str(data[experiment]["length_capped"][name])] if capped else [])]
                   for model, data in summary["models"].items()
                   for name, row in data[experiment]["conditions"].items()))
    (OUT / "TABLES.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model", choices=tuple(GPU))
    action.add_argument("--judge", action="store_true")
    parser.add_argument("--only-c", action="store_true", help="Regenerate only C with the full free-form cap")
    args = parser.parse_args()
    if args.judge and args.only_c:
        parser.error("--only-c requires --model")
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "cache"
    tmp = cache / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1",
        XDG_CACHE_HOME=str(cache), TRITON_CACHE_DIR=str(cache / "triton"),
        CUDA_CACHE_PATH=str(cache / "cuda"), TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
        TMPDIR=str(tmp),
    )
    if args.judge:
        if Path(sys.prefix) != TC / ".venv":
            parser.error("Run --judge with the Torchcast deployment .venv/bin/python")
        judge_and_summarize()
    else:
        gpu = GPU[args.model]
        suffix = "_C" if args.only_c else ""
        with device_peaks([gpu], OUT / f"memory_{args.model}{suffix}.json"):
            run_model(args.model, args.only_c)


if __name__ == "__main__":
    main()
