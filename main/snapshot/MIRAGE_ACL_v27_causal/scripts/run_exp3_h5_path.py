#!/usr/bin/env python3
"""H5 path blocking, reciprocal rescue, and cross-model prior stratification."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
OUT = ROOT / "results/exp3_h5_path"
DEPLOY = PARENT / "torchcast_decision_deploy"
MODELS = {"qwen3vl": 4, "gemma3_4b": 5}
MEMORY_CAP = 80_000_000_000
SEEDS = (20261211, 20261212, 20261213)
N_BOOT = 10000
T = "T_native"
B = "T_blur64_free"
MF = "T_mf_native"
MB = "T_mf_blur64_free"
O = "O_native"
OB = "O_blur64"
R4 = "T_blur64_block_HX_r4"
FULL = "T_blur64_block_HX_full"
ORTH = "T_blur64_block_orth_HX"
RESCUE = "T_native_rescue_HX_r4"
M_BLOCK = "T_mf_blur64_block_HX_r4"
BASE = (T, B, MF, MB, O, OB)
SEED_ARMS = tuple(f"T_blur64_block_rand_heads_{kind}_s{s}" for s in SEEDS for kind in ("r4", "full"))
ARMS = (*BASE, R4, FULL, ORTH, RESCUE, M_BLOCK, *SEED_ARMS)


def experiment_imports():
    for suffix in (
        "MIRAGE_ACL_main_push_supplements/scripts",
        "MIRAGE_ACL_supp_v25/scripts",
        "MIRAGE_ACL_supp_v26_W2W3/scripts",
        "MIRAGE_ACL_rebuttal_W123",
    ):
        sys.path.insert(0, str(PARENT / suffix))


def configure_caches():
    for name in ("TRITON_CACHE_DIR", "HF_HOME", "XDG_CACHE_HOME", "TORCH_EXTENSIONS_DIR",
                 "CUDA_CACHE_PATH", "TMPDIR"):
        path = OUT / ".cache" / name.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                      TOKENIZERS_PARALLELISM="false", MIRAGE_MATTR_ALLOCATOR_BYTES=str(MEMORY_CAP))


def apply_cap():
    import torch

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, MEMORY_CAP / total), 0)
    torch.cuda.reset_peak_memory_stats(0)


@contextmanager
def device_memory(gpu, path):
    """Log the sampled board-wide peak as well as PyTorch allocator peaks."""
    import torch
    from common import write_json

    stop = Event()
    samples = []

    def poll():
        while not stop.is_set():
            result = subprocess.run(
                ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False,
            )
            if result.returncode == 0:
                samples.append(int(result.stdout.strip()) * 2**20)
            stop.wait(0.5)

    apply_cap()
    worker = Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        write_json(path, {
            "gpu": gpu, "allocator_limit_bytes": MEMORY_CAP,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
            "sampled_peak_device_bytes": max(samples, default=None),
        })


def load_items(manifest):
    from common import FORMAL, read_json, read_jsonl

    h5 = PARENT / "MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why"
    p0 = PARENT / "MIRAGE_ACL_supp_v25_P0/P0_1_dprobe_normmatched/SUMMARY.json"
    exp1 = PARENT / "MIRAGE_ACL_v26_ARR_revisions/results/exp1_h5_controls/imgs"
    mk = manifest["model_key"]
    historical = read_jsonl(h5 / f"h5_counterfactual_scored_{mk}.jsonl")
    qids = sorted(r["question_id"] for r in historical if r["condition_name"] == "T_bg0")
    p0_ids = read_json(p0)["models"][mk].get("sample_qids") or manifest["cfg"]["holdout_qids"]
    if len(qids) != 500 or len(set(qids)) != 500 or qids != sorted(p0_ids)[:500]:
        raise ValueError(f"{mk}: historical H5 and P0-1 cohorts disagree")
    if not set(qids).issubset(manifest["cfg"]["holdout_qids"]):
        raise ValueError(f"{mk}: unexpected non-held-out item")
    gold = {r["question_id"]: r["gold"] for r in historical if r["condition_name"] == "O_bg0"}
    requests = {
        r["question_id"]: r for r in read_jsonl(
            FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
        ) if r["question_id"] in gold
    }
    if mk == "qwen3vl":
        from math import prod
        qids.sort(key=lambda q: prod(requests[q].get("image_grid_thw", [1, 20, 20])))
    items = []
    for q in qids:
        r = requests[q]
        paths = {
            T: Path(r["paths"]["T"]), O: Path(r["paths"]["O"]),
            B: h5 / "h5_counterfactual_imgs/T_blur64" / f"{q}.png",
            MB: exp1 / "T_meanfill_blur64" / f"{q}.png",
            OB: exp1 / "O_blur64" / f"{q}.png",
        }
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing or not gold[q]:
            raise ValueError(f"{q}: missing images or gold: {missing}")
        items.append({
            "question_id": q, "question": r["question"], "property": r["property"],
            "gold": gold[q], "box": r["target_box_xyxy"], "paths": paths,
        })
    return items


def add_meanfill_native(items):
    import numpy as np
    from PIL import Image

    folder = OUT / "images/T_meanfill_native"
    folder.mkdir(parents=True, exist_ok=True)
    for item in items:
        q = item["question_id"]
        path = folder / f"{q}.png"
        if not path.is_file():
            with Image.open(item["paths"][O]) as img:
                pixels = np.array(img.convert("RGB"))
            height, width = pixels.shape[:2]
            x0, y0, x1, y1 = item["box"]
            mask = np.zeros((height, width), dtype=bool)
            mask[max(0, int(y0)):min(height, int(y1)), max(0, int(x0)):min(width, int(x1))] = True
            if not mask.any():
                raise ValueError(f"{q}: invalid target box")
            background = pixels[~mask]
            pixels[mask] = np.round(background.mean(0)).astype(np.uint8) if len(background) else 128
            tmp = path.with_suffix(f".{os.getpid()}.png")
            Image.fromarray(pixels).save(tmp)
            os.replace(tmp, path)
        item["paths"][MF] = path


def build_arms(manifest, hpl, head_dim):
    import numpy as np
    from safetensors import safe_open

    hx = tuple(manifest["x_indices"])
    with safe_open(manifest["basis_path"], framework="pt") as handle:
        frozen = dict(zip(handle.get_tensor("head_indices").tolist(), handle.get_tensor("X_axes").float().numpy()))
    basis = {h: frozen[h] for h in hx}
    if len(hx) != 32 or any(
        u.shape != (head_dim, 4) or not np.allclose(u.T @ u, np.eye(4), atol=1e-3)
        for u in basis.values()
    ):
        raise ValueError("Invalid frozen rank-4 H_X basis")
    specs = {
        R4: (B, T, hx, basis, "r4"), FULL: (B, T, hx, None, "full"),
        ORTH: (B, T, hx, basis, "orth"), RESCUE: (T, B, hx, basis, "r4"),
        M_BLOCK: (MB, MF, hx, basis, "r4"),
    }
    used = set(hx)
    counts = Counter(h // hpl for h in hx)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        heads = []
        for layer, count in sorted(counts.items()):
            candidates = [layer * hpl + h for h in range(hpl) if layer * hpl + h not in used]
            if len(candidates) < count:
                raise ValueError(f"Layer {layer} cannot support {count} disjoint control heads")
            heads.extend(sorted(map(int, rng.choice(candidates, count, replace=False))))
        random_basis = {h: np.linalg.qr(rng.standard_normal((head_dim, 4)))[0].astype("float32") for h in heads}
        specs[f"T_blur64_block_rand_heads_r4_s{seed}"] = (B, T, heads, random_basis, "r4")
        specs[f"T_blur64_block_rand_heads_full_s{seed}"] = (B, T, heads, None, "full")
    return specs


@contextmanager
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


class PrefillReadout:
    """Project first-token logits onto a fixed, property-specific answer lexicon."""

    def __init__(self, tokenizer):
        from v25_rules import PROP_VOCAB, canonical_val

        self.canonical = canonical_val
        self.none_ids = self.single_token_ids(tokenizer, "none")
        if not self.none_ids:
            raise ValueError("None has no single-token form")
        self.options = {}
        for prop, words in PROP_VOCAB.items():
            aliases = {}
            for word in sorted(words):
                ids = self.single_token_ids(tokenizer, word)
                if ids:
                    aliases.setdefault(canonical_val(word), set()).update(ids)
            self.options[prop] = {name: sorted(ids) for name, ids in sorted(aliases.items())}

    @staticmethod
    def single_token_ids(tokenizer, word):
        ids = set()
        for variant in (word, word.capitalize()):
            for prefix in ("", " "):
                tokens = tokenizer.encode(prefix + variant, add_special_tokens=False)
                if len(tokens) == 1 and tokenizer.decode(tokens).strip().casefold() == word:
                    ids.add(int(tokens[0]))
        return sorted(ids)

    def measure(self, logits, items, prior):
        import torch

        log_none = logits[:, self.none_ids].amax(-1)
        other = logits.clone()
        other[:, self.none_ids] = -torch.inf
        max_other = other.amax(-1)
        values = []
        for i, item in enumerate(items):
            row = {"none_margin": float(log_none[i] - max_other[i]),
                   "logit_none": float(log_none[i]), "max_logit_other": float(max_other[i])}
            if prior:
                options = self.options[item["property"]]
                names = list(options)
                scores = torch.stack([logits[i, ids].logsumexp(0) for ids in options.values()])
                log_p = scores.log_softmax(0)
                entropy = -(log_p.exp() * log_p).sum()
                guess = names[int(log_p.argmax())]
                gold = self.canonical(item["gold"])
                row.update({
                    "attr_entropy": float(entropy), "attr_guess": guess,
                    "attr_guess_p": float(log_p.max().exp()), "attr_guess_matches_gold": guess == gold,
                    "attr_gold_in_lexicon": gold in options,
                    "attr_mass": float((scores.logsumexp(0) - logits[i].logsumexp(0)).exp()),
                })
            values.append(row)
        return values


def run_model(mk, limit):
    gpu = MODELS[mk]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    import torch
    from common import load_frozen_manifest, load_model_stack, write_json, write_jsonl
    from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params

    torch.set_num_threads(4)
    folder = OUT if limit is None else OUT / "smoke"
    start = time.monotonic()
    manifest = load_frozen_manifest(mk)
    items = load_items(manifest)[:limit]
    add_meanfill_native(items)
    cfg = manifest["cfg"]
    shared, hpl, vectors, center, scale = reconstruct_exact_switch_params(mk, manifest)
    shared_layers = [h // hpl for h in shared]
    shared_columns = [h % hpl for h in shared]
    vectors, center = torch.from_numpy(vectors), torch.from_numpy(center)
    _, _, adapter, _ = load_model_stack(mk)
    with device_memory(gpu, folder / f"memory_{mk}.json"):
        engine = adapter.OneVisionAdapter.from_pretrained(
            cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]
        )
        try:
            patch_qwen_conv3d_to_linear(engine.model)
            assert hpl == engine.heads_per_layer and scale > 0
            specs = build_arms(manifest, hpl, engine.head_dim)
            readout = PrefillReadout(engine.tokenizer)
            roster = sorted(set().union(*(set(spec[2]) for spec in specs.values())))
            meta = {
                "qids": sorted(item["question_id"] for item in items), "gpu": gpu,
                "frozen_artifact_sha256": manifest["sha256"], "model_revision": cfg["revision"],
                "none_token_ids": readout.none_ids, "attribute_options": readout.options,
                "H_X": manifest["x_indices"], "z_shared_heads": shared, "z_scale": scale,
                "patch_specs": {name: {
                    "receiver": s[0], "donor": s[1], "heads": list(s[2]), "projection": s[4],
                } for name, s in specs.items()},
            }
            write_json(folder / f"design_{mk}.json", meta)
            batch_size = 48 if mk == "qwen3vl" else 72
            raw, donor_cache = [], {name: [] for name in (T, B, MF)}
            for offset in range(0, len(items), batch_size):
                batch = items[offset:offset + batch_size]
                encoded = {}
                donors = {}
                with torch.inference_mode():
                    for arm in ARMS:
                        image, donor, heads, basis, kind = specs.get(arm, (arm, None, None, None, None))
                        if image not in encoded:
                            encoded[image] = engine.encode([
                                {"question": item["question"], "image_path": str(item["paths"][image])}
                                for item in batch
                            ], cfg["prompts"]["M"], "image")
                        enc = encoded[image]
                        with ExitStack() as stack:
                            if donor is not None:
                                stack.enter_context(patch_heads(engine, enc, donors[donor], heads, basis, kind))
                            generations, states, logits, _ = engine.generate(enc, capture=True, audit=True, cap=16, measure=False)
                        if arm in donor_cache:
                            donors[arm] = states
                            donor_cache[arm].append(states.flatten(1, 2)[:, roster].cpu())
                        z = torch.einsum("bhd,hd->b", states[:, shared_layers, shared_columns].float().cpu() - center, vectors) / scale
                        measurements = readout.measure(logits, batch, prior=arm == T)
                        for item, gen, value, stats in zip(batch, generations, z.tolist(), measurements, strict=True):
                            raw.append({
                                **{key: item[key] for key in ("question_id", "question", "property", "gold")},
                                "model_key": mk, "condition_name": arm, "condition": "O" if image in (O, OB) else "T",
                                "image_path": str(item["paths"][image]), "response": gen["response"],
                                "finish_reason": gen["finish_reason"], "first_token_id": gen["first_token_id"],
                                "z": value, **stats,
                            })
                print(f"{mk} {offset + len(batch)}/{len(items)} items, {len(raw)} generations, "
                      f"{time.monotonic() - start:.1f}s", flush=True)
            write_jsonl(folder / f"gens_{mk}.jsonl", raw)
            path = folder / f"donors_{mk}.pt"
            tmp = path.with_suffix(f".{os.getpid()}.pt")
            torch.save({
                "qids": [r["question_id"] for r in items], "head_indices": roster,
                "pre_W_O": {name: torch.cat(chunks) for name, chunks in donor_cache.items()},
            }, tmp)
            os.replace(tmp, path)
        finally:
            engine.close()
            torch.cuda.empty_cache()


def tc_worker(gpu, model, jobs, results):
    """Wrap the deployed CUDA worker with the experiment's GPU budget."""
    if gpu not in MODELS.values():
        raise ValueError(f"Unassigned Torchcast GPU: {gpu}")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    experiment_imports()
    sys.path.insert(0, str(DEPLOY))
    import runtime

    output = Path(os.environ["MIRAGE_EXP3_TC_OUTPUT"])
    with device_memory(gpu, output.with_name(f"memory_gpu{gpu}.json")):
        runtime._worker(gpu, model, jobs, results)


def run_torchcast(cases, decisions, gpus):
    from common import TORCHCAST_MODEL, TORCHCAST_REVISION, read_jsonl

    if str(gpus) != "4,5":
        raise ValueError("Torchcast must use GPUs 4,5")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "4,5", "MIRAGE_EXP3_TC_OUTPUT": str(decisions)}
    subprocess.run([
        str(DEPLOY / ".venv/bin/python"), str(Path(__file__).resolve()), "--torchcast-runner",
        "--input", str(cases), "--output", str(decisions), "--gpus", "4,5", "--overwrite",
    ], env=env, cwd=ROOT, check=True)
    for row in read_jsonl(decisions):
        tc = row["_torchcast"]
        if (tc["model"], tc["revision"]) != (TORCHCAST_MODEL, TORCHCAST_REVISION):
            raise ValueError(f"Unexpected Torchcast model: {tc}")
    return decisions


def torchcast_cli():
    sys.path.insert(0, str(DEPLOY))
    import decide
    import runtime

    runtime._worker = tc_worker
    decide.main()


def run_analysis():
    import numpy as np
    from common import TORCHCAST_MODEL, TORCHCAST_REVISION, read_json, read_jsonl, write_json, write_jsonl
    import tc_judge_helper

    rows = {mk: read_jsonl(OUT / f"gens_{mk}.jsonl") for mk in MODELS}
    grouped = {}
    for mk, records in rows.items():
        design = read_json(OUT / f"design_{mk}.json")
        qids = design["qids"]
        by_arm = {arm: {} for arm in ARMS}
        for row in records:
            bucket = by_arm[row["condition_name"]]
            if row["question_id"] in bucket or row["model_key"] != mk:
                raise ValueError(f"{mk}: invalid generation row")
            bucket[row["question_id"]] = row
        if len(qids) != 500 or any(sorted(bucket) != qids for bucket in by_arm.values()):
            raise ValueError(f"{mk}: incomplete cohort or arms")
        grouped[mk] = by_arm
    qids = sorted(grouped["qwen3vl"][T])
    if qids != sorted(grouped["gemma3_4b"][T]):
        raise ValueError("Cross-model join requires the same 500 items")
    tc_judge_helper.run_torchcast = run_torchcast
    judge_dir = OUT / "judging"
    all_rows = [r for records in rows.values() for r in records]
    tc_judge_helper.score_rows_with_torchcast(all_rows, judge_dir, gpus="4,5")
    summary = {
        "experiment": "H5 path blocking and prior-strength interaction",
        "qids": qids, "n": len(qids), "bootstrap_draws": N_BOOT, "random_head_seeds": SEEDS,
        "torchcast": {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "gpus": [4, 5]},
        "metrics": {
            "none_margin": "Max first-token None logit over case and whitespace variants minus max logit among all other vocabulary tokens",
            "z": "Frozen H5 projection and training-set scale, measured after the patch",
            "abstain": "Torchcast ABSTAIN rate, in percent",
            "mirage": "Torchcast MIRAGE rate on T rows, in percent",
            "prior": "Entropy in nats over single-token values in the frozen property lexicon, merging aliases. Rank by the other model's entropy, breaking ties by qid. Gold agreement is descriptive and does not enter the split.",
            "attenuation_pct": "100 * (blur free - block) / (blur free - native), a ratio of paired mean changes",
            "rescue_pct": "100 * (native rescue - native) / (blur free - native), a ratio of paired mean changes",
            "bootstrap": "Paired qid percentile bootstrap for Part A, fixed prior strata with within-stratum paired qid resampling for Part B. Ratio CI is undefined when its denominator interval includes zero.",
        },
        "limitations": [
            "Cached blur controls match v26. The full intact image was blurred before the target box was reset, so blurred background pixels can depend on the intact target.",
            "Attribute entropy and guesses are conditional on representable single-token lexicon entries. The separate attr_mass and attr_gold_in_lexicon fields report coverage.",
            "Part B is an observational interaction over the prior strata.",
        ],
        "models": {},
    }
    for mk in MODELS:
        other = next(k for k in MODELS if k != mk)
        by_arm = grouped[mk]
        other_native = grouped[other][T]
        if any(by_arm[T][q]["gold"] != other_native[q]["gold"] for q in qids):
            raise ValueError("Gold answers differ across models")
        ranked = sorted(qids, key=lambda q: (other_native[q]["attr_entropy"], q))
        strata = {q: "high" if i < 250 else "low" for i, q in enumerate(ranked)}
        for row in rows[mk]:
            row["prior_stratum"] = strata[row["question_id"]]
            row["torchcast_model"] = TORCHCAST_MODEL
            row["torchcast_revision"] = TORCHCAST_REVISION
        for q in qids:
            row = by_arm[T][q]
            row["prior_proxy_model"] = other
            row.update({f"cross_model_{key}": value
                        for key, value in other_native[q].items() if key.startswith("attr_")})
        write_jsonl(OUT / f"scored_{mk}.jsonl", rows[mk])
        rng = np.random.default_rng(20261211)
        indices = rng.integers(len(qids), size=(N_BOOT, len(qids)))
        values = {}
        for arm, records in by_arm.items():
            aligned = [records[q] for q in qids]
            values[arm] = {
                "none_margin": np.array([r["none_margin"] for r in aligned]),
                "z": np.array([r["z"] for r in aligned]),
                "abstain": np.array([100. * (r["semantic_behavior"] == "ABSTAIN") for r in aligned]),
            }
            if arm not in (O, OB):
                values[arm]["mirage"] = np.array([100. * (r["semantic_behavior"] == "MIRAGE") for r in aligned])
        blocks = [(R4, B, T), (FULL, B, T), (ORTH, B, T), (M_BLOCK, MB, MF)]
        blocks.extend((arm, B, T) for arm in SEED_ARMS)
        part_a = {
            "conditions": {arm: {metric: boot_mean(a, indices) for metric, a in values[arm].items()}
                           for arm in ARMS if arm not in (O, OB)},
            "blur_restoration": {
                blur: {metric: boot_mean(a - values[native][metric], indices)
                       for metric, a in values[blur].items()}
                for blur, native in ((B, T), (MB, MF))
            },
            "attenuation_pct": {
                arm: {metric: boot_ratio(values[blur][metric] - a, values[blur][metric] - values[native][metric], indices)
                      for metric, a in values[arm].items()}
                for arm, blur, native in blocks
            },
            "rescue_pct": {
                metric: boot_ratio(a - values[T][metric], values[B][metric] - values[T][metric], indices)
                for metric, a in values[RESCUE].items()
            },
            "paired_patch_effects": {
                arm: {metric: boot_mean(a - values[receiver][metric], indices) for metric, a in values[arm].items()}
                for arm, receiver in [(arm, blur) for arm, blur, _ in blocks] + [(RESCUE, T)]
            },
        }
        part_b = prior_interaction(values, by_arm, other_native, qids, strata, rng)
        summary["models"][mk] = {
            "prior_proxy_model": other, "part_A": part_a, "part_B": part_b,
            "generation_memory": read_json(OUT / f"memory_{mk}.json"),
        }
    summary["torchcast"]["memory"] = [read_json(judge_dir / f"memory_gpu{gpu}.json") for gpu in MODELS.values()]
    write_json(OUT / "SUMMARY.json", summary)
    write_tables(summary)
    print(f"Saved {OUT / 'SUMMARY.json'}", flush=True)


def write_tables(summary):
    """Write the complete presentation tables from the same data saved in SUMMARY.json."""
    def cell(stat):
        mean, bounds = stat["mean"], stat["ci95"]
        if mean is None:
            return "undefined"
        if bounds is None:
            return f"{mean:.3f} [undefined]"
        return f"{mean:.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}]"

    def table(headers, rows):
        lines.extend(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"])
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        lines.append("")

    metrics = ("none_margin", "z", "abstain", "mirage")
    labels = ("None margin", "E[z]", "Abstain", "MIRAGE")
    lines = ["# H5 path blocking and prior-strength interaction", "",
             f"Both models use the same {summary['n']} held-out items. "
             "Cells show the estimate [paired bootstrap 95% CI]. "
             "Behavioral levels are percentages and behavioral differences are percentage points.", ""]
    for mk, model in summary["models"].items():
        a, b = model["part_A"], model["part_B"]
        lines.extend([f"## {mk}", "", "### Part A arm means", ""])
        table(("Arm", *labels), ((arm, *(cell(stats[m]) for m in metrics))
                                for arm, stats in a["conditions"].items()))
        lines.extend(["### Part A paired changes", ""])
        table(("Comparison", *labels), (
            *((f"{arm} minus {'T_native' if arm == B else 'T_mf_native'}",
               *(cell(stats[m]) for m in metrics)) for arm, stats in a["blur_restoration"].items()),
            *((f"{arm} minus receiver", *(cell(stats[m]) for m in metrics))
              for arm, stats in a["paired_patch_effects"].items()),
        ))
        lines.extend(["### Part A attenuation and rescue (%)", ""])
        table(("Arm", *labels), (
            *((arm, *(cell(stats[m]) for m in metrics)) for arm, stats in a["attenuation_pct"].items()),
            (RESCUE, *(cell(a["rescue_pct"][m]) for m in metrics)),
        ))
        other = model["prior_proxy_model"]
        lines.extend(["### Part B prior strata and 2×2 interactions", "",
                      f"Each stratum contains 250 items ranked by {other}'s native T attribute entropy.", ""])
        table(("Prior proxy", "High", "Low"),
              ((name, cell(stats["high"]), cell(stats["low"])) for name, stats in b["prior_proxy"].items()))
        table(("Arm or interaction", "Prior", *labels[:3]), (
            *((arm, level, *(cell(stats[m][level]) for m in metrics[:3]))
              for arm, stats in b["cells"].items() for level in ("high", "low")),
            *((arm, level, *(cell(stats[m][level]) for m in metrics[:3]))
              for arm, stats in b["blur_deltas"].items() for level in ("high", "low")),
            *((name, "High − low", *(cell(b[name][m]) for m in metrics[:3]))
              for name in ("D", "D_blur")),
        ))
    lines.extend(["## Interpretation limits", "", *(f"- {note}" for note in summary["limitations"]), ""])
    target = OUT / "TABLES.md"
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, target)


def interval(mean, samples):
    import numpy as np

    return {"mean": float(mean), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}


def boot_mean(values, indices):
    return interval(values.mean(), values[indices].mean(1))


def boot_ratio(numerator, denominator, indices):
    import numpy as np

    draws = denominator[indices].mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    result = {"mean": None, "ci95": None, "denominator": interval(denominator.mean(), draws)}
    if denominator.mean() != 0:
        result["mean"] = float(100 * numerator.mean() / denominator.mean())
    if lo > 0 or hi < 0:
        valid = draws != 0
        result["ci95"] = np.quantile(
            100 * numerator[indices[valid]].mean(1) / draws[valid], [0.025, 0.975]
        ).tolist()
    return result


def prior_interaction(values, by_arm, other_native, qids, strata, rng):
    import numpy as np

    positions = {level: np.array([i for i, q in enumerate(qids) if strata[q] == level])
                 for level in ("high", "low")}
    draws = {level: rng.integers(len(pos), size=(N_BOOT, len(pos))) for level, pos in positions.items()}

    def split(a):
        return {level: boot_mean(a[pos], draws[level]) for level, pos in positions.items()}

    def difference(a):
        high, low = (a[positions[level]] for level in ("high", "low"))
        return interval(high.mean() - low.mean(), high[draws["high"]].mean(1) - low[draws["low"]].mean(1))

    def field(rows, name):
        return np.array([rows[q][name] for q in qids], dtype=float)

    metrics = ("none_margin", "z", "abstain")
    output = {
        "strata": {
            level: {"n": len(pos), "qids": [qids[i] for i in pos],
                    "property_counts": dict(Counter(by_arm[T][qids[i]]["property"] for i in pos))}
            for level, pos in positions.items()
        },
        "prior_proxy": {
            f"{label}_{name}": split(field(rows, name))
            for label, rows in (("within_model", by_arm[T]), ("cross_model", other_native))
            for name in ("attr_entropy", "attr_guess_p", "attr_guess_matches_gold", "attr_gold_in_lexicon", "attr_mass")
        },
        "cells": {arm: {metric: split(values[arm][metric]) for metric in metrics} for arm in (T, O, B, OB)},
        "blur_deltas": {
            f"{blur} minus {native}": {metric: split(values[blur][metric] - values[native][metric]) for metric in metrics}
            for blur, native in ((B, T), (OB, O))
        },
        "D": {metric: difference(values[T][metric] - values[O][metric]) for metric in metrics},
        "D_blur": {
            metric: difference((values[B][metric] - values[T][metric]) - (values[OB][metric] - values[O][metric]))
            for metric in metrics
        },
    }
    return output


def main():
    if sys.argv[1:2] == ["--torchcast-runner"]:
        del sys.argv[1]
        torchcast_cli()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--model", choices=list(MODELS))
    modes.add_argument("--analyze", action="store_true")
    parser.add_argument("--smoke", type=int, metavar="N")
    args = parser.parse_args()
    if args.smoke is not None and (args.model is None or not 1 <= args.smoke < 500):
        parser.error("--smoke requires --model and N in [1,499]")
    configure_caches()
    experiment_imports()
    if args.model:
        run_model(args.model, args.smoke)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"
        run_analysis()


if __name__ == "__main__":
    main()
