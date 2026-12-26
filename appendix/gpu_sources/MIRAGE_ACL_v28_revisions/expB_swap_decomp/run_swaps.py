"""Run the exact-cohort natural projection swap and norm interventions."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
REF = BASE / "MIRAGE_ACL_v26_ARR_revisions"
OLD = BASE / "MIRAGE_ACL_v27_causal"
SUPP = BASE / "MIRAGE_ACL_supp_v26_W2W3"
ARCHIVE = OLD / "results/exp4_6_gaps"
TC = BASE / "torchcast_decision_deploy"
GEMMA4_SITE = (BASE / "MIRAGE_exp/formal/mattr_gemma4_12b_gqa_pairs_neutral_20261206_mainline_20261204"
               / ".venv-vllm/lib/python3.12/site-packages")
MODELS = {
    "qwen3vl": ("1", 21, 24, 500),
    "gemma3_4b": ("2", 17, 36, 500),
    "qwen35_9b": ("1", 19, 48, 300),
    "gemma4_12b": ("2", 28, 32, 300),
}
ALLOCATOR_ENV = 91_268_055_040
ALLOCATOR_LIMIT = 76_000_000_000

sys.dont_write_bytecode = True
sys.path.insert(0, str(OLD / "scripts"))
from run_exp4_6_gaps import device_peaks, encode, run_forward as _base_run_forward

def run_forward(engine, encoded, layer, switch, cap, none_id, **kwargs):
    if not hasattr(engine, "attention_layers"):
        return _base_run_forward(engine, encoded, layer, switch, cap, none_id, **kwargs)
    # Hybrid attention (e.g. Qwen3.5-9B): translate attention-slot indices to physical decoder layers.
    groups, vectors, means, scale = switch
    attn_layers = engine.attention_layers
    mapped_groups = {attn_layers[slot]: cols for slot, cols in groups.items()}
    return _base_run_forward(engine, encoded, layer, (mapped_groups, vectors, means, scale), cap, none_id, **kwargs)

from common import load_frozen_manifest, load_model_stack, read_json, read_jsonl, sha256_file
from exp2_gemma_qwen_disconnect_diag import get_none_token_id
from run_h5_scene_counterfactual import SHAM_REQ, patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params

import numpy as np


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def unit(vec):
    return vec / np.linalg.norm(vec)


def fit_residuals(manifest, layer):
    """Read the formal fit split at the intervention decoder output."""
    cfg = read_json(manifest["root"] / "results/ACLResidualProbe/CONFIG.json")
    fit = cfg["qids"]["fit"]
    assert not set(fit) & set(manifest["cfg"]["holdout_qids"])
    positions = {q: i for i, q in enumerate(fit)}
    by_view = {v: np.empty((len(fit), cfg["hidden_size"]), dtype=np.float32) for v in ("T", "O", "S")}
    seen = {v: set() for v in by_view}
    for job in cfg["jobs"]:
        v = job["condition"]
        if v not in by_view:
            continue
        selected = [(i, positions[q]) for i, q in enumerate(job["qids"]) if q in positions]
        if selected:
            source, target = zip(*selected)
            assert not seen[v].intersection(target)
            by_view[v][list(target)] = np.load(job["output"], mmap_mode="r")[layer + 1, list(source)]
            seen[v].update(target)
    assert all(len(ids) == len(fit) for ids in seen.values())
    assert all(np.isfinite(x).all() for x in by_view.values())
    return by_view


def prepare(model, manifest, requests):
    gpu, layer, _, n = MODELS[model]
    old = n == 500
    cfg = manifest["cfg"]
    residuals = fit_residuals(manifest, layer)
    probe = manifest["probe_npz"]
    if model == "gemma4_12b":
        # The bridge script uses SELECTED.json for L28 and the separate L37
        # train-AUROC probe for its cross-layer diagnostic. Swap the L28 probe.
        selected = read_json(manifest["root"] / "results/ACLResidualProbe/SELECTED.json")
        assert selected["decoder_layer"] == layer and selected["completed_blocks"] == layer + 1
        probe = Path(selected["model_path"])
        assert sha256_file(probe) == selected["model_sha256"]
    else:
        assert manifest["decoder_layer"] == layer
    with np.load(probe) as p:
        weights, scale = (p[k].astype(np.float64) for k in ("weights", "scale"))
    w_raw = weights / np.where(scale < 1e-6, 1.0, scale)
    mean_diff = residuals["T"].mean(0, dtype=np.float64) - residuals["O"].mean(0, dtype=np.float64)
    if old:
        setup = read_json(ARCHIVE / f"setup_{model}.json")
        assert setup["layer"] == layer and setup["model_revision"] == cfg["revision"]
        with np.load(ARCHIVE / f"residuals_{model}.npz") as archive:
            names = ("d_md", "d_md_perp", "d_lambda10_std", "d_probe_raw", "d_probe_std")
            qids = archive["question_ids"].tolist()
            vectors = {name: archive[name] for name in names}
            rng = np.random.default_rng(42)
            for i in range(5):
                random = unit(rng.normal(size=weights.shape).astype(np.float32))
                if i < 3:
                    assert np.array_equal(random, archive[f"rand_{i}"])
                vectors[f"rand_{i}"] = random
            cached_h = {v: archive[f"h_{v}"] for v in ("T", "S")}
        assert sorted(qids) == setup["heldout_qids"]
        delta_md = setup["steer_delta_md"]
    else:
        qids = sorted(cfg["holdout_qids"])[:n]
        qids.sort(key=lambda q: (np.prod(requests[q]["image_grid_thw"]), q))
        vectors = {"d_md": unit(mean_diff), "d_probe_raw": unit(w_raw), "d_probe_std": unit(weights)}
        delta_md = float(np.linalg.norm(mean_diff))
        cached_h = None
    assert len(set(qids)) == n and set(qids) <= set(cfg["holdout_qids"])
    assert np.allclose(vectors["d_probe_raw"], unit(w_raw), atol=2e-7, rtol=2e-6)

    # Apply the sample covariance of the pooled T/O/S training rows without
    # materializing the full hidden-size square matrix.
    x = np.concatenate(list(residuals.values())).astype(np.float64)
    x -= x.mean(0)
    probe_columns = np.column_stack([vectors["d_probe_raw"], w_raw])
    cov_products = x.T @ (x @ probe_columns) / (len(x) - 1)
    cov_units = np.column_stack([unit(cov_products[:, i]) for i in range(2)])
    assert np.allclose(cov_units[:, 0], cov_units[:, 1], atol=2e-7, rtol=2e-6)
    vectors["d_cov_probe"] = cov_units[:, 0]
    vectors = {k: np.asarray(v, dtype=np.float32) for k, v in vectors.items()}
    sigma_u = {} if cached_h is None else {
        k: float((np.concatenate([cached_h["T"], cached_h["S"]]).astype(np.float64) @ v).std())
        for k, v in vectors.items()
    }
    metadata = {
        "gpu": int(gpu), "layer": layer, "model_revision": cfg["revision"],
        "delta_md": delta_md, "sigma_u_intervention": sigma_u, "probe_path": str(probe),
        "probe_sha256": sha256_file(probe), "reference_artifact_sha256": manifest["sha256"],
        "covariance_training_pairs": len(x) // 3,
        "covariance_probe_product_l2": float(np.linalg.norm(cov_products[:, 0])),
        "covariance_raw_weight_product_l2": float(np.linalg.norm(cov_products[:, 1])),
        "covariance_forms_unit_l2_difference": float(np.linalg.norm(cov_units[:, 0] - cov_units[:, 1])),
    }
    np.savez(OUT / f"directions_{model}.npz", question_ids=np.array(qids), **vectors,
             cov_times_probe_unit=cov_products[:, 0], cov_times_raw_weight=cov_products[:, 1])
    atomic_json(OUT / f"prepared_{model}.json", metadata)
    return qids, vectors, cached_h, metadata


def newer_switch(model, manifest, engine, requests):
    from safetensors import safe_open
    from common import read_jsonl
    from exp6b_gemma4_h4 import capture_wo_only

    cfg = manifest["cfg"]
    shared = sorted(manifest["shared_indices"])
    hpl = int(cfg["geometry"]["heads"])
    if model == "qwen35_9b":
        parts = SUPP / "Mechanism_Why/qwen35_n1000"
        with_parts = []
        for path in sorted(parts.glob("shard_*.npz")):
            with np.load(path) as p:
                with_parts.extend(zip(p["train_qids"].tolist(), p["wo_tr_o"], p["wo_tr_a"], strict=True))
        qids, orig, audit = zip(*sorted(with_parts, key=lambda item: item[0]), strict=True)
        orig, audit = np.stack(orig), np.stack(audit)
    else:
        qids = sorted(cfg["protocol"]["candidate_qids"])[:1200]
        images = [{"question": requests[q]["question"], "image_path": requests[q]["paths"]["T"]} for q in qids]
        panels = []
        for arm in ("M", "R"):
            print(f"{model}: capturing exact switch training panel {arm}", flush=True)
            panels.append(capture_wo_only(engine, images, cfg["prompts"][arm], shared, hpl, 32))
        orig, audit = panels
    assert list(qids) == sorted(cfg["protocol"]["candidate_qids"])[:1200]
    wanted = set(qids)
    labels = {(r["question_id"], r["arm"]): r["semantic_behavior"]
              for r in read_jsonl(manifest["root"] / "results/Native/scored.jsonl")
              if r["condition"] == "T" and r["question_id"] in wanted and r["arm"] in ("M", "R1_neutral")}
    affirm = [labels[q, "M"] == "MIRAGE" for q in qids]
    abstain = [labels[q, "R1_neutral"] == "ABSTAIN" for q in qids]
    orig, audit = orig.astype(np.float64), audit.astype(np.float64)
    diff = audit[abstain].mean(0) - orig[affirm].mean(0)
    means = (0.5 * (orig.mean(0) + audit.mean(0))).astype(np.float32)
    with safe_open(manifest["basis_path"], framework="pt") as f:
        bases = dict(zip(f.get_tensor("head_indices").tolist(), f.get_tensor("X_axes").float().numpy(), strict=True))
    vectors = []
    for i, h in enumerate(shared):
        basis = bases[h][:diff.shape[1]].astype(np.float64)
        projected = basis @ (basis.T @ diff[i])
        vectors.append(projected / (np.linalg.norm(projected) + 1e-12))
    vectors = np.stack(vectors).astype(np.float32)
    scores = [np.einsum("bkd,kd->b", a.astype(np.float32) - means, vectors) for a in (orig, audit)]
    return shared, hpl, vectors, means, float(np.concatenate(scores).std()) + 1e-12


def use_raw_gemma4_logits(engine):
    """Use raw first-token logits for the same dynamic margin as Table 27."""
    generate = engine.generate

    def generate_raw(encoded, **kwargs):
        if not kwargs.get("audit"):
            return generate(encoded, **kwargs)
        first = []

        def observe(_model, _args, output):
            if not first:
                first.append(output.logits[:, -1].float().cpu())

        hook = engine.model.register_forward_hook(observe)
        try:
            rows, heads, _, norms = generate(encoded, **kwargs)
        finally:
            hook.remove()
        return rows, heads, first[0], norms

    engine.generate = generate_raw


def run(model, batch_override, max_batches):
    import torch
    import transformers

    gpu, layer, batch, n = MODELS[model]
    old = n == 500
    manifest = load_frozen_manifest(model)
    cfg = manifest["cfg"]
    requests = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
    prepared = OUT / f"prepared_{model}.json"
    if prepared.is_file():
        metadata = read_json(prepared)
        assert metadata["layer"] == layer and metadata["model_revision"] == cfg["revision"]
        with np.load(OUT / f"directions_{model}.npz") as archive:
            qids = archive["question_ids"].tolist()
            vectors = {k: archive[k] for k in archive.files if k.startswith(("d_", "rand_"))}
    else:
        qids, vectors, _, metadata = prepare(model, manifest, requests)
    print(f"{model}: prepared L{layer}, {len(qids)} held-out pairs", flush=True)
    _, _, adapter, _ = load_model_stack(model)
    engine = adapter.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16,
                                                     cfg["decoder"]["attention_backend"])
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_LIMIT / torch.cuda.get_device_properties(0).total_memory, 0)
    if model.startswith("qwen"):
        patch_qwen_conv3d_to_linear(engine.model)

    try:
        switch_path = OUT / f"switch_{model}.npz"
        if switch_path.is_file():
            with np.load(switch_path) as saved:
                shared, v, m, scale = (saved[k] for k in ("shared", "vectors", "means", "sd"))
            shared, scale = shared.tolist(), float(scale)
            hpl = int(cfg["geometry"]["heads"])
            assert set(shared) == set(manifest["shared_indices"])
        else:
            shared, hpl, v, m, scale = (reconstruct_exact_switch_params(model, manifest) if old
                                       else newer_switch(model, manifest, engine, requests))
            switch_tmp = switch_path.with_suffix(".tmp.npz")
            np.savez(switch_tmp, shared=np.array(shared), vectors=v, means=m, sd=scale)
            switch_tmp.replace(switch_path)
        if model == "gemma4_12b":
            use_raw_gemma4_logits(engine)
        none_id = get_none_token_id(engine.tokenizer)
        groups = {}
        order = sorted(range(len(shared)), key=lambda i: shared[i] // hpl)
        for i in order:
            slot, column = divmod(shared[i], hpl)
            groups.setdefault(slot, []).append(column)
        switch = groups, torch.from_numpy(v[order]).cuda(), torch.from_numpy(m[order]).cuda(), scale
        units = {name: torch.from_numpy(vec).cuda() for name, vec in vectors.items()}
        metadata.update(shared_heads=shared, switch_sd=scale, none_id=none_id,
                        none_token=engine.tokenizer.decode([none_id]), batch=batch_override or batch,
                        interpreter=sys.executable, pytorch_version=torch.__version__,
                        transformers_version=transformers.__version__,
                        transformers_package=transformers.__file__)
        batch = batch_override or batch
        result_dir = OUT / f"batches_{model}"
        result_dir.mkdir(exist_ok=True)
        starts = list(range(0, len(qids), batch))
        for start in starts[:max_batches]:
            these = qids[start:start + batch]
            filename = result_dir / f"{start:04d}"
            rows_path = filename.with_suffix(".json")
            if rows_path.exists():
                previous = read_json(rows_path)
                if previous["question_ids"] != these:
                    raise ValueError(f"Stored batch does not match current batch size at {filename}")
                continue
            cache = engine.image_cache(max_entries=2) if hasattr(engine, "image_cache") else nullcontext()
            rows, live = {}, {}
            with cache:
                enc = {v: encode(engine, requests, these, v, cfg["prompts"]["M"]) for v in ("T", "S")}

                def measure(name, view, cap=1, **hooks):
                    result, state = run_forward(engine, enc[view], layer, switch, cap, none_id, **hooks)
                    rows[name] = [{k: row[k] for k in ("z", "none_margin", "response", "finish_reason")}
                                  for row in result]
                    return state

                for view in enc:
                    live[view] = measure(f"{view}/ORIG", view, 12 if old and view == "T" else 1,
                                         save_residual=True)
                for name, u in units.items():
                    for receiver, donor in (("T", "S"), ("S", "T")):
                        measure(f"{receiver}<-{donor}/{name}", receiver, swap=(live[donor], u))
                    for alpha in (.25, .5):
                        for sign in (-1, 1):
                            steer = u * (sign * alpha * metadata["delta_md"])
                            measure(f"fd/{name}/{alpha}/{sign}", "T", steer=steer)
                    if old:
                        sigma = metadata["sigma_u_intervention"][name]
                        for multiple in (1, 2):
                            measure(f"std/{name}/{multiple}", "T", 12, steer=u * (multiple * sigma))
            tmp_h = filename.with_suffix(".tmp.npz")
            np.savez(tmp_h, **{f"h_{v}": h.cpu().numpy() for v, h in live.items()})
            tmp_h.replace(filename.with_suffix(".npz"))
            atomic_json(rows_path, {"question_ids": these, "rows": rows})
            print(f"{model} {start + len(these)}/{n}", flush=True)
        metadata.update(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if all((result_dir / f"{start:04d}.json").is_file() for start in starts):
            atomic_json(OUT / f"setup_{model}.json", metadata)
    finally:
        engine.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--batch", type=int)
    p.add_argument("--max-batches", type=int)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    gpu = MODELS[args.model][0]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu:
        p.error(f"This model requires exactly CUDA_VISIBLE_DEVICES={gpu}")
    if args.prepare_only:
        manifest = load_frozen_manifest(args.model)
        requests = {r["question_id"]: r for r in read_jsonl(SHAM_REQ)}
        prepare(args.model, manifest, requests)
        return
    if args.model == "gemma4_12b":
        # The deployment environment's Transformers lacks Gemma4 Unified.
        # Keep the required interpreter and import the reference run's packages.
        pythonpath = os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if pythonpath[0] != str(GEMMA4_SITE):
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(GEMMA4_SITE), *filter(None, pythonpath)]))
            os.execve(sys.executable, [sys.executable, "-B", "-u", *sys.argv], env)
    cache = OUT / "cache" / f"gpu{gpu}"
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ.update(MIRAGE_MATTR_ALLOCATOR_BYTES=str(ALLOCATOR_ENV), HF_HUB_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", XDG_CACHE_HOME=str(cache),
                      TRITON_CACHE_DIR=str(cache / "triton"), CUDA_CACHE_PATH=str(cache / "cuda"),
                      TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"), TMPDIR=str(cache / "tmp"))
    # Apply the whole-device experiment limit during model loading as well.
    import torch
    set_fraction = torch.cuda.set_per_process_memory_fraction

    def clamp_fraction(fraction, device=None):
        total = torch.cuda.get_device_properties(device).total_memory
        return set_fraction(min(fraction, ALLOCATOR_LIMIT / total), device)

    torch.cuda.set_per_process_memory_fraction = clamp_fraction
    with device_peaks([int(gpu)], OUT / f"memory_{args.model}.json"):
        run(args.model, args.batch, args.max_batches)


if __name__ == "__main__":
    main()
