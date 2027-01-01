"""Full-2000 extension of the two newer models' projection swap protocol."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
EXP = BASE / "MIRAGE_ACL_v28_revisions/expB_swap_decomp"
sys.path.insert(0, str(EXP))
import run_swaps as old
sys.path.insert(0, str(OUT.parent / "MIRAGE_latex_swaps_2000"))
import numpy as np

MODELS = {"qwen35_9b": (19, 48), "gemma4_12b": (28, 32)}
DIRECTIONS = ("d_md", "d_cov_probe", "d_probe_raw", "d_probe_std")
ALPHAS = (.25, .5)
SHARDS = 2
CAP = 12
MEMORY_CAP = 76_000_000_000


def historical_comparison(rows, archived, residuals, archived_residuals):
    assert set(rows) == set(archived)
    comparison = {}
    for field in ("z", "none_margin"):
        errors = {key: np.array([a[field] - b[field]
                                 for a, b in zip(rows[key], archived[key], strict=True)])
                  for key in rows}
        delta = np.concatenate(list(errors.values()))
        comparison[field] = {
            "max_abs": float(np.abs(delta).max()),
            "mean_abs": float(np.abs(delta).mean()),
            "p95_abs": float(np.quantile(np.abs(delta), .95)),
            "native_mean_delta": {key: float(errors[key].mean()) for key in ("T/ORIG", "S/ORIG")},
        }
    comparison["response_disagreements"] = {
        key: sum(a["response"] != b["response"] for a, b in zip(rows[key], archived[key], strict=True))
        for key in rows
    }
    comparison["residuals"] = {}
    for view, residual in residuals.items():
        reference = archived_residuals[view].astype(np.float64)
        error = residual.astype(np.float64) - reference
        comparison["residuals"][view] = {
            "max_abs": float(np.abs(error).max()),
            "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(reference)),
        }
    return comparison


def runtime_receipt(adapter, cfg):
    import torch
    import transformers
    return dict(torch=str(torch.__version__), transformers=transformers.__version__,
                adapter_sha256=old.sha256_file(adapter.__file__),
                runner_sha256=old.sha256_file(old.__file__),
                attention_backend=cfg["decoder"]["attention_backend"],
                cuda=torch.version.cuda, device=torch.cuda.get_device_name(0))


def context(model):
    manifest = old.load_frozen_manifest(model)
    cfg = manifest["cfg"]
    requests = {row["question_id"]: row for row in old.read_jsonl(old.SHAM_REQ)}
    setup = old.read_json(EXP / f"setup_{model}.json")
    bank = EXP / f"directions_{model}.npz"
    switch = OUT / f"switch_{model}.npz"
    layer, size = MODELS[model]
    assert setup["layer"] == layer and setup["model_revision"] == cfg["revision"] and setup["batch"] == size
    with np.load(bank, allow_pickle=False) as source:
        cohort = source["question_ids"].tolist()
        directions = {key: source[key] for key in DIRECTIONS}
    ids = set(cfg["holdout_qids"])
    assert len(ids) == 2000 and len(cohort) == len(set(cohort)) == 300 and set(cohort) <= ids
    assert all(np.isfinite(v).all() and np.isclose(np.linalg.norm(v), 1) for v in directions.values())
    additional = sorted(ids - set(cohort), key=lambda q: (np.prod(requests[q]["image_grid_thw"]), q))
    for q in ids:
        assert all(Path(requests[q]["paths"][view]).is_file() for view in ("T", "S")), q
    batches = [panel[i:i + size] for panel in (cohort, additional) for i in range(0, len(panel), size)]
    receipt = dict(model=model, revision=cfg["revision"], layer=layer, batch_size=size, n=2000,
                   direction_sha256=old.sha256_file(bank), switch_sha256=old.sha256_file(switch),
                   historical_n=300, eps_multiples=ALPHAS, delta_md=setup["delta_md"],
                   spec_sha256=old.sha256_file(switch), response_cap=CAP)
    return manifest, requests, cohort, directions, batches, receipt


def prepare():
    for model in MODELS:
        _, _, cohort, _, batches, receipt = context(model)
        historic = sorted((EXP / f"batches_{model}").glob("*.json"))
        assert [old.read_json(path)["question_ids"] for path in historic] == batches[:len(historic)]
        assert sum(len(old.read_json(path)["question_ids"]) for path in historic) == len(cohort)
        receipt["batch_plan"] = batches
        old.atomic_json(OUT / f"design_{model}.json", receipt)
        print(model, "2000 paired inputs and historical batch order verified", flush=True)


def run(model, stage, shard, preflight, allow_gemma_historical_drift=False):
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    if model == "gemma4_12b" and sys.path[1] != str(old.GEMMA4_SITE) and str(old.GEMMA4_SITE) not in sys.path:
        raise RuntimeError("Set PYTHONPATH to the historical Gemma4 package directory")
    import torch
    manifest, requests, cohort, vectors, batches, receipt = context(model)
    cfg = manifest["cfg"]
    design = old.read_json(OUT / f"design_{model}.json")
    assert design.pop("batch_plan") == batches
    assert design == json.loads(json.dumps(receipt))
    out = OUT / stage / model
    out.mkdir(parents=True, exist_ok=True)
    cache = OUT / "cache" / f"gpu{gpu}"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(MIRAGE_MATTR_ALLOCATOR_BYTES="76000000000",
                      TRITON_CACHE_DIR=str(cache / "triton"),
                      CUDA_CACHE_PATH=str(cache / "cuda"), XDG_CACHE_HOME=str(cache))
    if preflight:
        assert stage == "native"
        selected = [0]
    else:
        assert (OUT / f"preflight_{model}.json").is_file()
        selected = list(range(shard, len(batches), SHARDS))
    sigmas = old.read_json(OUT.parent / "MIRAGE_latex_swaps_2000" / f"sigma_{model}.json")["sigma"] if stage == "behavior" else {}
    layer, size = MODELS[model]
    _, _, adapter, _ = old.load_model_stack(model)
    torch.cuda.set_per_process_memory_fraction(MEMORY_CAP / torch.cuda.get_device_properties(0).total_memory)
    provenance = dict(design=receipt["spec_sha256"], runtime=runtime_receipt(adapter, cfg))
    if not preflight:
        assert old.read_json(OUT / f"preflight_{model}.json")["provenance"] == provenance

    def complete(i):
        path = out / f"{i:04d}.json"
        if not path.is_file():
            return False
        panel = old.read_json(path)
        assert panel["question_ids"] == batches[i]
        return panel.get("provenance") == provenance and (stage == "behavior" or path.with_suffix(".npz").is_file())

    if not preflight and all(complete(i) for i in selected):
        return
    engine = adapter.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16,
                                                       cfg["decoder"]["attention_backend"])
    try:
        if model.startswith("qwen"):
            old.patch_qwen_conv3d_to_linear(engine.model)
        if model == "gemma4_12b":
            old.use_raw_gemma4_logits(engine)
        none_id = old.get_none_token_id(engine.tokenizer)
        with np.load(OUT / f"switch_{model}.npz", allow_pickle=False) as saved:
            shared, v, m, scale = (saved[k] for k in ("shared", "vectors", "means", "sd"))
        assert set(shared.tolist()) == set(manifest["shared_indices"])
        hpl = int(cfg["geometry"]["heads"])
        groups = {}
        order = sorted(range(len(shared)), key=lambda i: shared[i] // hpl)
        for i in order:
            slot, column = divmod(int(shared[i]), hpl)
            groups.setdefault(slot, []).append(column)
        switch = groups, torch.from_numpy(v[order]).cuda(), torch.from_numpy(m[order]).cuda(), float(scale)
        units = {key: torch.from_numpy(vec).cuda() for key, vec in vectors.items()}
        for i in selected:
            path = out / f"{i:04d}.json"
            if not preflight and complete(i):
                continue
            ids = batches[i]
            rows, live = {}, {}
            image_cache = engine.image_cache(max_entries=2) if hasattr(engine, "image_cache") else nullcontext()
            with image_cache:
                views = ("T", "S") if stage == "native" else ("T",)
                enc = {view: old.encode(engine, requests, ids, view, cfg["prompts"]["M"]) for view in views}

                def measure(name, view, cap=1, **hooks):
                    output, state = old.run_forward(engine, enc[view], layer, switch, cap, none_id, **hooks)
                    rows[name] = [{field: row[field] for field in ("z", "none_margin", "response", "finish_reason")}
                                  for row in output]
                    return state

                if stage == "native":
                    for view in views:
                        live[view] = measure(f"{view}/ORIG", view, save_residual=True)
                    if preflight:
                        for view in views:
                            measure(f"{view}/zero", view, steer=units["d_md"] * 0)
                            assert rows.pop(f"{view}/zero") == rows[f"{view}/ORIG"], view
                    for name, unit in units.items():
                        for receiver, donor in (("T", "S"), ("S", "T")):
                            measure(f"{receiver}<-{donor}/{name}", receiver, swap=(live[donor], unit))
                        for alpha in ALPHAS:
                            for sign in (-1, 1):
                                measure(f"fd/{name}/{alpha}/{sign}", "T",
                                        steer=unit * (sign * alpha * receipt["delta_md"]))
                else:
                    measure("T/ORIG", "T", CAP)
                    for name, unit in units.items():
                        measure(f"std/{name}/2", "T", CAP, steer=unit * (2 * sigmas[name]))
            if stage == "native":
                residuals = {f"h_{view}": live[view].cpu().numpy() for view in views}
                assert all(np.isfinite(h).all() for h in residuals.values())
                if preflight:
                    previous = EXP / f"batches_{model}" / f"{i * size:04d}.json"
                    hist = old.read_json(previous)
                    assert hist["question_ids"] == ids and set(hist["rows"]) == set(rows)
                    with np.load(previous.with_suffix(".npz"), allow_pickle=False) as archived:
                        parity = historical_comparison(rows, hist["rows"], residuals, archived)
                    old.atomic_json(OUT / "status" / f"historical_{model}_{i:04d}.json", parity)
                    print(model, "historical batch", i, parity, flush=True)
                    if preflight:
                        matched = parity["none_margin"]["max_abs"] <= 1.0
                        if not matched and not (model == "gemma4_12b" and allow_gemma_historical_drift):
                            raise RuntimeError("Archived preflight tolerance exceeded. See per-condition diagnostics.")
                        old.atomic_json(OUT / f"preflight_{model}.json",
                                        dict(qids=ids, parity=parity, gpu=gpu, archived_match=matched,
                                             exact_zero_control=True, provenance=provenance))
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, **residuals)
                tmp.replace(path.with_suffix(".npz"))
            old.atomic_json(path, dict(question_ids=ids, rows=rows, provenance=provenance))
            print(model, stage, i, len(ids), "peak reserved", torch.cuda.max_memory_reserved(), flush=True)
    finally:
        engine.close()
    old.atomic_json(OUT / f"peak_{model}_{stage}_{'pre' if preflight else shard}.json",
        dict(gpu=gpu, allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved()))


def load_panel(stage, model, batches):
    provenance = old.read_json(OUT / f"preflight_{model}.json")["provenance"]
    for i, ids in enumerate(batches):
        path = OUT / stage / model / f"{i:04d}.json"
        panel = old.read_json(path)
        assert panel["question_ids"] == ids
        assert panel["provenance"] == provenance
        yield path, ids, panel["rows"]


def sigma(only_model=None):
    for model in (only_model,) if only_model else MODELS:
        _, _, _, vectors, batches, _ = context(model)
        panels = {"T": [], "S": []}
        for path, ids, _ in load_panel("native", model, batches):
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as source:
                for view in panels:
                    assert len(source[f"h_{view}"]) == len(ids)
                    panels[view].append(source[f"h_{view}"])
        pooled = np.concatenate([*panels["T"], *panels["S"]]).astype(np.float64)
        assert len(pooled) == 4000 and np.isfinite(pooled).all()
        scores = {name: float((pooled @ vec.astype(np.float64)).std()) for name, vec in vectors.items()}
        assert min(scores.values()) > 0
        old.atomic_json(OUT / f"sigma_{model}.json", dict(n=2000, sigma=scores))
        print(model, "pooled T/S", scores, flush=True)


def analyze(gpus):
    import wave1_runtime as judge
    summary = {}
    for model in MODELS:
        _, req, _, vectors, batches, receipt = context(model)
        ids = [q for batch in batches for q in batch]
        assert len(ids) == len(set(ids)) == 2000
        rows = []
        values = {}
        h = {"T": [], "S": []}
        for path, qs, conditions in load_panel("native", model, batches):
            for cond, group in conditions.items():
                values.setdefault(cond, []).extend(group)
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
                for view in h:
                    h[view].append(f[f"h_{view}"])
        for i, qs in enumerate(batches):
            panel = old.read_json(OUT.parent / "MIRAGE_latex_swaps_2000" / "behavior" / model / f"{i:04d}.json")
            assert panel["question_ids"] == qs
            conditions = panel["rows"]
            for cond, group in conditions.items():
                for q, row in zip(qs, group, strict=True):
                    rows.append(dict(row, model_key=model, condition="T", question_id=q, condition_name=cond,
                        question=req[q]["question"], property=req[q]["property"]))
        assert len(rows) == 10000 and len({(r["question_id"], r["condition_name"]) for r in rows}) == 10000
        scored = old.read_jsonl(OUT.parent / "MIRAGE_latex_swaps_2000" / f"scored_{model}.jsonl")
        assert len(scored) == len(rows) and all(r.items() <= s.items() and s["judge_revision"] == judge.REVISION for r, s in zip(rows, scored))
        labels = {(r["question_id"], r["condition_name"]): r["semantic_behavior"] for r in scored}
        draws = np.random.default_rng(0).integers(0, 2000, (2000, 2000))
        h = {view: np.concatenate(parts).astype(np.float64) for view, parts in h.items()}

        def ci(point, boot):
            point = float(point)
            return dict(estimate=point, ci95=np.quantile(boot, [.025, .975]).tolist())

        def avg(x):
            return ci(x.mean(), x[draws].mean(axis=1))

        def array(cond, metric):
            return np.array([row[metric] for row in values[cond]], dtype=np.float64)

        def guess(cond):
            return np.array([100 * (labels[q, cond] == "MIRAGE") for q in ids], dtype=np.float64)

        baseline = guess("T/ORIG")
        result = dict(n=2000, native_mirage_pct=avg(baseline), directions={},
                      sigma=old.read_json(OUT.parent / "MIRAGE_latex_swaps_2000" / f"sigma_{model}.json")["sigma"])
        for name, vec in vectors.items():
            proj = (h["T"] - h["S"]) @ vec
            data = dict(mean_projection=avg(proj), abs_mean_projection=abs(float(proj.mean())),
                        cohen_dz=float(proj.mean() / proj.std(ddof=1)),
                        mirage_2sigma_delta_pp=avg(guess(f"std/{name}/2") - baseline), fd={}, swap={})
            for alpha in ALPHAS:
                data["fd"][str(alpha)] = {}
                for metric in ("z", "none_margin"):
                    slope = (array(f"fd/{name}/{alpha}/1", metric) -
                             array(f"fd/{name}/{alpha}/-1", metric)) / (2 * alpha * receipt["delta_md"])
                    data["fd"][str(alpha)][metric] = avg(slope)
            for receiver, donor in (("T", "S"), ("S", "T")):
                data["swap"][f"{receiver}<-{donor}"] = {}
                for metric in ("z", "none_margin"):
                    reference = array(f"{receiver}/ORIG", metric)
                    gap = array(f"{donor}/ORIG", metric) - reference
                    change = array(f"{receiver}<-{donor}/{name}", metric) - reference
                    gap_boot = gap[draws].mean(axis=1)
                    transferable = abs(gap.mean()) > 1e-12 and np.all(np.abs(gap_boot) > 1e-12)
                    data["swap"][f"{receiver}<-{donor}"][metric] = dict(delta=avg(change),
                        transfer_pct=ci(100 * change.mean() / gap.mean(),
                                       100 * change[draws].mean(axis=1) / gap_boot) if transferable else None)
            result["directions"][name] = data
        summary[model] = result
    old.atomic_json(OUT / "SWAPS_2000_SUMMARY.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "native", "sigma", "behavior", "analyze"))
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--allow-gemma-historical-drift", action="store_true")
    p.add_argument("--gpus", default="4,5,6,7")
    args = p.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "sigma":
        sigma(args.model)
    else:
        if args.stage == "analyze":
            analyze(args.gpus)
        else:
            gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
            with old.device_peaks([gpu], OUT / f"memory_{args.model}_{args.stage}_{'pre' if args.preflight else args.shard}.json"):
                run(args.model, args.stage, args.shard, args.preflight, args.allow_gemma_historical_drift)
