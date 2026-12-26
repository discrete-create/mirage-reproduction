"""ACL step 6: grouped residual probes, independent calibration, and full holdout."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
import fcntl
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

from expanded_sham_data import MANIFEST, RECEIPT
from onevision_protocol import NATIVE_CONFIG, ROOT, atomic, digest, indexed, read


STAGE = "ACLResidualProbe"
VIEWS = ("T", "O", "S")
FORMAL = Path(__file__).resolve().parents[1]
FROZEN = FORMAL / "mattr_qwen3vl_gqa_pairs_neutral_20261201/results/G1_head_output_linear_readout"
SPLIT = FORMAL / "mattr_qwen3vl_gqa_pairs_20261125/acl_todo/G1/FIT_CALIBRATION.json"
PILOT = ROOT / "results/ResidualEvidenceProbe"
L2_GRID = (.01, .001, .1)
RECALL = .80


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def write_arrays(path, **arrays):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(path)


def plan_pilot(cfg, manifest_hash, wanted):
    import numpy as np

    if cfg["model_type"] != "qwen3_vl" or not (PILOT / "COMPLETE.json").is_file():
        return [], None
    path = PILOT / "PLAN.json"
    receipt = read(PILOT / "COMPLETE.json")
    check(receipt["plan_sha256"] == digest(path), "Qwen pilot plan seal disagrees")
    pilot = read(path)
    pilot_cfg = read(pilot["config"])
    check(pilot["config_sha256"] == digest(pilot["config"]), "Qwen pilot model config seal disagrees")
    check(pilot["requests_sha256"] == manifest_hash == digest(pilot["requests"]),
          "Qwen pilot input manifest differs from expanded S")
    check(all(pilot_cfg[k] == cfg[k] for k in ("model", "revision", "geometry", "decoder", "checkpoint"))
          and pilot_cfg["prompts"]["M"] == cfg["prompts"]["M"], "Qwen pilot model/prompt differs")
    check(receipt["rows"] == 30000 and receipt["layers"] == cfg["geometry"]["layers"] + 1
          and pilot["view_order"] == list(VIEWS), "Qwen pilot shape or view order differs")
    jobs = []
    for job in pilot["jobs"]:
        members = [i for i, q in enumerate(job["qids"]) if q in wanted]
        if not members or not Path(job["output"]).is_file():
            continue
        arr = np.load(job["output"], mmap_mode="r", allow_pickle=False)
        expected = (receipt["layers"], len(job["qids"]), cfg["geometry"]["hidden_size"])
        check(arr.shape == expected and arr.dtype == np.float16, f"Invalid Qwen residual cache {job['output']}")
        jobs.append({**job, "qids": [job["qids"][i] for i in members], "rows": members,
                     "stored_qids": len(job["qids"]), "cache": "pilot"})
    return jobs, {"plan": str(path), "plan_sha256": digest(path),
                  "receipt_sha256": digest(PILOT / "COMPLETE.json")}


def prepare(folder):
    import numpy as np
    from e_jobs import batches, consistent
    from sklearn.model_selection import GroupKFold

    cfg = read(NATIVE_CONFIG)
    requests_hash = digest(MANIFEST)
    check(requests_hash == read(RECEIPT)["manifest_sha256"], "Expanded S manifest seal disagrees")
    requests = indexed(MANIFEST)
    frozen = read(FROZEN / "layer_bands_80/FIT_CONFIG.json")
    capture_file = FROZEN / "CONFIG.json"
    check(digest(SPLIT) == frozen["calibration_sha256"]
          and digest(capture_file) == frozen["capture_config_sha256"], "Archived probe split seal disagrees")
    archived = read(capture_file)["qids"]["train"]
    split = read(SPLIT)
    fit, cal = ([archived[i] for i in frozen[k]] for k in ("train_indices_for_gate", "calibration_indices"))
    test = sorted(cfg["protocol"]["holdout_qids"])
    check((len(fit), len(cal), len(test)) == (5725, 1469, 2000), "Unexpected split sizes")
    check(set(fit) == set(split["fit_qids"]) and set(cal) == set(split["calibration_qids"]),
          "Archived index-to-question mapping differs from the frozen split")
    check(set(cfg.get("holdout_qids", test)) == set(test) and len(set(fit + cal + test)) == 9194,
          "Overlapping question IDs or unexpected holdout")
    check(set(fit + cal).issubset(cfg["protocol"]["candidate_qids"]), "Fit/calibration outside training")
    check({q for q, row in requests.items() if row["split"] == "train"
           and row["sham_geometry"]["kind"] == "existing_same_size"} == set(fit + cal),
          "Fit and calibration must cover the legacy same-size S training set")
    check(all(requests[q]["split"] == "val" for q in test), "Unexpected holdout request split")

    def groups(ids):
        return [requests[q]["source_image_id"] for q in ids]

    group_fit, group_cal, group_test = map(groups, (fit, cal, test))
    check(set(group_fit) == set(split["fit_source_image_ids"])
          and set(group_cal) == set(split["calibration_source_image_ids"]), "Frozen source-image groups disagree")
    check(all(set(a).isdisjoint(b) for a, b in itertools.combinations((group_fit, group_cal, group_test), 2)),
          "Source-image split leakage")
    folds = np.full(len(fit), -1)
    sources = np.array(group_fit)
    for i, (tr, ev) in enumerate(GroupKFold(5).split(fit, groups=sources)):
        check(set(sources[tr]).isdisjoint(sources[ev]), f"Source-image leakage in fold {i}")
        folds[ev] = i
    check((folds >= 0).all(), "Incomplete grouped folds")

    wanted = set(fit + cal + test)
    jobs, pilot = plan_pilot(cfg, requests_hash, wanted)
    coverage = Counter((j["condition"], q) for j in jobs for q in j["qids"])
    for view in VIEWS:
        missing = sorted(wanted - {q for v, q in coverage if v == view})
        for job in batches({**cfg, "qids": missing}, requests, (view,), missing):
            jobs.append({**job, "output": str(folder / "capture" / f"{job['id']}.npy"), "cache": "new"})
    check(Counter((j["condition"], q) for j in jobs for q in j["qids"])
          == Counter(itertools.product(VIEWS, wanted)), "Residual capture schedule is incomplete or duplicated")
    artifacts = (Path(__file__).resolve(), NATIVE_CONFIG, MANIFEST, RECEIPT, SPLIT, capture_file,
                 FROZEN / "layer_bands_80/FIT_CONFIG.json")
    plan = {
        "stage": STAGE, "model": cfg["model"], "revision": cfg["revision"], "native_config": str(NATIVE_CONFIG),
        "sources_sha256": {str(path): digest(path) for path in artifacts}, "jobs": jobs, "pilot": pilot,
        "requests": str(MANIFEST), "qids": {"fit": fit, "calibration": cal, "test": test},
        "fold_ids": folds.tolist(), "sources": {"fit": group_fit, "calibration": group_cal, "test": group_test},
        "sham_geometry": {q: requests[q]["sham_geometry"]["kind"] for q in fit + cal + test},
        "view_order": list(VIEWS), "positive": "T", "recall": RECALL,
        "positions": cfg["geometry"]["layers"] + 1, "hidden_size": cfg["geometry"]["hidden_size"],
        "feature": "entire residual at last valid native M prefill token; block input 0, then every block output",
        "capture_dtype": "float32" if cfg["model_type"] == "gemma3" else "float16", "l2_grid": list(L2_GRID), "negative_weights": frozen["negative_weights"],
        "objective": "weighted mean BCE plus L2/2 times squared coefficient norm; unpenalized intercept",
        "weight_rule": "equal total positive and negative weights; O:S ratio chosen on fitting folds",
        "solver": {"max_iter": 120, "tolerance_grad": 2e-6, "tolerance_change": 1e-8},
        "selection": "maximum mean grouped validation AUROC; exact ties prefer earlier grid/decoder position",
    }
    consistent(folder / "CONFIG.json", plan)
    return plan


def capture(engine, cfg, requests, view, ids):
    import numpy as np
    import torch
    from e_jobs import PACK, _core

    encoded = None
    try:
        with torch.inference_mode(), ExitStack() as stack:
            encoded = engine.encode(_core.inputs_for(requests, ids, view), cfg["prompts"]["M"], PACK[view])
            mask = encoded["attention_mask"]
            positions = torch.arange(mask.shape[1], device=mask.device)
            last = torch.where(mask.bool(), positions, -1).amax(dim=1)
            check(bool((last >= 0).all()), "Prompt without an effective token")
            batch = torch.arange(len(ids), device=mask.device)
            states = [None] * (len(engine.layers) + 1)

            storage_dtype = torch.float32 if cfg["model_type"] == "gemma3" else torch.float16

            def store(slot, state):
                check(states[slot] is None, f"Decoder block hook fired more than once: {slot}")
                states[slot] = state[batch.to(state.device), last.to(state.device), :].to(storage_dtype)

            def before(_module, args, kwargs):
                store(0, args[0] if args else kwargs["hidden_states"])

            def observe(slot):
                def after(_module, _args, output):
                    store(slot, output[0] if isinstance(output, (tuple, list)) else output)
                return after

            stack.callback(engine.layers[0].register_forward_pre_hook(before, with_kwargs=True).remove)
            for slot, layer in enumerate(engine.layers, 1):
                stack.callback(layer.register_forward_hook(observe(slot)).remove)
            engine.prefill_logits(encoded)
            check(all(state is not None for state in states), "Missing decoder residual state")
            result = torch.stack(states).cpu().numpy()
        check(result.shape == (cfg["geometry"]["layers"] + 1, len(ids), cfg["geometry"]["hidden_size"]),
              f"Unexpected residual tensor shape {result.shape}")
        check(np.isfinite(result).all(), f"Non-finite residual in {storage_dtype}: {view}/{ids[0]}")
        return result
    except torch.cuda.OutOfMemoryError:
        if len(ids) < 2:
            raise
    del encoded
    torch.cuda.empty_cache()
    middle = len(ids) // 2
    return np.concatenate([capture(engine, cfg, requests, view, part)
                           for part in (ids[:middle], ids[middle:])], axis=1)


def open_capture(plan, job):
    import numpy as np

    arr = np.load(job["output"], mmap_mode="r", allow_pickle=False)
    expected = (plan["positions"], job.get("stored_qids", len(job["qids"])), plan["hidden_size"])
    check(arr.dtype == np.dtype(plan["capture_dtype"]) and arr.shape == expected,
          f"Bad residual cache {job['output']}")
    return arr


def read_layer(plan, layer, ids):
    import numpy as np

    index = {q: i for i, q in enumerate(ids)}
    matrix = np.empty((len(ids), len(VIEWS), plan["hidden_size"]), dtype=np.float32)
    seen = 0
    for job in plan["jobs"]:
        target = [(i, index[q]) for i, q in enumerate(job["qids"]) if q in index]
        if target:
            source, dest = zip(*target)
            if "rows" in job:
                source = [job["rows"][i] for i in source]
            matrix[list(dest), VIEWS.index(job["condition"])] = open_capture(plan, job)[layer, list(source)]
            seen += len(dest)
    check(seen == len(ids) * len(VIEWS) and np.isfinite(matrix).all(), "Incomplete or non-finite probe matrix")
    return matrix


def auc(scores, views=VIEWS):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    selected = scores[:, [VIEWS.index(view) for view in views]]
    labels = np.broadcast_to([view == "T" for view in views], selected.shape)
    return float(roc_auc_score(labels.ravel(), selected.ravel()))


def feature_indices(qix):
    import numpy as np

    return (np.asarray(qix)[:, None] * len(VIEWS) + np.arange(len(VIEWS))).ravel()


def standardized(x, train_q, eval_q):
    train = x[feature_indices(train_q)]
    ev = x[feature_indices(eval_q)]
    mean = train.mean(0)
    scale = train.std(0, unbiased=False).clamp_min(1e-6)
    return (train - mean) / scale, (ev - mean) / scale, mean, scale


def solve(train, ev, l2, negative, settings):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits

    y = train.new_tensor([1., 0., 0.]).repeat(len(train) // len(VIEWS))
    frac_o = negative[0] / sum(negative)
    weights = train.new_tensor([1.5, 1.5 * frac_o, 1.5 * (1 - frac_o)]).repeat(len(y) // len(VIEWS))
    params = train.new_zeros(train.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([params], line_search_fn="strong_wolfe", history_size=20, **settings)

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = (weights * binary_cross_entropy_with_logits(
            train @ params[:-1] + params[-1], y, reduction="none")).mean()
        loss = loss + l2 / 2 * params[:-1].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    objective = float(closure().detach())
    gradient = float(params.grad.abs().max())
    with torch.no_grad():
        score_train = (train @ params[:-1] + params[-1]).cpu().numpy().reshape(-1, len(VIEWS))
        score_eval = (ev @ params[:-1] + params[-1]).cpu().numpy().reshape(-1, len(VIEWS))
    status = {"objective": objective, "max_gradient": gradient, "iterations": opt.state[params]["n_iter"]}
    return score_train, score_eval, params.detach().cpu().numpy(), status


def set_precision(device, threads=1):
    import torch

    torch.set_num_threads(threads)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True


def fit_layer(folder, plan, layer, device):
    import numpy as np
    import torch

    out = folder / "models" / f"{layer:02d}"
    ids = plan["qids"]
    n = len(ids["fit"])
    arr = read_layer(plan, layer, ids["fit"] + ids["test"])
    x = torch.from_numpy(arr.reshape(-1, plan["hidden_size"])).to(device)
    grid = list(itertools.product(plan["l2_grid"], plan["negative_weights"]))
    folds = np.asarray(plan["fold_ids"])
    oof = np.empty((len(grid), n, len(VIEWS)), np.float32)
    metrics = [[] for _ in grid]
    for i in range(5):
        ev = np.flatnonzero(folds == i)
        train, valid, _, _ = standardized(x, np.flatnonzero(folds != i), ev)
        for j, (l2, weight) in enumerate(grid):
            a, b, _, stat = solve(train, valid, l2, weight, plan["solver"])
            oof[j, ev] = b
            metrics[j].append({"fold": i, "train_auc": auc(a), "validation_auc": auc(b), **stat})
        del train, valid
    tuning = [
        {"l2": l2, "negative_weights": weight, "folds": result,
         "cv_auc": float(np.mean([f["validation_auc"] for f in result]))}
        for (l2, weight), result in zip(grid, metrics, strict=True)
    ]
    winner = max(range(len(tuning)), key=lambda i: tuning[i]["cv_auc"])
    l2, weight = grid[winner]
    train, test, mean, scale = standardized(x, np.arange(n), np.arange(n, len(arr)))
    a, b, params, stat = solve(train, test, l2, weight, plan["solver"])
    same = np.array([plan["sham_geometry"][q] == "existing_same_size" for q in ids["test"]])
    result = {
        "completed_blocks": layer, "decoder_layer": layer - 1 if layer else None,
        "l2": l2, "negative_weights": weight, "cv_auc": tuning[winner]["cv_auc"],
        "cv_train_auc": float(np.mean([f["train_auc"] for f in metrics[winner]])),
        "folds": metrics[winner], "grid": tuning, "train_auc": auc(a), "test_auc": auc(b),
        "test_T_O": auc(b, ("T", "O")), "test_T_S": auc(b, ("T", "S")),
        "test_same_size_auc": auc(b[same]), "test_same_size_T_S": auc(b[same], ("T", "S")),
        "same_size_questions": int(same.sum()), "refit_status": stat, "fit_device": device,
    }
    write_arrays(out.with_suffix(".npz"), mean=mean.cpu().numpy(), scale=scale.cpu().numpy(), weights=params[:-1],
                 bias=params[-1], fit_scores=a, oof_scores=oof[winner], test_scores=b)
    atomic(out.with_suffix(".json"), result)
    print(f"Block {layer:02d} CV AUROC {result['cv_auc']:.5f}", flush=True)


def gpu_worker(folder, work, gpu):
    import numpy as np
    import torch

    config = folder / "CONFIG.json"
    plan = read(config)
    manifest = read(work)
    check(manifest["config_sha256"] == digest(config), "GPU work manifest config seal disagrees")
    set_precision("cuda" if manifest["phase"] == "fit" else "cpu")
    torch.cuda.set_device(0)
    limit = int(os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"])
    torch.cuda.set_per_process_memory_fraction(min(1, limit / torch.cuda.get_device_properties(0).total_memory))
    if manifest["phase"] == "fit":
        for job in manifest["work"][gpu]:
            fit_layer(folder, plan, job["layer"], "cuda")
        return
    from adapter import OneVisionAdapter

    cfg = read(plan["native_config"])
    requests = indexed(plan["requests"])
    engine = OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16,
                                              cfg["decoder"]["attention_backend"])
    try:
        check(len(engine.layers) + 1 == plan["positions"], "Loaded decoder geometry differs from the probe plan")
        for job in manifest["work"][gpu]:
            values = capture(engine, cfg, requests, job["condition"], job["qids"])
            path = Path(job["output"])
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.save(stream, values, allow_pickle=False)
            temp.replace(path)
            print(f"{job['id']}: {len(job['qids'])}", flush=True)
    finally:
        engine.close()


def dispatch(folder, plan, phase, jobs, devices):
    if not jobs:
        return
    from gpu_shared import available_inventory
    import gpu_supervisor

    admitted = available_inventory()
    pools = {gpu: [] for gpu in devices if int(gpu) in admitted}
    check(pools, f"No requested H20 has headroom for {phase}")
    weights = dict.fromkeys(pools, 0)
    for job in sorted(jobs, key=lambda j: -j["weight"]):
        gpu = min(weights, key=weights.get)
        pools[gpu].append(job)
        weights[gpu] += job["weight"]
    tag = str(time.time_ns())
    work = folder / "jobs" / f"{phase}_{tag}.json"
    atomic(work, {"phase": phase, "config_sha256": digest(folder / "CONFIG.json"), "work": pools})
    gpu_supervisor.HERE = folder
    args = {gpu: [str(Path(__file__).resolve()), "worker", "--output", str(folder),
                  "--work", str(work), "--gpu", gpu] for gpu, tasks in pools.items() if tasks}
    return gpu_supervisor.supervise(
        phase, list(args), tag, args,
        lambda: {"pending": sum(not Path(job["output"]).is_file() for job in jobs)}, model_path=plan["model"])


def cpu_fit(folder, plan, layers, workers, threads):
    if not layers:
        return
    if workers == 1:
        set_precision("cpu", threads)
        for layer in layers:
            fit_layer(folder, plan, layer, "cpu")
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=set_precision, initargs=("cpu", threads)) as pool:
        tasks = [pool.submit(fit_layer, folder, plan, layer, "cpu") for layer in layers]
        for task in tasks:
            task.result()


def select_threshold(calibration, recall):
    import numpy as np

    t = np.sort(np.asarray(calibration[:, 0], dtype=np.float32))
    check(len(t) and np.isfinite(t).all(), "Invalid calibration T scores")
    boundary = t[len(t) - math.ceil(recall * len(t))]
    # Freeze a float32 threshold below the boundary to preserve strict > in inference.
    return float(np.nextafter(boundary, np.float32(-np.inf)))


def gate_metrics(scores, threshold):
    from numpy import sum as count

    triggered = scores > threshold
    return {
        "questions": len(scores), "triggered": {v: int(count(triggered[:, i])) for i, v in enumerate(VIEWS)},
        "T_recall": float(triggered[:, 0].mean()), "O_false_trigger_rate": float(triggered[:, 1].mean()),
        "S_false_trigger_rate": float(triggered[:, 2].mean()), "AUROC": auc(scores),
        "T_vs_O_AUROC": auc(scores, ("T", "O")), "T_vs_S_AUROC": auc(scores, ("T", "S")),
    }


def write_csv(path, names, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, names)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def score_rows(folder, plan, selected, calibration):
    import numpy as np

    for layer in range(plan["positions"]):
        with np.load(folder / "models" / f"{layer:02d}.npz", allow_pickle=False) as model:
            scores = {"fit": model["fit_scores"], "test": model["test_scores"]}
            oof = model["oof_scores"]
        if layer == selected:
            scores["calibration"] = calibration
        for split, matrix in scores.items():
            for i, q in enumerate(plan["qids"][split]):
                for j, view in enumerate(VIEWS):
                    yield {"completed_blocks": layer, "decoder_layer": layer - 1 if layer else None,
                           "split": split, "fold": plan["fold_ids"][i] if split == "fit" else None,
                           "question_id": q, "source_image_id": plan["sources"][split][i],
                           "sham_geometry": plan["sham_geometry"][q], "view": view, "label_T": int(view == "T"),
                           "refit_logit": float(matrix[i, j]),
                           "out_of_fold_logit": float(oof[i, j]) if split == "fit" else None}


def report(folder, plan):
    import numpy as np
    from threadpoolctl import threadpool_limits

    model_files = [folder / "models" / f"{i:02d}" for i in range(plan["positions"])]
    rows = [read(path.with_suffix(".json")) for path in model_files]
    selected = max(rows, key=lambda row: row["cv_auc"])
    layer = selected["completed_blocks"]
    model_path = model_files[layer].with_suffix(".npz")
    with np.load(model_path, allow_pickle=False) as model, threadpool_limits(limits=1):
        mean, scale, weights, bias = (model[k] for k in ("mean", "scale", "weights", "bias"))
        cal = read_layer(plan, layer, plan["qids"]["calibration"])
        cal = ((cal - mean) / scale) @ weights + bias
        test = model["test_scores"]
    threshold = select_threshold(cal, plan["recall"])
    same = np.array([plan["sham_geometry"][q] == "existing_same_size" for q in plan["qids"]["test"]])
    selected_path = folder / "SELECTED.json"
    chosen = {
        "completed_blocks": layer, "decoder_layer": selected["decoder_layer"],
        "l2": selected["l2"], "negative_weights": selected["negative_weights"], "cv_auc": selected["cv_auc"],
        "model_path": str(model_path), "model_sha256": digest(model_path), "threshold": threshold,
        "target_T_recall": plan["recall"], "threshold_rule": "T positive; hard trigger iff logit > threshold",
        "calibration": gate_metrics(cal, threshold), "test": gate_metrics(test, threshold),
        "test_same_size": gate_metrics(test[same], threshold),
    }
    atomic(selected_path, chosen)
    summary = folder / "SUMMARY.json"
    atomic(summary, {"selected": chosen, "layers": rows,
                     "counts": {split: len(ids) for split, ids in plan["qids"].items()},
                     "pilot_reused_rows": sum(len(j["qids"]) for j in plan["jobs"] if j["cache"] == "pilot")})
    table = folder / "LAYER_AUROC.csv"
    key = ("completed_blocks", "decoder_layer", "l2", "negative_weights", "cv_train_auc", "cv_auc", "train_auc",
           "test_auc", "test_T_O", "test_T_S", "test_same_size_auc", "test_same_size_T_S", "same_size_questions")
    fields = [f"fold_{fold}_{metric}" for fold in range(5) for metric in ("train_auc", "validation_auc")]
    write_csv(table, key + tuple(fields), (
        {**{k: row[k] for k in key}, **{
            f"fold_{item['fold']}_{metric}": item[metric]
            for item in row["folds"] for metric in ("train_auc", "validation_auc")}}
        for row in rows))
    scores = folder / "QUESTION_SCORES.csv"
    columns = ("completed_blocks", "decoder_layer", "split", "fold", "question_id", "source_image_id",
               "sham_geometry", "view", "label_T", "refit_logit", "out_of_fold_logit")
    write_csv(scores, columns, score_rows(folder, plan, layer, cal))
    artifacts = [selected_path, summary, table, scores]
    artifacts.extend(path.with_suffix(suffix) for path in model_files for suffix in (".npz", ".json"))
    atomic(folder / "COMPLETE.json", {
        "state": "complete", "stage": STAGE, "config_sha256": digest(folder / "CONFIG.json"),
        "artifacts_sha256": {str(path): digest(path) for path in artifacts},
        "positions": len(rows), "selected_completed_blocks": layer,
        "capture_rows": sum(len(j["qids"]) for j in plan["jobs"]),
    })


def run(args):
    from full_workers import configured_devices, physical_devices

    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare(folder)
        reused = sum(len(j["qids"]) for j in plan["jobs"] if j["cache"] == "pilot")
        missing = [j for j in plan["jobs"] if not Path(j["output"]).is_file()]
        print(json.dumps({"stage": STAGE, "plan": str(folder / "CONFIG.json"), "pilot_reused_rows": reused,
                          "missing_capture_rows": sum(len(j["qids"]) for j in missing),
                          "positions": plan["positions"]}), flush=True)
        if args.action == "plan":
            return
        devices = physical_devices(args.gpus) if args.gpus else configured_devices()
        check(set(devices).issubset(configured_devices()), f"GPU selection {devices} exceeds admitted cards")
        devices = tuple(map(str, devices))
        if args.action in ("run", "capture"):
            dispatch(folder, plan, "capture", missing, devices)
        for job in plan["jobs"]:
            open_capture(plan, job)
        if args.action == "capture":
            return
        layers = [layer for layer in range(plan["positions"])
                  if not all((folder / "models" / f"{layer:02d}{suffix}").is_file()
                             for suffix in (".json", ".npz"))]
        if args.fit_device == "cpu":
            cpu_fit(folder, plan, layers, args.fit_workers, args.fit_threads)
        else:
            jobs = [{"layer": layer, "weight": 1, "output": str(folder / "models" / f"{layer:02d}.json")}
                    for layer in layers]
            dispatch(folder, plan, "fit", jobs, devices)
        report(folder, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "capture", "fit", "worker"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / STAGE)
    parser.add_argument("--gpus")
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--fit-workers", type=int, default=1)
    parser.add_argument("--fit-threads", type=int, default=1)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    if args.action == "worker":
        gpu_worker(args.output, args.work, args.gpu)
    else:
        check(min(args.fit_workers, args.fit_threads) > 0, "CPU fit workers and threads must be positive")
        run(args)
