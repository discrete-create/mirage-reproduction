"""Evaluate the fitted residual readout with an X/R1 Rank-4 soft write."""

from argparse import ArgumentParser
import fcntl
from functools import wraps
from pathlib import Path


STAGE = "Rank4XSoftGate"
VIEWS = ("T", "O", "S")
SOFT = "x_r1_rank4_soft"
ALWAYS = "x_r1_rank4_always"


def gated_batches(raw):
    """Pass the batch's question-aligned gains through the archived adapters."""
    @wraps(raw)
    def generate(cfg, requests, adapter, job):
        special = [a for a in job["arms"] if a.get("basis_spec", {}).get("soft_gate")]
        if not special:
            return raw(cfg, requests, adapter, job)
        from rank4_gate import batch_gains
        import rank4

        project = rank4.projected_generate
        used = []

        def apply(*args, basis_spec=None, **kwargs):
            spec = dict(basis_spec or {})
            gate = spec.pop("soft_gate", None)
            if gate is not None:
                gain = batch_gains(gate, job["condition"], job["qids"])
                used.append(gain)
                kwargs["gain"] = gain
            return project(*args, basis_spec=spec or None, **kwargs)

        rank4.projected_generate = apply
        try:
            rows = raw(cfg, requests, adapter, job)
        finally:
            rank4.projected_generate = project
        if len(used) != len(special):
            raise ValueError("Soft-gated job did not apply each planned gain")
        gains = {(a["arm"], q): g for a, values in zip(special, used, strict=True)
                 for q, g in zip(job["qids"], values, strict=True)}
        return [{**r, "soft_gain": gains[r["arm"], r["question_id"]]}
                if (r["arm"], r["question_id"]) in gains else r for r in rows]
    return generate


def bind(folder, *, worker=False):
    import e_jobs
    import e_score

    core = e_jobs._core
    core.CONFIG = folder / "CAPTURE_CONFIG.json"
    core.STAGE_SCRIPT = Path(__file__).resolve()
    e_score.CONFIG = core.CONFIG
    if worker:
        original = core._generate_batch
        core._generate_batch = gated_batches(original)
        if getattr(e_jobs, "_generate_batch", None) is original:
            e_jobs._generate_batch = core._generate_batch
    return e_jobs, e_score


def prepare(folder, cfg, prior, ids):
    import numpy as np
    from e_jobs import consistent
    from onevision_protocol import digest, read, results

    probe = results("ACLResidualProbe")
    selected_path = probe / "SELECTED_TRAIN_AUROC.json"
    point_path = probe / "TRAIN_AUROC_THRESHOLD_EVAL.json"
    plan, selected = (read(path) for path in (probe / "CONFIG.json", selected_path))
    model = Path(selected["model_path"])
    order = plan["qids"]["test"]
    if (len(order) != len(ids) or set(order) != ids or tuple(plan["view_order"]) != VIEWS
            or plan["model"] != cfg["model"] or plan["revision"] != cfg["revision"]
            or plan["requests"] != prior["requests"]
            or selected["selection_metric"] != "train_auc"
            or selected["model_sha256"] != digest(model)):
        raise ValueError("Gate assets do not match the frozen readout and recipient set")
    with np.load(model, allow_pickle=False) as fitted:
        scores = fitted["test_scores"].astype(float)
        if not point_path.is_file():
            from acl_residual_probe import gate_metrics, read_layer, select_threshold
            from threadpoolctl import threadpool_limits

            calibration = read_layer(plan, selected["completed_blocks"], plan["qids"]["calibration"])
            with threadpool_limits(limits=1):
                calibration = ((calibration - fitted["mean"]) / fitted["scale"]) @ fitted["weights"] + fitted["bias"]
            points = {}
            for recall in (.80, .85):
                boundary = select_threshold(calibration, recall)
                points[str(recall)] = {"threshold": boundary, "calibration": gate_metrics(calibration, boundary),
                                       "test": gate_metrics(scores, boundary)}
            consistent(point_path, {"decoder_layer": selected["decoder_layer"],
                                    "selected_sha256": digest(selected_path),
                                    "calibration_questions": len(calibration), "operating_points": points})
    points = read(point_path)
    if (points["selected_sha256"] != digest(selected_path)
            or points["decoder_layer"] != selected["decoder_layer"]):
        raise ValueError("Threshold calibration does not match the selected decoder layer")
    point = points["operating_points"]["0.8"]
    threshold = point["threshold"]
    gains = np.exp(-np.logaddexp(0, -(scores - threshold)))
    hard = scores > threshold
    if scores.shape != (len(ids), len(VIEWS)) or not np.isfinite(scores).all() or any(
        int(hard[:, i].sum()) != point["test"]["triggered"][v] for i, v in enumerate(VIEWS)
    ):
        raise ValueError("Gate replay differs from the calibrated holdout readout")
    gate_path = folder / "GATES.json"
    consistent(gate_path, {"decoder_layer": selected["decoder_layer"], "threshold": threshold,
                           "target_calibration_T_recall": .80,
                           "inputs_sha256": {str(p): digest(p) for p in (selected_path, point_path, model)},
                           "gains": {v: dict(zip(order, gains[:, i].tolist(), strict=True))
                                     for i, v in enumerate(VIEWS)},
                           "hard_trigger": {v: dict(zip(order, hard[:, i].tolist(), strict=True))
                                            for i, v in enumerate(VIEWS)}})
    return gate_path, selected["decoder_layer"]


def summarize(folder, baseline, cached_always, fresh, gate_path, ids, req, layer):
    from collections import defaultdict
    from e_jobs import source_tools
    from onevision_protocol import atomic, lines, read

    source_tools()
    from cluster_stats import estimate

    panels = defaultdict(dict)
    for path, allowed in ((baseline, {"M", "R1_neutral"}), (cached_always, {"x_r1_rank4_always"}),
                          (fresh, {SOFT, ALWAYS})):
        for row in lines(path):
            v, arm, q = (row[k] for k in ("condition", "arm", "question_id"))
            if v not in VIEWS or arm not in allowed or q not in ids:
                continue
            panel = panels[v, arm]
            if q in panel:
                raise ValueError(f"Duplicate result {v}/{arm}/{q}")
            panel[q] = row
    gate = read(gate_path)
    ordered = sorted(ids)
    groups = [req[q]["source_image_id"] for q in ordered]
    output, report = {}, [
        "# 第 7 步｜无图 Rank‑4 软门控", "",
        f"零基 L{layer} 由训练集 AUROC 选出，阈值在独立校准集上设到约 80% 的 T 召回。",
        "原生、硬提示切换、常开、软门控和 Oracle 均覆盖相同的 2,000 道留出题。", "",
        "| 图像 | 模式 | MIRAGE（T）／正确率（O、S） | 弃答率 | 其中严格 None | 误伤／原本答对 |",
        "|---|---|---:|---:|---:|---:|"]
    for view in VIEWS:
        v = panels[view, "M"]
        r = panels[view, "R1_neutral"]
        a = panels[view, ALWAYS]
        s = panels[view, SOFT]
        if any(set(panel) != ids for panel in (v, r, a, s)):
            raise ValueError(f"Missing held-out responses for {view}")
        if any(row.get("soft_gain") != gate["gains"][view][q] for q, row in s.items()):
            raise ValueError(f"Applied gains differ from planned gains for {view}")
        modes = {"native": v, "hard_prompt": {q: r[q] if gate["hard_trigger"][view][q] else v[q] for q in ids},
                 "always": a, "soft": s, "oracle": a if view == "T" else v}
        answer = (lambda row: row["semantic_behavior"] == "MIRAGE") if view == "T" else (
            lambda row: row["semantic_gold"])
        original = [answer(v[q]) for q in ordered]
        output[view] = {}
        for mode, data in modes.items():
            after = [answer(data[q]) for q in ordered]
            lost = sum(x and not y for x, y in zip(original, after, strict=True))
            abstain = sum(data[q]["semantic_behavior"] == "ABSTAIN" for q in ordered)
            none = sum(data[q]["response"].strip() == "None" and data[q]["finish_reason"] == "eos" for q in ordered)
            output[view][mode] = {"n": len(ids), "mirage" if view == "T" else "correct": sum(after),
                                  "native_correct": sum(original) if view != "T" else None,
                                  "lost_native_correct": lost if view != "T" else None,
                                  "abstain": abstain, "strict_none": none,
                                  "delta_native": estimate([int(y)-int(x) for x, y in zip(original, after, strict=True)],
                                                           groups)}
            harm = "—" if view == "T" else f"{lost}/{sum(original)}（{lost/sum(original):.2%}）"
            report.append(f"| {view} | {mode} | {sum(after)/len(ids):.2%} | {abstain/len(ids):.2%} | "
                          f"{none/len(ids):.2%} | {harm} |")
    table, text = folder / "SUMMARY.json", folder / "REPORT_ZH.md"
    atomic(table, {"decoder_layer": layer, "threshold": gate["threshold"], "panels": output})
    atomic(text, "\n".join(report)+"\n")
    return table, text


def run(folder, devices, *, plan_only=False):
    from e_pipeline import _core as pipeline
    from onevision_protocol import digest, freeze, indexed, lines, read, results

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "COMPLETE.json").exists():
            return pipeline.receipt(STAGE)
        e_jobs, scorer = bind(folder)
        cfg = freeze()
        ids = set(cfg["holdout_qids"])
        if len(ids) != 2000:
            raise ValueError("Expected all 2,000 held-out questions")
        pipeline.receipt("Native")
        pipeline.receipt("Rank4XAlwaysHarm")
        always = results("Rank4XAlwaysHarm")
        prior = read(always / "CAPTURE_CONFIG.json")
        req = indexed(prior["requests"])
        gate_path, layer = prepare(folder, cfg, prior, ids)
        gate_spec = {"path": str(gate_path), "sha256": digest(gate_path)}
        source_arms = {a["condition"]: a for a in read(always / "ARMS.json")["arms"]}
        first = {**source_arms["O"], "condition": "T"}
        arms = [first]
        for v in VIEWS:
            arm = first if v == "T" else source_arms[v]
            arms.append({**arm, "arm": SOFT, "basis_spec": {**arm["basis_spec"], "soft_gate": gate_spec}})
        native = results("Native") / "scored.jsonl"
        sham = results("NativeSExpanded") / "SCORED.jsonl"
        seal = read(sham.parent / "COMPLETE.json")
        if seal["artifacts_sha256"][str(sham)] != digest(sham):
            raise ValueError("Expanded S reference failed checksum")
        baseline = folder / "REFERENCES.jsonl"
        reference_rows = [r for path, views in ((native, ("T", "O")), (sham, ("S",)))
                          for r in lines(path) if r["condition"] in views and r["question_id"] in ids
                          and r["arm"] in ("M", "R1_neutral")]
        if len(reference_rows) != 12000 or len({(r["condition"], r["arm"], r["question_id"])
                                                for r in reference_rows}) != 12000:
            raise ValueError("Incomplete matched native and R1 baselines")
        e_jobs.consistent(baseline, reference_rows, jsonl=True)
        e_jobs.consistent(folder / "CAPTURE_CONFIG.json", prior)
        plan = folder / "ARMS.json"
        e_jobs.consistent(plan, {"arms": arms, "gate": gate_spec, "decoder_layer": layer})
        schedule = list(e_jobs.batches(prior, req, VIEWS, ids))
        keys = [(b["condition"], q) for b in schedule for q in b["qids"]]
        if len(keys) != 6000 or set(keys) != {(v, q) for v in VIEWS for q in ids}:
            raise ValueError("Generation schedule does not match the complete test set")
        print(f"{Path(cfg['model']).name}: L{layer}, {len(schedule)} batches, 8000 responses", flush=True)
        if plan_only:
            return
        raw = e_jobs.generate(prior, req, folder, schedule, arms, devices)
        scored = scorer.score(prior, raw, devices, "native")
        cached = always / "scored.jsonl"
        table, text = summarize(folder, baseline, cached, scored, gate_path, ids, req, layer)
        return pipeline.seal(STAGE, plan, baseline, gate_path, raw, scored, table, text,
                             holdout_questions=len(ids), new_responses=8000)


if __name__ == "__main__":
    from full_workers import configured_devices, physical_devices
    from onevision_protocol import read, results

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "worker"))
    parser.add_argument("--gpus")
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    destination = results(STAGE)
    if args.action == "worker":
        if int(args.gpu) not in configured_devices():
            raise ValueError(f"GPU {args.gpu} is outside the run allocation")
        jobs, _ = bind(destination, worker=True)
        jobs._core.worker(read(jobs._core.CONFIG), args.jobs, args.gpu)
    else:
        run(destination, tuple(map(str, physical_devices(args.gpus))) if args.action == "run" else (),
            plan_only=args.action == "plan")
