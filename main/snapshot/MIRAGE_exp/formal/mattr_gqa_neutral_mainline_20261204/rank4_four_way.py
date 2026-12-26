"""Run donor-specific, separately fitted Rank-4 transfers on T and X."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import fcntl
from pathlib import Path

from e5_cross_donors import head_rosters


STAGE = "Rank4FourWay"
ARROWS = (("T", "T"), ("X", "T"), ("X", "X"), ("T", "X"))


def run(devices, *, plan_only=False, t_to_x_only=False):
    import numpy as np
    from safetensors.numpy import load_file

    from e_controls import patch_arm
    from e_jobs import batches, consistent, source_tools
    from e_pipeline import _core as pipeline
    from onevision_protocol import atomic, digest, freeze, indexed, lines, read, results

    arrows = (("T", "X"),) if t_to_x_only else ARROWS
    stage = "Rank4TtoX" if t_to_x_only else STAGE
    conditions = tuple(dict.fromkeys(receiver for _, receiver in arrows))
    folder = results(stage)
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "COMPLETE.json").exists():
            return pipeline.receipt(stage)
        cfg = freeze()
        ids = set(cfg["holdout_qids"])
        train = set(cfg["protocol"]["candidate_qids"])
        if len(ids) != 2000 or len(train) != 8000 or ids.intersection(train):
            raise ValueError("Expected disjoint 8,000 training and 2,000 holdout questions")
        pipeline.receipt("Rank4ModalityAlignment")
        basis_dir = results("Rank4ModalityAlignment")
        basis = basis_dir / "BASES.safetensors"
        info = read(basis_dir / "SUMMARY.json")
        if (info["questions_per_modality"], info["rank"], info["head_dim"]) != (
            len(train), 4, cfg["geometry"]["head_dim"]
        ):
            raise ValueError("Expected independently fitted T and X rank-four bases")
        if any(digest(p) != sha for p, sha in info["inputs_sha256"].items()):
            raise ValueError("Frozen rank-four fit inputs changed")
        geometry = load_file(basis)
        raw_rosters = head_rosters(cfg, pipeline)
        rosters = {"T": raw_rosters["image_top32"], "X": raw_rosters["text_top32"]}
        axis_heads = geometry["head_indices"].tolist()
        for donor in ("T", "X"):
            axes = geometry[f"{donor}_axes"]
            if (not set(rosters[donor]).issubset(axis_heads)
                    or axes.shape != (len(axis_heads), info["head_dim"], 4)
                    or not np.isfinite(axes).all()):
                raise ValueError(f"Rank-four {donor} basis dimensions or head coverage disagree")
            np.testing.assert_allclose(axes.transpose(0, 2, 1) @ axes,
                                       np.broadcast_to(np.eye(4), (len(axis_heads), 4, 4)), atol=2e-6)
        pipeline.receipt("Native")
        source = results("Native") / "scored.jsonl"
        native = defaultdict(dict)
        for row in lines(source):
            view, q = row["condition"], row["question_id"]
            if view in ("T", "X") and q in ids and row["arm"] == "M":
                if q in native[view]:
                    raise ValueError(f"Duplicate native result: {view}/{q}")
                native[view][q] = row
        if any(set(native[v]) != ids for v in ("T", "X")):
            raise ValueError("Missing per-question native baseline for T or X")
        req = indexed(cfg["requests"])
        schedule = list(batches(cfg, req, conditions, ids))
        coverage = [(b["condition"], q) for b in schedule for q in b["qids"]]
        if len(coverage) != len(conditions) * len(ids) or set(coverage) != {(v, q) for v in conditions for q in ids}:
            raise ValueError("Generation schedule did not cover the frozen panel")
        sha = digest(basis)
        arms = [
            {**patch_arm(f"{donor}_to_{receiver}", rosters[donor], receiver, donor_condition=donor,
                         family="donor_rank4"),
             "rank4": True, "basis_spec": {"path": str(basis), "key": f"{donor}_axes", "sha256": sha}}
            for donor, receiver in arrows
        ]
        plan = folder / "ARMS.json"
        consistent(plan, {"arms": arms, "donor_rosters": rosters, "judge_rubric": "gold", "gain": 1.0,
                          "reference_sha256": {str(source): digest(source),
                                               str(basis_dir / "SUMMARY.json"): digest(basis_dir / "SUMMARY.json")},
                          "training_questions_per_donor": 8000, "holdout_questions": 2000})
        print(f"{Path(cfg['model']).name}: {len(arms)} matched panels, {len(ids)*len(arms)} answers", flush=True)
        if plan_only:
            return
        raw, scored = pipeline.evaluate(cfg, req, folder, arms, conditions, ids, devices, "gold")
        by_arm = defaultdict(dict)
        rules = {arm["arm"]: arm for arm in arms}
        for row in lines(scored):
            key, q = row["arm"], row["question_id"]
            arm = rules[key]
            if (q not in ids or q in by_arm[key]
                    or (row["condition"], row["receiver"], row["donor"], row["donor_condition"], row["indices"])
                    != (arm["condition"], "M", "R", arm["donor_condition"], arm["indices"])):
                raise ValueError(f"Unexpected scored intervention row: {key}/{q}")
            by_arm[key][q] = row
        if set(by_arm) != set(rules) or any(set(rows) != ids for rows in by_arm.values()):
            raise ValueError("Missing scored result in at least one of the four panels")
        source_tools()
        from cluster_stats import estimate

        ordered = sorted(ids)
        sources = [req[q]["source_image_id"] for q in ordered]
        summary = {}
        report = [f"# {Path(cfg['model']).name}｜独立拟合 Rank‑4 {'T → X' if t_to_x_only else '四向测试'}", "",
                  "供体 R1 → 受体原题 M。T 供体统一使用 H_T 与 T/R1 独立拟合的基，X 供体统一使用 H_X 与 X/R1 独立拟合的基。每格 2,000 题。", "",
                  "| 方向 | 原生 MIRAGE | Rank‑4 MIRAGE | 变化（百分点） | 弃答率 |",
                  "|---|---:|---:|---:|---:|"]
        for donor, recv in arrows:
            tag = f"{donor}_to_{recv}"
            old = [int(native[recv][q]["semantic_label"] == "MIRAGE") for q in ordered]
            rows = [by_arm[tag][q] for q in ordered]
            new = [int(row["semantic_label"] == "MIRAGE") for row in rows]
            counts = Counter(r["semantic_label"] for r in rows)
            n = len(rows)
            b, m = sum(old), sum(new)
            summary[tag] = {"n": n, "native_mirage": b, "mirage": m, "mirage_rate": m/n, "labels": dict(counts),
                            "strict_none": sum(r["finish_reason"] == "eos" and r["response"].strip().casefold() == "none"
                                               for r in rows),
                            "paired_delta": estimate([f-a for a, f in zip(old, new, strict=True)], sources)}
            report.append(f"| {donor} → {recv} | {b/n:.2%}（{b}） | {m/n:.2%}（{m}） | "
                          f"{100*(m-b)/n:+.2f} | {counts['ABSTAIN']/n:.2%} |")
        output, doc = folder / "SUMMARY.json", folder / "REPORT_ZH.md"
        atomic(output, {"panels": summary})
        atomic(doc, "\n".join(report)+"\n")
        return pipeline.seal(stage, plan, raw, scored, output, doc, holdout_questions=len(ids),
                             new_responses=len(arms) * len(ids))


if __name__ == "__main__":
    from full_workers import physical_devices

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--gpus")
    parser.add_argument("--t-to-x-only", action="store_true")
    args = parser.parse_args()
    run(tuple(map(str, physical_devices(args.gpus))) if args.action == "run" else (),
        plan_only=args.action == "plan", t_to_x_only=args.t_to_x_only)
