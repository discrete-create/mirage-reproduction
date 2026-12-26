"""Measure O/S harm from the protocol's always-on X/R1 Rank-4 intervention."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path

from e5_cross_donors import head_rosters


STAGE = "Rank4XAlwaysHarm"
ARM = "x_r1_rank4_always"
VIEWS = ("O", "S")


def bind_worker(folder):
    import e_jobs

    e_jobs._core.CONFIG = folder / "CAPTURE_CONFIG.json"
    e_jobs._core.STAGE_SCRIPT = Path(__file__).resolve()
    return e_jobs


def run(folder, devices, *, plan_only=False):
    from safetensors import safe_open

    from e_controls import patch_arm
    from e_pipeline import _core as pipeline
    from e_score import score
    from onevision_protocol import EXPERIMENT_CONFIG, atomic, digest, freeze, indexed, lines, read, results

    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "COMPLETE.json").is_file():
            return pipeline.receipt(STAGE)
        cfg = freeze()
        ids = set(cfg["holdout_qids"])
        if len(ids) != 2000 or ids.intersection(cfg["train_qids"]):
            raise ValueError("Expected all 2,000 held-out questions with no training overlap")
        roster = head_rosters(cfg, pipeline)["text_top32"]
        pipeline.receipt("Rank4ModalityAlignment")
        alignment = results("Rank4ModalityAlignment")
        basis = alignment / "BASES.safetensors"
        meta = read(alignment / "SUMMARY.json")
        width = cfg["geometry"]["head_dim"]
        if (meta["rank"], meta["questions_per_modality"], meta["head_dim"]) != (4, 8000, width):
            raise ValueError("Expected the frozen X/R1 Rank-4 basis from 8,000 training questions")
        with safe_open(basis, framework="np") as data:
            heads = data.get_tensor("head_indices").tolist()
            if not set(roster) <= set(heads) or data.get_slice("X_axes").get_shape() != [len(heads), width, 4]:
                raise ValueError("The X basis does not cover the frozen text circuit")
        pipeline.receipt("Native")
        expanded = results("NativeSExpanded")
        spec = read(expanded / "CONFIG.json")
        sham = expanded / "SCORED.jsonl"
        seal = read(expanded / "COMPLETE.json")
        if (seal["state"] != "complete" or seal["config_sha256"] != digest(expanded / "CONFIG.json")
                or seal["artifacts_sha256"][str(sham)] != digest(sham)
                or any(spec[key] != cfg[key] for key in ("model", "revision", "decoder", "prompts", "judge"))):
            raise ValueError("The expanded S baseline does not match this run")
        native = results("Native") / "scored.jsonl"
        req = indexed(spec["requests"])
        keys = {(v, q) for v in VIEWS for q in ids}
        references = {}
        for v, path in zip(VIEWS, (native, sham), strict=True):
            for row in lines(path):
                q = row["question_id"]
                if row["condition"] == v and row["arm"] == "M" and q in ids:
                    if (v, q) in references or not Path(req[q]["paths"][v]).is_file():
                        raise ValueError(f"Invalid baseline or recipient image for {v}/{q}")
                    references[v, q] = row
        if set(references) != keys:
            raise ValueError("Incomplete original/sham baseline coverage")

        e_jobs = bind_worker(folder)
        resolved = {**cfg, "requests": spec["requests"],
                    "condition_qids": {**cfg["condition_qids"], "S": spec["condition_qids"]["S"]}}
        e_jobs.consistent(folder / "CAPTURE_CONFIG.json", resolved)
        arms = [{**patch_arm(ARM, roster, v, donor_condition="X", family="projection"),
                 "rank4": True, "basis_spec": {"path": str(basis), "key": "X_axes", "sha256": digest(basis)}}
                for v in VIEWS]
        plan = folder / "ARMS.json"
        e_jobs.consistent(plan, {"arms": arms, "gain": 1, "holdout_count": len(ids),
                                "inputs_sha256": {str(p): digest(p) for p in
                                                 (EXPERIMENT_CONFIG, native, sham, Path(spec["requests"]))}})
        baseline = folder / "REFERENCES.jsonl"
        e_jobs.consistent(baseline, [references[k] for k in sorted(keys)], jsonl=True)
        schedule = list(e_jobs.batches(resolved, req, VIEWS, ids))
        scheduled = [(batch["condition"], q) for batch in schedule for q in batch["qids"]]
        if len(scheduled) != len(keys) or set(scheduled) != keys:
            raise ValueError("Generation schedule does not match the full held-out set")
        print(f"{Path(cfg['model']).name}: {len(scheduled)} held-out responses; {len(schedule)} batches", flush=True)
        if plan_only:
            return
        raw = e_jobs.generate(resolved, req, folder, schedule, arms, devices)
        scored = score(resolved, raw, devices, "gold")
        edited = {}
        for row in lines(scored):
            key = row["condition"], row["question_id"]
            if key in edited or (row["arm"], row["receiver"], row["donor"], row["donor_condition"], row["indices"]) != (
                ARM, "M", "R", "X", roster
            ):
                raise ValueError(f"Unexpected intervention output for {key}")
            edited[key] = row
        if set(edited) != keys:
            raise ValueError("Incomplete scored held-out set")
        e_jobs.source_tools()
        from cluster_stats import estimate

        summary = {}
        doc = [f"# {Path(cfg['model']).name}｜常开无图 R1 Rank‑4 的误伤", "",
               "受体为 O/M 或 S/M。只在无图 Top‑32 上写入同题 X/R1 的 Rank‑4 投影，不加门控。",
               "每种图的正确率分母为完整 2,000 题。误伤率分母为原本答对的题数。", "",
               "| 图像 | 原生正确率 | 常开正确率 | 原答对后失去正确性 | 其中变弃答 | 原错误后答对 |",
               "|---|---:|---:|---:|---:|---:|"]
        ordered = sorted(ids)
        groups = [req[q]["source_image_id"] for q in ordered]
        for v in VIEWS:
            before = [references[v, q]["semantic_gold"] for q in ordered]
            after = [edited[v, q]["semantic_gold"] for q in ordered]
            lost = [a and not b for a, b in zip(before, after, strict=True)]
            lost_count = sum(lost)
            lost_to_abstain = sum(h and edited[v, q]["semantic_label"] == "ABSTAIN"
                                  for q, h in zip(ordered, lost, strict=True))
            gained = sum(b and not a for a, b in zip(before, after, strict=True))
            original = sum(before)
            rate = lost_count / original
            summary[v] = {"n": len(ids), "native_correct": original, "rank4_correct": sum(after),
                          "lost_native_correct": lost_count, "harm_rate": rate,
                          "lost_to_abstain": lost_to_abstain, "gained_correct": gained,
                          "accuracy_delta": estimate([int(b) - int(a) for a, b in zip(before, after, strict=True)], groups)}
            doc.append(f"| {v} | {original/len(ids):.2%} | {sum(after)/len(ids):.2%} | "
                       f"{lost_count}/{original}（{rate:.2%}） | {lost_to_abstain} | {gained} |")
        table, report = folder / "SUMMARY.json", folder / "REPORT_ZH.md"
        atomic(table, summary)
        atomic(report, "\n".join(doc) + "\n")
        return pipeline.seal(STAGE, plan, baseline, raw, scored, table, report,
                             holdout_questions=len(ids), new_responses=len(keys))


if __name__ == "__main__":
    from full_workers import configured_devices, physical_devices
    from onevision_protocol import read, results

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "worker"))
    parser.add_argument("--gpus")
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    out = results(STAGE)
    if args.action == "worker":
        if int(args.gpu) not in configured_devices():
            raise ValueError(f"GPU {args.gpu} is not allocated to this run")
        jobs = bind_worker(out)
        jobs._core.worker(read(jobs._core.CONFIG), args.jobs, args.gpu)
    else:
        run(out, tuple(map(str, physical_devices(args.gpus))) if args.action == "run" else (),
            plan_only=args.action == "plan")
