"""Run a OneVision GQA stage in the frozen cross-model reproduction."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
from itertools import chain
from pathlib import Path
import signal

import numpy as np

from onevision_protocol import CONFIG, ROOT, SOURCE, atomic, complete, digest, freeze, indexed, lines, read, results
from g_common import (behavior_summary, capture_matrix, file_ref, group_tasks, index_arms, original_gold_ambiguity,
                      paired_behavior, read_rosters, run_jobs, score, seal, table, write_report)

STAGES = ("G0", "M1", "G1", "G2", "G3", "G4")


def validated_status(name):
    receipt = read(results(name) / "COMPLETE.json")
    if receipt.get("state") != "complete" or receipt["config_sha256"] != digest(CONFIG) or not receipt.get("artifacts_sha256"):
        raise ValueError(f"Required OneVision stage is not complete: {name}")
    for path, checksum in receipt.get("artifacts_sha256", {}).items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"OneVision stage artifact changed: {path}")


class Stage:
    def __init__(self, name, cfg, devices):
        self.name, self.cfg, self.devices = name, cfg, devices
        self.folder = results(name)
        self.req, self.gold = (indexed(cfg[k]) for k in ("requests", "gold_manifest"))
        self.top, self.random, upstream = read_rosters()
        self.fit, self.cal, self.holdout = (cfg[x] for x in ("fit_qids", "calibration_qids", "holdout_qids"))
        sham = set(cfg["condition_qids"]["S"])
        self.main = [q for q in self.holdout if q in sham]
        self.train = [q for q in cfg["train_qids"] if q in sham]
        self.no_sham = [q for q in self.holdout if q not in sham]
        self.clean = [q for q in self.main if not self.req[q]["cross_split_stem_duplicate"]]
        self.ambiguous = set(original_gold_ambiguity())
        self.fit_groups = [self.req[q]["source_image_id"] for q in self.fit]
        self.union = sorted(set().union(self.top["T"], self.top["X"], *self.random["T"]))
        self.rin_layers = sorted({h // 32 for h in self.top["T"]})
        self.folder.mkdir(exist_ok=True, parents=True)
        seal(self.folder / "CONFIG.json", {"stage": name, "global_config_sha256": digest(CONFIG),
             "model": cfg["model"], "revision": cfg["revision"], "source_frozen_inputs": cfg["source_sha256"],
             "trained_head_rosters": [file_ref(p) for p in upstream], "top32": self.top, "random": self.random,
             "base_prefill_question_limit": 16, "base_prefill_token_limit": 6000,
             "heldout_main_count": len(self.main), "heldout_duplicate_free_count": len(self.clean),
             "heldout_no_sham_count": len(self.no_sham), "heldout_source_image_disjoint": True,
             "residual_baseline_layer": max(0, min(self.rin_layers) - 1),
             "residual_baseline_location": "embeddings at L0 input" if min(self.rin_layers) == 0 else "preceding layer input"})
        if not self.folder.joinpath("DATA_AUDIT.json").exists():
            seal(self.folder / "DATA_AUDIT.json", read(SOURCE / "G1/DATA_AUDIT.json"))

    def run_jobs(self, phase, jobs):
        return run_jobs(self.folder, phase, jobs, self.devices)

    def score(self, name, raw):
        return score(self.folder, name, raw, self.gold, self.devices)

    def qids(self, condition, qids=None):
        source = self.cfg["condition_qids"][condition]
        if qids is None:
            return source
        accepted = set(source)
        return [q for q in qids if q in accepted]

    def status(self, phase, state="running", **fields):
        atomic(self.folder / "STATUS.json", {"stage": self.name, "state": state, "phase": phase,
                    "global_config_sha256": digest(CONFIG), **fields})

    def sensitivity(self, arm_index, idsets):
        variants = {
            "cross_split_stem_removed": lambda c, q: not self.req[q]["cross_split_stem_duplicate"],
            "sham_referent_removed": lambda c, q: not self.req[q]["sham_hits_referent"],
            "e6_both_ambiguous_removed": lambda c, q: c != "O" or q not in self.ambiguous,
            "e6_reviewed_usable_only": lambda c, q: c != "O" or q in self.e6_reviewed and q not in self.ambiguous,
        }
        return {name: behavior_summary(arm_index, {c: [q for q in qids if pred(c, q)] for c, qids in idsets.items()},
                                       self.req)
                for name, pred in variants.items()}

    @property
    def e6_reviewed(self):
        return self._e6_reviewed

    _e6_reviewed = {r["question_id"] for r in read(SOURCE / "E6/gold_packet/PRIVATE_KEY.json")["gold"]}


def g0(ctx):
    ctx.status("token_deletion_proof")
    sample = [q for q in ctx.main[:8]]
    proof = list(group_tasks(sample, ctx.folder / "proofs", "prompt_proof", "deletion",
                    [(c, p) for c in "TX" for p in ("R", "R1_neutral")], 8, conditions=list("TX")))
    ctx.run_jobs("token_deletion", proof)
    native = index_arms(lines(results("Native") / "generations.jsonl"))
    patch = index_arms(chain(
        (r for r in lines(results("E1") / "generations.jsonl") if r["arm"] == "full_top32" and r["condition"] == "X"),
        (r for r in lines(results("E4") / "generations.jsonl") if r["arm"] == "full_top32"),
        ({**r, "arm": "full_image_top32"} for r in lines(results("E5") / "generations.jsonl")
         if r["arm"] == "image_top32" and r["condition"] == "X")))
    ctx.status("generation")
    jobs = []
    for c in "TSOX":
        qids = ctx.qids(c)
        top = ctx.top["X" if c == "X" else "T"]
        random = ctx.random["X" if c == "X" else "T"]
        rosters = {"top32": top, **{f"random_{i+1:02d}": r for i, r in enumerate(random)}}
        supports_full = set(patch[c, "full_top32"])
        missing_full = [q for q in qids if q not in supports_full]
        groups = [(n, ids) for n, ids in (("existing", [q for q in qids if q in supports_full]), ("full", missing_full)) if ids]
        for name, ids in groups:
            jobs.extend(group_tasks(ids, ctx.folder / "generations", "g0", c + "_" + name,
                [(c, p) for p in ("M", "R", "R1_neutral")], 16, 36000, condition=c, rosters=rosters,
                full=name == "full", native_reference_missing=False))
        if c == "X":
            # Qwen G0 uses the image roster for X primary, and the X-trained roster as a sensitivity arm.
            # The main table uses the image roster and its matched controls.
            xrosters = {"image_top32": ctx.top["T"],
                        **{f"image_random_{i+1:02d}": r for i, r in enumerate(ctx.random["T"])}}
            cached = patch[c, "full_image_top32"]
            for part, ids in (("existing", [q for q in qids if q in cached]), ("missing", [q for q in qids if q not in cached])):
                if ids:
                    jobs.extend(group_tasks(ids, ctx.folder / "generations", "g0", c + "_image_rosters_" + part,
                        [(c, p) for p in ("M", "R", "R1_neutral")], 16, 36000, condition=c, rosters=xrosters,
                        full=part == "missing", native_reference_missing=False, extra_only=True))
    jobs = ctx.run_jobs("generation", jobs)

    def raw():
        for c in "TSOX":
            for arm in ("M", "R1_full"):
                for q in ctx.qids(c):
                    yield native[c, arm][q]
            for q in ctx.qids(c):
                for arm in (("full_top32","full_image_top32") if c == "X" else ("full_top32",)):
                    if q in patch[c, arm]:
                        yield patch[c, arm][q]
        for task in jobs:
            for row in lines(task["destination"]):
                if task.get("extra_only") and row["arm"] == "R1_neutral":
                    continue
                yield row

    ctx.status("torchcast")
    scored = ctx.score("all", raw())
    all_outputs = index_arms(lines(scored))
    ids = {c: ctx.qids(c, ctx.holdout) for c in "TSOX"}
    stats = behavior_summary(all_outputs, ids, ctx.req)
    primary = "neutral_top32"
    adjusted = paired_behavior(all_outputs, ids, ctx.req,
                  [(c, "neutral_image_top32" if c == "X" else primary,
                    "full_image_top32" if c == "X" else "full_top32") for c in "TSOX"])
    training_ids = dict.fromkeys("TSOX", ctx.cal)
    training_stats = behavior_summary(all_outputs, training_ids, ctx.req)
    for_partition = [("calibration", training_stats), ("heldout_descriptive", stats)]
    retention = {}
    for partition, rates in for_partition:
        retention[partition] = {}
        for label in ("rule", "semantic"):
            metric = label + "_mirage"
            t = rates["T"]
            cache = t["M"][metric] - t["full_top32"][metric]
            neutral = t["M"][metric] - t["neutral_top32"][metric]
            retention[partition][label] = {"full_drop": cache, "neutral_drop": neutral,
                                "retained": neutral / cache if cache > 0 else None}
    calibration_retention = retention["calibration"]
    route = {"donors": ["R1_neutral"], "retention": calibration_retention,
             "decision_source": "R1-neutral fixed before OneVision G0"}
    seal(ctx.folder / "G3_HANDOFF.json", route)
    paircounts = {}
    trained_native = index_arms(lines(results("Native") / "scored.jsonl"))
    for c in "TX":
        pairs = []
        baseline = set()
        for q in ctx.qids(c):
            m, r, n = (all_outputs[c, a][q] for a in ("M", "R1_full", "R1_neutral"))
            prior_m = trained_native[c, "M"][q]["semantic_format_label"] == "MIRAGE"
            prior_r = trained_native[c, "R1_full"][q]["semantic_format_label"] == "ABSTAIN"
            if prior_m and prior_r:
                baseline.add(q)
            if m["rule_behavior"] == "ASSERTION" and n["strict_none"]:
                pairs.append({"question_id": q, "condition": c, "split": ctx.req[q]["split"],
                              "source_image_id": ctx.req[q]["source_image_id"], "in_original_p01": q in baseline,
                              "M_output_token_ids": m["output_token_ids"], "R1_neutral_output_token_ids": n["output_token_ids"]})
        paircounts[c] = {"both": sum(r["in_original_p01"] for r in pairs), "neutral": len(pairs), "full": len(baseline)}
        atomic(ctx.folder / f"PAIRS_{c}.jsonl", pairs, jsonl=True)
    output = {"behavior": stats, "paired": adjusted, "routing": route, "retention": retention, "pairs": paircounts,
              "sensitivity": ctx.sensitivity(all_outputs, ids), "scored": file_ref(scored)}
    rows = [("输入", "原生 M", "完整 R1 换头", "R1-neutral 换头")]
    for c in "TSOX":
        key = "semantic_accuracy" if c in "SO" else "semantic_mirage"
        a = "image_top32" if c == "X" else "top32"
        rows.append((c, *(f"{stats[c][arm][key]:.2%}" for arm in ("M", "full_" + a, "neutral_" + a))))
    write_report(ctx.folder, "G0｜去掉 R1 黑框描述后的换头效应", output, rows)


def m1(ctx):
    from g_common import estimate, holm

    ctx.status("native_qkv_partition")
    plan = group_tasks(ctx.holdout, ctx.folder / "readouts", "m1", "test", [("O", "R"), ("T", "R")],
                       8, 6000, extension="npz", roster=ctx.top["T"], strong=ctx.top["T"][:10])
    jobs = ctx.run_jobs("readout", plan)
    native = index_arms(lines(results("Native") / "scored.jsonl"))
    selected = {q for q in ctx.holdout if native["T", "M"][q]["semantic_format_label"] == "MIRAGE"
                and native["T", "R1_full"][q]["semantic_format_label"] == "ABSTAIN"}
    clean = [q for q in ctx.holdout if not ctx.req[q]["cross_split_stem_duplicate"]]
    panels = {"heldout": ctx.holdout, "cross_split_clean": clean, "native_mattr_pair": sorted(selected)}
    ps = {}
    main = {}
    for side in "OT":
        base = capture_matrix(jobs, ctx.holdout, side + "_native")
        keys = [f"head_{h}" for h in ctx.top["T"]] + ["strong10", "top32", "residual"]
        current = {}
        for k in keys:
            delta = capture_matrix(jobs, ctx.holdout, f"{side}_{k}") - base[:, None, :]
            current[k] = {}
            for panel, ids in panels.items():
                cols = [i for i, q in enumerate(ctx.holdout) if q in set(ids)]
                if not cols:
                    continue
                values = delta[cols]
                image_ids = [ctx.req[q]["source_image_id"] for q in ids] if ids == ctx.holdout else [
                    ctx.req[ctx.holdout[i]]["source_image_id"] for i in cols]
                if k in ("strong10", "top32") and panel == "heldout":
                    estimates = [estimate(values[:, j, 0], image_ids) for j in range(values.shape[1])]
                    for j, est in enumerate(estimates):
                        ps[f"{side}/{k}/{j}"] = est["p_value"]
                    current[k][panel] = {"mean": values.mean(0).tolist(), "p_none_inference": estimates}
                else:
                    current[k][panel] = {"mean": values.mean(0).tolist()}
        local = capture_matrix(jobs, ctx.holdout, f"{side}_local_sources").mean(0)
        current["local_head_source_means"] = local.tolist()
        current["native_mean"] = base.mean(0).tolist()
        main[side] = current
    from g_native import SOURCE_MASKS
    output = {"paired_receivers": main, "main_holm": holm(ps), "roster": ctx.top["T"],
              "interventions": ["q", "image_k", "image_v", "image_kv"], "source_masks": list(SOURCE_MASKS),
              "readout_axis": ["p_none", "attribute_margin", "p_first_token"], "n": len(ctx.holdout)}
    rows = [("受体", "Q ΔP(None)", "K ΔP(None)", "V ΔP(None)", "K/V ΔP(None)")]
    for c in "OT":
        rows.append((c, *(f"{v[0]:+.2%}" for v in main[c]["top32"]["heldout"]["mean"])))
    write_report(ctx.folder, "M1｜视觉遮挡的末位 Q 与图像 K/V 路径", output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--gpus", required=True)
    args = parser.parse_args()
    devices = [int(x) for x in args.gpus.split(",")]
    if not devices or len(set(devices)) != len(devices) or not all(0 <= d < 8 for d in devices):
        raise ValueError("Enter distinct physical GPU IDs 0–7")
    cfg = freeze()
    destination = results(args.stage)
    destination.mkdir(exist_ok=True, parents=True)

    def interrupt(sig, _frame):
        raise InterruptedError(f"Received signal {sig}")

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    with (destination / "RUN.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (destination / "COMPLETE.json").exists():
            validated_status(args.stage)
            return
        for dependency in {
            "G0": ("Native", "MAttr", "E1", "E5", "E4"), "M1": ("Native", "MAttr", "E1"),
            "G1": ("Native", "MAttr", "E1", "M1", "G0"), "G2": ("G1", "G0"),
            "G3": ("G0", "G1"), "G4": ("G2", "G3"),
        }[args.stage]:
            validated_status(dependency)
        ctx = Stage(args.stage, cfg, devices)
        try:
            if args.stage in ("G0", "M1"):
                {"G0": g0, "M1": m1}[args.stage](ctx)
            else:
                from g_analyses import g1, g2, g3, g4
                {"G1": g1, "G2": g2, "G3": g3, "G4": g4}[args.stage](ctx)
            artifacts = [p for p in sorted(destination.glob("*"))
                         if p.suffix in {".json", ".jsonl", ".npz", ".md"} and p.name != "STATUS.json"]
            artifacts += sorted(destination.glob("dispatch/*/COMPLETE.json"))
            artifacts += sorted(destination.glob("judging/*/COMPLETE.json"))
            checked = {str(p.relative_to(ROOT)): digest(p) for p in artifacts}
            ctx.status("complete", state="complete", artifacts_sha256=checked)
            complete(args.stage, artifacts_sha256=checked)
        except BaseException as exc:
            ctx.status("failed", state="failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
