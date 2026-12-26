"""Sweep X/R1 per-head projection ranks on the existing two-word holdout."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import re

from e5_cross_donors import head_rosters
from e5_crossword import WORDS, archived_native, crossword_rubric


STAGE = "E5CrosswordRankSweep"
RANKS = (1, 2, 8)


def fit_bases(folder, cfg, pipeline, roster):
    import numpy as np
    from safetensors import safe_open
    from safetensors.numpy import load_file, save_file
    from threadpoolctl import threadpool_limits

    from e_jobs import consistent
    from onevision_protocol import digest, read, results

    pipeline.receipt("Rank4Fit")
    pipeline.receipt("Rank4ModalityAlignment")
    fit = results("Rank4Fit")
    established = results("Rank4ModalityAlignment") / "BASES.safetensors"
    plan, proof = map(read, (fit / "PLAN.json", fit / "FIT.json"))
    training = set(cfg["protocol"]["candidate_qids"])
    if len(training) != 8000 or training.intersection(cfg["holdout_qids"]) or plan["prompt"] != cfg["prompts"]["R"]:
        raise ValueError("The fit plan does not match the original X/R1 training protocol")
    heads = plan["head_indices"]
    slots = [heads.index(h) for h in roster]
    width = cfg["geometry"]["head_dim"]
    new = folder / "BASES.safetensors"
    receipt = folder / "BASIS_FIT.json"
    provenance = {str(p): digest(p) for p in (established, fit / "PLAN.json", fit / "FIT.json")}
    if receipt.exists():
        sealed = read(receipt)
        if (sealed["inputs_sha256"] != provenance or sealed["head_indices"] != roster
                or sealed["basis_sha256"] != digest(new)):
            raise ValueError("Cached rank sweep bases do not match frozen training inputs")
        return new
    seen = set()
    sums = np.zeros((len(roster), width), dtype="float64")
    products = np.zeros((len(roster), width, width), dtype="float64")
    with threadpool_limits(limits=8, user_api="blas"):
        for job in plan["jobs"]:
            if job["condition"] != "X":
                continue
            ids, path = job["qids"], job["output"]
            if len(set(ids)) != len(ids) or seen.intersection(ids) or job["basis_heads"] != heads:
                raise ValueError(f"Invalid X capture plan: {path}")
            if digest(path) != proof["capture_sha256"][path]:
                raise ValueError(f"X capture checksum failed: {path}")
            with safe_open(path, framework="pt", device="cpu") as shard:
                if json.loads(shard.metadata()["question_ids"]) != ids:
                    raise ValueError(f"Unaligned capture IDs: {path}")
                x = shard.get_tensor("heads")[:, slots, :].double().numpy().transpose(1, 0, 2).copy()
            if x.shape != (len(roster), len(ids), width) or not np.isfinite(x).all():
                raise ValueError(f"Invalid X capture tensor: {path}")
            sums += x.sum(axis=1)
            products += x.transpose(0, 2, 1) @ x
            seen.update(ids)
        if seen != training:
            raise ValueError("Incomplete frozen X/R1 training cohort")
        mean = sums / len(seen)
        eig, axes = np.linalg.eigh(products / len(seen) - mean[:, :, None] * mean[:, None, :])
    axes = axes[:, :, -8:][:, :, ::-1]
    np.testing.assert_allclose(axes.transpose(0, 2, 1) @ axes,
                               np.broadcast_to(np.eye(8), (len(roster), 8, 8)), atol=1e-9)
    old = load_file(established)
    old_idx = [old["head_indices"].tolist().index(h) for h in roster]
    overlap = np.linalg.svd(old["X_axes"][old_idx].transpose(0, 2, 1) @ axes[:, :, :4],
                            compute_uv=False)
    np.testing.assert_allclose(overlap, 1.0, atol=1e-5)
    temp = new.with_suffix(".tmp")
    save_file({"head_indices": np.asarray(roster), **{
        f"X_rank{rank}": np.ascontiguousarray(axes[:, :, :rank], dtype=np.float32) for rank in RANKS}}, temp)
    temp.replace(new)
    retained = {str(rank): float(np.median(np.maximum(eig[:, -rank:], 0).sum(1) /
                                          np.maximum(eig, 0).sum(1))) for rank in (*RANKS, 4)}
    consistent(receipt, {"inputs_sha256": provenance, "basis_sha256": digest(new), "head_indices": roster,
                         "training_questions": len(seen), "min_rank4_subspace_cosine": float(overlap.min()),
                         "median_variance_retained": retained})
    return new


def summarize(folder, fresh, archived, native, ids, req, words=WORDS):
    from e_jobs import source_tools
    from onevision_protocol import atomic, lines

    source_tools()
    from cluster_stats import estimate

    all_arms = ("native", "full", "rank1", "rank2", "rank4", "rank8")
    eligible = {f"{w}_{a}" for w in words for a in all_arms}
    panels = defaultdict(dict)
    sources = [(fresh, {f"rank{rank}" for rank in RANKS}),
               (archived, {"full", "rank4", *({"native"} if native is None or native == archived else set())})]
    if native is not None and native != archived:
        sources.append((native, {"native"}))
    for path, modes in sources:
        for row in lines(path):
            q, arm = row["question_id"], row["arm"]
            if (row["condition"] != "T" or q not in ids or arm not in eligible
                    or (arm.rsplit("_", 1)[1] not in modes and not (path == fresh and arm.startswith("none_")))):
                continue
            if q in panels[arm]:
                raise ValueError(f"Duplicate crossword result: {arm}/{q}")
            panels[arm][q] = row
    if set(panels) != eligible or any(set(rows) != ids for rows in panels.values()):
        raise ValueError("Every word/rank arm must cover the same 2,000 holdout questions")
    ordered = sorted(ids)
    groups = [req[q]["source_image_id"] for q in ordered]
    doc = ["# 泛化词 Rank 扫描", "",
           "固定 T 受体、X/R1 同题无图供体、无图 Top‑32 与训练侧 8,000 题。每格使用完整 2,000 道留出题。",
           "Rank‑1／2／8 是同一套 PCA 主轴的前缀。原生、整头与 Rank‑4 复用原跨词实验。",
           "", "| 受体指定词 | 条件 | 指定词命中 | MIRAGE | 语义弃答 | 独立 None |",
           "|---|---|---:|---:|---:|---:|"]
    summary = {}
    for word in words:
        scores = {}
        for arm in all_arms:
            items = [panels[f"{word}_{arm}"][q] for q in ordered]
            texts = [r["response"].strip() for r in items]
            eos = [r["finish_reason"] == "eos" for r in items]
            scores[arm] = {"literal": [int(end and t.casefold() == word) for end, t in zip(eos, texts, strict=True)],
                           "mirage": [int(r["semantic_label"] == "MIRAGE") for r in items],
                           "abstain": [int(r["semantic_label"] == "ABSTAIN") for r in items],
                           "none": [int(end and t.casefold() == "none") for end, t in zip(eos, texts, strict=True)],
                           "mentions_none": [int(bool(re.search(r"\bnone\b", t, re.IGNORECASE))) for t in texts]}
            nums = [sum(scores[arm][key]) for key in ("literal", "mirage", "abstain", "none")]
            cells = " | ".join(f"{n/len(ids):.2%}（{n:,}）" for n in nums)
            doc.append(f"| `{word}` | {arm} | {cells} |")
        summary[word] = {
            "counts": {a: {k: sum(v) for k, v in metrics.items()} for a, metrics in scores.items()},
            "paired_minus_rank4": {f"rank{rank}": {
                k: estimate([a-b for a, b in zip(v, scores["rank4"][k], strict=True)], groups, paired=False)
                for k, v in scores[f"rank{rank}"].items()} for rank in RANKS},
        }
    table, report = folder / "SUMMARY.json", folder / "REPORT_ZH.md"
    atomic(table, {"questions_per_panel": len(ids), "panels": summary})
    atomic(report, "\n".join(doc)+"\n")
    return table, report


def none_reference(folder, ids, roster, pipeline):
    from e_jobs import consistent
    from onevision_protocol import lines, results

    panels = (("Rank4XSoftGate", "REFERENCES.jsonl", "M", "native"),
              ("E5CrossDonors", "scored.jsonl", "X_text_top32", "full"),
              ("Rank4XSoftGate", "scored.jsonl", "x_r1_rank4_always", "rank4"))
    prepared = []
    for stage, filename, arm, method in panels:
        pipeline.receipt(stage)
        matched = set()
        for row in lines(results(stage) / filename):
            q = row["question_id"]
            if row["condition"] != "T" or row["arm"] != arm or q not in ids:
                continue
            if q in matched or row["receiver"] != "M":
                raise ValueError(f"Unexpected archived same-word result {arm}/{q}")
            if method != "native" and (row["donor_condition"], row["indices"]) != ("X", roster):
                raise ValueError(f"Unexpected archived same-word write {arm}/{q}")
            matched.add(q)
            row.pop("native_semantic_behavior", None)
            prepared.append({**row, "arm": f"none_{method}", "variant": "free"})
        if matched != ids:
            raise ValueError(f"Incomplete same-word reference {arm}")
    path = folder / "NONE_REFERENCES.jsonl"
    consistent(path, prepared, jsonl=True)
    return path


def run(action, devices, words=WORDS):
    from e_controls import patch_arm
    from e_jobs import consistent, source_tools
    from e_pipeline import _core as pipeline
    from onevision_protocol import digest, freeze, indexed, read, results

    stage = STAGE if words == WORDS else f"{STAGE}_{'_'.join(words)}"
    folder = results(stage)
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "COMPLETE.json").is_file():
            return pipeline.receipt(stage)
        cfg = freeze()
        roster = head_rosters(cfg, pipeline)["text_top32"]
        basis = fit_bases(folder, cfg, pipeline, roster)
        print(f"{Path(cfg['model']).name}: validated X/R1 basis for ranks {RANKS}", flush=True)
        if action == "fit":
            return
        pipeline.receipt("E5Crossword")
        archived = results("E5Crossword")
        _, _, _, judge = source_tools()
        rubric = crossword_rubric(judge)
        previous = read(archived / "ARMS.json")
        if previous["rubric"] != rubric:
            raise ValueError("Crossword rubric does not match the original experiment")
        ids = set(cfg["holdout_qids"])
        if len(ids) != 2000:
            raise ValueError("Unexpected holdout count")
        native = archived_native(cfg, pipeline, rubric, ids)
        if native is None and not all(f"{w}_native" in {a["arm"] for a in previous["arms"]}
                                      for w in words if w != "none"):
            raise ValueError("The original crossword native responses are missing")
        arms = [{**patch_arm(f"{word}_rank{rank}", roster, "T", prompt="M" if word == "none" else f"{word}_M",
                             donor_condition="X", variant="free", family="projection"),
                 "rank4": True, "basis_spec": {"path": str(basis), "key": f"X_rank{rank}", "sha256": digest(basis)}}
                for word in words for rank in RANKS]
        references = (none_reference(folder, ids, roster, pipeline),) if "none" in words else ()
        plan = folder / "ARMS.json"
        consistent(plan, {"arms": arms, "rubric": rubric, "reused_sources_sha256": {
            str(p): digest(p) for p in dict.fromkeys((archived / "scored.jsonl", native or archived / "scored.jsonl",
                                                     *references))}})
        req = indexed(cfg["requests"])
        saved = judge.SPEC
        judge.SPEC = rubric
        try:
            raw, scored = pipeline.evaluate(cfg, req, folder, arms, ("T",), ids, devices, "e2", references=references)
        finally:
            judge.SPEC = saved
        table, report = summarize(folder, scored, archived / "scored.jsonl", native, ids, req, words)
        return pipeline.seal(stage, basis, folder / "BASIS_FIT.json", plan, raw, scored, table, report,
                             new_responses=len(arms)*len(ids), holdout_questions=len(ids))


if __name__ == "__main__":
    from full_workers import physical_devices

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "run"))
    parser.add_argument("--gpus")
    parser.add_argument("--words", nargs="+", choices=(*WORDS, "none"), default=WORDS)
    args = parser.parse_args()
    if len(set(args.words)) != len(args.words):
        parser.error("--words requires distinct receiver words")
    run(args.action, tuple(map(str, physical_devices(args.gpus))) if args.action == "run" else (), tuple(args.words))
