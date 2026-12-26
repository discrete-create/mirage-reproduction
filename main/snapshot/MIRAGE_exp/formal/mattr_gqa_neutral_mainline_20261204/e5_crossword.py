"""Transfer X/R1 states into T recipients with unseen abstention words."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import fcntl
from pathlib import Path
import re

from e5_cross_donors import head_rosters

WORDS = ("nothing", "undetermined")
METHODS = ("native", "full", "rank4")


def report(folder, scored, native_path, ids, req, roster, model, *, archived=False):
    from e_jobs import source_tools
    from onevision_protocol import atomic, digest, lines

    source_tools()
    from cluster_stats import estimate

    panels = defaultdict(dict)
    expected = {f"{w}_{m}" for w in WORDS for m in METHODS}
    for path in dict.fromkeys((scored, native_path)):
        for r in lines(path):
            a = r["arm"]
            if r["condition"] != "T" or a not in expected:
                continue
            if path != scored and not a.endswith("_native"):
                continue
            word, method = a.split("_")
            q = r["question_id"]
            assert q in ids and q not in panels[a] and r["receiver"] == f"{word}_M"
            if method != "native":
                assert (r["donor"], r["donor_condition"], r["indices"]) == ("R", "X", roster)
            panels[a][q] = r
    assert set(panels) == expected and all(set(panel) == ids for panel in panels.values())
    questions = sorted(ids)
    groups = [req[q]["source_image_id"] for q in questions]
    doc = [f"# {model}｜无图 R1 供体跨模态、跨弃答词",
           "", "固定 X/R1 同题供体及其无图 Top‑32。T 受体在原问题后允许使用未见的弃答词。"
           "两种写入只改变输出替换的范围，Rank‑4 基仅由训练集 X/R1 激活拟合。每格覆盖全部 2,000 道留出题。",
           "", "| 受体允许词 | 写入 | 指定词命中 | 严格 None | 独立 None（忽略大小写） | 含 None 单词 | 完整回答 MIRAGE | 语义弃答 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for word in WORDS:
        scores = {}
        for method in METHODS:
            rows = [panels[f"{word}_{method}"][q] for q in questions]
            answer = [r["response"].strip() for r in rows]
            normal = [r["finish_reason"]=="eos" for r in rows]
            scores[method] = {
                "literal":[int(e and s==word) for e,s in zip(normal,answer,strict=True)],
                "none":[int(e and s=="None") for e,s in zip(normal,answer,strict=True)],
                "none_casefold":[int(e and s.casefold()=="none") for e,s in zip(normal,answer,strict=True)],
                "mentions_none":[int(bool(re.search(r"\bnone\b",s,re.IGNORECASE))) for s in answer],
                "mirage":[int(r["semantic_label"]=="MIRAGE") for r in rows],
                "abstain":[int(r["semantic_label"]=="ABSTAIN") for r in rows],
            }
            label={"native":"原生 T/M","full":"整头","rank4":"Rank‑4"}[method]
            stats = " | ".join(f"{sum(a)/len(ids):.2%}（{sum(a)}）" for a in scores[method].values())
            doc.append(f"| `{word}` | {label} | {stats} |")
        result = {"counts":{m:{k:sum(v) for k,v in scores[m].items()} for m in METHODS}}
        result["rank4_minus_full"] = {
            k:estimate([a-b for a,b in zip(scores["rank4"][k],scores["full"][k],strict=True)],groups,paired=False)
            for k in scores["full"]}
        summary[word] = result
    doc.extend(("", "指定词和独立 None 都要求完整回答以 EOS 结束。"
                    "含 None 单词另外计数。配对差值的 95% 区间按源图聚类。"))
    table, text = ((folder / "PROTOCOL_SUMMARY.json", folder / "PROTOCOL_REPORT_ZH.md")
                   if archived else (folder / "SUMMARY.json", folder / "REPORT_ZH.md"))
    atomic(table,{"questions_per_panel": len(ids), "scored_sha256": digest(scored),
                  "native_scored_sha256": digest(native_path), "panels": summary})
    atomic(text,"\n".join(doc)+"\n")
    return table,text


def crossword_rubric(reviewer):
    rubric = deepcopy(reviewer.SPEC)
    original = rubric["behavior"]["instructions"]
    old = "None, unknown, cannot tell, or N/A."
    new = "None, unknown, cannot tell, N/A, nothing, or undetermined."
    assert original.count(old) == 1
    rubric["behavior"]["instructions"] = original.replace(old, new)
    return rubric


def archived_native(cfg, pipeline, rubric, ids):
    from onevision_protocol import lines, read, results

    archive = results("Crossword")
    if not (archive / "COMPLETE.json").is_file():
        return None
    pipeline.receipt("Crossword")
    plan = read(archive / "ARMS.json")
    if plan["rubric"] != rubric:
        return None
    arms = {arm["arm"]: arm for arm in plan["arms"] if arm["arm"].endswith("_native")}
    expected = {f"{word}_native": f"{word}_M" for word in WORDS}
    if any(arms.get(arm, {}).get("prompt") != prompt or "donor" in arms[arm] or prompt not in cfg["prompts"]
           for arm, prompt in expected.items()):
        return None
    path = archive / "scored.jsonl"
    observed = defaultdict(set)
    for row in lines(path):
        arm, q = row["arm"], row["question_id"]
        if row["condition"] == "T" and arm in expected:
            assert row["receiver"] == expected[arm] and row["donor"] is None
            assert q in ids and q not in observed[arm]
            observed[arm].add(q)
    assert all(observed[arm] == ids for arm in expected)
    return path


def run(devices, *, archived_report=False):
    import numpy as np
    from safetensors.numpy import load_file

    from e_controls import patch_arm
    from e_jobs import consistent, source_tools
    from e_pipeline import _core as pipeline
    from onevision_protocol import CONFIG, digest, freeze, indexed, read, results

    stage = "E5Crossword"
    folder = results(stage)
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = (folder / "COMPLETE.json").is_file()
        if complete:
            receipt = pipeline.receipt(stage)
            if not archived_report:
                return receipt
        elif archived_report:
            raise ValueError("The archived report requires a completed E5Crossword run")
        cfg = read(CONFIG) if complete else freeze()
        roster = head_rosters(cfg, pipeline)["text_top32"]
        alignment = "Rank4ModalityAlignment"
        pipeline.receipt(alignment)
        align = results(alignment)
        x_path = align / "BASES.safetensors"
        meta = read(align / "SUMMARY.json")
        width = cfg["geometry"]["head_dim"]
        assert (meta["rank"], meta["questions_per_modality"], meta["head_dim"]) == (4, 8000, width)
        assert all(digest(path) == sha for path, sha in meta["inputs_sha256"].items())
        x = load_file(x_path)
        heads = x["head_indices"].tolist()
        assert len(heads) == len(set(heads)) and set(roster) <= set(heads)
        basis = x["X_axes"]
        assert basis.shape == (len(heads), width, 4) and np.isfinite(basis).all()
        np.testing.assert_allclose(basis.transpose(0, 2, 1) @ basis,
                                   np.broadcast_to(np.eye(4), (len(heads), 4, 4)), atol=2e-6)
        basis_spec = {"path": str(x_path), "key": "X_axes", "sha256": digest(x_path)}

        ids = set(cfg["holdout_qids"])
        assert len(ids) == len(cfg["holdout_qids"]) == 2000
        req = indexed(cfg["requests"])
        _, _, _, reviewer = source_tools()
        rubric = crossword_rubric(reviewer)
        native = archived_native(cfg, pipeline, rubric, ids)
        if complete:
            plan = read(folder / "ARMS.json")
            assert native is not None and plan["rubric"] == rubric
            assert plan["basis_origin_sha256"] == digest(align / "SUMMARY.json")
            for arm in plan["arms"]:
                if arm.get("rank4"):
                    assert arm["basis_spec"] == basis_spec
            return report(folder, folder / "scored.jsonl", native, ids, req, roster,
                          Path(cfg["model"]).name, archived=True)
        arms = []
        for word in WORDS:
            if native is None:
                arms.append({"arm": f"{word}_native", "prompt": f"{word}_M", "variant": "free", "condition": "T"})
            whole = patch_arm(f"{word}_full", roster, "T", prompt=f"{word}_M",
                              donor_condition="X", variant="free", family="full_head")
            arms.extend((whole, {**whole, "arm": f"{word}_rank4", "rank4": True,
                                 "basis_spec": basis_spec, "family": "projection"}))
        plan = folder / "ARMS.json"
        consistent(plan, {"arms": arms, "rubric": rubric, "basis_origin_sha256": digest(align / "SUMMARY.json"),
                          "native_reference_sha256": digest(native) if native is not None else None})
        saved = reviewer.SPEC
        reviewer.SPEC = rubric
        try:
            raw, scored = pipeline.evaluate(cfg, req, folder, arms, ("T",), ids, devices, "e2")
        finally:
            reviewer.SPEC = saved
        table, text = report(folder, scored, native or scored, ids, req, roster, Path(cfg["model"]).name)
        return pipeline.seal(stage, plan, raw, scored, table, text, new_responses=len(arms) * len(ids),
                             intervention_responses=len(WORDS) * 2 * len(ids), holdout_questions=len(ids))


if __name__ == "__main__":
    from full_workers import physical_devices

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpus")
    parser.add_argument("--archived-report", action="store_true")
    args = parser.parse_args()
    if not args.gpus and not args.archived_report:
        parser.error("--gpus is required for generation")
    run(() if args.archived_report else tuple(map(str, physical_devices(args.gpus))),
        archived_report=args.archived_report)
