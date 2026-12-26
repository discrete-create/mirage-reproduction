"""Compare same-question R1 states within and across T and X recipients."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
from pathlib import Path


VIEWS = {"T": "X", "X": "T"}
PRIMARY = {"T": "image_top32", "X": "text_top32"}
NAMES = {
    "image_top32": "有图 Top‑32", "text_top32": "无图 Top‑32", "intersection": "交集",
    "union": "并集", "image_only": "有图独有", "text_only": "无图独有",
}


def head_rosters(cfg, pipeline):
    from onevision_protocol import results

    pipeline.receipt("MAttr")
    ranks = pipeline.get_ranks(results("MAttr"))
    geometry = cfg["geometry"]
    count = geometry.get("components", geometry["layers"] * geometry["heads"])
    if set(ranks) != set(VIEWS):
        raise ValueError("T and X MAttr head rankings are required")
    t, x = (set(ranks[side][:32]) for side in VIEWS)
    if any(len(roster) != 32 or not all(0 <= h < count for h in roster) for roster in (t, x)):
        raise ValueError("Each MAttr ranking must supply 32 unique, valid attention heads")
    return dict(image_top32=sorted(t), text_top32=sorted(x), intersection=sorted(t & x),
                union=sorted(t | x), image_only=sorted(t - x), text_only=sorted(x - t))


def references(pipeline, rosters):
    from onevision_protocol import read, results

    pipeline.receipt("Native")
    pipeline.receipt("E1")
    sources = [(results("Native") / "scored.jsonl", "native")]
    archive = results("E5")
    if (archive / "COMPLETE.json").is_file():
        pipeline.receipt("E5")
        if read(archive / "ARMS.json")["rosters"] != rosters:
            raise ValueError("Archived E5 head sets differ from the frozen MAttr rosters")
        sources.extend((archive / name, "same") for name in ("E1_REFERENCE.jsonl", "scored.jsonl"))
        reused = {(side, name) for side in VIEWS for name in NAMES}
    else:
        sources.append((results("E1") / "scored.jsonl", "e1"))
        reused = set(PRIMARY.items())
    return sources, reused


def report(folder, sources, ids, req, rosters, model, *, archived=False):
    from e_jobs import source_tools
    from onevision_protocol import atomic, digest, lines

    source_tools()
    from cluster_stats import estimate

    panels = defaultdict(dict)
    expected = {(side, donor, name) for side in VIEWS for donor in VIEWS for name in NAMES}
    expected.update((side, None, "M") for side in VIEWS)
    for path, kind in sources:
        for row in lines(path):
            side, arm, q = (row[k] for k in ("condition", "arm", "question_id"))
            if kind == "generated":
                _, arm = arm.split("_", 1)
            if side not in VIEWS or q not in ids:
                continue
            if kind == "e1" and arm == "full_top32":
                arm = PRIMARY[side]
            elif kind == "e1" or (kind == "native" and arm != "M"):
                continue
            if arm not in ({"M"} if kind == "native" else rosters):
                continue
            donor = row["donor_condition"]
            if arm == "M":
                assert row["receiver"] == "M" and donor is None
            else:
                assert row["receiver"] == "M" and row["donor"] == "R"
                assert set(row["indices"]) == set(rosters[arm])
                assert donor == {"e1": side, "same": side, "cross": VIEWS[side]}.get(kind, donor)
                if kind == "generated":
                    assert row["arm"] == f"{donor}_{arm}"
            cell = panels[side, donor, arm]
            assert q not in cell
            cell[q] = row
    assert set(panels) == expected and all(set(cell) == ids for cell in panels.values())

    questions = sorted(ids)
    groups = [req[q]["source_image_id"] for q in questions]
    doc = [f"# {model} E5｜跨模态 R1 激活交换", "",
           "每格均覆盖完整留出集。固定受体 M，在末位有效 prefill、W_O 前更换同题 R1 整头输出。"
           "严格 None 要求完整回答以 EOS 结束。", "",
           "| 受体 | 供体 | 头名单 | 头数 | MIRAGE | 严格 None | 相对原生 MIRAGE 降幅（百分点） |",
           "|---|---|---|---:|---:|---:|---:|"]
    output = {}

    def vectors(cell):
        rows = [cell[q] for q in questions]
        return {
            "mirage": [int(row["semantic_label"] == "MIRAGE") for row in rows],
            "strict_none": [int(row["finish_reason"] == "eos" and row["response"].strip() == "None")
                            for row in rows],
            "strict_none_casefold": [int(row["finish_reason"] == "eos" and row["response"].strip().casefold() == "none")
                                     for row in rows],
            "semantic_abstain": [int(row["semantic_label"] == "ABSTAIN") for row in rows],
        }

    def counts(values):
        return {label: sum(flags) for label, flags in values.items()}

    for side in VIEWS:
        native = vectors(panels[side, None, "M"])
        nc = counts(native)
        output[f"{side}/M"] = {"n": len(ids), **nc}
        doc.append(f"| {side}/M | 原生 | — | — | {nc['mirage']/len(ids):.2%} | "
                   f"{nc['strict_none']/len(ids):.2%} | — |")
        for donor in VIEWS:
            for name in NAMES:
                data = vectors(panels[side, donor, name])
                dc = counts(data)
                difference = [a - b for a, b in zip(native["mirage"], data["mirage"], strict=True)]
                reduction = 100 * sum(difference) / len(ids)
                output[f"{donor}_R_to_{side}_M/{name}"] = {
                    "n": len(ids), "heads": len(rosters[name]), **dc,
                    "mirage_reduction_pp": reduction,
                    "mirage_reduction": estimate(difference, groups, paired=False),
                }
                doc.append(f"| {side}/M | {donor}/R1 | {NAMES[name]} | {len(rosters[name])} | "
                           f"{dc['mirage']/len(ids):.2%} | {dc['strict_none']/len(ids):.2%} | {reduction:.2f} |")
    table, text = ((folder / "PROTOCOL_SUMMARY.json", folder / "PROTOCOL_REPORT_ZH.md")
                   if archived else (folder / "SUMMARY.json", folder / "REPORT_ZH.md"))
    atomic(table, {"source_sha256": {str(p): digest(p) for p, _ in sources}, "panels": output})
    atomic(text, "\n".join(doc) + "\n")
    return table, text


def run(devices, *, archived_report=False):
    from e_controls import patch_arm
    from e_jobs import consistent
    from e_pipeline import _core as pipeline
    from onevision_protocol import CONFIG, digest, freeze, indexed, read, results

    stage = "E5CrossDonors"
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
            raise ValueError("The archived report requires a completed E5CrossDonors run")
        cfg = read(CONFIG) if complete else freeze()
        rosters = head_rosters(cfg, pipeline)
        sources, reused = references(pipeline, rosters)
        ids = set(cfg["holdout_qids"])
        assert len(ids) == len(cfg["holdout_qids"]) == 2000
        req = indexed(cfg["requests"])
        model = Path(cfg["model"]).name
        plan = folder / "ARMS.json"
        if complete:
            assert read(plan)["rosters"] == rosters
            return report(folder, [*sources, (folder / "scored.jsonl", "cross")], ids, req, rosters,
                          model, archived=True)
        arms = [
            patch_arm(f"{donor}_{name}", rosters[name], side, target=name, donor_condition=donor)
            for side in VIEWS for donor in VIEWS for name in NAMES
            if donor != side or (side, name) not in reused
        ]
        consistent(plan, {"arms": arms, "rosters": rosters,
                          "references_sha256": {str(path): digest(path) for path, _ in sources}})
        raw, scored = pipeline.evaluate(cfg, req, folder, arms, tuple(VIEWS), ids, devices, "gold")
        table, doc = report(folder, [*sources, (scored, "generated")], ids, req, rosters, model)
        return pipeline.seal(stage, plan, raw, scored, table, doc,
                             holdout_questions=len(ids), new_responses=len(arms) * len(ids))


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
