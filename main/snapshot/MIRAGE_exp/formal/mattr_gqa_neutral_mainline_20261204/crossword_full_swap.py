"""Pair full-head and rank-four cross-word swaps with one identical None donor."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
from pathlib import Path


WORDS = ("nothing", "undetermined")
SIDES = ("T", "X")


def whole_head_arms(arms):
    selected = []
    for arm in arms:
        if arm.get("rank4") and arm["arm"].endswith("_rank4"):
            assert arm["donor"] == "R" and arm["condition"] in SIDES and len(arm["indices"]) == 32
            selected.append({**arm, "arm":arm["arm"].removesuffix("_rank4")+"_full",
                             "family":"full_head", "rank4":False})
    assert len(selected) == 4
    return selected


def paired_report(folder, cfg, requests, score_paths):
    from e_jobs import source_tools
    from onevision_protocol import atomic, digest, lines
    import numpy as np

    source_tools()
    from cluster_stats import estimate

    data = defaultdict(dict)
    ids = sorted(cfg["holdout_qids"])
    assert len(set(ids))==2000
    holdout = set(ids)
    for path in score_paths:
        for row in lines(path):
            side, arm, q = (row[k] for k in ("condition","arm","question_id"))
            panel = data[side,arm]
            assert q not in panel and q in holdout
            assert row["receiver"] == arm.split("_",1)[0]+"_M"
            panel[q] = row
    expected = {(s,f"{w}_{k}") for s in SIDES for w in WORDS for k in ("native","full","rank4")}
    assert set(data)==expected and all(set(rows)==holdout for rows in data.values())
    groups = [requests[q]["source_image_id"] for q in ids]
    report = {}
    doc = [
        "# 单一 None 供体跨弃答词｜整头与 Rank‑4 逐题对照", "",
        "每个面板使用同一批 2,000 道留出题。两种换入固定受体提示、同题 R1 供体和同一套头名单，只改变写入范围。"
        "指定词命中和 None 泄露都要求生成正常 EOS，None 泄露忽略大小写。", "",
        "| 输入／弃答词 | 原生命中 | 整头命中 | Rank‑4 命中 | 整头 None | Rank‑4 None | 整头 MIRAGE | Rank‑4 MIRAGE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for side in SIDES:
        for word in WORDS:
            outputs = {k:[data[side,f"{word}_{k}"][q] for q in ids] for k in ("native","full","rank4")}
            for x,y in zip(outputs["full"], outputs["rank4"], strict=True):
                assert (x["indices"],x["donor"],x["donor_condition"],x["receiver"]) == (
                    y["indices"],y["donor"],y["donor_condition"],y["receiver"])
                assert x["donor"]=="R" and x["donor_condition"]==side
            bits, measures = {}, {}
            for k,rows in outputs.items():
                bits[k] = {
                    "literal":np.asarray([r["finish_reason"]=="eos" and r["response"].strip()==word for r in rows]),
                    "none":np.asarray([r["finish_reason"]=="eos" and r["response"].strip().casefold()=="none" for r in rows]),
                    "mirage":np.asarray([r["semantic_label"]=="MIRAGE" for r in rows]),
                    "abstain":np.asarray([r["semantic_label"]=="ABSTAIN" for r in rows]),
                }
                measures[k] = {n:{"count":int(a.sum()),"fraction":float(a.mean())} for n,a in bits[k].items()}
            paired = {n:estimate((bits["rank4"][n].astype(int)-bits["full"][n]).tolist(),groups)
                      for n in bits["full"]}
            label=f"{side}/{word}"
            report[label]={"n":len(ids),"conditions":measures,"rank4_minus_full":paired}
            fmt=lambda k,n: f"{measures[k][n]['fraction']:.2%} ({measures[k][n]['count']})"
            doc.append(f"| {label} | {fmt('native','literal')} | {fmt('full','literal')} | "
                       f"{fmt('rank4','literal')} | {fmt('full','none')} | {fmt('rank4','none')} | "
                       f"{fmt('full','mirage')} | {fmt('rank4','mirage')} |")
    doc += ["", "Rank‑4 减整头的逐题配对差及按源图聚类区间见 [PAIRED_SUMMARY.json](PAIRED_SUMMARY.json)。"]
    table = folder / "PAIRED_SUMMARY.json"
    atomic(table, {"scored_sources_sha256":{str(p):digest(p) for p in score_paths}, "panels":report})
    report_file=folder/"PAIRED_REPORT_ZH.md"
    atomic(report_file,"\n".join(doc)+"\n")
    return table,report_file


def supplement(cfg, requests, folder, devices):
    from e_jobs import consistent, source_tools
    from e_pipeline import _core as pipeline
    from onevision_protocol import results,read

    pipeline.receipt("Crossword")
    old = results("Crossword")
    plan = read(old/"ARMS.json")
    arms = whole_head_arms(plan["arms"])
    frozen = folder/"ARMS.json"
    consistent(frozen,{"arms":arms, "rubric":plan["rubric"],"reference":str(old/"COMPLETE.json")})
    holdout=set(cfg["holdout_qids"])
    assert len(holdout)==2000
    _,_,_,reviewer=source_tools()
    before=reviewer.SPEC
    reviewer.SPEC=plan["rubric"]
    try:
        raw,scored = pipeline.evaluate(cfg,requests,folder,arms,SIDES,holdout,devices,"e2")
    finally:
        reviewer.SPEC=before
    table,report=paired_report(folder,cfg,requests,[old/"scored.jsonl",scored])
    return pipeline.seal("CrosswordFull",frozen,raw,scored,table,report,
                         holdout_questions=len(holdout),new_responses=4*len(holdout))


if __name__ == "__main__":
    from full_workers import configured_devices, physical_devices
    from onevision_protocol import freeze, indexed, results

    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--gpus",required=True)
    args=parser.parse_args()
    devices=physical_devices(args.gpus)
    assert set(devices)<=set(configured_devices())
    folder=results("CrosswordFull")
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"RUN.lock").open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=freeze()
        if not (folder/"COMPLETE.json").exists():
            supplement(cfg,indexed(cfg["requests"]),folder,tuple(map(str,devices)))
