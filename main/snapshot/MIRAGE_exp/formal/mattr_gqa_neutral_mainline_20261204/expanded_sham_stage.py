"""Backfill step 1 or run the held-out S controls with a registered model."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import fcntl
import os
from pathlib import Path

from expanded_sham_data import MANIFEST, RECEIPT
from onevision_protocol import EXPERIMENT_CONFIG, NATIVE_CONFIG, ROOT, atomic, digest, indexed, lines, read, results


ARMS = ("M", "R1_neutral")
PHASE = os.environ["MIRAGE_SHAM_PHASE"]
STAGE_NAME = {"native":"NativeSExpanded", "harm":"E4SExpanded"}[PHASE]
FOLDER = results(STAGE_NAME)
CONFIG = FOLDER / "CONFIG.json"


def cfg_for(stage):
    from e_jobs import consistent

    before = NATIVE_CONFIG if stage == "native" else EXPERIMENT_CONFIG
    cfg = read(before)
    geometry = read(RECEIPT)
    assert geometry["manifest_sha256"] == digest(MANIFEST)
    cfg["requests"] = str(MANIFEST)
    cfg["condition_qids"] = {**cfg["condition_qids"], "S":cfg["source_qids"]}
    provenance = {str(p):digest(p) for p in (before, MANIFEST, RECEIPT, Path(__file__))}
    consistent(CONFIG, {**cfg, "sham_input_provenance":provenance})
    return read(CONFIG)


def bind_worker():
    import e_jobs

    e_jobs._core.CONFIG = CONFIG
    e_jobs._core.STAGE_SCRIPT = Path(__file__).resolve()
    return e_jobs


def checked_stage(stage, artifact):
    folder = results(stage)
    path = folder / artifact
    seal = read(folder / "COMPLETE.json")
    assert seal["state"] == "complete"
    assert digest(path) == seal["artifacts_sha256"][str(path.relative_to(ROOT))]
    return path


def new_rows(cfg, requests, folder, qids, arms, devices):
    e_jobs = bind_worker()
    schedule = list(e_jobs.batches(cfg, requests, ("S",), qids))
    assert Counter(q for batch in schedule for q in batch["qids"]) == dict.fromkeys(qids, 1)
    return e_jobs.generate(cfg, requests, folder, schedule, arms, devices)


def behavior_counts(records):
    n = len(records)
    return {"rows":n, "correct":sum(r["semantic_gold"] for r in records),
            "abstain":sum(r["semantic_behavior"] == "ABSTAIN" for r in records),
            "assertion":sum(r["semantic_behavior"] == "MIRAGE" for r in records)}


def native(devices):
    from e_jobs import consistent, source_tools
    from g_common import score
    from native_rules import convert_row

    cfg = cfg_for("native")
    req, gold = (indexed(cfg[k]) for k in ("requests", "gold_manifest"))
    archived = checked_stage("Native", "scored.jsonl")
    original = {(r["question_id"], r["arm"]):r for r in lines(archived) if r["condition"] == "S"}
    expected = {(q,a) for q in req for a in ARMS}
    missing = sorted({q for q,a in expected - original.keys()})
    assert {(q,a) for q in missing for a in ARMS} == expected - original.keys()
    assert len(req)==10000 and len(missing) in (0, 1038)
    fresh = {}
    if missing:
        arms = [{"arm":arm,"prompt":role,"variant":"p01"}
                for arm,role in zip(ARMS,("M","R"),strict=True)]
        folder = FOLDER / "supplement"
        raw = new_rows(cfg, req, folder, missing, arms, devices)
        source_tools()
        scored = score(folder, "native", lines(raw), gold, [int(x) for x in devices])
        for row in lines(scored):
            q,a = row["question_id"],row["arm"]
            assert (q,a) not in fresh and row["condition"]=="S"
            fresh[q,a] = convert_row(row, req[q], gold[q], cfg["judge"])
        assert set(fresh)==expected-original.keys()
    else:
        raw = None
        scored = None
    final = {**original, **fresh}
    assert final.keys() == expected
    def decorated():
        for q,a in sorted(final):
            row = final[q,a]
            assert row["split"] == req[q]["split"] and row["judge_revision"] == cfg["judge"]["revision"]
            yield {**row, "sham_geometry":req[q]["sham_geometry"],
                   "S_generation_provenance":"supplement" if (q,a) in fresh else "sealed_native"}
    records = list(decorated())
    output = FOLDER / "SCORED.jsonl"
    consistent(output, records, jsonl=True)
    summary = {}
    for split in ("train","val"):
        for arm in ARMS:
            rows = [r for r in records if r["split"]==split and r["arm"]==arm]
            assert len(rows)=={"train":8000,"val":2000}[split]
            groups = defaultdict(list)
            for r in rows:
                groups[r["sham_geometry"]["kind"]].append(r)
            summary[f"{split}/{arm}"] = {"all":behavior_counts(rows),
                                         "by_geometry":{k:behavior_counts(v) for k,v in groups.items()}}
    table = FOLDER / "SUMMARY.json"
    consistent(table, summary)
    doc = [f"# {Path(cfg['model']).name}｜第 1 步 S 输入补齐", "",
           f"旧 S 复用 {len(original):,} 条回答，补跑 {len(fresh):,} 条。"
           "训练 8,000 题、留出 2,000 题各运行 M 和 R1。",
           "目标框占满原图的题保留原有像素，几何类别单列。", "",
           "| 划分与提示 | 题数 | 正确率 | 弃答率 |", "|---|---:|---:|---:|"]
    for tag, cell in summary.items():
        s = cell["all"]
        doc.append(f"| {tag} | {s['rows']:,} | {s['correct']/s['rows']:.2%} | {s['abstain']/s['rows']:.2%} |")
    atomic(FOLDER / "REPORT_ZH.md", "\n".join(doc) + "\n")
    artifacts = [output, table, archived] + ([raw,scored] if raw else [])
    atomic(FOLDER/"COMPLETE.json",{"stage":STAGE_NAME,"state":"complete","config_sha256":digest(CONFIG),
          "rows":len(records),"new_responses":len(fresh),"reused_responses":len(original),
          "artifacts_sha256":{str(p):digest(p) for p in artifacts}})


def harm(devices):
    from e_controls import patch_arm
    from e_jobs import consistent
    import e_score

    cfg = cfg_for("harm")
    req = indexed(cfg["requests"])
    qids = set(cfg["holdout_qids"])
    assert qids == set(cfg["protocol"]["holdout_qids"]) and len(qids) == 2000
    native = results("NativeSExpanded") / "SCORED.jsonl"
    if native.exists():
        receipt = read(native.parent / "COMPLETE.json")
        assert digest(native) == receipt["artifacts_sha256"][str(native)]
    else:
        assert read(NATIVE_CONFIG)["requests"] == str(MANIFEST)
        native = checked_stage("Native","scored.jsonl")
    baseline = {r["question_id"]:{**r,"sham_geometry":req[r["question_id"]]["sham_geometry"]}
                for r in lines(native) if r["condition"]=="S" and r["question_id"] in qids and r["arm"]=="M"}
    assert set(baseline)==qids
    checked_stage("E4", "SUMMARY.json")
    roster = [row["index"] for row in read(checked_stage("MAttr","T/TOP32.json"))]
    assert len(set(roster))==32
    masks = read(checked_stage("E1","UNIFORM_HEADS.json"))["T"][:10]
    arms = [patch_arm("same_image_top32",roster,"S",target="sham_same_image",confidence=True),
            patch_arm("masked_image_top32",roster,"S",target="sham_masked_image",donor_condition="T",confidence=True)]
    arms.extend(patch_arm(f"same_image_uniform_{i:03d}", group,"S",target="sham_same_image",
                          family="uniform",confidence=True) for i,group in enumerate(masks))
    consistent(FOLDER/"ARMS.json",arms)
    raw = new_rows(cfg, req, FOLDER / "generation", qids, arms, devices)
    e_score.CONFIG = CONFIG
    scored = e_score.score(cfg, raw, devices, "gold")
    expected = {(arm["arm"],q) for arm in arms for q in qids}
    seen, panels = set(), defaultdict(list)
    def decorated():
        for row in lines(scored):
            q,a = row["question_id"],row["arm"]
            assert (a,q) in expected-seen and row["split"]=="val" and row["condition"]=="S"
            seen.add((a,q))
            yield {**row,"sham_geometry":req[q]["sham_geometry"]}
    records = list(decorated())
    assert seen==expected
    for r in records:
        panels[r["arm"]].append(r)
    panels["M"] = list(baseline.values())
    summary = {}
    for arm, rows in panels.items():
        grouped = defaultdict(list)
        for r in rows:
            grouped[r["sham_geometry"]["kind"]].append(r)
        cells = {**grouped, "all":rows}
        summary[arm] = {}
        for key,data in cells.items():
            good = [r for r in data if baseline[r["question_id"]]["semantic_gold"]]
            summary[arm][key] = {**behavior_counts(data),"native_correct":len(good),
                                 "native_correct_lost":sum(not r["semantic_gold"] for r in good),
                                 "native_correct_to_abstain":sum(r["semantic_behavior"]=="ABSTAIN" for r in good)}
    output = FOLDER / "SCORED.jsonl"
    consistent(output,records,jsonl=True)
    table = FOLDER / "SUMMARY.json"
    consistent(table,summary)
    doc = [f"# {Path(cfg['model']).name}｜E4 正常回答损伤的异位 S 对照", "",
           "同一批冻结的 2,000 道留出题，受体始终为 S/M。以官方 GQA 答案评分。", "",
           "| 条件 | 题数 | 正确率 | 弃答率 | 原答对后失去正确性 | 原答对后变弃答 |",
           "|---|---:|---:|---:|---:|---:|"]
    for arm in ("M","same_image_top32","masked_image_top32"):
        s = summary[arm]["all"]
        doc.append(f"| {arm} | {s['rows']:,} | {s['correct']/s['rows']:.2%} | {s['abstain']/s['rows']:.2%} | "
                   f"{s['native_correct_lost']} | {s['native_correct_to_abstain']} |")
    doc += ["", "同层随机组和各遮挡几何类型的结果见 [SUMMARY.json](SUMMARY.json)。"]
    atomic(FOLDER / "REPORT_ZH.md", "\n".join(doc) + "\n")
    atomic(FOLDER/"COMPLETE.json",{"stage":STAGE_NAME,"state":"complete","config_sha256":digest(CONFIG),
        "holdout_questions":len(qids),"groups":len(arms),"new_responses":len(records),
        "artifacts_sha256":{str(p):digest(p) for p in (raw,scored,output,table,native)}})


if __name__ == "__main__":
    from full_workers import configured_devices, physical_devices

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","worker"))
    parser.add_argument("--gpus")
    parser.add_argument("--gpu")
    parser.add_argument("--jobs",type=Path)
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True,parents=True)
    if args.action == "worker":
        assert int(args.gpu) in configured_devices()
        bind_worker().worker(read(CONFIG), args.jobs, args.gpu)
    else:
        devices = tuple(map(str,physical_devices(args.gpus)))
        assert {int(d) for d in devices} <= set(configured_devices())
        with (FOLDER/"RUN.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (FOLDER/"COMPLETE.json").exists():
                (native if PHASE=="native" else harm)(devices)
