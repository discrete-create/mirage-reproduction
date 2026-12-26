"""Evaluate the five closest archived OneVision norm controls above the 90% floor."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import math
from pathlib import Path

from e1_onevision_norm_backfill import verify_roster


def archived_candidates(archive, target, confirm_ids):
    from onevision_protocol import read

    for path in sorted(archive.glob("WAVE*_confirm_JOBS.json")):
        totals = {}
        for job in read(path)["jobs"]:
            if (job["condition"], job["direction"]) != ("T", "forward"):
                continue
            result = read(job["output"])
            assert job["target"] == target and job["qids"] == result["qids"]
            for row in job["candidates"]:
                k = row["id"]
                state = totals.setdefault(k,{"ids":set(),"target":0.,"group":0.,"indices":row["indices"]})
                assert state["indices"] == row["indices"] and state["ids"].isdisjoint(job["qids"])
                state["ids"].update(job["qids"])
                state["target"] += result["target_sq_sum"]
                state["group"] += result["group_sq_sums"][k]
        for k,state in totals.items():
            assert state["ids"] == confirm_ids and state["target"] > 0
            yield {"id":k,"indices":state["indices"],"rms_ratio":math.sqrt(state["group"]/state["target"])}


def run(devices):
    from e_controls import patch_arm
    from e_jobs import consistent
    from e_pipeline import _core as pipeline
    from onevision_protocol import atomic, digest, freeze, indexed, lines, read, results

    name="E1OneVisionNorm90"
    folder=results(name)
    folder.mkdir(exist_ok=True)
    with (folder/"RUN.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (folder/"COMPLETE.json").exists():
            pipeline.receipt(name)
            return
        cfg=freeze()
        assert cfg["model_key"]=="onevision2"
        archive, supplemental = results("E1"),results("E1OneVisionNormBackfill")
        pipeline.receipt("E1")
        pipeline.receipt("E1OneVisionNormBackfill")
        target=read(archive/"ARMS.json")["rankings"]["T"][:32]
        proof=read(supplemental/"SEARCH_PLAN.json")
        confirm=set(read(archive/"LIVE_NORM.json")["confirmation_ids"])
        assert set(proof["confirm_ids"])==confirm and len(confirm)==80 and proof["target"]==target
        all_rows=[*archived_candidates(archive,target,confirm),
                  *read(supplemental/"CONFIRMATION.json")["results"]]
        heads=cfg["geometry"]["heads"]
        quotas=Counter(x//heads for x in target)
        seen=set()
        selected=[]
        for row in sorted(all_rows,key=lambda r:(abs(r["rms_ratio"]-1),r["id"])):
            if row["rms_ratio"] < .90:
                continue
            key=tuple(sorted(row["indices"]))
            if key in seen:
                continue
            verify_roster(row["indices"],target,quotas,heads)
            selected.append(row)
            seen.add(key)
            if len(selected)==5:
                break
        assert len(selected)==5
        arms=[patch_arm(f"norm90_{i+1}",row["indices"],"T",family="norm",target="full_top32")
              for i,row in enumerate(selected)]
        plan=folder/"ARMS.json"
        ids=set(cfg["holdout_qids"])
        assert len(ids)==2000 and ids.isdisjoint(confirm)
        consistent(plan,{"arms":arms,"selected":selected,"norm_floor":.9,
                         "selection":"closest absolute distance from 1; same-layer quotas and disjoint target",
                         "confirmed_candidates":len(all_rows),"holdout":sorted(ids),
                         "original_receipts":{str(p):digest(p) for p in
                              (archive/"COMPLETE.json",supplemental/"COMPLETE.json")}})
        req=indexed(cfg["requests"])
        raw,scored=pipeline.evaluate(cfg,req,folder,arms,("T",),ids,devices,"gold")
        baseline={}
        for r in lines(archive/"NATIVE_REFERENCE.jsonl"):
            if r["condition"]=="T" and r["arm"]=="M":
                assert r["question_id"] in ids and r["question_id"] not in baseline
                baseline[r["question_id"]]=r["semantic_label"]=="MIRAGE"
        assert set(baseline)==ids
        panels={a["arm"]:{} for a in arms}
        for r in lines(scored):
            a,q=r["arm"],r["question_id"]
            assert r["condition"]=="T" and q in ids and q not in panels[a]
            panels[a][q]=r["semantic_label"]=="MIRAGE"
        base=sum(baseline.values())/len(ids)
        report=["# OneVision E1 有图正向｜90% 范数匹配对照","",
                "在原有 80 道训练确认题上，选与目标扰动范数最接近的五套名单，要求达到目标范数的 90%。"
                "名单逐层匹配头数、与目标头互斥。每套使用相同的全部 2,000 道留出题。","",
                f"原生 MIRAGE 率 {base:.2%}。","",
                "| 对照 | 确认范数比 | MIRAGE | 相对原生降幅 |","|---|---:|---:|---:|"]
        stats={}
        for a,row in zip(arms,selected,strict=True):
            arm=a["arm"]; assert set(panels[arm])==ids
            rate=sum(panels[arm].values())/len(ids)
            stats[arm]={"candidate":row["id"],"rms_ratio":row["rms_ratio"],
                        "mirage":rate,"drop_pp":100*(base-rate)}
            report.append(f"| {arm} | {row['rms_ratio']:.3%} | {rate:.2%} | {(base-rate)*100:+.2f} pp |")
        table,doc=folder/"SUMMARY.json",folder/"REPORT_ZH.md"
        atomic(table,{"native_mirage":base,"controls":stats})
        atomic(doc,"\n".join(report)+"\n")
        pipeline.seal(name,plan,raw,scored,table,doc,new_responses=10000,holdout_questions=2000)


if __name__=="__main__":
    from full_workers import physical_devices
    p=ArgumentParser(description=__doc__)
    p.add_argument("--gpus",required=True)
    run(tuple(map(str,physical_devices(p.parse_args().gpus))))
