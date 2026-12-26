"""Score O/S harm with the frozen block-20 residual gate and the existing Rank-4 write."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import os
from pathlib import Path


def bind_generation(folder):
    from e_jobs import _core

    _core.CONFIG = folder / "CAPTURE_CONFIG.json"
    _core.STAGE_SCRIPT = Path(__file__).resolve()
    return _core


def stage_name():
    return "Rank4AlwaysHarm" if os.environ.get("MIRAGE_RANK4_ALWAYS_HARM") == "1" else "Rank4ResidualHarm"


def run(devices):
    import numpy as np
    from e_controls import patch_arm
    from e_jobs import batches, consistent, generate, source_tools
    from e_pipeline import _core as pipeline
    from e_score import score
    from onevision_protocol import atomic, digest, freeze, indexed, lines, read, results

    stage = stage_name()
    always = stage == "Rank4AlwaysHarm"
    edit_name = "rank4_forward" if always else "residual_rank4_gate"
    folder = results(stage)
    folder.mkdir(exist_ok=True)
    with (folder/"RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder/"COMPLETE.json").is_file():
            pipeline.receipt(stage)
            return
        cfg = freeze()
        for prerequisite in ("Rank4Fit", "Rank4Gate", "Native"):
            pipeline.receipt(prerequisite)
        ids = set(cfg["holdout_qids"])
        probe = results("ResidualEvidenceProbe")
        plan_path, weights_path = probe/"PLAN.json", probe/"models/20.npz"
        operating = probe/"L20_RECALL85.json"
        plan, point = read(plan_path), read(operating)
        assert len(ids) == 2000 and set(plan["test_ids"]) == ids
        assert not set(plan["train_ids"]) & ids
        assert read(probe/"SUMMARY.json")["selected_by_cv"] == point["completed_decoder_blocks"] == 20
        assert plan["view_order"] == ["T", "O", "S"]
        expanded = results("NativeSExpanded")
        spec = read(expanded/"CONFIG.json")
        assert all(spec[k] == cfg[k] for k in ("model", "revision", "decoder", "prompts"))
        assert spec["requests"] == plan["requests"] and digest(spec["requests"]) == plan["requests_sha256"]
        req = indexed(spec["requests"])
        views = ("O", "S")
        assert all(Path(req[q]["paths"][v]).is_file() for q in ids for v in views)
        gate = {}
        if not always:
            threshold = point["calibrated_on_training_oof"]["threshold"]
            with np.load(weights_path, allow_pickle=False) as z:
                oof, test = z["oof_scores"], z["test_scores"]
            assert oof.shape == (8000,3) and test.shape == (2000,3)
            assert float(np.partition(oof[:,0], 1200)[1200]) == threshold
            gates = np.exp(-np.logaddexp(0, -(test.astype(float)-threshold)))
            assert np.isfinite(gates).all()
            gates_path = folder/"GATES.json"
            consistent(gates_path, {"probe":"block20_full_residual","threshold":threshold,
                      "gains":{v:dict(zip(plan["test_ids"],gates[:,i].tolist(),strict=True))
                               for i,v in enumerate(views,1)},
                      "provenance":{str(p):digest(p) for p in (plan_path,weights_path,operating)}})
            gate = {"gate":{"path":str(gates_path),"sha256":digest(gates_path)}}
        roster = pipeline.get_ranks(results("MAttr"))["T"][:32]
        fresh_views = ("S",) if always else views
        arms = [{**patch_arm(edit_name,roster,v),"rank4":True,**gate} for v in fresh_views]
        old = results("Rank4Gate")
        source = expanded/"SCORED.jsonl"
        native_sha = read(expanded/"COMPLETE.json")["artifacts_sha256"][str(source)]
        assert digest(source) == native_sha
        refs = []
        for v,path in (("O",old/"REFERENCES.jsonl"),("S",source)):
            for r in lines(path):
                if r["condition"] == v and r["arm"] == "M" and r["question_id"] in ids:
                    r.pop("native_semantic_behavior",None)
                    refs.append(r)
        assert len(refs) == 4000 and {(r["condition"],r["question_id"]) for r in refs} == {
            (v,q) for v in views for q in ids}
        if always:
            archived = [r for r in lines(old/"scored.jsonl")
                        if r["condition"] == "O" and r["arm"] == edit_name]
            assert len(archived) == 2000 and {r["question_id"] for r in archived} == ids
            assert all((r["receiver"],r["donor"],r["donor_condition"],r["indices"]) ==
                       ("M","R","O",roster) for r in archived)
            refs.extend(archived)
        reference = folder/"REFERENCES.jsonl"
        consistent(reference,refs,jsonl=True)
        resolved_cfg = {**cfg,"requests":spec["requests"]}
        consistent(folder/"CAPTURE_CONFIG.json",resolved_cfg)
        bind_generation(folder)
        raw = generate(resolved_cfg,req,folder,batches(resolved_cfg,req,fresh_views,ids),arms,devices)
        scored = score({**cfg,"requests":spec["requests"]},raw,devices,"gold",references=(reference,))
        source_tools()
        from cluster_stats import estimate

        data = {}
        for r in lines(scored):
            key = r["condition"],r["arm"],r["question_id"]
            assert key not in data
            data[key] = r
        assert set(data) == {(v,a,q) for v in views for a in ("M",edit_name) for q in ids}
        results_by_view = {}
        report = ["# 第 7 步｜第 20 块残差门控在证据充分图上的误伤","",
                  "阈值用训练侧五折分数校准到 85% T 召回，再冻结用于留出集。使用与旧门控一致的 Top‑32 和 Rank‑4 写入。",
                  "每种图用完整 2,000 道留出题。误伤指原本答对，干预后失去正确性。","",
                  "| 图像 | 原生正确 | 干预后正确 | 误伤 / 原本答对 | 其中变弃答 | 原本错后改对 |",
                  "|---|---:|---:|---:|---:|---:|"]
        if always:
            report[:3] = ["# 第 7 步｜常开 Rank‑4 在证据充分图上的误伤","",
                          "每题施加完整 Rank‑4 增量。复用原图结果，新增异位黑框的 2,000 道留出题。"]
        ordered = sorted(ids)
        for v in views:
            native = [data[v,"M",q] for q in ordered]
            edited = [data[v,edit_name,q] for q in ordered]
            a,b = (np.array([r["semantic_gold"] for r in panel],dtype=bool) for panel in (native,edited))
            hurt = a & ~b
            abstain = np.array([r["semantic_label"]=="ABSTAIN" for r in edited])
            fixed = ~a & b
            grouped = Counter(req[q]["sham_geometry"]["kind"] for q,h in zip(ordered,hurt) if v=="S" and h)
            result = {"n":len(ids),"native_correct":int(a.sum()),"gated_correct":int(b.sum()),
                      "lost_native_correct":int(hurt.sum()),"lost_to_abstain":int((hurt&abstain).sum()),
                      "gained_correct":int(fixed.sum()),"harm_rate":float(hurt.sum()/a.sum()),
                      "accuracy_delta":estimate((b.astype(int)-a).tolist(),[req[q]["source_image_id"] for q in ordered]),
                      "harm_by_sham_geometry":dict(grouped)}
            results_by_view[v] = result
            report.append(f"| {v} | {a.mean():.2%} | {b.mean():.2%} | {hurt.sum()}/{a.sum()} ({result['harm_rate']:.2%}) | "
                          f"{result['lost_to_abstain']} | {fixed.sum()} |")
        report.extend(("", "S 的 2,000 道题均有图像文件。其中 3 道无可用背景面积，按既定协议在 S 条件保留原图像素。"))
        table, doc = folder/"SUMMARY.json", folder/"REPORT_ZH.md"
        atomic(table,results_by_view)
        atomic(doc,"\n".join(report)+"\n")
        artifacts = (raw,scored,reference,table,doc)
        if not always:
            artifacts += (gates_path,)
        pipeline.seal(stage,*artifacts,holdout_questions=2000,new_responses=2000 if always else 4000)


if __name__ == "__main__":
    from full_workers import configured_devices, physical_devices
    from onevision_protocol import read, results
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","worker"),default="run",nargs="?")
    parser.add_argument("--gpus")
    parser.add_argument("--jobs",type=Path)
    parser.add_argument("--gpu")
    args=parser.parse_args()
    if args.action=="worker":
        assert int(args.gpu) in configured_devices()
        core=bind_generation(results(stage_name()))
        core.worker(read(core.CONFIG),args.jobs,args.gpu)
    else:
        run(tuple(map(str,physical_devices(args.gpus))))
