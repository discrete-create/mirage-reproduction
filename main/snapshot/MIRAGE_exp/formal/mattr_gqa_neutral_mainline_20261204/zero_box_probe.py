"""Train X/O and mismatched-image/O gates without box-derived labels."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
from pathlib import Path
import os
import random
import time

from onevision_protocol import CONFIG, atomic, digest, indexed, read, results

OUT = results("ZeroBoxProbe")
LAYERS = (18, 19)
VIEWS = ("T", "O", "S")
SEED = 20261205
RECALL = .80


def prepare():
    from PIL import Image
    from sklearn.model_selection import GroupShuffleSplit
    from e_jobs import batches, consistent

    cfg = read(CONFIG)
    pilot = results("ResidualEvidenceProbe")
    path = pilot/"PLAN.json"
    plan = read(path)
    assert read(pilot/"COMPLETE.json")["plan_sha256"] == digest(path)
    assert plan["config_sha256"] == digest(CONFIG) and plan["requests_sha256"] == digest(plan["requests"])
    req = indexed(plan["requests"])
    train, test = sorted(cfg["protocol"]["candidate_qids"]), sorted(cfg["holdout_qids"])
    assert (len(train),len(test)) == (8000,2000)
    split = GroupShuffleSplit(n_splits=1,test_size=.20,random_state=SEED)
    f,c = next(split.split(train,groups=[req[q]["source_image_id"] for q in train]))
    fit, cal = ([train[i] for i in indices] for indices in (f,c))
    source = lambda ids: {req[q]["source_image_id"] for q in ids}
    assert source(fit).isdisjoint(source(cal)) and source(train).isdisjoint(source(test))
    rng, mismatches = random.Random(SEED), {}
    for partition in (fit, cal):
        pools = defaultdict(dict)
        for q in partition:
            row = req[q]
            pools[tuple(row["image_grid_thw"])][row["source_image_id"]] = q
        for q in partition:
            row = req[q]
            source_id,grid = row["source_image_id"],tuple(row["image_grid_thw"])
            pool = [dq for sid,dq in pools[grid].items() if sid!=source_id]
            resized = not pool
            donor_q = rng.choice(pool if pool else [dq for dq in partition
                                                     if req[dq]["source_image_id"] != source_id])
            image = Path(req[donor_q]["paths"]["O"])
            if resized:
                dims = row["source_dimensions"]
                suffix = f"{image.stem}_{dims[0]}x{dims[1]}.png"
                dest = OUT/"resized"/suffix
                dest.parent.mkdir(exist_ok=True,parents=True)
                if not dest.is_file():
                    with Image.open(image) as src:
                        t = dest.with_suffix(".tmp")
                        src.convert("RGB").resize(tuple(dims),Image.Resampling.BICUBIC).save(t,format="PNG")
                        t.replace(dest)
                image = dest
            mismatches[q] = {"donor":donor_q,"path":str(image),"resized":resized,"grid":list(grid)}
    jobs = []
    for view, old_view in (("X","X"),("Mismatch","O")):
        for j in batches({**cfg,"qids":train},req,(old_view,),train):
            name = f"{view}_{j['id']}"
            jobs.append({**j,"condition":view,"id":name,"output":str(OUT/"capture"/f"{name}.npy")})
    assert Counter((j["condition"],q) for j in jobs for q in j["qids"])==dict.fromkeys(
        ((v,q) for v in ("X","Mismatch") for q in train),1)
    record = {"layers":list(LAYERS),"primary":18,"seed":SEED,"recall":RECALL,
              "fit":fit,"calibration":cal,"test":test,"mismatches":mismatches,
              "requests":plan["requests"],"pilot_plan":str(path),"pilot_plan_sha256":digest(path),
              "model_config":str(CONFIG),"model_config_sha256":digest(CONFIG),"jobs":jobs}
    consistent(OUT/"PLAN.json",record)
    return record


def capture(engine,cfg,req,plan,job):
    import numpy as np
    import torch

    view,ids = (job[k] for k in ("condition","qids"))
    try:
        records = req if view=="X" else {q:{**req[q],"image_path":plan["mismatches"][q]["path"]} for q in ids}
        encoded = engine.encode([records[q] for q in ids],cfg["prompts"]["M"],"text" if view=="X" else "image")
        assert bool(encoded["attention_mask"][:,-1].all())
        if view=="Mismatch":
            expected = [plan["mismatches"][q]["grid"] for q in ids]
            assert encoded["image_grid_thw"].tolist()==expected, (job["id"],encoded["image_grid_thw"].tolist(),expected)
        observed = {}

        def hook(layer):
            def save(_m,_a,state):
                value = state[0] if isinstance(state,(tuple,list)) else state
                observed[layer] = value[:,-1,:].to(torch.float16)
            return save

        with torch.inference_mode(), ExitStack() as stack:
            for layer in LAYERS:
                stack.callback(engine.layers[layer-1].register_forward_hook(hook(layer)).remove)
            engine.prefill_logits(encoded)
            return torch.stack([observed[l] for l in LAYERS]).cpu().numpy()
    except torch.cuda.OutOfMemoryError:
        if len(ids)==1:
            raise
    torch.cuda.empty_cache()
    i=len(ids)//2
    return np.concatenate([capture(engine,cfg,req,plan,{**job,"qids":p}) for p in (ids[:i],ids[i:])],1)


def worker(gpu, manifest):
    import numpy as np
    import torch
    from adapter import NativeAdapter

    cfg = read(CONFIG)
    p = OUT/"PLAN.json"
    plan, work = read(p),read(manifest)
    assert work["plan_sha256"]==digest(p) and plan["model_config_sha256"]==digest(CONFIG)
    req=indexed(plan["requests"])
    model=NativeAdapter.from_pretrained(cfg["model"],"cuda:0",torch.bfloat16,cfg["decoder"]["attention_backend"])
    try:
        for job in work["jobs"][gpu]:
            values=capture(model,cfg,req,plan,job)
            assert values.shape==(len(LAYERS),len(job["qids"]),4096) and np.isfinite(values).all()
            out=Path(job["output"])
            out.parent.mkdir(exist_ok=True,parents=True)
            tmp=out.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f,values,allow_pickle=False)
            tmp.replace(out)
    finally:
        model.close()


def dispatch(plan, devices):
    import gpu_supervisor
    from gpu_shared import available_inventory

    pending=[j for j in plan["jobs"] if not Path(j["output"]).is_file()]
    if not pending:
        return
    admitted=available_inventory()
    pools={d:[] for d in devices if int(d) in admitted}
    if not pools:
        raise RuntimeError("No allowed physical GPU currently has enough headroom")
    w=dict.fromkeys(pools,0)
    for j in sorted(pending,key=lambda v:-v["weight"]):
        card=min(w,key=w.get)
        w[card]+=j["weight"]
        pools[card].append(j)
    tag=str(time.time_ns())
    manifest=OUT/"jobs"/f"{tag}.json"
    atomic(manifest,{"plan_sha256":digest(OUT/"PLAN.json"),"jobs":pools})
    gpu_supervisor.HERE=OUT
    gpu_supervisor.supervise("capture",[g for g in pools if pools[g]],tag,
          {g:[str(Path(__file__)), "--worker",g,"--manifest",str(manifest)] for g in pools},
          lambda:{"pending":sum(not Path(j["output"]).is_file() for j in pending)},model_path=read(CONFIG)["model"])


def load_inputs(plan, layer):
    import numpy as np

    train=plan["fit"]+plan["calibration"]
    test=plan["test"]
    train_idx={q:i for i,q in enumerate(train)}
    test_idx={q:i for i,q in enumerate(test)}
    expected={(v,q) for v in VIEWS for q in test} | {(v,q) for v in ("X","Mismatch","O") for q in train}
    seen=set()
    x={v:np.empty((len(train),4096),dtype=np.float32) for v in ("X","Mismatch","O")}
    held={v:np.empty((len(test),4096),dtype=np.float32) for v in VIEWS}
    saved=Path(plan["pilot_plan"])
    assert digest(saved)==plan["pilot_plan_sha256"]
    for jobs, slot in ((read(saved)["jobs"],layer),(plan["jobs"],LAYERS.index(layer))):
        for j in jobs:
            v=j["condition"]
            positions=[(i,q) for i,q in enumerate(j["qids"]) if (v,q) in expected]
            if not positions:
                continue
            values=np.load(j["output"],mmap_mode="r",allow_pickle=False)
            for index,data in ((train_idx,x),(test_idx,held)):
                mapping=[(i,index[q],q) for i,q in positions if q in index]
                if not mapping:
                    continue
                old,new,ids=zip(*mapping,strict=True)
                keys={(v,q) for q in ids}
                assert seen.isdisjoint(keys)
                data[v][list(new)]=values[slot,list(old)]
                seen.update(keys)
    assert seen==expected
    return x,held


def fit_positive(data,test,positive,nfit):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from acl_residual_probe import gate_metrics, select_threshold

    x=np.concatenate([data[positive][:nfit],data["O"][:nfit]])
    y=np.r_[np.ones(nfit),np.zeros(nfit)]
    mean=x.mean(0)
    scale=np.maximum(x.std(0),1e-6)
    classifier=LogisticRegression(C=1/(.01*len(x)),max_iter=1600,tol=1e-6)
    classifier.fit((x-mean)/scale,y)
    decision=lambda states:classifier.decision_function((states-mean)/scale)
    cal=np.column_stack([decision(data[v][nfit:]) for v in (positive,"O")])
    threshold=select_threshold(cal,RECALL)
    score=np.column_stack([decision(test[v]) for v in VIEWS])
    metrics=gate_metrics(score,threshold)
    return {"proxy_train_auc":float(roc_auc_score(y,decision(x))),
            "optimizer_iterations":int(classifier.n_iter_[0]),
            "optimizer_reached_iteration_limit":bool(classifier.n_iter_[0] >= classifier.max_iter),
            "proxy_calibration_auc":float(roc_auc_score(np.broadcast_to([1,0],cal.shape).ravel(),cal.ravel())),
            "proxy_calibration_recall":float((cal[:,0]>threshold).mean()),
            "proxy_calibration_O_false_trigger":float((cal[:,1]>threshold).mean()),
            "threshold":threshold,"zero_shot_test":metrics}, score, (mean,scale,classifier.coef_[0],classifier.intercept_)


def report(plan):
    import numpy as np
    from acl_residual_probe import write_arrays
    from threadpoolctl import threadpool_limits

    summary={}
    doc=["# Qwen3‑VL｜零目标框训练的证据探针","",
         "X 和同尺寸视觉网格的错配图分别作为代理正类，匹配原图 O 为负类。原始 8,000 道训练问题按源图独立划分拟合与校准。",
         "分类器只用这两个代理条件拟合，阈值在相同代理条件上校准到约 80% 召回。T/O/S 全部 2,000 道留出题用于零样本测试。",
         "第 18 块输出是按架构中点预先选定的位置，第 19 块输出对应此前的监督读出位置。","",
         "| 块后 | 正类 | 校准 AUROC | 校准正类召回 | T/O/S AUROC | T 召回 | O 误触发 | S 误触发 |",
         "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for layer in LAYERS:
        train,test=load_inputs(plan,layer)
        for pos in ("X","Mismatch"):
            with threadpool_limits(limits=1):
                r, scores, weights=fit_positive(train,test,pos,len(plan["fit"]))
            summary[f"{layer}/{pos}"]=r
            write_arrays(OUT/f"{layer}_{pos}.npz",question_ids=np.asarray(plan["test"]),scores=scores,
                         mean=weights[0],scale=weights[1],coef=weights[2],bias=weights[3])
            m=r["zero_shot_test"]
            doc.append(f"| {layer} | {pos} | {r['proxy_calibration_auc']:.4f} | "
                       f"{r['proxy_calibration_recall']:.2%} | {m['AUROC']:.4f} | "
                       f"{m['T_recall']:.2%} | {m['O_false_trigger_rate']:.2%} | {m['S_false_trigger_rate']:.2%} |")
    atomic(OUT/"SUMMARY.json",{"fit":len(plan["fit"]),"calibration":len(plan["calibration"]),
           "holdout":len(plan["test"]),"resized_mismatches":sum(x["resized"] for x in plan["mismatches"].values()),
           "models":summary})
    atomic(OUT/"REPORT_ZH.md","\n".join(doc)+"\n")
    atomic(OUT/"COMPLETE.json",{"plan_sha256":digest(OUT/"PLAN.json"),
           "artifacts_sha256":{x.name:digest(x) for x in OUT.iterdir()
                                if x.name in ("SUMMARY.json","REPORT_ZH.md") or x.suffix==".npz"}})
    print("\n".join(doc),flush=True)


if __name__=="__main__":
    from full_workers import physical_devices
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--worker")
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.worker:
        physical_devices(args.worker)
        worker(args.worker,args.manifest)
    else:
        with (OUT/"RUN.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            plan=prepare()
            dispatch(plan,tuple(map(str,physical_devices(args.gpus))))
            report(plan)
