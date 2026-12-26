"""Replay Table 9's remaining selected variants from the frozen E7 activations."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import torch

def source_functions(path):
    # The original in-process functions import no model code. Reuse their bodies
    # so CPU regeneration uses the same numerical operations and objective.
    tree=ast.parse(path.read_text(),filename=str(path))
    names={"fit_l2_logreg_gpu","score_logreg"}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(tree.body)==len(names)
    scope={"np":np,"torch":torch}
    exec(compile(tree,str(path),"exec"),scope)
    return scope["fit_l2_logreg_gpu"],scope["score_logreg"]

def convert(x):
    return np.nan_to_num(x.astype(np.float32),posinf=65504.,neginf=-65504.)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("workspace",type=Path)
    p.add_argument("--model",required=True,choices=("qwen3vl","gemma3_4b"))
    p.add_argument("--threads",type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    model=a.model
    e7=a.workspace/"MIRAGE_ACL_supp_v25"
    f=e7/"E7_probe_generalization"
    g=f/"shards"/model
    shards=4 if model=="qwen3vl" else 3
    labels=np.concatenate([json.loads((g/f"shard_{i}_of_{shards}.done.json").read_text())["my_vva_y"] for i in range(shards)])
    assert len(labels)==1000
    summary=json.loads((f/"SUMMARY.json").read_text())["models"][model]
    fit,score=source_functions(e7/"scripts/run_e7_probe_generalization.py")
    out={"y_vw":labels,"y_gqa":np.r_[np.ones(2000),np.zeros(4000)]}
    base=Path(__file__).resolve().parent/"inputs"
    if model=="gemma3_4b":
        for name,v,binary in (("strong_L2","a_orig_T_vs_OS_lr",False),("TS_LR","b_orig_T_vs_S_lr",True)):
            layer=summary["variants"][v]["selected_layer_by_gqa"]
            keys=["tr_T_ORIG","tr_S_ORIG"] if binary else ["tr_T_ORIG","tr_O_ORIG","tr_S_ORIG"]
            hold=["ho_T_ORIG","ho_O_ORIG","ho_S_ORIG"]
            data={k:[] for k in keys+hold+["vva"]}
            for i in range(shards):
                with np.load(g/f"s{i}/L{layer:02d}.npz",allow_pickle=False) as m:
                    for k,b in data.items(): b.append(convert(m[k]))
            data={k:np.concatenate(vv) for k,vv in data.items()}
            yt=np.r_[np.ones(8000),np.zeros(8000*(len(keys)-1))]
            params=fit(np.concatenate([data.pop(k) for k in keys]),yt,device="cpu")
            out[f"{name}_gqa"]=score(np.concatenate([data[k] for k in hold]),*params)
            out[f"{name}_vw"]=score(data["vva"],*params)
    lo,hi=summary["variants"]["f5_multilayer_unif_T_minus_S_md"]["layers"]
    keys=["tr_T_UNIF","tr_S_UNIF","ho_T_UNIF","ho_O_UNIF","ho_S_UNIF","vva"]
    by_shard={k:[] for k in keys}
    for i in range(shards):
        total={}
        for layer in range(lo,hi+1):
            with np.load(g/f"s{i}/L{layer:02d}.npz",allow_pickle=False) as q:
                for k in keys:
                    arr=convert(q[k])
                    if k in total: total[k]+=arr
                    else: total[k]=arr.astype(np.float64)
        for k in keys: by_shard[k].append((total.pop(k)/(hi-lo+1)).astype(np.float32))
    data={k:np.concatenate(v) for k,v in by_shard.items()}
    d=data.pop("tr_T_UNIF").mean(axis=0,dtype=np.float64)-data.pop("tr_S_UNIF").mean(axis=0,dtype=np.float64)
    d=(d/(np.linalg.norm(d)+1e-12)).astype(np.float32)
    out["multi_gqa"]=np.concatenate([data[k] for k in ("ho_T_UNIF","ho_O_UNIF","ho_S_UNIF")]) @ d
    out["multi_vw"]=data["vva"] @ d
    np.savez_compressed(base/f"{model}_9_selected.npz",**out)
if __name__=="__main__":
    main()
