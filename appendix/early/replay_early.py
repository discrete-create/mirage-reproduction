"""Recompute v13 Tables 6–15 from portable observations in inputs/."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

MODELS=("qwen3vl","gemma3_4b")

def json_read(p):
    return json.loads(p.read_text())

def archive(p):
    with np.load(p,allow_pickle=False) as a:
        return dict(a)

def ci(x):
    finite=np.asarray(x)[np.isfinite(x)]
    return np.percentile(finite,[2.5,97.5]).tolist() if len(finite) else None

def auc(y,s,resamples=0):
    y=np.asarray(y,dtype=int)
    s=np.asarray(s,dtype=float)
    value=float(roc_auc_score(y,s))
    if not resamples: return value
    rng=np.random.default_rng(0)
    dist=[]
    for _ in range(resamples):
        ix=rng.integers(len(y),size=len(y))
        if y[ix].min()!=y[ix].max():
            dist.append(roc_auc_score(y[ix],s[ix]))
    return dict(estimate=value,ci95=ci(dist))

def rate(x):
    return 100*float(np.mean(x))

def cluster_weights(groups,size=10000):
    _,ix=np.unique(groups,return_inverse=True)
    counts=np.bincount(ix)
    n=len(counts)
    draws=np.random.default_rng(0).multinomial(n,np.full(n,1/n),size=size)
    total=draws@counts
    def means(x):
        return draws@np.bincount(ix,weights=x,minlength=n)/total
    return means

def ratio(n,d,means):
    boot_d=means(d)
    mask=np.abs(boot_d)>1e-12
    value=100*float(np.mean(n)/np.mean(d)) if abs(np.mean(d))>1e-12 else None
    return dict(estimate=value,ci95=ci(100*means(n)[mask]/boot_d[mask]))

def lift(data):
    return {k:np.asarray(v) for k,v in data.items()}

def path_arrays(p, metric):
    z=archive(p)
    return dict(zip(z['arms'],z[metric].T.astype(float),strict=True))

def retained(panel, n, d, means):
    return dict(hx_abs=float(d.mean()),shared_abs=float(n.mean()),**ratio(n,d,means))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--inputs",type=Path,default=Path(__file__).resolve().parent/"inputs")
    cli.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"results.json")
    cli.add_argument("--skip-auc-ci",action="store_true",help="Skip Table 7 AUROC bootstrap for quick inspection.")
    args=cli.parse_args()
    inp=args.inputs
    counts=0 if args.skip_auc_ci else 2000
    image=json_read(inp/"images.json")
    image_ids=[image[q] for q in sorted(image)]
    path_boot=cluster_weights(image_ids)
    h=json_read(inp/"human_labels.json")
    def canonical(label):
        label = label.upper()
        if label in ("MIRAGE","ASSERTION","ASSERT_ATTRIBUTE"): return "ASSERT_ATTRIBUTE"
        if label in ("INSUFFICIENT","ABSTAIN"): return "ABSTAIN"
        return "OTHER"

    def agreement(a,b):
        classes=sorted(set(a)|set(b))
        ca=np.array([classes.index(x) for x in a])
        cb=np.array([classes.index(x) for x in b])
        estimate=float(cohen_kappa_score(a,b))
        ix=np.random.default_rng(0).integers(len(a),size=(10000,len(a)))
        po=(ca[ix]==cb[ix]).mean(axis=1)
        pe=sum((ca[ix]==i).mean(axis=1)*(cb[ix]==i).mean(axis=1) for i in range(len(classes)))
        kappa=np.divide(po-pe,1-pe,out=np.ones_like(po),where=~np.isclose(pe,1))
        return dict(n=len(a),agree=int(sum(x==y for x,y in zip(a,b))),kappa=estimate,kappa_ci95=ci(kappa))

    slices={key:[r for r in h if r[field]==key] for field in ("model","stratum") for key in {r[field] for r in h}}
    slices["overall"]=h
    result={str(t):{} for t in range(4,16)}
    result["4"]={"kind":"protocol index"}
    result["5"]={"kind":"prompt document","specification":json_read(inp/"prompts.json")}
    result["6"]={}
    original=json_read(inp/"human_comparator_archive.json")
    for name,subset in slices.items():
        a=[canonical(r["human1"]) for r in subset]
        result["6"][name]={judge:agreement(a,[canonical(r[judge]) for r in subset])
                           for judge in ("human2","torchcast","rule")}
        if name=="overall":
            reference=original["overall_human_vs_torchcast"]
        elif name in MODELS:
            reference=original["by_model"][name]["human_vs_torchcast"]
        else:
            reference=original["by_stratum"][name]["human_vs_torchcast"]
        result["6"][name]["archived_torchcast_ci95"]=reference["kappa_ci95"]
    old_e7=json_read(inp/"e7_archive.json")["models"]
    for model in MODELS:
        print("Replay",model,flush=True)
        w2=json_read(inp/f"{model}_7.json")
        w3=json_read(inp/f"{model}_8_9.json")
        b7={}
        for mode,arr in w2["controls"].items():
            arr=sorted(arr,key=lambda r:r["y"],reverse=True)
            yy=[r["y"] for r in arr if r["keep"]]
            assert len(arr)%2==0
            b7[mode]={"pairs":len(arr)//2,"positive":sum(yy),"negative":len(yy)-sum(yy),
                      "audit_rate":[rate([r["audit"] for r in arr if r["y"]==y]) for y in (1,0)]}
            for key in ("sLR","sMD","margin","confidence","vision"):
                b7[mode][key]=auc(yy,[r[key] for r in arr if r["keep"]],counts if key=="sLR" else 0)
        all_geom=w2["geom_test"]
        x=np.asarray([r["x"] for r in all_geom])
        y=np.asarray([r["y"] for r in all_geom])
        gtrain=w2["geom_train"]
        train_x=[r[1] for r in gtrain]
        ss=StandardScaler().fit(train_x)
        geometry=LogisticRegression(C=1.0).fit(ss.transform(train_x),[r[0] for r in gtrain])
        ex=[r for r in all_geom if r["exact"]]
        b7["exact_area"]={"questions":w2["n_exact"],**{s:auc([r["y"] for r in ex],[r[s] for r in ex],counts if s=="sLR" else 0) for s in ("sLR","sMD","margin")}}
        b7["geometry_adjusted"]={"questions":w2["n_geom_questions"],"geometry_only":auc(y,geometry.predict_proba(ss.transform(x))[:,1])}
        for s in ("sLR","sMD"):
            z=np.array([r[s] for r in all_geom])
            b7["geometry_adjusted"][s]=auc(y,z-LinearRegression().fit(x,z).predict(x),counts if s=="sLR" else 0)
        z=np.array([r["sLR"] for r in all_geom])
        ed=np.quantile(x[:,2],[0,.25,.5,.75,1])
        ed[-1]+=1e-6
        b7["centrality_quartile_mean"]=float(np.mean([auc(y[k],z[k]) for lo,hi in zip(ed[:-1],ed[1:]) if (k:=(x[:,2]>=lo)&(x[:,2]<hi)).any()]))
        result["7"][model]=b7
        b8={}
        for name,neg in (("GQA-A","O"),("GQA-B","S")):
            arr=[r for r in w3["gqa"] if r["view"] in ("T",neg) and r["assertion"]]
            yy=[r["view"]=="T" for r in arr]
            metrics=("sLR","sMD","margin","confidence")
            b8[name]=dict(n=len(yy),**{s:auc(yy,[r[s] for r in arr]) for s in metrics})
            if neg=="S":
                comparison=[r for r in w3["gqa"] if r["view"] in ("T","S") and r["non_abstention"]]
                b8[name].update({s:auc([r["view"]=="T" for r in comparison],[r[s] for r in comparison])
                                 for s in ("vision","vischeck")})
                b8[name]["n_vision_vischeck"]=len(comparison)
        for name,soft in (("VW-A",False),("VW-B",True)):
            arr=[r for r in w3["vizwiz"] if r["assertion"] and (not soft or r["y"] or r["accuracy"]>=.3)]
            metrics=("sLR","sMD","margin","confidence","vision","vischeck","indomain_vision") if not soft else ("sLR","sMD","margin","confidence")
            b8[name]=dict(n=len(arr),**{s:auc([r["y"] for r in arr],[r[s] for r in arr]) for s in metrics})
        result["8"][model]=b8
        # The policy of layer selection and score generation is unchanged. These
        # estimates are calculated only for variants with per-item input scores.
        a=w3["gqa"]; v=w3["vizwiz"]
        e=old_e7[model]
        v9={
            "frozen_LR":dict(gqa=auc([r["view"]=="T" for r in a],[r["sLR"] for r in a]),
                             vw=auc([r["y"] for r in v],[r["sLR"] for r in v])),
            "vision_only":dict(gqa=auc([r["view"]=="T" for r in a if r["view"]!="O"],[r["vision"] for r in a if r["view"]!="O"]),
                               vw=auc([r["y"] for r in v],[r["vision"] for r in v])),
        }
        # The Table 9 dMD variant is the exact score in the conditional-AUC cache.
        v9["dMD_main"]=dict(gqa=auc([r["view"]=="T" for r in a],[r["sMD"] for r in a]),
                            vw=auc([r["y"] for r in v],[r["sMD"] for r in v]))
        v9["archived_variants"]=e["variants"]
        more=inp/f"{model}_9_selected.npz"
        if more.exists():
            selected=archive(more)
            for key in ("strong_L2","TS_LR","multi"):
                if key+"_vw" in selected:
                    v9[key]={d:auc(selected["y_"+d],selected[f"{key}_{d}"]) for d in ("gqa","vw")}
        result["9"][model]=v9
        h=json_read(inp/f"{model}_10.json")
        ht,hx=set(h["heads"]["T"]),set(h["heads"]["X"])
        c=ht&hx
        b10={"expected_random":[1024/h["n_heads"],32*len(c)/h["n_heads"]],"overlaps":{}}
        for branch,roster in h["branches"].items():
            z=set(roster)
            b10["overlaps"][branch]=[len(z&ht),len(z&hx),len(z&c),len(z&c)/len(c)]
        result["10"][model]=b10
        vals={k:rate(r) for k,r in archive(inp/f"{model}_11.npz").items()}
        b11={}
        for roster in ("H_X","W1_B_prompt_free","W1_D_placebo","layer_matched","late_layer","norm_matched"):
            b11[roster]={}
            for mode in ("full_head","rank4"):
                v=[p for key,p in vals.items() if key.endswith("/"+mode) and
                   (key.split("/")[0]==roster or key.split("/")[0].startswith(roster+"_"))]
                b11[roster][mode]=dict(mean=float(np.mean(v)),min=min(v),max=max(v),seeds=len(v))
        result["11"][model]=b11
        b12={}
        for prompt in ("ORIG","AUDIT"):
            d=archive(inp/f"{model}_12_{prompt}.npz")
            clean=d["clean"]=="ABSTAIN"
            rand=[rate(v[clean]=="MIRAGE") for k,v in d.items() if k.startswith("mean_rand_heads")]
            r4=d["mean_rank4_HX"]=="MIRAGE"
            orth=d["mean_orth_HX"]=="MIRAGE"
            delta=100*(r4[clean].astype(float)-orth[clean])
            rng=np.random.default_rng(0)
            qboot=rng.integers(len(delta),size=(2000,len(delta)))
            donor_file=inp/f"{model}_12_donors.json"
            donor_info=json_read(donor_file).get(prompt,{}) if donor_file.is_file() else {}
            b12[prompt]=dict(n_clean=int(clean.sum()),cohort_n=len(clean),**donor_info,
                             clean_rate=rate(d["clean"]=="MIRAGE"),rank4_full=rate(r4),orth_full=rate(orth),
                             whole_head_full=rate(d["mean_full_head_HX"]=="MIRAGE"),
                             rank4_clean=rate(r4[clean]),orth_clean=rate(orth[clean]),
                             random_range=[min(rand),max(rand)],delta_clean=float(delta.mean()),
                             delta_ci95=ci(delta[qboot].mean(axis=1)))
        result["12"][model]=b12
        b13={}; b14={}; b15={"A":{},"B":{},"C":{}}
        for exp in ("E3","E4","E5","E5_clean","E6"):
            b14[exp]={}
            hxdata=None
            if exp in ("E3","E4","E5"):
                hxdata=archive(inp/f"{model}_13_{exp}.npz")
                b13[exp]={}
            for metric in ("margin","abstain"):
                factor=100 if metric=="abstain" else 1
                if hxdata is not None:
                    a0,a1,block,rescue,*rnd=hxdata[metric].astype(float)*factor
                    hf=a1-a0; hb=a1-block; hr=rescue-a0
                    rng=np.random.default_rng(0)
                    samples=rng.integers(len(hf),size=(10000 if exp=="E5" else 2000,len(hf)))
                    def legacy_mean(x): return x[samples].mean(axis=1)
                    b13[exp][metric]={"free":float(hf.mean()),"free_ci95":ci(legacy_mean(hf)),
                                       "block":ratio(hb,hf,legacy_mean),"rescue":ratio(hr,hf,legacy_mean),
                                       "random_block":ratio(a1-np.mean(rnd,axis=0),hf,legacy_mean)}
                panel={k:v*factor for k,v in path_arrays(inp/f"{model}_{exp}_p0.npz",metric).items()}
                controls={k:v*factor for k,v in path_arrays(inp/f"{model}_{exp}_secondary.npz",metric).items()}
                free=panel["B"]-panel["A"]
                secfree=controls["B"]-controls["A"]
                cb=panel["B"]-panel["C_r4_block"]; cr=panel["C_r4_rescue"]-panel["A"]
                random_block=np.mean([controls["B"]-v for k,v in controls.items() if k.startswith("random_") and k.endswith("_block")],axis=0)
                random_rescue=np.mean([v-controls["A"] for k,v in controls.items() if k.startswith("random_") and k.endswith("_rescue")],axis=0)
                b14[exp][metric]={"free":float(free.mean()),"free_ci95":ci(path_boot(free)),
                                   "block":ratio(cb,free,path_boot),"rescue":ratio(cr,free,path_boot),
                                   "random_block":ratio(random_block,secfree,path_boot),"random_rescue":ratio(random_rescue,secfree,path_boot)}
                if metric!="margin": continue
                if exp=="E5_clean":
                    hb=panel["B"]-panel["HX_r4_block"]; hr=panel["HX_r4_rescue"]-panel["A"]
                if exp=="E6":
                    hxpanel=archive(inp/f"{model}_15_replacement_hx.npz")
                    hb=hxpanel["B"]-hxpanel["HX_block"]; hr=hxpanel["HX_rescue"]-hxpanel["A"]
                b15["A"][exp]={"block":retained(panel,cb,hb,path_boot),"rescue":retained(panel,cr,hr,path_boot)}
                if exp=="E6":
                    b15["B"]={"rank4":{k:b14[exp][metric][k] for k in ("block","rescue")},
                              "random":{d:b14[exp][metric][f"random_{d}"] for d in ("block","rescue")}}
                    for suffix in ("full","orth"):
                        b15["B"][suffix]={"block":ratio(controls["B"]-controls[f"C_{suffix}_block"],secfree,path_boot),
                                           "rescue":ratio(controls[f"C_{suffix}_rescue"]-controls["A"],secfree,path_boot)}
                    suff=archive(inp/f"{model}_E1.npz")
                    necc=archive(inp/f"{model}_E2_ORIG.npz")
                    for seed in (1701,1702,1703):
                        split=set(h["split_overlap"][str(seed)]["C"])
                        b15["C"][str(seed)]=dict(
                            shared_size=len(split), shared_with_main=len(c&split),
                            guess_drop=rate(suff["native"])-rate(suff[f"disjoint_{seed}_rank4"]),
                            flip=rate(necc[f"disjoint_{seed}_rank4"]),
                            repl_block=100*float(np.mean(controls["B"]-controls[f"split_{seed}_block"])/np.mean(secfree)),
                            repl_rescue=100*float(np.mean(controls[f"split_{seed}_rescue"]-controls["A"])/np.mean(secfree)))
        result["13"][model]=b13
        result["14"][model]=b14
        result["15"][model]=b15
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
