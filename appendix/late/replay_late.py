"""Recompute Tables 24–28 with portable frozen observations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
MODELS = ("qwen3vl", "gemma3_4b", "qwen35_9b", "gemma4_12b")
METHODS = ("native_orig", "s_LR", "s_MD", "logit_margin")
OBSERVED = "frozen_observations"


def load(path):
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def group_weights(groups, draws, seed):
    unique, index = np.unique(groups, return_inverse=True)
    n = len(unique)
    weight = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws)
    return weight, index


def ci(draws):
    return np.percentile(draws, [2.5, 97.5]).tolist()


def threshold(scores, correct, budget):
    limits = np.r_[np.inf, np.unique(scores)[::-1]]
    loss = []
    for col in range(2):
        chosen = np.sort(scores[correct[:, col], col])
        loss.append(1 - np.searchsorted(chosen, limits, side="left") / len(chosen))
    return limits[np.maximum(*loss) <= budget][-1]


def gate_tables(d, model):
    correct, mirage = d["test_correct"], d["test_mirage"]
    weights,index = group_weights(d["images"],2000,42)
    totals = weights @ np.bincount(index)
    curves = []
    for name, cal, test in zip(d["methods"],d["cal"],d["test"],strict=True):
        for budget in (.05,.10):
            tau = threshold(cal,d["cal_correct"],budget)
            reject = test >= tau
            harm = (reject[:,:2] & correct).sum(0) / correct.sum(0) * 100
            remaining = mirage & ~reject[:,2]
            draws = 100*(weights @ np.bincount(index,weights=remaining))/totals
            curves.append(dict(model=model,method=str(name),budget_pct=100*budget,
                               threshold=float(tau),harm_pct=float(harm.max()),
                               O_harm_pct=float(harm[0]),S_harm_pct=float(harm[1]),
                               mirage_pct=100*float(remaining.mean()),mirage_n=int(remaining.sum()),n=2000,
                               ci95=ci(draws),basis=OBSERVED))
    bootstrap = 100*(weights @ np.bincount(index,weights=mirage))/totals
    curves.extend(dict(model=model,method="Native",budget_pct=100*budget,threshold=None,
                       harm_pct=0.,O_harm_pct=0.,S_harm_pct=0.,mirage_pct=100*float(mirage.mean()),
                       mirage_n=int(mirage.sum()),n=2000,ci95=ci(bootstrap),basis=OBSERVED)
                  for budget in (.05,.10))
    return curves


def curve_metrics(harm, mirage, prompt=False):
    if prompt:
        # The prompt-switch policy can improve a formerly wrong answer. Sort by
        # measured harm, then take the minimum MIRAGE at tied harm.
        sorted_harm = np.unique(harm)
        mirage = np.array([mirage[harm == h].min() for h in sorted_harm])
        harm = sorted_harm
    else:
        keep = np.r_[np.diff(harm)>1e-9,True]
        harm,mirage = harm[keep],mirage[keep]
    grid = np.linspace(0.,.20,201)
    y = np.interp(grid,harm,mirage)
    area = np.sum((y[:-1]+y[1:])*np.diff(grid)*.5)/.20
    return np.r_[np.interp([.05,.10],harm,mirage),area]


def vizwiz_table(d,model):
    una,correct = d["unanswerable"],d["correct"]
    native = una & d["native_mirage"]
    rng = np.random.default_rng(0)
    idx = rng.integers(len(una),size=(2000,len(una)))
    weight = np.concatenate([np.ones((1,len(una))),np.stack([np.bincount(r,minlength=len(una)) for r in idx])])
    den_m = weight @ una
    den_h = weight @ correct
    metrics, points = {}, {}
    for name,score in zip(d["methods"],d["scores"],strict=True):
        reject = score[:,None] >= np.r_[np.inf,np.quantile(score,1-np.arange(5,65,5)/100)]
        bad = (native[:,None] & ~reject)
        harm = (correct[:,None] & reject)
        rate = weight @ bad / den_m[:,None]
        cost = weight @ harm / den_h[:,None]
        metrics[str(name)] = np.stack([curve_metrics(h,m) for h,m in zip(cost,rate,strict=True)])
        points[str(name)] = list(zip(cost[0],rate[0]))
    # Prompt switch replays the actual independently judged AUDIT outputs.
    use = d["switch_scores"][:,None] >= np.r_[np.inf,d["switch_taus"]]
    mir = np.where(use,d["prompt_mirage"][:,None],native[:,None]) & una[:,None]
    harm = np.where(use,~d["prompt_correct"][:,None],False) & correct[:,None]
    pm = mir.sum(0)/una.sum()
    ph = harm.sum(0)/correct.sum()
    metrics["Prompt-switch"] = curve_metrics(ph,pm,prompt=True)[None,:]
    points["Prompt-switch"] = list(zip(ph,pm))
    metrics["Native"] = np.full((1,3),native.sum()/una.sum())
    result=[]
    margin=metrics["Output margin"]
    for name,a in metrics.items():
        delta=100*(a[0,1]-margin[0,1])
        bounds=ci(100*(a[1:,1]-margin[1:,1])) if len(a)>1 else None
        result.append(dict(model=model,method=name,mirage_at_5_pct=100*float(a[0,0]),
                           mirage_at_10_pct=100*float(a[0,1]),auc20_pct=100*float(a[0,2]),
                           delta_vs_margin_at_10_pp=float(delta),delta_ci95=bounds,
                           max_achieved_harm_pct=100*float(max((p[0] for p in points.get(name,[(0,0)])))),
                           n=1000,unanswerable_n=int(una.sum()),native_correct_n=int(correct.sum()),
                           basis=OBSERVED))
    scores=dict(zip(d["methods"],d["scores"],strict=True))
    diagnostics={}
    for name in ("MD cal selected","Output margin"):
        s=scores[name]
        cal = d["cal_md" if name.startswith("MD") else "cal_margin"]
        cutoff = np.quantile(cal,.20)
        diagnostics[name] = dict(all_auroc=roc_auc_score(una,s),
                                 asserted_auroc=roc_auc_score(una[d["native_mirage"]],s[d["native_mirage"]]),
                                 raw_gqa_tau80_harm_pct=100*float(np.sum(correct & (s>=cutoff)))/int(correct.sum()),
                                 target_q40_harm_pct=100*float(np.sum(correct & (s>=np.quantile(s,.60))))/int(correct.sum()))
    return result, diagnostics


def timing_table(path,model,origin):
    with path.open() as f:
        data=list(csv.DictReader(f))
    out=[]
    averages={}
    for method in METHODS:
        method_rows=[r for r in data if r["method"]==method]
        assert len(method_rows)==600 and len({(r["question_id"],r["view"]) for r in method_rows})==600
        avg=[float(np.mean([float(r["end_to_end_ms"]) for r in method_rows if r["view"]==v])) for v in "OST"]
        avg.append(float(np.mean([float(r["end_to_end_ms"]) for r in method_rows])))
        averages[method]=avg
        early=[r for r in method_rows if r["view"]=="T" and r["early_return"].lower() in ("true","1")]
        full=[r for r in early if r["decoder_last_layer_completed"].lower() in ("true","1")]
        out.append(dict(model=model,method=method,O_ms=avg[0],S_ms=avg[1],T_ms=avg[2],All_ms=avg[3],
                        T_ratio=avg[2]/averages["native_orig"][2],All_ratio=avg[3]/averages["native_orig"][3],
                        T_early=len(early),T_full_prefill=len(full),n_questions=200,basis=origin))
    return out


def ratio_retention(p, c):
    n_c = c["native"].astype(float)-c["C_rank4"]
    n_h = p["hx_native"].astype(float)-p["hx_rank4"]
    weights,index = group_weights(p["image_ids"],10000,0)
    draw=(weights@np.bincount(index,weights=n_c))/(weights@np.bincount(index,weights=n_h))
    return dict(estimate=100*float(n_c.mean()/n_h.mean()),ci95=ci(100*draw))


def cosine(a,b):
    return float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b)))


def conditional_scores(d, keep, keys):
    t,s=keep
    y=np.r_[np.ones(t.sum()),np.zeros(s.sum())]
    return {k: float(roc_auc_score(y,np.r_[d[f"T_{k}"][t],d[f"S_{k}"][s]])) for k in keys}


def cross_table(inp,model):
    patch, c, nat, swap = [load(inp/f"{model}_{name}.npz") for name in ("patch","E1","native","swap")]
    shared = sorted(set(patch["ht"]) & set(patch["hx"]))
    assert shared == list(patch["shared"])
    assert len(c["native"])==len(patch["ids"])==2000
    rate=lambda x: 100*float(np.mean(x))
    gap=float((swap["T/ORIG"]-swap["S/ORIG"]).mean())
    out=dict(model=model,n=2000,shared_heads=len(shared),split_sizes=patch["split_sizes"].tolist(),
             C_pct={key:rate(c[key]) for key in ("native","C_full","C_rank4")},
             HX_pct={key:rate(patch[key]) for key in ("hx_native","hx_full","hx_rank4")},
             effect_retention=ratio_retention(patch,c),
             cosine_raw=cosine(patch["d_md"],patch["d_probe_raw"]),
             cosine_standardized=cosine(patch["d_md"],patch["d_probe_std"]),
             gap_transferred_pct={k:100*float((swap[f"T<-S/{k}"]-swap["T/ORIG"]).mean())/(-gap)
                                  for k in ("d_probe_raw","d_md","d_cov_probe")},
             native_x_t_pct={k:rate(nat[k]) for k in "XT"},basis=OBSERVED)
    if "other_original" in patch:
        out["other_original_patch_pct"]=rate(patch["other_original"])
    if model in MODELS[:2]:
        out["GQAB"]=conditional_scores(nat,(nat["T"],nat["S"]),("probe","conf","margin"))
        # Confidence is a certainty score, so reverse its sign for missing evidence.
        out["GQAB"]["conf"]=1-out["GQAB"]["conf"]
        d=load(inp/f"{model}_supp.npz")
        fixed=d["lr"][:,[0,2]]
        fixed=(fixed-fixed.mean())/fixed.std()
        z=dict(zip(d["conditions"],d["direct_z"],strict=True))
        orig,audit=z["ORIG"],z["AUDIT"]
        out["E_z"]={"O_ORIG":float(orig[:,0].mean()),"T_ORIG":float(orig[:,1].mean()),"T_AUDIT":float(audit[:,1].mean())}
        out["bias_gain"]={"delta_a":float((audit-orig).mean()),"orig":float((orig*fixed).mean()),"audit":float((audit*fixed).mean())}
    elif model == "qwen35_9b":
        d=load(inp/f"{model}_probe.npz")
        out["GQAB"]=conditional_scores(d,(d["T_keep"],d["S_keep"]),("probe","conf","margin"))
        # The compact diagnostic already stores the negative maximum probability.
        out["GQAB"]["confidence_definition"]="negative maximum first-token probability"
    else:
        d=load(inp/f"{model}_diagnostic.npz")
        out["cached_refit_GQAB"]=conditional_scores(d,(d["T_keep"],d["S_keep"]),("L28","L37"))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--inputs",type=Path,default=ROOT/"inputs")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--timing-dir",type=Path,help="Fresh original timing runner directory")
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    summary={"Table24":[],"Table25":[],"Table26":[],"Table27":[],"Table28":[],"VizWiz_diagnostics":{}}
    for model in MODELS[:2]:
        rates=gate_tables(load(a.inputs/f"{model}_supp.npz"),model)
        summary["Table25"].extend(rates)
        summary["Table24"].extend(r for r in rates if r["budget_pct"]==10 and r["method"] in ("s_LR","s_MD","logit_margin","Native"))
        rates,diag=vizwiz_table(load(a.inputs/f"{model}_vizwiz.npz"),model)
        summary["Table26"].extend(rates)
        summary["VizWiz_diagnostics"][model]=diag
        archived=a.timing_dir or a.inputs
        summary["Table27"].extend(timing_table(archived/f"latency_rows_{model}_10.csv",model,
                                                "fresh_timing" if a.timing_dir else "archived_timing_observations"))
    for model in MODELS:
        summary["Table28"].append(cross_table(a.inputs,model))
    for table,rows in summary.items():
        (a.out/f"{table}.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    print("Recomputed Tables 24–28 from their frozen observations.")


if __name__=="__main__":
    main()
