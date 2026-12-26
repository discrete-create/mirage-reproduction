"""Generate manuscript-ready tables and figures from completed C3 artifacts."""
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import csv

from assets import ROOT, MODELS

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):return json.loads(Path(path).read_text())


def summary():
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    completed=[m for m in MODELS if (ROOT/'evaluation'/m/'heldout'/'metrics.csv').is_file()]
    if not completed:raise RuntimeError('No completed held-out evaluation')
    methods=[]
    mech=[]
    metrics_all=[]
    supplement=[]
    vizwiz=[]
    paired_all=[]
    time_rows=[]
    status={}
    for model in completed:
        fit=ROOT/'fit'/model
        spec=read(fit/'heldout_configs.json')
        status[model]=dict(selected=spec['selection'])
        status[model]['supplementary_stages']={}
        for stage in ('ablation','heldout_ablation','natural','uncertainty','nonblack'):
            path=ROOT/'evaluation'/model/stage/'metrics.csv'
            status[model]['supplementary_stages'][stage]=path.is_file()
            if path.is_file():supplement.append(pd.read_csv(path))
        vpath=ROOT/'vizwiz'/model/'metrics.csv'
        status[model]['supplementary_stages']['vizwiz']=vpath.is_file()
        if vpath.is_file():vizwiz.append(pd.read_csv(vpath))
        held=ROOT/'evaluation'/model/'heldout'
        metrics=pd.read_csv(held/'metrics.csv')
        cal=pd.read_csv(ROOT/'evaluation'/model/'calibration'/'metrics.csv')
        for frame in (metrics,cal):
            metrics_all.append(frame)
        key=metrics.pivot(index='method',columns='metric',values='value_pct')
        ck=cal.pivot(index='method',columns='metric',values='value_pct')
        for choice in spec['selection']:
            name=choice['chosen']
            row=dict(model=model,family=choice['family'],budget_pct=choice['budget'],config=name,
                     active_feasible=choice['active_feasible'])
            row.update({f'test_{k}':v for k,v in key.loc[name].items()})
            row.update({f'calibration_{k}':v for k,v in ck.loc[name].items()})
            methods.append(row)
        for budget in (5,10):
            for name in ['native','audit',f'existing_s_LR_gate_{budget}',f'existing_s_MD_gate_{budget}']:
                row=dict(model=model,family=name.rsplit('_gate_',1)[0],budget_pct=budget,config=name)
                row.update({f'test_{k}':v for k,v in key.loc[name].items()})
                row.update({f'calibration_{k}':v for k,v in ck.loc[name].items()})
                methods.append(row)
        p=pd.read_csv(held/'paired.csv');p.insert(0,'model',model);paired_all.append(p)
        z=pd.read_csv(held/'mechanism.csv');z.insert(0,'model',model);mech.append(z)
        latency_dir=ROOT/'latency'/model
        samples=list(latency_dir.glob('shard_*_of_*/items.jsonl'))
        if samples and all((p.parent/'done.json').exists() for p in samples):
            items=pd.concat([pd.read_json(p,lines=True,dtype={'question_id':str,'image_id':str}) for p in samples],ignore_index=True)
            assert items.question_id.nunique()==200
            assert not items.duplicated(['method','question_id','view']).any()
            status[model]['latency_complete']=True
            for view in ('T','O','S','all'):
                select=items if view=='all' else items[items.view==view]
                native=select[select.method=='native']
                for method,g in select.groupby('method'):
                    time_rows.append(dict(model=model,method=method,view=view,n=len(g),n_questions=g.question_id.nunique(),batch_size=1,
                                          mean_prefill_gpu_ms=g.prefill_gpu_batch_ms.mean(),
                                          mean_e2e_ms=g.end_to_end_ms.mean(),p50_e2e_ms=g.end_to_end_ms.median(),
                                          p95_e2e_ms=g.end_to_end_ms.quantile(.95),mean_generated_tokens=g.generated_tokens.mean(),
                                          early_return_pct=100*g.early_return.mean(),
                                          prefill_ratio=g.prefill_gpu_batch_ms.mean()/native.prefill_gpu_batch_ms.mean(),
                                          e2e_ratio=g.end_to_end_ms.mean()/native.end_to_end_ms.mean()))
            items.to_parquet(out/f'{model}_latency_items.parquet',index=False)
        else:status[model]['latency_complete']=False
    table=pd.DataFrame(methods)
    table.to_csv(out/'main_method_comparison.csv',index=False)
    pd.concat(metrics_all).to_csv(out/'calibration_heldout_metrics.csv',index=False)
    if supplement:pd.concat(supplement).to_csv(out/'behavioral_ablation_and_robustness.csv',index=False)
    if vizwiz:pd.concat(vizwiz).to_csv(out/'vizwiz_zero_shot.csv',index=False)
    pd.concat(paired_all).to_csv(out/'paired_differences.csv',index=False)
    mech=pd.concat(mech)
    mech.to_csv(out/'mechanism.csv',index=False)
    if time_rows:pd.DataFrame(time_rows).to_csv(out/'latency.csv',index=False)
    memory=[]
    for p in sorted((ROOT/'logs').glob('*memory.csv'))+sorted((ROOT/'logs').glob('*_gpu.csv')):
        by_gpu={}
        with p.open() as f:
            for line in csv.reader(f):
                if len(line)<3:continue
                try:gpu,used=int(line[1]),int(line[2])
                except ValueError:continue
                by_gpu[gpu]=max(by_gpu.get(gpu,0),used)
        for gpu,used in by_gpu.items():
            memory.append(dict(source=p.name,gpu=gpu,peak_device_mib=used,peak_device_GB=used*1024**2/1e9))
    if memory:pd.DataFrame(memory).to_csv(out/'peak_memory.csv',index=False)
    offline=[]
    for model in completed:
        offline.extend(read(ROOT/'fit'/model/'offline_ridge_metrics.json'))
        extra=ROOT/'fit'/model/'supervision_candidates.json'
        if extra.is_file():offline.extend(dict(model=model,**r) for r in read(extra))
    pd.DataFrame(offline).to_csv(out/'offline_ablation_table.csv',index=False)
    save_status={'models':status,'heldout_fully_evaluated':completed}
    (out/'status.json').write_text(json.dumps(save_status,indent=2))
    # Scientific plots with explicit actual harm, no interpolation of held-out points.
    fig,axes=plt.subplots(1,len(completed),figsize=(5.6*len(completed),4.2),squeeze=False)
    for i,model in enumerate(completed):
        t=table[table.model==model]
        ax=axes[0,i]
        for family,g in t.groupby('family'):
            ax.scatter(g.test_worst_total_harm,g.test_T_mirage,s=29,label=family)
        ax.set(xlabel='Held-out worst total correctness harm (%)',ylabel='T MIRAGE (%)',title=model)
        ax.axvline(5,color='.8');ax.axvline(10,color='.8')
        ax.legend(fontsize=6,loc='best')
    fig.tight_layout();fig.savefig(out/'mirage_harm_pareto.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,len(completed),figsize=(5.6*len(completed),4),squeeze=False)
    for i,model in enumerate(completed):
        ax=axes[0,i]
        spec=read(ROOT/'fit'/model/'heldout_configs.json')
        x=np.linspace(-2.5,2.5,100)
        dat=mech[(mech.model==model)&(mech.view==f'L{18 if model=="qwen3vl" else 14}')]
        named=['native',*sorted({r['chosen'] for r in spec['selection'] if r['family']=='C3'})]
        for name in dict.fromkeys(named):
            d=dat[dat.method==name].set_index('metric')
            ax.plot(x,d.at['intercept','value']+d.at['gain','value']*x,label=name)
        ax.set(title=model,xlabel='Frozen native upstream MD score (standardized)',ylabel='Fitted circuit z')
        ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(out/'bias_gain.pdf');plt.close(fig)
    notes=['# C3 actual results','',
           'C3 fits only the image-disjoint development fitting set and uses one original-image prefill. '
           'All fitting, hyperparameters and the operating-point selection precede held-out generation. '
           'See asset_manifest.json for the 34 source-image-overlap exclusions and historical basis/probe data usage.','',
           '## Primary results','',
           '| Model | Harm budget | C3 selected configuration | C3 actual total harm | C3 MIRAGE | LR gate actual total harm | LR gate MIRAGE |',
           '|---|---:|---|---:|---:|---:|---:|']
    for model in completed:
        t=table[table.model==model]
        for b in (5,10):
            c=t[(t.family=='C3')&(t.budget_pct==b)].iloc[0]
            g=t[(t.family=='existing_s_LR')&(t.budget_pct==b)].iloc[0]
            notes.append(f"| {model} | {b}% | {c.config} | {c.test_worst_total_harm:.2f}% | {c.test_T_mirage:.2f}% | {g.test_worst_total_harm:.2f}% | {g.test_T_mirage:.2f}% |")
    notes += ['','The active C3 candidate and calibration operating point are recorded even when no active candidate satisfies a budget. '
              'The paired_differences.csv table contains image-grouped fixed-configuration confidence intervals. '
              'Gate labels are derived from the freshly judged native output and the frozen score threshold. '
              'The complete calibrated ridge grid, including all fitted feature and circuit controls, is in offline_ablation_table.csv. '
              'Behavioral results are reported only for actually executed configurations.','',
              'The model-specific evaluation directory retains real generations, Torchcast decisions, and successful/failed answer changes. '
              'The run log and manifests record code and data provenance.']
    notes += ['','## Recommendation']
    for model in completed:
        t=table[table.model==model]
        viable=[]
        competitive=[]
        for budget in (5,10):
            c=t[(t.family=='C3')&(t.budget_pct==budget)].iloc[0]
            gate=t[(t.family=='existing_s_LR')&(t.budget_pct==budget)].iloc[0]
            native=t[(t.family=='native')&(t.budget_pct==budget)].iloc[0]
            if c.config!='native' and c.test_worst_total_harm<=budget and c.test_T_mirage<native.test_T_mirage:
                viable.append(budget)
            if c.config!='native' and c.test_worst_total_harm<=gate.test_worst_total_harm and c.test_T_mirage<=gate.test_T_mirage:
                competitive.append(budget)
        if competitive:
            notes.append(f'\n{model} reaches a held-out operating point at least as good as the existing LR gate in both total harm and MIRAGE under calibration budget(s) {competitive}. Cross-domain natural abstention and behavioral controls are needed before selecting the paper main method.')
        elif viable:
            notes.append(f'\n{model} has an active correction reducing MIRAGE within held-out harm budget(s) {viable}. No selected C3 operating point dominates the LR gate on both measurements. Retain the gate as the principal performance comparison and treat the correction as mechanistic evidence pending the controls.')
        else:
            notes.append(f'\n{model} has no selected active C3 configuration that both reduces MIRAGE and meets the tested held-out total harm budgets. Do not select C3 as the principal mitigation method on these results.')
    (out/'REPORT.md').write_text('\n'.join(notes)+'\n')


if __name__=='__main__':summary()
