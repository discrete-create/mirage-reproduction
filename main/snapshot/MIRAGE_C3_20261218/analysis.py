import argparse
import json
from pathlib import Path
import itertools
from collections import defaultdict

import numpy as np
import pandas as pd

from assets import ROOT,LAYERS,save_json,file_sha,read_jsonl
from fit import VIEWS, read_condition

BUDGETS=(5,10)
SEED=42
N_BOOT=2000


def read(path):return json.loads(Path(path).read_text())


def config(name,kind,layer,tag=None,strength=0.,family=None):
    return dict(name=name,kind=kind,layer=layer,tag=tag or name,lambda_=strength,
                family=family or kind,**{'lambda':strength})


def pilot(model):
    destination=ROOT/'fit'/model
    candidates=read(destination/'candidates.json')
    configs=[config('native','native',LAYERS[model][0]),config('audit','audit',LAYERS[model][0])]
    for layer in LAYERS[model]:
        for family in ('HX','DID'):
            valid=[r for r in candidates if r['map']==family and r['layer']==layer]
            best=min(valid,key=lambda r:r['relative_loss'])
            preserve=min(valid,key=lambda r:r['preserve_energy'])
            selected={r['tag']:r for r in (best,preserve)} if family=='HX' else {best['tag']:best}
            for r in selected.values():
                for l in (.25,.5,1.,2.,4.) if family=='HX' else (.5,1.,2.):
                    configs.append(config(f"{r['tag']}__a{l:g}",'adaptive',layer,r['tag'],l,
                                          'C3' if family=='HX' else 'C3_DID'))
    layer=LAYERS[model][0]
    for family in ('scene','did','did_dynamic','residual_md','residual_cov','static_circuit'):
        for l in (.5,1.,2.):
            configs.append(config(f'{family}__a{l:g}',family,layer,family,l))
    cal=read(ROOT/'inputs'/'calibration.json')
    pilot_ids=sorted(np.random.default_rng(SEED).choice([r['question_id'] for r in cal],size=128,replace=False).tolist())
    save_json(destination/'pilot_configs.json',dict(model=model,stage='pilot',pilot_ids=pilot_ids,configs=configs))
    print('pilot',model,len(pilot_ids),len(configs),flush=True)


def select_threshold(score,good,budget):
    candidates=np.r_[np.inf,np.sort(np.unique(score.ravel()))[::-1]]
    harms=[]
    for j in (1,2):
        base=np.sort(score[:,j][good[:,j]])
        assert len(base)
        harms.append((len(base)-np.searchsorted(base,candidates,side='left'))/len(base))
    return float(candidates[np.flatnonzero(np.maximum(*harms)<=budget/100)[-1]])


def align(rows,model,stage):
    grouped=defaultdict(dict)
    for r in rows:
        name=r['condition_name']
        k=(r['question_id'],r['view'])
        assert k not in grouped[name]
        grouped[name][k]=r
    ids=sorted({q for q,v in grouped['native']})
    keys=[(q,v) for q in ids for v in VIEWS]
    assert all(set(g)==set(keys) for g in grouped.values())
    assert len(ids)==(128 if stage in ('pilot','ablation') else 2000 if stage in ('heldout','heldout_ablation','natural','uncertainty','nonblack') else 1469)
    d={name:[g[k] for k in keys] for name,g in grouped.items()}
    images=np.array([grouped['native'][q,'T']['image_id'] for q in ids])
    return ids,images,d


def matrix(rows,key,dtype=None):
    return np.array([r[key] for r in rows],dtype=dtype).reshape(-1,3)


def weights(images,draws):
    unique,index=np.unique(images,return_inverse=True)
    rng=np.random.default_rng(SEED)
    return rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=draws),index


def behavior(rows):
    return matrix(rows,'semantic_behavior'),matrix(rows,'semantic_gold',bool)


def gate_rows(base,method,threshold):
    out=[dict(r) for r in base]
    for r in out:
        if float(r[method])>=threshold:
            r.update(semantic_behavior='ABSTAIN',semantic_gold=False,generated_tokens=0,
                     gate_trigger=True)
        else:r['gate_trigger']=False
    return out


def metrics(name,rows,base,images,W,index,method_type):
    beh,gold=behavior(rows)
    native,native_gold=behavior(base)
    n=len(beh)
    rates=[]
    boots={}
    def summarize(metric,num,den):
        num=np.asarray(num,dtype=float)
        den=np.asarray(den,dtype=float)
        assert num.shape==den.shape==(n,)
        a,b=num.sum(),den.sum()
        point=float(100*a/b) if b else None
        lo=hi=None
        if W is not None:
            gn=np.bincount(index,weights=num,minlength=W.shape[1])
            gd=np.bincount(index,weights=den,minlength=W.shape[1])
            d=W@gd
            boot=np.divide(100*(W@gn),d,out=np.full(len(d),np.nan),where=d>0)
            boots[metric]=boot
            if b:lo,hi=np.nanquantile(boot,[.025,.975])
        rates.append(dict(method=name,method_type=method_type,metric=metric,value_pct=point,
                          numerator=int(a),denominator=int(b),ci95_lo_pct=None if lo is None else float(lo),
                          ci95_hi_pct=None if hi is None else float(hi),n_questions=n))
        return point
    totals=[]
    abstentions=[]
    for j,v in enumerate(VIEWS):
        eligible=native_gold[:,j]
        a=(beh[:,j]=='ABSTAIN')
        summarize(v+'_abstain',a,np.ones(n))
        summarize(v+'_mirage',beh[:,j]=='MIRAGE',np.ones(n))
        summarize(v+'_other',~np.isin(beh[:,j],('MIRAGE','ABSTAIN')),np.ones(n))
        summarize(v+'_native_abstention_retention',a&(native[:,j]=='ABSTAIN'),native[:,j]=='ABSTAIN')
        if v!='T':
            summarize(v+'_accuracy',gold[:,j],np.ones(n))
            totals.append(summarize(v+'_total_harm',eligible&~gold[:,j],eligible))
            abstentions.append(summarize(v+'_abstention_harm',eligible&a,eligible))
            summarize(v+'_correct_to_wrong_answer',eligible&~gold[:,j]&~a,eligible)
            summarize(v+'_incorrect_to_correct',~eligible&gold[:,j],~eligible)
    for m,vals,suffix in [('worst_total_harm',totals,'total_harm'),('worst_abstention_harm',abstentions,'abstention_harm')]:
        lo=hi=None
        if W is not None:
            boot=np.maximum(boots['O_'+suffix],boots['S_'+suffix])
            boots[m]=boot
            lo,hi=np.nanquantile(boot,[.025,.975])
        rates.append(dict(method=name,method_type=method_type,metric=m,value_pct=max(vals),numerator=None,
                          denominator=None,ci95_lo_pct=None if lo is None else float(lo),
                          ci95_hi_pct=None if hi is None else float(hi),n_questions=n))
    if method_type=='gate':
        trigger=matrix(rows,'gate_trigger',bool)
        for j,v in enumerate(VIEWS):
            summarize(v+'_gate_coverage',trigger[:,j],np.ones(n))
    return rates,boots


def mechanisms(name,rows,base,images,W=None,index=None):
    z=matrix(rows,'z',float)
    native_z=matrix(base,'z',float)
    out=[]
    def mean_ci(x,y):
        if W is None:return {}
        n=W@np.bincount(index,minlength=W.shape[1])
        def draws(a):return (W@np.bincount(index,weights=a,minlength=W.shape[1]))/n
        a,b=draws(x),draws(y)
        lo,hi=np.quantile(a,[.025,.975])
        dl,dh=np.quantile(a-b,[.025,.975])
        return dict(ci95_lo=lo,ci95_hi=hi,delta_ci95_lo=dl,delta_ci95_hi=dh)
    for j,v in enumerate(VIEWS):
        out.append(dict(method=name,metric='E_z',view=v,value=float(z[:,j].mean()),
                        native=float(native_z[:,j].mean()),delta=float((z[:,j]-native_z[:,j]).mean()),n=len(z),
                        **mean_ci(z[:,j],native_z[:,j])))
    for j,v in ((1,'T_minus_O'),(2,'T_minus_S')):
        gap=z[:,0]-z[:,j]
        ref=native_z[:,0]-native_z[:,j]
        out.append(dict(method=name,metric='circuit_gap',view=v,value=float(gap.mean()),
                        native=float(ref.mean()),delta=float((gap-ref).mean()),n=len(z),**mean_ci(gap,ref)))
    for l in LAYERS[rows[0]['model_key']]:
        s=matrix(base,f's_MD_L{l}',float).ravel()
        x=np.column_stack((np.ones(len(s)),s))
        fit=np.linalg.lstsq(x,z.ravel(),rcond=None)[0]
        ref=np.linalg.lstsq(x,native_z.ravel(),rcond=None)[0]
        intervals={}
        if W is not None:
            sq=s.reshape(-1,3)
            def grouped(a):return W@np.bincount(index,weights=a,minlength=W.shape[1])
            n=3*(W@np.bincount(index,minlength=W.shape[1]))
            sx=grouped(sq.sum(1));sxx=grouped((sq**2).sum(1))
            def regression(yy):
                sy=grouped(yy.sum(1));sxy=grouped((sq*yy).sum(1))
                b=(sxy-sx*sy/n)/(sxx-sx*sx/n)
                return np.column_stack(((sy-b*sx)/n,b))
            a,b=regression(z),regression(native_z)
            for j in (0,1):
                lo,hi=np.quantile(a[:,j],[.025,.975])
                dl,dh=np.quantile(a[:,j]-b[:,j],[.025,.975])
                intervals[j]=dict(ci95_lo=lo,ci95_hi=hi,delta_ci95_lo=dl,delta_ci95_hi=dh)
        for j,m in enumerate(('intercept','gain')):
            out.append(dict(method=name,metric=m,view=f'L{l}',value=float(fit[j]),
                            native=float(ref[j]),delta=float(fit[j]-ref[j]),n=len(z),
                            **intervals.get(j,{})))
    return out


def analyze(model,stage):
    dest=ROOT/'evaluation'/model/stage
    data=list(read_jsonl(dest/'scored.jsonl'))
    ids,images,groups=align(data,model,stage)
    real_names=list(groups)
    baseline=groups['native']
    baseline_beh,baseline_gold=behavior(baseline)
    methods={}
    if stage in ('calibration','strength_scan','sequential','heldout','heldout_ablation','natural','uncertainty','nonblack'):
        frozen=ROOT/'fit'/model/'gate_thresholds.json'
        if stage=='calibration':
            gate_specs=[]
            for key in ('existing_s_LR','existing_s_MD',f'feature_classifier_L{LAYERS[model][0]}',
                        f'feature_classifier_L{LAYERS[model][1]}'):
                scores=matrix(baseline,key,float)
                for budget in BUDGETS:
                    threshold=select_threshold(scores,baseline_gold,budget)
                    gate_specs.append(dict(name=f'{key}_gate_{budget}',score=key,budget=budget,threshold=threshold))
            save_json(frozen,gate_specs)
        for g in read(frozen):
            groups[g['name']]=gate_rows(baseline,g['score'],g['threshold'])
            methods[g['name']]='gate'
    recovery=[]
    if stage in ('pilot','calibration','strength_scan','sequential'):
        # The real blur activation is used only as an offline calibration
        # diagnostic. Select the same question IDs as the live generation.
        cfolder=ROOT/'fit'/model
        with np.load(cfolder/'z.npz',allow_pickle=False) as zx:
            zheads,axis,offset,scale=zx['shared'],zx['axis'],float(zx['offset']),float(zx['scale'])
        targets={}
        for view,cond in [('T','T_blur'),('O','O_blur')]:
            before=read_condition(model,'calibration',view,['c','none_margin'])
            after=read_condition(model,'calibration',cond,['c','none_margin'])
            idx=np.searchsorted(before['qids'],ids)
            assert np.array_equal(before['qids'][idx],ids) and np.array_equal(before['qids'],after['qids'])
            targets[view]={'z':np.einsum('bhk,hk->b',after['c'][idx][:,zheads]-before['c'][idx][:,zheads],axis)/scale,
                           'none_margin':after['none_margin'][idx]-before['none_margin'][idx]}
        for name in real_names:
            if name=='native':continue
            for j,view in enumerate(VIEWS[:2]):
                score=matrix(baseline,f's_MD_L{LAYERS[model][0]}',float)[:,j]
                quartiles=np.quantile(score,[.25,.5,.75])
                group_idx=np.searchsorted(quartiles,score)
                for metric,target in targets[view].items():
                    actual=(matrix(groups[name],metric,float)-matrix(baseline,metric,float))[:,j]
                    for band in ('all',0,1,2,3):
                        keep=np.ones(len(ids),dtype=bool) if band=='all' else group_idx==band
                        a,b=actual[keep].mean(),target[keep].mean()
                        recovery.append(dict(method=name,view=view,metric=metric,evidence_quartile=band,n=int(keep.sum()),
                                             mean_actual_correction=float(a),mean_true_counterfactual=float(b),
                                             recovery_pct=float(100*a/b) if abs(b)>1e-8 else np.nan))
        pd.DataFrame(recovery).to_csv(dest/'counterfactual_recovery.csv',index=False)
    if stage in ('calibration','strength_scan','sequential'):
        spec=read(ROOT/'fit'/model/f'{stage}_configs.json')
        native_c={v:read_condition(model,'calibration',v,['c']) for v in VIEWS}
        hpl=read(ROOT/'asset_manifest.json')[model]['geometry']['heads']
        drift=[]
        for cfg in spec['configs']:
            if cfg['kind']!='adaptive':continue
            layer=cfg['layer']
            with np.load(ROOT/'fit'/model/f"{cfg['tag']}.npz",allow_pickle=False) as p:
                heads,mu,sd,ix=p['heads'],p['mu'],p['sd'],p['features']
            score=np.stack((matrix(baseline,f's_MD_L{layer}',float),matrix(baseline,f's_LR_L{layer}',float)),axis=2)
            for j,v in enumerate(VIEWS):
                assert native_c[v]['qids'].tolist()==ids
                c=native_c[v]['c'][:,heads]
                f=np.concatenate((c,np.broadcast_to(score[:,j,None,:],(len(ids),len(heads),2))),axis=-1)[:,:,ix]
                norm=(f-mu)/sd
                for l in sorted(set(heads//hpl)):
                    mask=heads//hpl==l
                    ref=np.sqrt((norm[:,mask]**2).mean((1,2)))
                    field=f'feature_rms_L{l}'
                    if not all(field in r for r in groups[cfg['name']]):continue
                    actual=matrix(groups[cfg['name']],field,float)[:,j]
                    drift.append(dict(method=cfg['name'],view=v,layer=int(l),native_mean_rms=float(ref.mean()),
                                      corrected_mean_rms=float(actual.mean()),
                                      relative_rms=float(actual.mean()/max(ref.mean(),1e-9)),
                                      n=len(ref)))
        pd.DataFrame(drift).to_csv(dest/'cross_layer_feature_drift.csv',index=False)
    W,index=weights(images,N_BOOT) if stage!='pilot' else (None,None)
    all_metrics=[]
    all_boot={}
    mech=[]
    latency=[]
    for name,rows in groups.items():
        rt,boot=metrics(name,rows,baseline,images,W,index,methods.get(name,'forward'))
        all_metrics.extend(rt)
        all_boot[name]=boot
        if methods.get(name)!='gate':
            mech.extend(mechanisms(name,rows,baseline,images,W,index))
            for view in (*VIEWS,'all'):
                part=rows if view=='all' else [r for r in rows if r['view']==view]
                # Batch-amortized, not B=1 latency.
                latency.append(dict(method=name,view=view,n=len(part),protocol='batch_amortized',
                                    mean_prefill_ms=float(np.mean([r['prefill_gpu_batch_ms']/r['batch_size'] for r in part])),
                                    mean_e2e_ms=float(np.mean([(r['preprocessing_batch_ms']+r['inference_batch_ms'])/r['batch_size'] for r in part]))))
    table=pd.DataFrame(all_metrics)
    table.insert(0,'model',model)
    table.insert(1,'stage',stage)
    table.to_csv(dest/'metrics.csv',index=False)
    pd.DataFrame(mech).to_csv(dest/'mechanism.csv',index=False)
    pd.DataFrame(latency).to_csv(dest/'latency_batch.csv',index=False)
    if stage in ('calibration','heldout','heldout_ablation','natural','uncertainty','nonblack'):
        strata=[]
        prop=np.array([r['property'] for r in baseline[::3]])
        for label,keep in [('non_color',prop!='color'),*[(x,prop==x) for x in sorted(set(prop))]]:
            if keep.sum()<10:continue
            sub_idx=np.flatnonzero(np.repeat(keep,3))
            sub_images=images[keep]
            sub_base=[baseline[i] for i in sub_idx]
            sub_W,sub_index=weights(sub_images,N_BOOT)
            if not matrix(sub_base,'semantic_gold',bool)[:,1:].any(0).all():continue
            for name,rows in groups.items():
                result,_=metrics(name,[rows[i] for i in sub_idx],sub_base,sub_images,sub_W,sub_index,methods.get(name,'forward'))
                for r in result:
                    r['property_subset']=label
                    strata.append(r)
        pd.DataFrame(strata).to_csv(dest/'property_subgroups.csv',index=False)
    if W is not None:
        paired=[]
        refs=['native']+[name for name in groups if name.startswith(('existing_s_LR_gate_','existing_s_MD_gate_'))]
        lookup={(r['method'],r['metric']):r['value_pct'] for r in all_metrics}
        for name in groups:
            for ref in refs:
                if name==ref:continue
                for metric in ('T_mirage','worst_total_harm','worst_abstention_harm'):
                    diff=all_boot[name][metric]-all_boot[ref][metric]
                    lo,hi=np.nanquantile(diff,[.025,.975])
                    paired.append(dict(method=name,reference=ref,metric=metric,
                                       difference_pp=lookup[name,metric]-lookup[ref,metric],
                                       ci95_lo_pp=lo,ci95_hi_pp=hi,n_questions=len(ids)))
        pd.DataFrame(paired).to_csv(dest/'paired.csv',index=False)
        if methods:
            gate_items=[]
            discord=[]
            for gate in methods:
                gr=groups[gate]
                for r in gr:
                    gate_items.append(dict(method=gate,question_id=r['question_id'],view=r['view'],
                                           rejected=r['gate_trigger'],label=r['semantic_behavior'],
                                           correct=r['semantic_gold']))
                gb,gg=behavior(gr)
                for name in real_names:
                    if name=='native':continue
                    cb,cg=behavior(groups[name])
                    for j,view in enumerate(VIEWS):
                        g_ab=gb[:,j]=='ABSTAIN'; c_ab=cb[:,j]=='ABSTAIN'
                        for direction,mask in [('gate_only_abstain',g_ab&~c_ab),('correction_only_abstain',~g_ab&c_ab)]:
                            discord.append(dict(method=name,reference=gate,view=view,direction=direction,
                                                n=int(mask.sum()),n_mirage=int((mask&(cb[:,j]=='MIRAGE')).sum()),
                                                n_correct=int((mask&cg[:,j]).sum()),n_reference_correct=int((mask&gg[:,j]).sum())))
            pd.DataFrame(gate_items).to_csv(dest/'gate_items.csv',index=False)
            pd.DataFrame(discord).to_csv(dest/'gate_disagreements.csv',index=False)
    # Export native vs intervention response transitions for failure/case inspection.
    cases=[]
    for name in real_names:
        if name=='native':continue
        for b,r in zip(baseline,groups[name],strict=True):
            if r['semantic_behavior']!=b['semantic_behavior'] or r['semantic_gold']!=b['semantic_gold']:
                cases.append(dict(method=name,question_id=r['question_id'],view=r['view'],
                                  native_response=b['response'],corrected_response=r['response'],
                                  native_label=b['semantic_behavior'],label=r['semantic_behavior'],
                                  native_correct=b['semantic_gold'],corrected_correct=r['semantic_gold'],
                                  z_native=b['z'],z=r['z']))
    with (dest/'changed_cases.jsonl').open('w') as f:
        for row in cases:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(model,stage,len(ids),len(groups),'metrics complete',flush=True)


def pick(group,metrics,budget):
    entries=[]
    for c in group:
        r=metrics.loc[c['name']]
        entries.append((c,float(r['worst_total_harm']),float(r['T_mirage'])))
    feasible=[v for v in entries if v[1]<=budget]
    return min(feasible,key=lambda x:(x[2],x[1],x[0]['name'])) if feasible else min(entries,key=lambda x:(x[1],x[2],x[0]['name']))


def select(model,stage):
    folder=ROOT/'fit'/model
    source=read(folder/f'{stage}_configs.json')
    d=pd.read_csv(ROOT/'evaluation'/model/stage/'metrics.csv')
    m=d.pivot(index='method',columns='metric',values='value_pct')
    cfg=source['configs']
    baseline=[c for c in cfg if c['kind'] in ('native','audit')]
    groups=defaultdict(list)
    for c in cfg:
        if c['kind'] not in ('native','audit'):groups[c['family']].append(c)
    selections=[]
    shortlist={c['name']:c for c in baseline}
    for family,group in groups.items():
        for budget in BUDGETS:
            c,h,t=pick(group,m,budget)
            feasible=h<=budget
            if stage=='calibration' and not feasible:
                chosen=baseline[0]
            else:chosen=c
            shortlist[chosen['name']]=chosen
            selections.append(dict(family=family,budget=budget,chosen=chosen['name'],active_candidate=c['name'],
                                   active_candidate_harm=h,active_candidate_T_mirage=t,active_feasible=feasible))
            if stage=='pilot':
                # Keep a conservative intensity for full calibration if pilot estimates shift.
                close=[x for x in group if x['tag']==c['tag'] and x['lambda']<c['lambda']]
                if close and (not feasible or h>budget-3):
                    low=max(close,key=lambda x:x['lambda'])
                    shortlist[low['name']]=low
            elif not feasible:
                # Evaluate the least harmful active configuration as a predeclared
                # exploratory failure point, even if the budget-specific choice is native.
                shortlist[c['name']]=c
    if stage=='pilot':
        # On the full calibration set, also evaluate the best reconstruction
        # map that was not screened online. Match its predicted visible-view
        # correction energy to an active pilot point. This tests recovery
        # quality separately from shrinkage and remains calibration-only.
        offline=read(folder/'candidates.json')
        for layer in LAYERS[model]:
            local=[c for c in groups['C3'] if c['layer']==layer]
            trial,_,_=pick(local,m,10)
            ref=next(r for r in offline if r['tag']==trial['tag'])
            strong=max((r for r in offline if r['layer']==layer and r['map']=='HX'),key=lambda r:r['r2'])
            if strong['tag']!=ref['tag']:
                target=trial['lambda']*np.sqrt(ref['preserve_energy']/max(strong['preserve_energy'],1e-8))
                strength=min((.25,.5,1.,1.5,2.,3.,4.),key=lambda a:abs(a-target))
                name=f"{strong['tag']}__a{strength:g}"
                shortlist[name]=config(name,'adaptive',layer,strong['tag'],strength,'C3')
    next_stage='calibration' if stage=='pilot' else 'heldout'
    new=dict(model=model,stage=next_stage,configs=list(shortlist.values()),selection=selections,
             selection_dataset=stage,selection_metrics_sha256=file_sha(ROOT/'evaluation'/model/stage/'metrics.csv'))
    if next_stage=='heldout':
        new.update(frozen=True,map_sha256={str(p):file_sha(p) for p in sorted(folder.glob('*.npz'))})
        for f in (folder/'gate_thresholds.json',folder/'readout_metrics.json',
                  ROOT/'assets'/model/'basis.npz',ROOT/'asset_manifest.json'):
            new['map_sha256'][str(f)]=file_sha(f)
    save_json(folder/f'{next_stage}_configs.json',new)
    print(model,next_stage,len(shortlist),selections,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--action',choices=('pilot','analyze','select'),required=True)
    ap.add_argument('--stage',choices=('pilot','calibration','strength_scan','sequential','heldout','ablation','heldout_ablation','natural','uncertainty','nonblack'))
    args=ap.parse_args()
    if args.action=='pilot':pilot(args.model)
    elif args.action=='analyze':analyze(args.model,args.stage)
    else:select(args.model,args.stage)
