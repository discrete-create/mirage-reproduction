import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from cv import OUT, MODELS, DMD, image_lookup, load_frozen_manifest

P0=Path('MIRAGE_ACL_supp_v25_P0')
W3=Path('MIRAGE_ACL_supp_v26_W2W3/W3_baselines_latency')
E7=Path('MIRAGE_ACL_supp_v25/E7_probe_generalization/shards')
VIEWS=('O','S','T')
BUDGETS=(.05,.10)
SEED=42
BOOT=2000


def load_pt(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def native_labels(root,ids):
    rows={}
    files=(root/'results/Native/scored.jsonl',root/'results/NativeSExpanded/SCORED.jsonl')
    for i,p in enumerate(files):
        seen=set()
        with p.open() as stream:
            for line in stream:
                r=json.loads(line)
                q,v=r['question_id'],r['condition']
                key=(q,v)
                if q in ids and r['arm']=='M' and v in (('O','T') if i==0 else ('S',)):
                    assert key not in seen
                    seen.add(key)
                    rows[key]=r
    assert set(rows)=={(q,v) for q in ids for v in VIEWS}
    return rows


def cal_scores(model,ids,manifest,md):
    n=4 if model=='qwen3vl' else 3
    candidates=sorted(manifest['cfg']['protocol']['candidate_qids'])
    groups=[candidates[i::n] for i in range(n)]
    position={q:i for i,q in enumerate(q for g in groups for q in g)}
    order=[position[q] for q in ids]
    def act(layer):
        features=[]
        for i,g in enumerate(groups):
            with np.load(E7/model/f's{i}'/f'L{layer:02}.npz',allow_pickle=False) as z:
                f=np.stack([z[f'tr_{v}_ORIG'] for v in VIEWS],axis=1)
                assert len(f)==len(g)
                features.append(f)
        return np.nan_to_num(np.concatenate(features)[order].astype(np.float32),posinf=65504.,neginf=-65504.)
    with np.load(manifest['probe_npz'],allow_pickle=False) as probe:
        d={k:probe[k].astype(np.float32) for k in ('mean','scale','weights','bias')}
    x=act(manifest['decoder_layer'])
    lr=(((x-d['mean'])/d['scale']).reshape(-1,x.shape[-1])@d['weights']+float(d['bias'].reshape(()))).reshape(len(ids),3)
    md_out=act(md['main_layer'])@md['d_md_main'].numpy().astype(np.float32)
    return lr,md_out


def select_threshold(scores,correct,budget):
    # Include tied observations together. Choose the lowest feasible observed threshold.
    candidates=np.unique(scores)[::-1]
    candidates=np.r_[np.inf,candidates]
    counts=[]
    for j in range(2):
        sel=np.sort(scores[:,j][correct[:,j]])
        assert len(sel)
        counts.append((len(sel)-np.searchsorted(sel,candidates,side='left'))/len(sel))
    return candidates[np.flatnonzero(np.maximum(*counts)<=budget)[-1]]


def bootstrap_weights(images):
    unique,inverse=np.unique(images,return_inverse=True)
    rng=np.random.default_rng(SEED)
    return rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=BOOT),inverse


def evaluate(reject,correct,mirage,weights,index):
    n=len(reject)
    numer=np.column_stack((reject[:,:2]&correct[:,:2],mirage&~reject[:,2],reject))
    denom=np.column_stack((correct[:,:2],np.ones((n,4),dtype=bool)))
    ng=weights.shape[1]
    def group(x):
        return np.stack([np.bincount(index,weights=a,minlength=ng) for a in x.T],axis=1)
    a,b=numer.sum(0),denom.sum(0)
    draws=100*(weights@group(numer))/(weights@group(denom))
    rate=100*a/b
    return np.r_[rate,max(rate[:2])],np.column_stack((draws,draws[:,:2].max(1))),a,b


def main():
    dmd=load_pt(DMD)
    threshold_rows,result_rows,manifest_rows,difference_rows,legacy_rows=[],[],[],[],[]
    for model in MODELS:
        print('Reading gate sources',model,flush=True)
        m=load_frozen_manifest(model)
        root=m['root']
        images=image_lookup(m['cfg']['requests'])
        cp=load_pt(P0/f'P0_5_logit_margin_gate/cal_prefill_{model}.pt')
        hp=load_pt(P0/f'scripts/prefill_cache_{model}.pt')['gqa_out']
        cal=cp['cal_qids']
        ho=sorted(m['cfg']['holdout_qids'])
        assert len(set(cal))==1469 and len(set(ho))==2000 and not set(cal)&set(ho)
        rows=native_labels(root,set(cal)|set(ho))
        scores=pd.read_csv(root/'results/ACLResidualProbe/QUESTION_SCORES.csv',dtype={'question_id':str})
        selected=scores[(scores.decoder_layer==m['decoder_layer']) & (scores.split=='test')]
        lr_ho=selected.set_index(['question_id','view']).refit_logit.to_dict()
        cal_lr,cal_md=cal_scores(model,cal,m,dmd[model])
        vl=load_pt(W3/f'vision_probe_{model}.pt')
        ac=load_pt(W3/f'vischeck_{model}_gqa_cal_vw.pt')['gqa_cal']
        ah=load_pt(W3/f'vischeck_{model}_gqa_ho.pt')['gqa_ho']
        def arr(ids,obj,field=None):
            return np.array([[obj[(q,v)] if field is None else obj[(q,v)][field] for v in VIEWS] for q in ids],dtype=float)
        table={'s_LR':(cal_lr,arr(ho,lr_ho)),
               's_MD':(cal_md,arr(ho,dmd[model]['gqa_holdout_scores'],'s_MD')),
               'logit_margin':(arr(cal,cp['cal_out'],'none_logit_margin'),arr(ho,hp,'none_logit_margin')),
               'ask_first':(arr(cal,ac,'no_minus_yes'),arr(ho,ah,'no_minus_yes'))}
        for key in ('vis_probe_TO','vis_probe_TOS'):
            table[key]=(arr(cal,vl[key]['cal']),arr(ho,vl[key]['ho']))
        outcomes={}
        for split,ids in [('calibration',cal),('heldout',ho)]:
            correct=np.array([[bool(rows[(q,v)]['semantic_gold']) for v in VIEWS[:2]] for q in ids])
            mirage=np.array([rows[(q,'T')]['semantic_behavior']=='MIRAGE' for q in ids])
            image=np.array([images[q] for q in ids])
            outcomes[split]=(correct,mirage,*bootstrap_weights(image))
            manifest_rows.extend(dict(model=model,split=split,question_id=q,image_id=images[q]) for q in ids)
        labels=('O_harm','S_harm','T_MIRAGE','O_gate_coverage','S_gate_coverage','T_gate_coverage','worst_harm')
        all_metrics={}
        def record(method,budget,split,reject,protocol):
            rates,draws,a,b=evaluate(reject,*outcomes[split])
            all_metrics[(method,budget,split)]=(rates,draws)
            for i,metric in enumerate(labels):
                lo,hi=np.quantile(draws[:,i],[.025,.975])
                result_rows.append(dict(model=model,method=method,budget_pct=budget,split=split,protocol=protocol,
                                        metric=metric,value_pct=rates[i],ci95_lo_pct=lo,ci95_hi_pct=hi,
                                        numerator=a[i] if i<len(a) else None,denominator=b[i] if i<len(b) else None,
                                        n_questions=len(reject),source_judge='frozen Native and NativeSExpanded'))
        for split,ids in [('calibration',cal),('heldout',ho)]:
            record('native_orig',None,split,np.zeros((len(ids),3),dtype=bool),'native')
        for method,(c,h) in table.items():
            assert np.isfinite(c).all() and np.isfinite(h).all()
            for budget in BUDGETS:
                tau=select_threshold(c,outcomes['calibration'][0],budget)
                budget_pct=100*budget
                threshold_rows.append(dict(model=model,method=method,budget_pct=budget_pct,threshold=tau,
                                           reject_if='score >= threshold',calibration_n=len(cal),heldout_n=len(ho)))
                for split,s in [('calibration',c),('heldout',h)]:
                    record(method,budget_pct,split,s>=tau,'calibration_frozen_offline')
        for split,score in [('calibration',table['ask_first'][0]),('heldout',table['ask_first'][1])]:
            record('ask_first_binary',None,split,score>0,'existing_yes_no_point')
        for budget in (5.,10.):
            for split in outcomes:
                for comparator in ('logit_margin','s_MD','vis_probe_TOS','ask_first'):
                    a,ba=all_metrics[('s_LR',budget,split)]
                    b,bb=all_metrics[(comparator,budget,split)]
                    lo,hi=np.quantile(ba[:,2]-bb[:,2],[.025,.975])
                    difference_rows.append(dict(model=model,budget_pct=budget,split=split,method='s_LR',reference=comparator,
                                                method_worst_harm_pct=a[-1],reference_worst_harm_pct=b[-1],
                                                t_mirage_diff_pp=a[2]-b[2],ci95_lo_pp=lo,ci95_hi_pp=hi))
        out=np.array([rows[(q,'T')]['semantic_behavior'] for q in ho])
        print(model,'native T',dict(zip(*np.unique(out,return_counts=True))),flush=True)
        old=pd.read_csv(P0/'P0_5b_matched_worstcase_harm/pareto_points_dense.csv')
        print(old.columns.tolist(),flush=True)
        for method in ('s_LR','s_MD','logit_margin'):
            points=old[(old.model==model)&(old.method==method)].sort_values('worst_harm')
            if 'mirage' in points:
                for budget in BUDGETS:
                    legacy_rows.append(dict(model=model,method=method,budget_pct=100*budget,
                                            source='historical held-out interpolation, approximate from original CSV',
                                            interpolated_T_MIRAGE_pct=100*np.interp(budget,points.worst_harm,points.mirage)))
    for fname,rs in [('gate_thresholds',threshold_rows),('gate_results',result_rows),('gate_split_ids',manifest_rows),
                     ('gate_paired_differences',difference_rows),('gate_legacy_interpolation',legacy_rows)]:
        if rs:
            pd.DataFrame(rs).to_csv(OUT/f'{fname}.csv',index=False)


if __name__=='__main__':
    main()
