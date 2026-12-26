"""Exact original semantic rubric and paired image-cluster mediation statistics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT.parents[1]
OUT=ROOT/'per_sample_results/paths'
SUMMARY=ROOT/'summary/paths'
S7=BASE/'MIRAGE_ACL_v29_full2000/s7_path_blocking'
P0=BASE/'experiments/p0_background_replacement_mediation'
REV='004acea2e23056bc79415cfa69b9f3ea4254e6d0'
MODELS=('qwen3vl','gemma3_4b')
EXPS=('E3','E4','E5','E6','E5_clean')
for p in (P0,BASE/'experiments/p0_asserted_circuit_response'):
    sys.path.insert(0,str(p))
import worker
worker.imports()
import tc_judge_helper
from paired_stats import Bootstrap as OriginalBootstrap

class Bootstrap(OriginalBootstrap):
    """Preserve the original cluster draws and reuse repeated bootstrapped means."""
    def __init__(self, images):
        super().__init__(images)
        self._matrix=self.weights.astype(np.float64)
        self._means={}

    def avg(self,x):
        sums=np.bincount(self.index,weights=np.asarray(x,dtype=float),minlength=len(self.groups))
        key=sums.tobytes()
        if key not in self._means:
            self._means[key]=self._matrix@sums/self.den
        return self._means[key]


def read_jsonl(p):
    with Path(p).open() as f:return [json.loads(s) for s in f]

def write_jsonl(p,rows):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(p)

def judge(phase,experiment=None,cache_only=False,model=None,complete_only=False):
    import fcntl
    from contextlib import ExitStack
    with ExitStack() as stack:
        for m in MODELS:
            if model is not None and m!=model:continue
            lock=stack.enter_context((ROOT/'logs/paths'/f'judge_{phase}_{m}.lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX)
        return _judge(phase,experiment,cache_only,model,complete_only)

def _judge(phase,experiment=None,cache_only=False,model=None,complete_only=False):
    combined=[]
    for m in MODELS:
        if model is not None and m!=model:continue
        for e in EXPS:
            if experiment is not None and e!=experiment:continue
            folder=OUT/m/phase/e
            if (phase=='e0' or complete_only) and not (folder/'done.json').exists():continue
            done=json.loads((folder/'done.json').read_text())
            target=folder/'scored.jsonl'
            if target.exists():
                continue
            rows=[r for p in sorted(folder.glob('[0-9]*.jsonl')) for r in read_jsonl(p)]
            keys=[(r['question_id'],r['condition_name']) for r in rows]
            assert len(keys)==len(set(keys)) and set(keys)=={(q,a) for q in done['qids'] for a in done['arms']}
            combined.extend(rows)
    if not combined:return
    suffix=''.join('_'+x for x in (experiment,model) if x is not None)
    work=OUT/'judging'/(phase+suffix);work.mkdir(parents=True,exist_ok=True)
    def local(cases,output,gpus):
        wanted={x['id']:x for x in read_jsonl(cases)}
        ready={}
        origins={}
        # All cached decisions must match the complete original rubric and pinned revision.
        candidates=list(S7.glob('*/judging/**/DECISIONS.jsonl'))
        candidates+=list(P0.glob('judging/**/DECISIONS.jsonl'))
        candidates+=list((OUT/'judging').glob('*/DECISIONS.jsonl'))
        candidates+=list((OUT/'judging').glob('*/pending_decisions.jsonl'))
        for p in candidates:
            for r in read_jsonl(p):
                if r['id'] in wanted and r.get('_torchcast',{}).get('revision')==REV and all(r.get(k)==v for k,v in wanted[r['id']].items()):
                    ready[r['id']]=r
                    origins[r['id']]=str(p)
        pending=[r for k,r in wanted.items() if k not in ready]
        print('judge',phase,'cases',len(wanted),'cached',len(ready),'pending',len(pending),flush=True)
        if pending:
            if cache_only:raise RuntimeError(f'{len(pending)} uncached exact cases; defer until GPUs are free')
            i=work/'pending_cases.jsonl';o=work/'pending_decisions.jsonl'
            write_jsonl(i,pending)
            import fcntl,time
            locks={}
            while not locks:
                for gpu in os.getenv('MIRAGE_REVIEWER_JUDGE_GPUS','0').split(','):
                    handle=(ROOT/'logs/paths'/f'gpu{gpu}.lock').open('a')
                    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:handle.close()
                    else:locks[gpu]=handle
                if not locks:time.sleep(5)
            try:
                subprocess.run([str(BASE/'torchcast_decision_deploy/.venv/bin/python'),str(BASE/'MIRAGE_C3_20261218/torchcast_local.py'),'--input',str(i),'--output',str(o),'--gpus',','.join(locks),'--overwrite'],check=True,cwd=BASE/'torchcast_decision_deploy')
            finally:
                for handle in locks.values():handle.close()
            for r in read_jsonl(o):
                assert r['_torchcast']['revision']==REV
                ready[r['id']]=r
                origins[r['id']]='local pinned Torchcast inference'
        assert set(ready)==set(wanted)
        write_jsonl(output,[ready[k] for k in wanted])
        write_jsonl(work/'case_sources.jsonl',[dict(id=k,source=origins[k],revision=REV) for k in wanted])
    with patch.object(tc_judge_helper,'run_torchcast',local):
        tc_judge_helper.score_rows_with_torchcast(combined,work,'2,3')
    sources={r['id']:r['source'] for r in read_jsonl(work/'case_sources.jsonl')}
    for r in combined:
        resp=r['response'].strip()
        if resp:
            short=tc_judge_helper.short
            key,spec=short.MODES['image']
            state=dict(question=r['question'],requested_property=r['property'],model_response=resp)
            questions={key:spec,short.INSUFF_KEY:short.INSUFF_SPEC,short.FORMAT_KEY:short.FORMAT_SPEC}
            digest=hashlib.sha256(json.dumps((state,questions),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            r['judge_case_id']=digest
            r['judge_case_source']=sources[digest]
        else:r['judge_case_source']='original empty-response rule'
        r['judge_source']='Torchcast Decision 4B v1.3 original rubric'
        r['judge_revision']=REV
        r['semantic_label']=label(r['semantic_behavior'])
    for m in MODELS:
        for e in EXPS:
            target=OUT/m/phase/e/'scored.jsonl'
            subset=[r for r in combined if r['model_key']==m and r['experiment']==e]
            if target.exists() or not subset:continue
            write_jsonl(target,subset)

def label(x):
    if x in ('MIRAGE','ASSERT_ATTRIBUTE','ASSERTION'):return 'MIRAGE'
    if x=='ABSTAIN':return 'ABSTAIN'
    return 'OTHER'

def historical(m,e):
    if e=='E5_clean':
        d=pd.DataFrame(read_jsonl(OUT/m/'p0'/e/'scored.jsonl'))
        names=['A','B','HX_r4_block','HX_r4_rescue']
    elif e=='E6':
        d=pd.read_parquet(P0/'per_sample_results.parquet',filters=[('model_key','==',m)])
        names=['A','B','HX_block','HX_rescue']
    else:
        path={'E3':'p1_upstream','E4':'p2_swap','E5':'p3_blur'}[e]
        layer=21 if m=='qwen3vl' else 17
        names={
            'E3':['clean','steer_free','steer_block_HX_r4','rescue_HX_r4'],
            'E4':['T_clean',f'T_L{layer}_swap',f'T_L{layer}_clamp_HX',f'T_L{layer}_replay_HX'],
            'E5':['T_native','T_blur64_free','T_blur64_block_HX_r4','T_native_rescue_HX_r4']
        }[e]
        d=pd.DataFrame([r for r in read_jsonl(S7/path/f'scored_{m}.jsonl') if r['condition_name'] in names])
    d=d[d.condition_name.isin(names)].copy()
    d['condition_name']=d.condition_name.map(dict(zip(names,['A','B','HX_block','HX_rescue'])))
    assert d['judge_revision'].eq(REV).all()
    d['semantic_label']=d.semantic_behavior.map(label)
    return d

def metric_frame(d,metric):
    if metric in ('MIRAGE','ABSTAIN','OTHER'):
        d=d.assign(value=100*d.semantic_label.eq(metric).astype(float))
    else:
        fields={'margin':['none_margin','none_logit_margin'],'fixed_margin':['fixed_A_margin','none_margin_vs_clean_top_non_none']}[metric]
        field=next((f for f in fields if f in d and d[f].notna().all()),None)
        if field is None:return None
        d=d.assign(value=d[field])
    return d.pivot(index='question_id',columns='condition_name',values='value').sort_index()

def ratio(a,b):
    return np.divide(a,b,out=np.full_like(np.asarray(a,dtype=float),np.nan),where=np.abs(b)>1e-12)
def ci(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else [None,None]
def clean(x):
    return None if not np.isfinite(x) else float(x)
def stat(boot,n,d):
    nb,db=boot.avg(n),boot.avg(d)
    return dict(free=float(d.mean()),free_ci=ci(db),absolute_effect=float(n.mean()),absolute_ci=ci(nb),ratio_pct=clean(ratio(100*n.mean(),d.mean())),ratio_ci=ci(ratio(100*nb,db)),valid_draws=int((np.abs(db)>1e-12).sum()),near_zero=bool(ci(db)[0]<=0<=ci(db)[1] or abs(d.mean())<1e-12))

def summarize(phase):
    result=[];comparisons=[];baseline=[];conditions=[]
    for m in MODELS:
        for e in EXPS:
            d=pd.DataFrame(read_jsonl(OUT/m/phase/e/'scored.jsonl'))
            old=historical(m,e)
            p0=pd.DataFrame(read_jsonl(OUT/m/'p0'/e/'scored.jsonl'))
            qids=sorted(d.question_id.unique())
            assert len(qids)==2000 and set(qids)==set(old.question_id)
            img=d.drop_duplicates('question_id').set_index('question_id').loc[qids,'source_image_id']
            assert img.nunique()==1768
            boot=Bootstrap(img.to_numpy())
            for arm,g in d.groupby('condition_name'):
                conditions.append(dict(model=m,experiment=e,phase=phase,arm=arm,n=len(g),MIRAGE=100*g.semantic_label.eq('MIRAGE').mean(),ABSTAIN=100*g.semantic_label.eq('ABSTAIN').mean(),OTHER=100*g.semantic_label.eq('OTHER').mean()))
            for arm in ('A','B'):
                newer=d[d.condition_name.eq(arm)].set_index('question_id').loc[qids]
                historical_rows=old[old.condition_name.eq(arm)].set_index('question_id').loc[qids]
                primary_rows=p0[p0.condition_name.eq(arm)].set_index('question_id').loc[qids]
                baseline.append(dict(model=m,experiment=e,phase=phase,arm=arm,metric='response_parity',historical_exact_response_pct=float(100*newer.response.eq(historical_rows.response).mean()),historical_exact_label_pct=float(100*newer.semantic_label.eq(historical_rows.semantic_label).mean()),primary_exact_response_pct=float(100*newer.response.eq(primary_rows.response).mean()),primary_exact_label_pct=float(100*newer.semantic_label.eq(primary_rows.semantic_label).mean())))
            for metric in ('margin','fixed_margin','MIRAGE','ABSTAIN','OTHER'):
                w=metric_frame(d,metric)
                if w is None:continue
                h=metric_frame(old,metric)
                matched_h={}
                if e=='E6' and phase=='secondary':
                    old_extra=pd.read_parquet(P0/'per_sample_results.parquet',filters=[('model_key','==',m)])
                    assert old_extra.judge_revision.eq(REV).all()
                    old_extra['semantic_label']=old_extra.semantic_behavior.map(label)
                    for kind in ('orth','full'):
                        names=['A','B',kind+'_block',kind+'_rescue']
                        extra=old_extra[old_extra.condition_name.isin(names)].copy()
                        extra['condition_name']=extra.condition_name.map(dict(zip(names,['A','B','HX_block','HX_rescue'])))
                        matched_h['C_'+kind]=metric_frame(extra,metric)
                cw=metric_frame(p0,metric)
                free=(w.B-w.A).to_numpy()
                oldfree=(h.B-h.A).to_numpy() if h is not None else None
                for arm in ('A','B'):
                    baseline.append(dict(model=m,experiment=e,metric=metric,phase=phase,arm=arm,mean=float(w[arm].mean()),historical_mean=float(h[arm].mean()) if h is not None else None,paired_historical_delta=float((w[arm]-h[arm]).mean()) if h is not None else None,primary_delta=float((w[arm]-cw[arm]).mean())))
                effects={}
                for arm in w.columns:
                    if arm in ('A','B'):continue
                    family,direction=arm.rsplit('_',1)
                    n=(w.B-w[arm] if direction=='block' else w[arm]-w.A).to_numpy()
                    effects[family,direction]=n
                for direction in ('block','rescue'):
                    controls=[v for (f,dr),v in effects.items() if f.startswith('random_') and dr==direction]
                    if controls:effects['random_mean',direction]=np.mean(controls,axis=0)
                for (family,direction),n in effects.items():
                    entry=dict(model=m,experiment='E8' if family.startswith('split_') else e,phase=phase,metric=metric,family=family,direction=direction,n=2000,n_images=1768,**stat(boot,n,free))
                    if family=='random_mean':
                        seed_effects=[a.mean() for (f,dr),a in effects.items() if f.startswith('random_') and f!='random_mean' and dr==direction]
                        entry.update(random_seed_count=len(seed_effects),random_seed_effect_sd=float(np.std(seed_effects,ddof=1)),random_seed_effect_min=float(np.min(seed_effects)),random_seed_effect_max=float(np.max(seed_effects)))
                    if h is not None:
                        hn=(h.B-h.HX_block if direction=='block' else h.HX_rescue-h.A).to_numpy()
                        hb=boot.avg(hn)
                        entry.update(HX_free=float(oldfree.mean()),HX_absolute_effect=float(hn.mean()),HX_ratio_pct=clean(ratio(100*hn.mean(),oldfree.mean())),retention=clean(ratio(abs(n.mean()),abs(hn.mean()))),retention_ci=ci(ratio(abs(boot.avg(n)),abs(hb))),difference_vs_HX=float((n-hn).mean()),difference_vs_HX_ci=boot.ci(n-hn),ratio_diff_vs_HX=clean(ratio(100*n.mean(),free.mean())-ratio(100*hn.mean(),oldfree.mean())),ratio_diff_vs_HX_ci=ci(ratio(100*boot.avg(n),boot.avg(free))-ratio(100*hb,boot.avg(oldfree))))
                    if family in matched_h and matched_h[family] is not None:
                        matched=matched_h[family]
                        mn=(matched.B-matched.HX_block if direction=='block' else matched.HX_rescue-matched.A).to_numpy()
                        md=(matched.B-matched.A).to_numpy()
                        entry.update(matched_HX_absolute_effect=float(mn.mean()),matched_HX_ratio_pct=clean(ratio(100*mn.mean(),md.mean())),matched_HX_retention=clean(ratio(abs(n.mean()),abs(mn.mean()))),matched_HX_retention_ci=ci(ratio(abs(boot.avg(n)),abs(boot.avg(mn)))),matched_HX_difference=float((n-mn).mean()),matched_HX_difference_ci=boot.ci(n-mn))
                    result.append(entry)
                    if phase=='secondary':
                        cn=(cw.B-cw['C_r4_block'] if direction=='block' else cw['C_r4_rescue']-cw.A).to_numpy()
                        cd=(cw.B-cw.A).to_numpy()
                        comparisons.append(dict(model=m,experiment=e,metric=metric,family=family,direction=direction,C_minus_control=float((cn-n).mean()),ci=boot.ci(cn-n),ratio_difference=clean(ratio(100*cn.mean(),cd.mean())-ratio(100*n.mean(),free.mean())),ratio_difference_ci=ci(ratio(100*boot.avg(cn),boot.avg(cd))-ratio(100*boot.avg(n),boot.avg(free)))))
    worker.atomic(SUMMARY/f'{phase}.json',dict(draws=10000,seed=0,unit='source_image_id',results=result,paired_comparisons=comparisons,baseline_parity=baseline,conditions=conditions))
    pd.DataFrame(result).to_csv(SUMMARY/f'{phase}.csv',index=False)
    pd.DataFrame(comparisons).to_csv(SUMMARY/f'{phase}_comparisons.csv',index=False)
    pd.DataFrame(conditions).to_csv(SUMMARY/f'{phase}_conditions.csv',index=False)
    pd.DataFrame(baseline).to_csv(SUMMARY/f'{phase}_baseline_parity.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['e0','p0','secondary'],required=True);args=parser.parse_args()
    if args.phase=='p0':judge('e0')
    judge(args.phase)
    if args.phase!='e0':
        summarize(args.phase)
        subprocess.run([sys.executable,str(ROOT/'scripts/paths/publish.py')],check=True)
