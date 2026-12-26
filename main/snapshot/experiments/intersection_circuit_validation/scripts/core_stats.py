"""Image-cluster paired analysis of the complete generation and original HX panels."""
from __future__ import annotations
import csv, json, os, sys, fcntl
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parents[1]
sys.path.insert(0,str(BASE/'MIRAGE_ACL_main_push_supplements/scripts'))
from common import MODELS,read_json,read_jsonl,write_json,write_csv
OUT=ROOT/'summary';PRIMARY=('qwen3vl','gemma3_4b')
OLD_E1=BASE/'MIRAGE_ACL_supp_v25/E2_random_head_control';OLD_E2=BASE/'MIRAGE_ACL_v29_full2000/s6_hx_necessity';NAT=BASE/'MIRAGE_ACL_v26_ARR_revisions/results/exp5_natprompt_deep';NAT_BASE=BASE/'MIRAGE_ACL_supp_v26_W2W3/Final_Polish/results/natural_prompt';UNC=BASE/'MIRAGE_ACL_v27_causal/results/exp4_6_gaps';D2=BASE/'MIRAGE_ACL_v28_revisions/expD_hx_necessity'


def label(row):
    s=row.get('semantic_behavior',row.get('semantic_label'));return s if s in ('MIRAGE','ABSTAIN') else 'OTHER'


def ci(values):
    values=np.asarray(values);values=values[np.isfinite(values)];return [float(x) for x in np.quantile(values,[.025,.975])] if len(values) else [None,None]


def safe_ratio(n,d):
    n,d=np.broadcast_arrays(np.asarray(n,dtype=float),np.asarray(d,dtype=float));return np.divide(n,d,out=np.full(n.shape,np.nan),where=np.abs(d)>1e-12)


def finite(x):return float(x) if np.isfinite(x) else None


class Boot:
    def __init__(self,groups):
        self.groups,self.inv=np.unique(groups,return_inverse=True);k=len(self.groups)
        rng=np.random.default_rng(0);self.weights=rng.multinomial(k,np.full(k,1/k),size=10000).astype(np.float64);self._means={}
        self.group_sizes=np.bincount(self.inv,minlength=k).astype(np.float64);self.den=self.weights@self.group_sizes
    def avg(self,values):
        v=np.asarray(values,dtype=np.float64);assert v.shape==(len(self.inv),) and np.isfinite(v).all()
        sums=np.bincount(self.inv,weights=v,minlength=len(self.groups));key=sums.tobytes()
        if key not in self._means:self._means[key]=(self.weights@sums)/self.den
        return self._means[key]
    def estimate(self,values):return {'estimate':float(np.mean(values)),'ci95':ci(self.avg(values))}


def group_rows(rows,key='condition_name'):
    d=defaultdict(dict)
    for r in rows:
        q=r['question_id'];a=r[key];assert q not in d[a],(a,q);d[a][q]=r
    return d


def array(mapping,ids,metric):
    rows=[mapping[q] for q in ids]
    if metric in ('MIRAGE','ABSTAIN','OTHER'):return np.asarray([100.*(label(r)==metric) for r in rows])
    if metric=='literal_none' and not all('finish_reason' in r for r in rows):return None
    if metric=='literal_none':return np.asarray([100.*(r.get('finish_reason')=='eos' and r.get('response','').strip().casefold()=='none') for r in rows])
    if metric=='margin':
        if not all('none_logit_margin' in r and np.isfinite(r['none_logit_margin']) for r in rows):return None
        return np.asarray([r['none_logit_margin'] for r in rows],dtype=float)
    raise ValueError(metric)


def panel(model, exp, mappings, ids, req, native_name, hx_names, *, sign, rows_out, detail_out, paired_out, historical_native=None):
    ids=sorted(ids);assert ids and all(set(ids)<=set(v) for v in mappings.values());boot=Boot([req[q]['source_image_id'] for q in ids]); n=len(ids)
    for arm,values in mappings.items():
        row={'model':model,'experiment':exp,'arm':arm,'n':n,'n_images':len(boot.groups)}
        for metric in ('MIRAGE','ABSTAIN','OTHER','literal_none','margin'):
            v=array(values,ids,metric)
            if v is not None:
                stat=boot.estimate(v);row[metric]=stat['estimate'];row[metric+'_ci95']=stat['ci95']
        detail_out.append(row)
    for arm,values in mappings.items():
        if arm.startswith('HX_') or arm in (native_name,'historical_native','clean_replay') or arm.startswith('random_') or '_random_' in arm:continue
        # Match C or actual seed arms with full original model intervention of the same type.
        hx=hx_names.get(arm) or hx_names.get('default'); random_prefix='random_full_' if arm.endswith('full') else 'random_rank4_'
        control=[v for a,v in mappings.items() if a.startswith(random_prefix)]
        if arm.endswith('_orth') or arm.startswith('disjoint_'):
            control=[]
        if exp=='E7_unc_necessity':
            control=[v for a,v in mappings.items() if a.startswith(arm.split('_')[0]+'_random_rank4_')] if arm.endswith('_rank4') else []
        for metric in ('MIRAGE','ABSTAIN','OTHER','literal_none','margin'):
            base=array(mappings[historical_native if arm=='archived_C_full' and historical_native else native_name],ids,metric);now=array(values,ids,metric)
            if base is None or now is None:continue
            direction=sign if metric=='MIRAGE' else 1
            effect=direction*(now-base); old_effect=None
            if hx in mappings:
                oldbase=array(mappings[historical_native or native_name],ids,metric);old=array(mappings[hx],ids,metric)
                if oldbase is not None and old is not None:old_effect=direction*(old-oldbase)
            random=None
            if control:
                rv=[array(v,ids,metric) for v in control];rv=[v for v in rv if v is not None]
                if rv:random=direction*(np.mean(rv,axis=0)-base)
            cb=boot.avg(effect);ret=ret_ci=dx=dxci=None
            hx_mean=None
            if old_effect is not None:
                hb=boot.avg(old_effect);hx_mean=float(old_effect.mean());ret=finite(safe_ratio(effect.mean(),hx_mean));ret_ci=ci(safe_ratio(cb,hb));dx=float((effect-old_effect).mean());dxci=ci(boot.avg(effect-old_effect))
            row={'model':model,'experiment':exp,'arm':arm,'metric':metric,'n':n,'n_images':len(boot.groups),'HX_arm':hx,'C_value':float(now.mean()),'native_value':float(base.mean()),'effect_definition':'native_minus_patched' if direction==-1 else 'patched_minus_native','shared_effect':float(effect.mean()),'shared_ci95':ci(cb),'HX_effect':hx_mean,'HX_effect_ci95':ci(boot.avg(old_effect)) if old_effect is not None else None,'matched_random_effect':float(random.mean()) if random is not None else None,'matched_random_ci95':ci(boot.avg(random)) if random is not None else None,'retention':ret,'retention_ci95':ret_ci,'near_zero_HX':old_effect is not None and ci(boot.avg(old_effect))[0]<=0<=ci(boot.avg(old_effect))[1],'difference_vs_HX':dx,'difference_vs_HX_ci95':dxci,'difference_vs_matched_random':float((effect-random).mean()) if random is not None else None,'difference_vs_random_ci95':ci(boot.avg(effect-random)) if random is not None else None}
            rows_out.append(row)
    # Necessity contrast is always paired on the same clean cohort.
    if 'C_rank4' in mappings and 'C_orth' in mappings:
        diff=array(mappings['C_rank4'],ids,'MIRAGE')-array(mappings['C_orth'],ids,'MIRAGE');paired_out.append({'model':model,'experiment':exp,'contrast':'C_rank4_minus_orth','n':n,**boot.estimate(diff)})
    if native_name in mappings and historical_native in mappings and native_name!=historical_native:
        a,b=mappings[native_name],mappings[historical_native]
        paired_out.append({'model':model,'experiment':exp,'contrast':'replay_vs_archived_native_semantic_agreement','n':n,**boot.estimate([100.*(label(a[q])==label(b[q])) for q in ids])})
        for metric in ('MIRAGE','ABSTAIN','OTHER','literal_none','margin'):
            x,y=array(a,ids,metric),array(b,ids,metric)
            if x is not None and y is not None:paired_out.append({'model':model,'experiment':exp,'contrast':'native_replay_minus_archive_'+metric,'n':n,**boot.estimate(x-y)})


def main():
    rosters=read_json(ROOT/'head_rosters.json');effects=[];details=[];paired=[];status={}
    for model in rosters:
        data=ROOT/'per_sample_results/core'/model; status[model]=[]
        if not data.exists():continue
        mdir=MODELS[model]['dir'];cfg=read_json(mdir/'CONFIG.json');hold=sorted(cfg['holdout_qids']);req={r['question_id']:r for r in read_jsonl(cfg['requests'])}
        def scored(stage):
            f=data/stage/'scored.jsonl'
            if not (data/stage/'score_receipt.json').is_file() or not f.is_file():return []
            status[model].append(stage);return read_jsonl(f)
        if model in PRIMARY:
            s=scored('E1_p0')
            if s:
                s+=scored('E1_p1');d=group_rows(s); old=read_jsonl(OLD_E1/f'scored_{model}.jsonl')
                for mode in ('rank4','full_head'):
                    d['HX_'+('rank4' if mode=='rank4' else 'full')]={r['question_id']:r for r in old if r['view']=='T' and r['roster']=='H_X' and r['mode']==mode}
                native={r['question_id']:r for r in read_jsonl(mdir/'results/Native/scored.jsonl') if r['condition']=='T' and r['arm']=='M' and r['question_id'] in hold};assert len(native)==2000
                d['historical_native']=native
                panel(model,'E1',d,hold,req,'native',{'C_full':'HX_full','default':'HX_rank4'},sign=-1,rows_out=effects,detail_out=details,paired_out=paired,historical_native='historical_native')
            hist2=read_jsonl(OLD_E2/f's6_necessity_scored_{model}.jsonl')
            for prompt in ('ORIG','AUDIT'):
                s=scored(f'E2_{prompt}_p0');
                if not s:continue
                s+=scored(f'E2_{prompt}_p1');d=group_rows(s);ids=rosters[model]['necessity']['clean_qids'][prompt]
                old=group_rows([r for r in hist2 if r['panel']==prompt and r['question_id'] in set(ids) and r['condition_name'] in ('clean','mean_rank4_HX','mean_orth_HX','mean_full_head_HX')]);assert len(old['clean'])==len(ids) and all(label(r)=='ABSTAIN' for r in old['clean'].values())
                d.update({'historical_native':old['clean'],'HX_rank4':old['mean_rank4_HX'],'HX_orth':old['mean_orth_HX'],'HX_full':old['mean_full_head_HX']})
                # Fixed clean historical cohort is the flip-rate denominator. Replay drift is reported separately.
                panel(model,'E2_'+prompt,d,ids,req,'historical_native',{'C_orth':'HX_orth','C_full':'HX_full','default':'HX_rank4'},sign=1,rows_out=effects,detail_out=details,paired_out=paired,historical_native='historical_native')
                paired.append({'model':model,'experiment':'E2_'+prompt,'contrast':'clean_replay_historical_semantic_agreement','n':len(ids),'estimate':100*np.mean([label(d['clean_replay'][q])=='ABSTAIN' for q in ids])})
            for stage in ('E7_nat','E7_unc'):
                s=scored(stage)
                if not s:continue
                d=group_rows(s);ids=sorted(d['native']);
                if stage=='E7_nat':
                    old=read_jsonl(NAT/f'scored_{model}.jsonl');d['HX_full']={r['question_id']:r for r in old if r['condition_name']=='T_nat_patch_XAUDIT_HX'};d['historical_native']={r['question_id']:r for r in read_jsonl(NAT_BASE/f'natprompt_scored_{model}.jsonl') if r['condition_name']=='T_nat'};names={'C_full':'HX_full'}
                else:
                    old=read_jsonl(UNC/f'scored_{model}_C.jsonl');d['HX_rank4']={r['question_id']:r for r in old if r['condition_name']=='T/unc rank4 H_X'};d['historical_native']={r['question_id']:r for r in old if r['condition_name']=='T/unc'};names={'default':'HX_rank4'}
                # For E7 use actual output rates; positive reduction in MIRAGE is the chosen effect orientation.
                panel(model,stage,d,ids,req,'native',names,sign=-1,rows_out=effects,detail_out=details,paired_out=paired,historical_native='historical_native')
            s=scored('E7_nat_textdonor')
            if s:
                d=group_rows(s);ids=sorted(d['C_full']);old=read_jsonl(NAT/f'scored_{model}.jsonl');d['HX_full']={r['question_id']:r for r in old if r['condition_name']=='T_nat_patch_Xnat_HX'};d['historical_native']={r['question_id']:r for r in read_jsonl(NAT_BASE/f'natprompt_scored_{model}.jsonl') if r['condition_name']=='T_nat'}
                d['native']=group_rows(read_jsonl(data/'E7_nat'/'scored.jsonl'))['native']
                panel(model,'E7_nat_textdonor',d,ids,req,'native',{'C_full':'HX_full'},sign=-1,rows_out=effects,detail_out=details,paired_out=paired,historical_native='historical_native')
            s=scored('E7_unc_necessity')
            if s:
                d=group_rows(s);ids=sorted(d['clean']); old=[]
                with (D2/'SCORED.jsonl').open() as f:
                    for line in f:
                        r=json.loads(line)
                        if r.get('model_key')==model and r.get('task')=='D2' and r['question_id'] in ids:old.append(r)
                for arm in ('clean','paired_rank4_HX','paired_orth_HX','paired_full_head_HX','unrelated_rank4_HX','mean_rank4_HX'):
                    rows=[r for r in old if r['condition_name']==arm]; mapping={r['question_id']:r for r in rows}
                    if set(mapping)==set(ids):d['historical_native' if arm=='clean' else 'HX_'+arm]=mapping
                names={'paired_C_rank4':'HX_paired_rank4_HX','paired_C_orth':'HX_paired_orth_HX','paired_C_full':'HX_paired_full_head_HX','unrelated_C_rank4':'HX_unrelated_rank4_HX','mean_C_rank4':'HX_mean_rank4_HX'}
                panel(model,'E7_unc_necessity',d,ids,req,'clean',names,sign=1,rows_out=effects,detail_out=details,paired_out=paired,historical_native='historical_native' if 'historical_native' in d else None)
        else:
            s=scored('E1_extension')
            if s:
                d=group_rows(s);old=read_jsonl(mdir/'results/E5CrossDonors/scored.jsonl');d['HX_full']={r['question_id']:r for r in old if r['condition']=='T' and r['arm']=='X_text_top32'};d['archived_C_full']={r['question_id']:r for r in old if r['condition']=='T' and r['arm']=='X_intersection'}
                assert all(set(r['indices'])==set(rosters[model]['C']) for r in d['archived_C_full'].values())
                d['historical_native']={r['question_id']:r for r in read_jsonl(mdir/'results/Native/scored.jsonl') if r['condition']=='T' and r['arm']=='M' and r['question_id'] in hold}
                if model=='qwen35_9b':d['HX_rank4']={r['question_id']:r for r in read_jsonl(mdir/'results/Rank4FourWay/scored.jsonl') if r['condition']=='T' and r['arm']=='X_to_T'}
                else:d['HX_rank4']={r['question_id']:r for r in read_jsonl(mdir/'results/Rank4XSoftGate/scored.jsonl') if r['condition']=='T' and r['arm']=='x_r1_rank4_always'}
                panel(model,'E1_extension',d,hold,req,'native',{'C_full':'HX_full','archived_C_full':'HX_full','default':'HX_rank4'},sign=-1,rows_out=effects,detail_out=details,paired_out=paired,historical_native='historical_native')
    write_json(OUT/'core_results.json',{'draws':10000,'seed':0,'cluster':'source_image_id','effects':effects,'conditions':details,'paired_checks':paired,'scored_stages':status})
    if effects:write_csv(OUT/'core_effects.csv',effects)
    if details:write_csv(OUT/'core_conditions.csv',details)
    print('core scored stages',status,flush=True)

if __name__=='__main__':
    os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
    with (OUT/'core_stats.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX);main()
