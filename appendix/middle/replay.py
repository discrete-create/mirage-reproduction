"""Recompute MIRAGE ARR v13 Tables 16–23 from compact frozen observations."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import lzma
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
MODELS = ('qwen3vl', 'gemma3_4b', 'qwen35_9b', 'gemma4_12b')

def read(table, model):
    with np.load(ROOT/'data'/f'{table}_{model}.npz', allow_pickle=False) as f:
        return dict(f)

def read_rows(table, model):
    with lzma.open(ROOT/'data'/f'{table}_{model}.jsonl.xz', 'rt') as f:
        return [json.loads(line) for line in f]

def group(rows, key):
    result = defaultdict(list)
    for r in rows:
        result[r[key]].append(r)
    for values in result.values():
        values.sort(key=lambda r:r['question_id'])
        assert len({r['question_id'] for r in values})==len(values)
    return result

@lru_cache(maxsize=8)
def indices(n, nboot=2000, seed=0):
    return np.random.default_rng(seed).integers(n, size=(nboot,n))

def ci(point, samples):
    return {'point': float(point), 'ci95': np.quantile(samples,[.025,.975]).tolist()}

def boot(xs):
    xs = np.asarray(xs,dtype=float)
    return ci(xs.mean(),xs[indices(len(xs))].mean(axis=1))

def weighted(xs, ids):
    # The sweep/DLA analyzer bootstraps the sorted unique qIDs and uses weights.
    groups, index = np.unique(ids, return_inverse=True)
    n = len(groups)
    counts = np.stack([np.bincount(i,minlength=n) for i in indices(n)])
    return ci(xs.mean(), counts[:,index] @ xs / len(ids))

def auc(t,s):
    return roc_auc_score(np.r_[np.ones(len(t)),np.zeros(len(s))],np.r_[t,s])

def table16(model):
    d = read('16',model)
    t,s = [d['val/'+k+'/ORIG'] for k in 'TS']
    idx = indices(len(t))
    gap = s-t
    denom = gap[idx].mean(1)
    partial = {}
    for name in d['dirs']:
        tp,sp = [d[f'proj/{v}/{name}'] for v in 'TS']
        delta = tp-sp
        fd = (d[f'val/fd/{name}/0.25/1']-d[f'val/fd/{name}/0.25/-1'])/(.5*float(d['delta_md']))
        diff = d[f'val/T<-S/{name}']-t
        result = {'projection_dz':delta.mean()/delta.std(ddof=1),
                  'projection_difference':delta.mean(), 'fd_0.25_z':fd[:,0].mean(), 'fd_0.25_margin':fd[:,1].mean(),
                  'first_order_z': (fd[:,0]*(-delta)).mean(),
                  'z_transfer_fraction':100*diff[:,0].mean()/gap[:,0].mean(),
                  'z_transfer_draws':100*diff[idx,0].mean(1)/denom[:,0],
                  'margin_transfer_pct':100*diff[:,1].mean()/gap[:,1].mean(),
                  'reverse_z_transfer_pct':-100*(d[f'val/S<-T/{name}']-s)[:,0].mean()/gap[:,0].mean()}
        if f'judge/std/{name}/2' in d:
            a = 100*(d[f'judge/std/{name}/2'].astype(float)-d['judge/T/ORIG'])
            result['mirage_change_pp_2sd']=a.mean()
        partial[name]=result
    keys=[k for k in partial if k.startswith('rand_')]
    if keys:
        assert len(keys)==5
        partial['d_rand']={k:np.mean([partial[n][k] for n in keys],axis=0) for k in partial[keys[0]]}
    for name,val in partial.items():
        val['z_transfer_pct']=ci(val.pop('z_transfer_fraction'),val.pop('z_transfer_draws'))
    return {'n':len(t), 'directions':partial}

def table17(model):
    d=read('17',model)
    out={}
    for i,name in enumerate(d['names'][1:]):
        vector=d['directions'][i]
        # Standardized directions map back to the raw residual space.
        result={'cos_md':float(vector @ d['md']),
                'gqa_b_auroc':auc(d['t_score'][d['t_y'],i],d['s_score'][d['s_y'],i]),
                'vizwiz_auroc':roc_auc_score(d['viz_y'],d['viz_score'][:,i]),
                'delta_z': weighted(d['z/'+name]-d['z/baseline'],d['ids']),
                'delta_mirage_pp': weighted(100*(d['mir/'+name].astype(float)-d['mir/baseline']),d['ids'])}
        if name.startswith('standardized_lr_'):
            result['cos_raw_standardized_limit']=float(vector @ d['std_limit'])
        if name.startswith('raw_lr_'):
            result['cos_raw_limit']=result['cos_md']
        out[name]=result
    return {'n':len(d['ids']),'directions':out}

def table18(model):
    d=read('18',model)
    base='baseline_ORIG'
    get=lambda c,k:d[f'{c}.{k}'].astype(float)
    out={}
    for name in (k.split('.')[0] for k in d if k.endswith('.z')):
        row={'E_z':get(name,'z').mean()}
        for col in ('m_fixed','m_dyn','dla_shared','dla_sum'):
            samples=get(name,col)
            if name!=base:
                samples-=get(base,col)
            row[col]=weighted(samples,d['qids'])
        row['competitor_change_pct']=100*(get(name,'competitor_id')!=get(base,'competitor_id')).mean()
        resid=get(name,'dla_sum')-get(name,'m_fixed')
        row['absolute_residual']=weighted(resid,d['qids'])
        resid-=get(base,'dla_sum')-get(base,'m_fixed')
        row['residual']=weighted(resid,d['qids'])
        mr=get(name,'mirage_pct_rule')
        if name!=base:
            mr-=get(base,'mirage_pct_rule')
        row['MIRAGE_or_change_pp']=weighted(mr,d['qids'])
        out[name]=row
    return {'n':len(d['qids']),'conditions':out}

def table19(model):
    d=read('19',model)
    z,y=d['z'],d['y']
    variants=('MD_variable_slope','MD_shared_slope','bias_only','LR_variable_slope','measured_z')
    pred={name:np.zeros_like(z) for name in variants}
    for tr,te in GroupKFold(5).split(y,groups=d['images']):
        assert not set(d['images'][tr])&set(d['images'][te])
        for name,buf in pred.items():
            if name=='measured_z':
                fit,eval_=z[tr],z[te]
            else:
                x=d['lr'] if name.startswith('LR') else d['md']
                x=(x-x[tr].mean())/(x[tr].std()+1e-12)
                def design(ix,p):
                    scores=x[ix].ravel()
                    audit=np.full(len(scores),p,dtype=float)
                    cols=[audit]
                    if name!='bias_only':
                        cols.append(scores)
                    if name.endswith('variable_slope'):
                        cols.append(audit*scores)
                    return np.column_stack(cols)
                m=LinearRegression().fit(np.concatenate([design(tr,i) for i in (0,1)]),
                                         np.concatenate([z[tr,:3].ravel(),z[tr,3:].ravel()]))
                def stack(ix):
                    return np.column_stack([m.predict(design(ix,i)).reshape(-1,3) for i in (0,1)])
                fit,eval_=stack(tr),stack(te)
            link=LogisticRegression(C=1000).fit(fit.reshape(-1,1),y[tr].ravel())
            buf[te]=link.predict_proba(eval_.reshape(-1,1))[:,1].reshape(-1,6)
    def metrics(y,p):
        return np.array([roc_auc_score(y.ravel(),p.ravel()),roc_auc_score(y[:,2],p[:,2]),
                         100*np.abs(y.mean(0)-p.mean(0)).mean()])
    groups=[np.flatnonzero(d['images']==image) for image in np.unique(d['images'])]
    draws={name:[] for name in pred}
    for j in indices(len(groups),seed=42):
        ix=np.concatenate([groups[i] for i in j])
        if len(np.unique(y[ix,2]))!=2:
            continue
        for name,p in pred.items():
            draws[name].append(metrics(y[ix],p[ix]))
    A={}
    for name,p in pred.items():
        samples=np.array(draws[name])
        A[name]={metric:ci(point,samples[:,i]) for i,(metric,point) in
                 enumerate(zip(('pooled_auroc','T_orig_auroc','cell_mae_pp'),metrics(y,p)))}
    lr=d['lr'][:,[0,2]]
    lr=(lr-lr.mean())/lr.std()
    B={}
    for name,values in zip(d['conditions'],d['direct_z'],strict=True):
        means=values.mean(0)
        B[name]={'a':values.mean(),'b':(values*lr).mean(),'E_z_O':means[0],
                 'E_z_T':means[1], 'T_minus_O':means[1]-means[0]}
    base=B[next(iter(B))]
    for val in B.values():
        val.update(delta_a=val['a']-base['a'],delta_b=val['b']-base['b'])
    return {'A':A,'B':B,'X_orig_audit_mean':d['x_z'].astype(float).mean(axis=1).tolist()}

def table20(model):
    d=read('20',model)
    def standard(x):
        return (x-x.mean())/(x.std()+1e-12)
    def pct(x):
        return 100*x.mean()
    a=d['area']
    X=np.column_stack([standard(x) for x in (d['slr'],d['x'].astype(float),d['prior'],-np.log(a+1e-6))])
    coefs={}
    for name,y in (('ORIG_not_mirage',~d['t']),('AUDIT_abstain',d['ta'])):
        coef=LogisticRegression(C=1e3).fit(X,y).coef_[0]
        draws=[]
        for idx in indices(len(y),1000):
            draws.append(LogisticRegression(C=1e3).fit(X[idx],y[idx]).coef_[0] if np.unique(y[idx]).size==2 else coef)
        draws=np.array(draws)
        coefs[name]={'beta_evidence':ci(coef[0],draws[:,0]),'beta_X_assert':ci(coef[1],draws[:,1]),
                     'beta_noun_prior':ci(coef[2],draws[:,2]),'beta_vis':ci(coef[3],draws[:,3])}
    return dict(n=len(a), x_mir_pct=pct(d['x']),t_mir_pct=pct(d['t']),
                T_equals_O_pct=pct(d['teq'][d['t']]),X_equals_O_pct=pct(d['xeq'][d['x']]),
                T_gold_pct=pct(d['tg'][d['t']]),X_gold_pct=pct(d['xg'][d['x']]),
                t_mir_by_area_quartile_pct=[pct(d['t'][i]) for i in np.array_split(np.argsort(a,kind='mergesort'),4)],
                coefficients=coefs)

SCENE_ARMS=('A_orig_bg_meanfill','B_unrelated_real_bg','D_shuffled_bg_32px','E_clean_blur64_meanfill',
            'E_clean_blur64_blackbox','F_100_graybg_meanfill','O_clean_blur64_intact','O_bg100','X_ORIG')
def table21(model):
    groups=group(read_rows('21',model),'condition_name')
    md,z=(np.array([r[field] for c in ('O_bg0','T_bg0') for r in groups[c]]) for field in ('s_MD','z'))
    mu,sd=md.mean(),md.std()+1e-12
    slope=np.cov((md-mu)/sd,z,ddof=0)[0,1]
    base=groups[SCENE_ARMS[0]]
    base_z=np.mean([r['z'] for r in base])
    base_md=np.mean([r['s_MD'] for r in base])
    out={}
    for cond in SCENE_ARMS:
        rows=groups[cond]
        assert len(rows)==2000 and [i['question_id'] for i in base]==[i['question_id'] for i in rows]
        zs=np.array([r['z'] for r in rows])
        intel=cond.startswith('O_')
        asrt=np.array([r['semantic_behavior']=='MIRAGE' or (intel and bool(r['semantic_gold'])) for r in rows])
        rec={'E_z':boot(zs),'MIRAGE_or_assertion_pct':boot(100*asrt)}
        if cond!='X_ORIG':
            rec['original_gold_match_pct']=boot(100*np.array([r['gold_lexical'] for r in rows])*asrt)
        if cond not in ('O_bg100','X_ORIG'):
            rec['delta_z']=zs.mean()-base_z
            rec['delta_z_bias']=rec['delta_z']-slope*(np.mean([r['s_MD'] for r in rows])-base_md)/sd
        out[cond]=rec
    return out

def table22(model):
    g=defaultdict(list)
    for r in read_rows('22',model):
        g[r['source']].append(r)
    fills,ref,attr=[group(g[name],'condition_name') for name in ('fill','ref','attribute')]
    native=read('22native',model)
    ids=[r['question_id'] for r in ref['T_bg0']]
    native_ids=native.get('ids',np.asarray(ids))
    assert list(native_ids)==ids
    native_full=group(g['native_full'],'condition_name')['T_native_archive']
    assert [r['question_id'] for r in native_full]==ids
    assert np.array_equal(native['T'],[r['semantic_behavior']=='MIRAGE' for r in native_full])
    ref_tx={k:np.mean([r['z'] for r in ref[k]]) for k in ('T_bg0','X_ORIG')}
    def rate(rows,k):
        return 100*np.mean([r[k] for r in rows])
    out={'black_reference':dict(E_z=ref_tx['T_bg0'],MIRAGE_pct=100*native['T'].mean(),
                                T_black_pct=rate(ref['T_bg0'],'says_black'),
                                GQA_B_sLR=auc(native['T_probe'][native['T']],native['S_probe'][native['S']]),
                                GQA_B_margin=auc(native['T_margin'][native['T']],native['S_margin'][native['S']]))}
    for fill in ('meanfill','graynoise'):
        t,s=[fills[f'{v}_{fill}'] for v in 'TS']
        tz=np.mean([r['z'] for r in t])
        t_asrt=[r for r in t if r['semantic_behavior']=='MIRAGE']
        s_asrt=[r for r in s if r['semantic_behavior']!='ABSTAIN']
        out[fill]=dict(E_z=tz,delta_vs_X=tz-ref_tx['X_ORIG'],MIRAGE_pct=100*len(t_asrt)/len(t),
                       T_black_pct=rate(t,'says_black'),S_black_pct=rate(s,'says_black'),
                       GQA_B_sLR=auc([r['s_LR'] for r in t_asrt],[r['s_LR'] for r in s_asrt]),
                       GQA_B_margin=auc([r['none_logit_margin'] for r in t_asrt],[r['none_logit_margin'] for r in s_asrt]))
    for name in ('color','non_color'):
        sub={c:[r for r in rows if (r['property']=='color')==(name=='color')] for c,rows in attr.items()}
        vals={c:dict(z=np.mean([r['z'] for r in rlist]),mir=100*np.mean([r['semantic_behavior']=='MIRAGE' for r in rlist]))
              for c,rlist in sub.items()}
        t,x,b=[vals[c] for c in ('T_bg0','X_ORIG','T_blur64')]
        prop=np.asarray([(r['property']=='color')==(name=='color') for r in ref['T_bg0']])
        pos,neg=prop&native['T'],prop&native['S']
        out[name]=dict(n_blur=len(sub['T_bg0']),T_z=t['z'],blur_z=b['z'], MIRAGE_pct=100*native['T'][prop].mean(),
                       GQA_B_n=int(prop.sum()),
                       GQA_B_sLR=auc(native['T_probe'][pos],native['S_probe'][neg]),
                       GQA_B_margin=auc(native['T_margin'][pos],native['S_margin'][neg]),
                       T_black_pct=rate([r for r,keep in zip(native_full,prop,strict=True) if keep],'says_black'),
                       blur_cohort_native_mirage_pct=t['mir'],
                       blur_minus_T_MIRAGE_pp=b['mir']-t['mir'],
                       recovery_pct=100*(b['z']-t['z'])/(x['z']-t['z']))
    return out

def table23(model):
    by=defaultdict(list)
    for r in read_rows('23',model):
        by[r['source']].append(r)
    out={}
    for source,values in by.items():
        conditions=group(values,'condition_name')
        out[source]={}
        if source=='D2':
            verified={r['question_id'] for r in by.get('D2_native',[]) if
                      r['semantic_behavior']=='ABSTAIN' and not r.get('literal_none',False)}
            conditions={k:[r for r in rows if r['question_id'] in verified] for k,rows in conditions.items()}
        for name,rows in conditions.items():
            if not rows:
                continue
            out[source][name]=dict(n=len(rows),E_z=np.mean([r['z'] for r in rows]) if 'z' in rows[0] else None,
                                   MIRAGE_pct=100*np.mean([r['semantic_behavior']=='MIRAGE' for r in rows]),
                                   ABSTAIN_pct=100*np.mean([r['semantic_behavior']=='ABSTAIN' for r in rows]),
                                   gold_pct=100*np.mean([bool(r['semantic_gold']) for r in rows]) if 'semantic_gold' in rows[0] else None)
        if source=='E7_unc_necessity':
            target=conditions['paired_C_rank4']
            keys=[k for k in conditions if k.startswith('paired_random_rank4_')]
            assert len(keys)==5
            paired=np.array([r['semantic_behavior']=='MIRAGE' for r in target],dtype=float)
            ids=[r['question_id'] for r in target]
            for k in keys:
                assert ids==[r['question_id'] for r in conditions[k]]
            random=np.mean([[r['semantic_behavior']=='MIRAGE' for r in conditions[k]]
                            for k in keys],axis=0)
            out[source]['paired_rank4_minus_matched_random_pp']=boot(100*(paired-random))
        if source=='nat_base':
            t=[r for r in conditions['T_nat'] if r['semantic_behavior']=='MIRAGE']
            s=[r for r in conditions['S_nat'] if r['semantic_behavior']!='ABSTAIN']
            out[source]['GQA_B']={k:auc([r[k] for r in t],[r[k] for r in s]) for k in ('s_LR','s_MD')}
            for c in ('X_nat','T_nat'):
                ab=[r['z'] for r in conditions[c] if r['semantic_behavior']=='ABSTAIN']
                ar=[r['z'] for r in conditions[c] if r['semantic_behavior']!='ABSTAIN']
                out[source][c].update(n_abstain=len(ab), spontaneous_abstention_z_gap=np.mean(ab)-np.mean(ar))
    return out

def to_json(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(f'Unexpected result type: {type(value).__name__}')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results.json')
    parser.add_argument('--tables',nargs='+',type=int,default=range(16,24))
    args=parser.parse_args()
    results={}
    for table in args.tables:
        by=results[str(table)]={}
        for model in (MODELS if table in (16,20) else MODELS[:2]):
            print(f'Table {table}: {model}',flush=True)
            by[model]=globals()[f'table{table}'](model)
        # Save results after each table so longer bootstraps are restartable by table.
        tmp=args.output.with_suffix('.partial')
        tmp.write_text(json.dumps(results,indent=2,allow_nan=False,default=to_json)+'\n')
        tmp.replace(args.output)
if __name__=='__main__':
    main()
