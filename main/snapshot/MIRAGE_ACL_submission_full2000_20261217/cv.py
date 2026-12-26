import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / 'MIRAGE_ACL_main_push_supplements/scripts'))
from common import load_frozen_manifest

MODELS = ('qwen3vl', 'gemma3_4b')
E1 = Path('MIRAGE_ACL_supp_v25/E1_bridge/per_item_scores.parquet')
DMD = Path('MIRAGE_ACL_supp_v25_P0/scripts/p0_dmd_cache.pt')
OLD = Path('MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why/A1_A2_SUMMARY.json')
SEED = 42
BOOT = 2000
CELLS = [(p, v) for p in ('ORIG', 'AUDIT') for v in ('O', 'S', 'T')]


def image_lookup(path):
    with open(path) as stream:
        rows = [json.loads(line) for line in stream]
    lookup = {str(r['question_id']): str(r['source_image_id']) for r in rows}
    assert len(lookup) == len(rows)
    return lookup


def build_input(model, source, md):
    manifest = load_frozen_manifest(model)
    images = image_lookup(manifest['cfg']['requests'])
    qids = sorted(map(str, manifest['cfg']['holdout_qids']))
    d = source[source.model == model].set_index(['id', 'prompt', 'view'])
    ix = pd.MultiIndex.from_tuples([(q,p,v) for q in qids for p,v in CELLS],
                                   names=['id','prompt','view'])
    assert len(set(qids)) == 2000 and d.index.is_unique and set(ix) == set(d.index)
    d = d.loc[ix].reset_index().rename(columns={'id':'question_id'})
    assert not d[['s','z','behavior']].isna().any().any()
    lr = d.s.to_numpy().reshape(-1,6)[:,:3]
    d['s_LR_ORIG'] = np.tile(lr, (1,2)).ravel()
    d['s_MD_ORIG'] = [md[model]['gqa_holdout_scores'][(q,v)]['s_MD']
                      for q,v in zip(d.question_id,d.view)]
    assert np.isfinite(d[['z','s_LR_ORIG','s_MD_ORIG']]).all().all()
    d['image_id'] = d.question_id.map(images)
    assert d.image_id.notna().all()
    d['abstain'] = (d.behavior == 'ABSTAIN').astype(int)
    return d, qids, d.image_id.to_numpy()[::6]


def first_stage(x, z, tr, te, variant, legacy):
    train = x[tr]
    center = x if legacy else train
    scale = center.std() + 1e-12
    xx = (x - center.mean()) / scale
    def design(ix, p):
        s = xx[ix].ravel()
        audit = np.full(len(s), p, dtype=float)
        if variant == 'bias_only':
            return audit[:,None]
        if variant == 'shared_slope':
            return np.column_stack((audit,s))
        return np.column_stack((audit,s,audit*s))
    tx = np.concatenate([design(tr,p) for p in (0,1)])
    tz = np.concatenate([z[tr,3*p:3*p+3].ravel() for p in (0,1)])
    reg = LinearRegression().fit(tx,tz)
    def predict(ix):
        return np.column_stack([reg.predict(design(ix,p)).reshape(-1,3) for p in (0,1)])
    fitted, pred = predict(tr),predict(te)
    a0 = reg.intercept_
    a1 = a0 + reg.coef_[0]
    b0 = reg.coef_[1] if variant != 'bias_only' else 0
    b1 = b0 + reg.coef_[2] if variant == 'variable_slope' else b0
    coefficients = dict(a_orig=a0,a_audit=a1,b_orig=b0,b_audit=b1,
                        delta_a=a1-a0,delta_b=b1-b0,gain_ratio=b1/b0 if abs(b0)>1e-12 else np.nan,
                        train_center=center.mean(),train_scale=scale)
    for p,prompt in enumerate(('orig','audit')):
        sl=slice(p*3,p*3+3)
        actual=z[te,sl]
        coefficients[f'r2_validation_{prompt}']=1-((actual-pred[:,sl])**2).sum()/((actual-actual.mean())**2).sum()
    return fitted,pred,coefficients


def metrics(y,p):
    return np.array([roc_auc_score(y.ravel(),p.ravel()),
                     roc_auc_score(y[:,2],p[:,2]),
                     100 * np.abs(y.mean(axis=0)-p.mean(axis=0)).mean()])


def bootstrap(y,pred,images):
    groups = [np.flatnonzero(images == image) for image in np.unique(images)]
    rng = np.random.default_rng(SEED)
    output = {tag:[] for tag in pred}
    for trial in range(BOOT):
        ix = np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        if np.unique(y[ix,2]).size != 2:
            continue
        for tag,p in pred.items():
            output[tag].append(metrics(y[ix],p[ix]))
    return {tag:np.array(draws) for tag,draws in output.items()}


def add_metrics(rows, model, protocol, tag, fold, y, p, boot=None):
    for i,(metric,value) in enumerate(zip(('pooled_auroc','T_ORIG_auroc','cell_mae_pp'),metrics(y,p))):
        lo,hi=np.quantile(boot[:,i],[.025,.975]) if boot is not None else (None,None)
        rows.append(dict(model=model,protocol=protocol,method=tag,fold=fold,metric=metric,
                         value=value,ci95_lo=lo,ci95_hi=hi,n_questions=len(y),
                         bootstrap_valid=len(boot) if boot is not None else None))


def write_oof(oof, path):
    key=['model','protocol','question_id','prompt','view']
    prediction_cols=['readout_input','oof_abstain_prob']
    assert not oof.duplicated([*key,'method']).any()
    metadata=oof.drop(columns=['method',*prediction_cols]).drop_duplicates()
    assert not metadata.duplicated(key).any()
    predictions=oof.pivot(index=key,columns='method',values=prediction_cols)
    predictions.columns=[f'{quantity}__{method}' for quantity,method in predictions.columns]
    compact=metadata.merge(predictions.reset_index(),on=key,validate='one_to_one')
    assert len(compact)==72000
    assert compact.filter(like='oof_abstain_prob__').count().sum()==len(oof)
    temporary=path.with_suffix('.tmp.parquet')
    compact.to_parquet(temporary,index=False,compression='zstd')
    temporary.replace(path)


def main():
    source=pd.read_parquet(E1)
    md=torch.load(DMD,map_location='cpu',weights_only=False)
    prior=json.loads(OLD.read_text())['A1_bias_gain_model']
    fold_rows, oof_rows, metric_rows, coef_rows, paired_rows, cell_rows, old_rows = ([] for _ in range(7))
    for model in MODELS:
        d,qids,images=build_input(model,source,md)
        y=d.abstain.to_numpy().reshape(-1,6)
        z=d.z.to_numpy().reshape(-1,6)
        scores={kind:d[f's_{kind}_ORIG'].to_numpy().reshape(-1,6)[:,:3] for kind in ('MD','LR')}
        qsplit=list(KFold(5,shuffle=True,random_state=SEED).split(qids))
        isplit=list(GroupKFold(5).split(qids,groups=images))
        for protocol,split in [('legacy_question',qsplit),('strict_question',qsplit),('strict_image',isplit)]:
            legacy=protocol=='legacy_question'
            modes=('variable_slope',) if legacy else ('variable_slope','shared_slope','bias_only')
            tags=['measured_z']+[f'{k}_{v}' for k in scores for v in modes]
            if not legacy:
                tags += [f'{k}_variable_slope_measured_link' for k in scores]
            pred={t:np.full_like(z,np.nan) for t in tags}
            zh={t:np.full_like(z,np.nan) for t in tags}
            fold_by_q=np.full(len(qids),-1)
            for fold,(tr,te) in enumerate(split):
                assert not set(tr)&set(te) and (fold_by_q[te]<0).all()
                overlap=len(set(images[tr])&set(images[te]))
                assert protocol!='strict_image' or overlap==0
                fold_by_q[te]=fold
                target=y[tr].ravel()
                link=LogisticRegression(C=1000).fit(z[tr].reshape(-1,1),target)
                def store(tag,link,values):
                    zh[tag][te]=values
                    pred[tag][te]=link.predict_proba(values.reshape(-1,1))[:,1].reshape(-1,6)
                    add_metrics(metric_rows,model,protocol,tag,fold,y[te],pred[tag][te])
                store('measured_z',link,z[te])
                for kind, x in scores.items():
                    for variant in modes:
                        fitted,values,coefs=first_stage(x,z,tr,te,variant,legacy)
                        tag=f'{kind}_{variant}'
                        fit=link if legacy else LogisticRegression(C=1000).fit(fitted.reshape(-1,1),target)
                        store(tag,fit,values)
                        coef_rows.append(dict(model=model,protocol=protocol,fold=fold,method=tag,**coefs))
                        if not legacy and variant=='variable_slope':
                            store(tag+'_measured_link',link,values)
                for i in te:
                    fold_rows.append(dict(model=model,protocol=protocol,fold=fold,question_id=qids[i],
                                          image_id=images[i],train_test_image_overlap=overlap,
                                          n_train_questions=len(tr),n_test_questions=len(te),
                                          n_train_abstain=target.sum(),n_train_nonabstain=len(target)-target.sum(),
                                          n_test_abstain=y[te].sum(),n_test_nonabstain=y[te].size-y[te].sum()))
            assert (fold_by_q>=0).all() and all(np.isfinite(p).all() for p in pred.values())
            draws=bootstrap(y,pred,images) if protocol=='strict_image' else {}
            for tag,p in pred.items():
                add_metrics(metric_rows,model,protocol,tag,'pooled',y,p,draws.get(tag))
                for j,(prompt,view) in enumerate(CELLS):
                    cell_rows.append(dict(model=model,protocol=protocol,method=tag,prompt=prompt,view=view,
                                          observed_pct=100*y[:,j].mean(),predicted_pct=100*p[:,j].mean(),
                                          absolute_error_pp=100*abs(y[:,j].mean()-p[:,j].mean()),n=len(y)))
                t=d.copy()
                t['protocol'],t['method'],t['fold']=protocol,tag,np.repeat(fold_by_q,6)
                t['readout_input'],t['oof_abstain_prob']=zh[tag].ravel(),p.ravel()
                oof_rows.append(t.drop(columns='s'))
            if legacy:
                for tag,oldkey in [('MD_variable_slope','oof_5fold_from_sMD_ab'),('LR_variable_slope','oof_5fold_from_sLR_ab'),('measured_z','oof_5fold_from_true_z')]:
                    for name,new in zip(('pooled_auroc','T_ORIG_auroc','mean_cell_mae_pp'),metrics(y,pred[tag])):
                        old=prior[model][oldkey][name]
                        old_rows.append(dict(model=model,method=tag,metric=name,source_legacy=old,replay=new,delta=new-old))
            if draws:
                pairs=[('MD_variable_slope','LR_variable_slope')]
                for k in scores:
                    pairs.extend((f'{k}_variable_slope',ref) for ref in (f'{k}_shared_slope',f'{k}_bias_only','measured_z'))
                for a,b in pairs:
                    diff=metrics(y,pred[a])-metrics(y,pred[b])
                    intervals=np.quantile(draws[a]-draws[b],[.025,.975],axis=0)
                    for i,name in enumerate(('pooled_auroc','T_ORIG_auroc','cell_mae_pp')):
                        paired_rows.append(dict(model=model,protocol=protocol,method=a,reference=b,
                                                metric=name,difference=diff[i],ci95_lo=intervals[0,i],
                                                ci95_hi=intervals[1,i],n_questions=len(y),bootstrap_valid=len(draws[a])))
            print(model,protocol,len(qids),len(set(images)),flush=True)
    for fname,rows in [('cv_folds',fold_rows),('cv_metrics',metric_rows),('cv_coefficients',coef_rows),
                       ('cv_paired_differences',paired_rows),('cv_cells',cell_rows),('cv_legacy_replay',old_rows)]:
        pd.DataFrame(rows).to_csv(OUT/f'{fname}.csv',index=False)
    oof=pd.concat(oof_rows,ignore_index=True)
    write_oof(oof,OUT/'cv_oof.parquet')


if __name__=='__main__':
    main()
