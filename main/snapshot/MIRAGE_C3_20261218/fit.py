import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from assets import ROOT, BASE, LAYERS, save_json, load_frozen_manifest

VIEWS=('T','O','S')
BETAS=(.1,.3,1.,3.,10.)
ETAS=(1e-5,1e-3,.1,1.,10.)
FEATURES={'all':(0,1,2,3,4,5),'c':(0,1,2,3),'LR':(5,),'MD':(4,),
          'LR_MD':(4,5),'c_LR':(0,1,2,3,5),'c_MD':(0,1,2,3,4)}


def read_condition(model,split,cond,fields):
    dest=ROOT/'capture'/model
    folders=sorted(dest.glob('shard_*_of_*'))
    assert folders
    all_data={'qids':[]}
    all_data.update({f:[] for f in fields})
    for folder in folders:
        paths=sorted((folder/split/cond).glob('*.npz'))
        for file in paths:
            with np.load(file,allow_pickle=False) as x:
                for k in all_data:
                    all_data[k].append(x[k])
    arrays={k:np.concatenate(v,axis=0) for k,v in all_data.items()}
    order=np.argsort(arrays['qids'])
    d={k:v[order] for k,v in arrays.items()}
    qids=[r['question_id'] for r in json.loads((ROOT/'inputs'/f'{split}.json').read_text())]
    assert d['qids'].tolist()==sorted(qids),(model,split,cond,len(d['qids']),len(qids))
    return d


def readouts(train,cal,layer,out):
    x={v:train[v][f'r{layer}'].astype(np.float32) for v in VIEWS}
    xc={v:cal[v][f'r{layer}'].astype(np.float32) for v in VIEWS}
    y=np.repeat([1,0,0],len(x['T']))
    source_hash=hashlib.sha256('\n'.join(train['T']['qids']).encode()).hexdigest()
    readout_path=out/f'readout_L{layer}.npz'
    saved_ok=False
    if readout_path.exists():
        with np.load(readout_path,allow_pickle=False) as saved:
            assert str(saved['fit_id_hash'])==source_hash
            md,w,bias,mu,sd,md_norm,iterations=[saved[k] for k in
                ('md','w','bias','feature_mu','feature_sd','md_norm','lr_iterations')]
            bias,md_norm,iterations=float(bias),float(md_norm),int(iterations)
            saved_ok=bool(saved['lr_converged']) if 'lr_converged' in saved.files else iterations<500
    if not saved_ok:
        data=np.concatenate([x[v] for v in VIEWS])
        # Equal weight for T and pooled O/S. Scores are continuous logits.
        mu=data.mean(0,dtype=np.float64).astype(np.float32)
        sd=data.std(0,dtype=np.float64).astype(np.float32)
        sd=np.maximum(sd,1e-6)
        norm=(data-mu)/sd
        lr=LogisticRegression(C=1.,solver='lbfgs',class_weight='balanced',
                              max_iter=2000,tol=1e-4,warm_start=readout_path.exists())
        if readout_path.exists():
            lr.coef_=np.asarray(w*sd,dtype=np.float64)[None,:]
            lr.intercept_=np.asarray([bias+mu@w],dtype=np.float64)
        lr.fit(norm,y)
        md=x['T'].mean(0,dtype=np.float64)-.5*(x['O'].mean(0,dtype=np.float64)+x['S'].mean(0,dtype=np.float64))
        md_norm=float(np.linalg.norm(md))
        md=(md/md_norm).astype(np.float32)
        w=(lr.coef_.ravel()/sd).astype(np.float32)
        bias=float(lr.intercept_[0]-mu@w)
        iterations=int(lr.n_iter_[0])
        lr_converged=iterations<lr.max_iter
    else:
        lr_converged=True
    def scores(d):
        return np.column_stack((d@md,d@w+bias))
    s_train=np.concatenate([scores(x[v]) for v in VIEWS])
    score_mu=s_train.mean(0)
    score_sd=np.maximum(s_train.std(0),1e-8)
    def scored(d):
        return {v:((scores(d[v])-score_mu)/score_sd).astype(np.float32) for v in VIEWS}
    st,sc=scored(x),scored(xc)
    stats={f'AUROC_{key}':float(roc_auc_score(y,np.concatenate([st[v][:,i] for v in VIEWS])))
           for i,key in enumerate(('MD','LR'))}
    yc=np.repeat([1,0,0],len(xc['T']))
    stats.update({f'cal_AUROC_{key}':float(roc_auc_score(yc,np.concatenate([sc[v][:,i] for v in VIEWS])))
                  for i,key in enumerate(('MD','LR'))})
    stats.update(n_fit=len(x['T']),layer=layer,lr_iterations=iterations,lr_converged=lr_converged,mean_difference_norm=md_norm)
    if not saved_ok:
        with readout_path.with_suffix('.tmp').open('wb') as temporary:
            np.savez(temporary,md=md,w=w,bias=bias,score_mu=score_mu,score_sd=score_sd,
                     feature_mu=mu,feature_sd=sd,md_norm=md_norm,lr_iterations=iterations,
                     lr_converged=lr_converged,fit_id_hash=source_hash)
        readout_path.with_suffix('.tmp').replace(readout_path)
    return st,sc,stats


def feature(coords,scores,ix):
    scores=np.broadcast_to(scores[:,None,:],(*coords.shape[:2],2))
    return np.concatenate((coords,scores),axis=2)[:,:,list(ix)].astype(np.float64)


def design(x,mu,sd):
    z=(x-mu)/sd
    return np.concatenate((z,np.ones((*z.shape[:2],1),dtype=np.float64)),axis=-1)


def build_ridge(train_x,target,cal_x,cal_target,betas=BETAS,etas=ETAS):
    mu=np.mean(np.concatenate([train_x[v] for v in VIEWS],axis=0),axis=0)
    sd=np.maximum(np.std(np.concatenate([train_x[v] for v in VIEWS],axis=0),axis=0),1e-8)
    x={v:design(train_x[v],mu,sd) for v in VIEWS}
    c={v:design(cal_x[v],mu,sd) for v in VIEWS}
    n=len(x['T'])
    xtx={v:np.einsum('nhi,nhj->hij',x[v],x[v])/n for v in VIEWS}
    xty=np.einsum('nhi,nhk->hik',x['T'],target)/n
    eye=np.eye(x['T'].shape[-1])
    eye[-1,-1]=0
    denom=max(float(np.mean(cal_target**2)),1e-9)
    # Calibration-only screening uses relative target MSE and energy on visible views.
    result=[]
    for beta in betas:
        for eta in etas:
            coef=np.linalg.solve(xtx['T']+beta*(xtx['O']+xtx['S'])+eta*eye,xty)
            pred={v:np.einsum('nhi,hik->nhk',c[v],coef) for v in VIEWS}
            residual=pred['T']-cal_target
            mse=float(np.mean(residual**2))
            preserve=float(np.mean(pred['O']**2)+np.mean(pred['S']**2))
            cos=np.sum(pred['T']*cal_target,axis=-1)/np.maximum(np.linalg.norm(pred['T'],axis=-1)*np.linalg.norm(cal_target,axis=-1),1e-12)
            r2=1-float(np.sum(residual**2)/max(np.sum((cal_target-cal_target.mean(axis=0))**2),1e-9))
            score=(mse+preserve)/denom
            result.append((dict(beta=beta,eta=eta,mse=mse,preserve_energy=preserve,relative_loss=score,
                                cosine_mean=float(cos.mean()),r2=r2),coef))
    return mu,sd,result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    args=parser.parse_args()
    model=args.model
    out=ROOT/'fit'/model
    out.mkdir(parents=True,exist_ok=True)
    data={}
    for split in ('fit','calibration'):
        d={}
        for v in (*VIEWS,'T_blur','O_blur'):
            fields=['c','orth','none_margin','vision_tokens','input_tokens']
            if v in VIEWS:fields.extend(f'r{l}' for l in LAYERS[model])
            d[v]=read_condition(model,split,v,fields)
        assert all(np.array_equal(d[v]['qids'],d['T']['qids']) for v in d)
        assert np.array_equal(d['T']['vision_tokens'],d['T_blur']['vision_tokens'])
        assert np.array_equal(d['O']['vision_tokens'],d['O_blur']['vision_tokens'])
        data[split]=d
    train,cal=data['fit'],data['calibration']
    with np.load(ROOT/'assets'/model/'basis.npz') as f:
        hx=list(f['hx'])
        shared=list(f['shared'])
        basis=f['basis']
    # Reconstruct the *original* E1 z coordinate for diagnostic comparability.
    import sys
    sys.path.insert(0,str(BASE/'MIRAGE_ACL_supp_v26_W2W3/scripts'))
    from run_h5_scene_counterfactual import reconstruct_exact_switch_params
    shared0,hpl,V,M,sd=reconstruct_exact_switch_params(model,load_frozen_manifest(model))
    assert set(shared0)==set(shared)
    axis=np.einsum('hdi,hd->hi',basis[shared0],V)
    np.savez(out/'z.npz',shared=shared0,axis=axis,offset=float((M*V).sum()),scale=sd)
    # Existing normalized static steering and covariance direction at later L21/L17.
    covsource=BASE/'MIRAGE_ACL_v28_revisions'/'expA_dla_whitening'/f'vectors_{model}.npz'
    with np.load(covsource) as raw:
        old=json.loads((BASE/'MIRAGE_ACL_supp_v25_P0/P0_1_dprobe_normmatched/SUMMARY.json').read_text())
        target_norm=4*old['models'][model]['geometry']['delta_md']
        np.savez(out/'residual_baselines.npz',md=raw['cov_inf']*target_norm,cov=raw['cov_100.0']*target_norm)
    # Mean T/AUDIT minus T/ORIG along the archived shared-head abstention axis.
    # Filter the archived E1 train IDs to the new fitting split.
    fit_ids=set(train['T']['qids'])
    archive=BASE/'MIRAGE_ACL_supp_v25/E1_bridge'
    sets=json.loads((archive/f'head_sets_{model}.json').read_text())
    pos=[sets['union_heads'].index(h) for h in shared0]
    total=np.zeros_like(V,dtype=np.float64)
    count=0
    for p in sorted((archive/'shards'/model).glob('shard_*_e1.npz')):
        with np.load(p,allow_pickle=False) as orig:
            keep=np.isin(orig['my_train'],list(fit_ids))
            a=orig['train_T_AUDIT_wo'][keep][:,pos].astype(np.float32)
            b=orig['train_T_ORIG_wo'][keep][:,pos].astype(np.float32)
            total+=(a-b).sum(0,dtype=np.float64)
            count+=int(keep.sum())
    assert count==len(fit_ids)
    amplitude=(total/count*V).sum(1)
    np.savez(out/'static_circuit.npz',heads=shared0,delta_c=axis*amplitude[:,None])
    # Fixed AUDIT directions from the original readout (shared) and mean scene direction otherwise.
    # True T_AUDIT/X_AUDIT-specific means can be added from additional development captures.
    rosters=json.loads((ROOT/'assets'/model/'rosters.json').read_text())
    readout_stats={}
    metrics=[]
    candidate_rows=[]
    for layer in LAYERS[model]:
        st,sc,info=readouts(train,cal,layer,out)
        info['conditional_tau_fit']=float(np.quantile(np.concatenate([st['O'][:,1],st['S'][:,1]]),.9))
        info['conditional_temperature']=.5
        readout_stats[str(layer)]=info
        heads=rosters[str(layer)]['HX']
        classifier_input=np.concatenate([
            np.column_stack((train[v]['c'][:,heads].reshape(len(st[v]),-1),st[v])) for v in VIEWS])
        cls_mu=classifier_input.mean(0)
        cls_sd=np.maximum(classifier_input.std(0),1e-8)
        classifier=LogisticRegression(C=1.,max_iter=500,class_weight='balanced').fit(
            (classifier_input-cls_mu)/cls_sd,np.repeat([1,0,0],len(st['T'])))
        np.savez(out/f'classifier_L{layer}.npz',heads=heads,mu=cls_mu,sd=cls_sd,
                 coef=classifier.coef_.ravel(),bias=classifier.intercept_[0])
        # Do full offline ridge search for primary maps in both layer settings and both
        # supervision goals. For ablations use the calibrated primary beta/eta.
        def coord(data,v,roster,orth_seed=None):
            if orth_seed is None:return data[v]['c'][:,roster]
            return data[v]['orth'][:,orth_seed,[hx.index(h) for h in roster]]
        def fit_one(name,roster,feature_kind,contrast,orth_seed=None,betas=BETAS,etas=ETAS,shuffle=False):
            ix=FEATURES[feature_kind]
            xt={v:feature(coord(train,v,roster,orth_seed),st[v],ix) for v in VIEWS}
            xc={v:feature(coord(cal,v,roster,orth_seed),sc[v],ix) for v in VIEWS}
            def target(d):
                t=coord(d,'T_blur',roster,orth_seed)-coord(d,'T',roster,orth_seed)
                if contrast=='did':t-=coord(d,'O_blur',roster,orth_seed)-coord(d,'O',roster,orth_seed)
                return t
            yt,yc=target(train),target(cal)
            if shuffle:yt=yt[np.random.default_rng(42).permutation(len(yt))]
            mu,sd,sols=build_ridge(xt,yt,xc,yc,betas,etas)
            for stat,coef in sols:
                metrics.append(dict(model=model,layer=layer,map=name,features=feature_kind,contrast=contrast,
                                    heads=len(roster),parameters=len(roster)*(len(ix)+1)*4,**stat))
            # Best eta within each beta keeps a meaningful preservation tradeoff.
            chosen=[]
            for beta in betas:
                best=min((a for a in sols if a[0]['beta']==beta),key=lambda a:a[0]['relative_loss'])
                stat,coef=best
                tag=f'L{layer}_{name}_b{beta:g}'
                np.savez(out/f'{tag}.npz',heads=roster,features=ix,mu=mu,sd=sd,
                         coef=coef.astype(np.float32),orth_seed=-1 if orth_seed is None else orth_seed,
                         readout_layer=layer,mean_target=yt.mean(0),target_rms=np.sqrt(np.mean(yt**2,axis=(0,2))))
                chosen.append(dict(tag=tag,layer=layer,kind='adaptive',map=name,contrast=contrast,**stat))
            return chosen
        primary=fit_one('HX',heads,'all','T')
        did=fit_one('DID',heads,'all','did')
        candidate_rows.extend(primary+did)
        best=min(primary,key=lambda r:r['relative_loss'])
        beta,eta=best['beta'],best['eta']
        for roster_name in ['shared',*[f'random_{i}' for i in range(5)],*[f'other_{i}' for i in range(5)]]:
            candidate_rows.extend(fit_one(roster_name,rosters[str(layer)][roster_name],'all','T',betas=(beta,),etas=(eta,)))
        for seed in range(5):
            candidate_rows.extend(fit_one(f'orth_{seed}',heads,'all','T',orth_seed=seed,betas=(beta,),etas=(eta,)))
        for kind in FEATURES:
            if kind!='all':
                candidate_rows.extend(fit_one(f'features_{kind}',heads,kind,'T',betas=(beta,),etas=(eta,)))
        candidate_rows.extend(fit_one('shuffled',heads,'all','T',betas=(beta,),etas=(eta,),shuffle=True))
        td=coord(train,'T_blur',heads)-coord(train,'T',heads)
        od=coord(train,'O_blur',heads)-coord(train,'O',heads)
        np.savez(out/f'constant_L{layer}.npz',heads=heads,scene=td.mean(0),did=(td-od).mean(0),readout_layer=layer)
        print(model,'fitted',layer,info,'best',best,flush=True)
    save_json(out/'readout_metrics.json',readout_stats)
    save_json(out/'offline_ridge_metrics.json',metrics)
    save_json(out/'candidates.json',candidate_rows)
    save_json(out/'done.json',{'n_fit':len(train['T']['qids']),'n_cal':len(cal['T']['qids']),'n_maps':len(candidate_rows),
                               'switch_score':'frozen archival E1 diagnosis; not used for correction fit'})


if __name__=='__main__':
    main()
