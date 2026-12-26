import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from cv import OUT, MODELS, image_lookup, load_frozen_manifest
from gate import bootstrap_weights

V28=Path('MIRAGE_ACL_v28_revisions')
V29=Path('MIRAGE_ACL_v29_full2000')
W23=Path('MIRAGE_ACL_supp_v26_W2W3')
DLA=V28/'expA_dla_whitening'
BG=V28/'expC_bg_semantic'
D1=V28/'expD_hx_necessity'
S6=V29/'s6_hx_necessity'
NONBLACK=W23/'Final_Polish/results/nonblack_occlusion'
H5=W23/'Mechanism_Why'
REV='004acea2e23056bc79415cfa69b9f3ea4254e6d0'
LABELS=('ASSERT_ATTRIBUTE','ABSTAIN','OTHER')


def rows(p):
    with p.open() as f:
        return [json.loads(line) for line in f]


def read(p):
    return json.loads(p.read_text())


def file_sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def grouped(inputs,key='condition_name'):
    out={}
    for r in inputs:
        q=r['question_id']
        value=out.setdefault(r[key],{})
        assert q not in value,(q,r[key])
        value[q]=r
    return out


def labels(r,key):
    return {'MIRAGE':'ASSERT_ATTRIBUTE','ASSERT_ATTRIBUTE':'ASSERT_ATTRIBUTE',
            'ABSTAIN':'ABSTAIN'}.get(r[key],'OTHER')


def grouped_ci(matrix,weights,index):
    counts=np.stack([np.bincount(index,weights=x,minlength=weights.shape[1]) for x in matrix.T],axis=1)
    return weights@counts


def transitions(scope,model,prompt,inputs,donors,images):
    out=[]; flips=[]; membership=[]
    gs=grouped(inputs)
    base=gs['clean']
    names=['mean_rank4_HX','mean_orth_HX']+[f'mean_rand_heads_rank4_seed{s}' for s in range(5)]
    qids=sorted(base)
    dset=set(donors)
    qset=set(qids)
    donor_image={images[q] for q in dset}
    overlap_images=donor_image&{images[q] for q in qset}
    for role,ids in [('recipient',qset),('mean_donor',dset)]:
        membership.extend(dict(scope=scope,model=model,prompt=prompt,role=role,question_id=q,image_id=images[q])
                          for q in sorted(ids))
    assert all(set(gs[n])==qset for n in names)
    weights,index=bootstrap_weights([images[q] for q in qids])
    for label_key in ('semantic_behavior','rule_behavior'):
        if any(label_key not in m[q] for m in [base,*(gs[n] for n in names)] for q in qids):
            continue
        before=np.array([labels(base[q],label_key) for q in qids])
        eligible=(before=='ABSTAIN')
        target={}
        interval={}
        for name in names:
            after=np.array([labels(gs[name][q],label_key) for q in qids])
            mirage=(after=='ASSERT_ATTRIBUTE')
            change=mirage-(before=='ASSERT_ATTRIBUTE').astype(int)
            joint=np.column_stack([(before==a)&(after==b) for a,b in itertools.product(LABELS,LABELS)])
            draws=grouped_ci(np.column_stack((joint,np.ones(len(qids)),eligible,mirage,eligible&mirage,change)),weights,index)
            b_joint=draws[:,:9]
            den,el,mir,flip,delta=draws[:,9:].T
            own=dict(scope=scope,model=model,prompt=prompt,arm=name,label_source=label_key,n=len(qids),
                     clean_abstain_n=int(eligible.sum()),mirage_n=int(mirage.sum()),flip_n=int((mirage&eligible).sum()),
                     donor_questions=len(dset),donor_recipient_question_overlap=len(dset&qset),
                     donor_recipient_image_overlap=len(overlap_images),bootstrap_draws=len(weights))
            own['mirage_pct']=100*mirage.mean()
            own['flip_pct_given_clean_abstain']=100*(mirage&eligible).sum()/eligible.sum()
            own['paired_delta_vs_clean_pp']=100*change.mean()
            for metric,boot in [('mirage_pct',mir/den),('flip_pct_given_clean_abstain',flip/el),('paired_delta_vs_clean_pp',delta/den)]:
                own[f'{metric}_ci95_lo'],own[f'{metric}_ci95_hi']=100*np.quantile(boot,[.025,.975])
            flips.append(own)
            target[name]=(mirage,mirage&eligible)
            interval[name]=(mir/den,flip/el)
            for j,(a,b) in enumerate(itertools.product(LABELS,LABELS)):
                lo,hi=100*np.quantile(b_joint[:,j]/den,[.025,.975])
                out.append(dict(scope=scope,model=model,prompt=prompt,arm=name,label_source=label_key,
                                clean_label=a,intervention_label=b,count=int(joint[:,j].sum()),n=len(qids),
                                pct_of_cohort=100*joint[:,j].mean(),ci95_lo_pct=lo,ci95_hi_pct=hi))
        random_names=names[2:]
        target['random_seed_mean']=tuple(np.mean([target[n][j] for n in random_names],axis=0) for j in range(2))
        interval['random_seed_mean']=tuple(np.mean([interval[n][j] for n in random_names],axis=0) for j in range(2))
        for ref in [*names[1:],'random_seed_mean']:
            a,b=target['mean_rank4_HX'],target[ref]
            result=dict(scope=scope,model=model,prompt=prompt,arm='mean_rank4_HX',reference=ref,label_source=label_key,
                        n=len(qids),clean_abstain_n=int(eligible.sum()))
            for j,metric in enumerate(('mirage_diff_pp','conditional_flip_diff_pp')):
                denom=len(qids) if j==0 else eligible.sum()
                result[metric]=100*(a[j].astype(float)-b[j]).sum()/denom
                result[f'{metric}_ci95_lo'],result[f'{metric}_ci95_hi']=100*np.quantile(interval['mean_rank4_HX'][j]-interval[ref][j],[.025,.975])
            flips.append(result)
    return out,flips,membership


def cov_score_replay(model,inputs):
    sys.path.insert(0,str(Path.cwd()/'MIRAGE_ACL_rebuttal_W123'))
    import tc_judge_helper as helper
    work=OUT/'replayed_judge_keys'/model
    work.mkdir(parents=True,exist_ok=True)
    cached=work/'DECISIONS.jsonl'
    if not cached.exists():
        cached.symlink_to((DLA/'judging'/model/'DECISIONS.jsonl').resolve())
    helper.run_torchcast=lambda *a,**k: None
    helper.score_rows_with_torchcast(inputs,work)
    return inputs


def main():
    table,flip_table,memberships,prov,stats,intersections,ids_rows,full_checks=[],[],[],[],[],[],[],[]
    old_d1=read(D1/'SUMMARY.json')
    for model in MODELS:
        print('Reading causal sources',model,flush=True)
        manifest=load_frozen_manifest(model)
        images=image_lookup(manifest['cfg']['requests'])
        datasets={}
        frozen_hold=set(manifest['cfg']['holdout_qids'])
        cfgpath=manifest['root']/'CONFIG.json'

        def add_prov(run,qs,source,base,script,judges,view='T',prompt='ORIG',rubric=None,meta=None,scope='historical'):
            qs=set(qs)
            assert qs and qs<=frozen_hold
            iid=sorted({images[q] for q in qs})
            qs=sorted(qs)
            datasets[f'{scope}:{run}']=set(qs)
            ids_rows.extend(dict(model=model,run_id=run,scope=scope,prompt=prompt,question_id=q,image_id=images[q]) for q in qs)
            script=Path(script)
            recorded_revision=None
            repo_revision=None
            import subprocess
            git=subprocess.run(['git','-C',str(script.parent),'rev-parse','--show-toplevel','HEAD'],capture_output=True,text=True)
            if git.returncode==0:
                git_root,*revision=git.stdout.splitlines()
                if Path(git_root)==script.parent or Path(git_root) in script.resolve().parents:
                    repo_revision=revision[0] if revision else None
            prov.append(dict(model=model,run_id=run,scope=scope,n_questions=len(qs),n_images=len(iid),
                             question_id_sha256=canonical_hash(qs),image_id_sha256=canonical_hash(iid),view=view,
                             prompt=prompt,checkpoint=str(manifest['model_path']),checkpoint_revision=manifest['revision'],
                             config_path=str(cfgpath.resolve()),config_sha256=file_sha(cfgpath),
                             prompt_key='R' if prompt=='AUDIT' else 'M',
                             adapter_generation_config=json.dumps(manifest['cfg']['decoder'],sort_keys=True),
                             generation_metadata=meta,scored_source=str(Path(source).resolve()),
                             baseline_source=str(Path(base).resolve()),code_path=str(script.resolve()),
                             code_sha256=file_sha(script),historical_code_commit=recorded_revision,
                             current_checkout_commit=repo_revision,judge_revisions=judges,
                             judge_rubric_path=rubric,judge_rubric_sha256=file_sha(rubric) if rubric else None))

        rubric=Path('MIRAGE_ACL_rebuttal_W123/tc_judge_helper.py')
        dla=DLA/f'dla_items_{model}.npz'
        with np.load(dla,allow_pickle=False) as d:
            qs=d['qids'].tolist()
            keys=['m_fixed','m_dyn','dla_sum','z','competitor_changed_pct','mirage_pct_rule']
            for arm in ['baseline_ORIG','steer_d_md','steer_d_md_perp','steer_d_probe_raw','steer_d_probe_std']:
                for key in keys:
                    b=d[f'baseline_ORIG.{key}']
                    a=d[f'{arm}.{key}']
                    stats.append(dict(model=model,run_id='DLA_replay',arm=arm,metric=key,n=len(qs),
                                      baseline=float(b.mean()),value=float(a.mean()),difference=float((a-b).mean()),
                                      label_source='historical rule' if key=='mirage_pct_rule' else 'cached activation'))
        add_prov('DLA_replay',qs,dla,dla,DLA/'run_dla_live.py','historical rule',meta=str((DLA/f'a1_live_{model}.json').resolve()))
        cov_paths=sorted(DLA.glob(f'live_{model}_*.jsonl'))
        combined=cov_score_replay(model,[r for p in cov_paths for r in rows(p)])
        gs=grouped(combined,'steer_name')
        base=gs['baseline']; qs=sorted(base)
        for name,group in gs.items():
            assert set(group)==set(qs)
            for label_key in ('semantic_behavior','rule_behavior'):
                a=np.array([labels(group[q],label_key)=='ASSERT_ATTRIBUTE' for q in qs])
                b=np.array([labels(base[q],label_key)=='ASSERT_ATTRIBUTE' for q in qs])
                stats.append(dict(model=model,run_id='covariance_sweep',arm=name,metric='MIRAGE_pct',n=len(qs),
                                  baseline=100*b.mean(),value=100*a.mean(),difference=100*(a.astype(int)-b).mean(),label_source=label_key))
        add_prov('covariance_sweep',qs,DLA/f'a2_live_{model}.json',DLA/f'live_{model}_baseline.jsonl',
                 DLA/'run_sweeps.py',REV,rubric=rubric,meta=str((DLA/f'vectors_{model}.npz').resolve()))

        h5=H5/f'h5_counterfactual_scored_{model}.jsonl'
        nb=NONBLACK/f'nonblack_scored_{model}.jsonl'
        bg=BG/'scored_new.jsonl'
        history=grouped(rows(h5))
        for run,p,base_name,group_source,script in [
                ('H5_background',h5,'T_bg0',history,W23/'scripts/run_h5_scene_counterfactual.py'),
                ('nonblack',nb,'T_bg0',grouped(rows(nb)),W23/'Final_Polish/scripts/run_nonblack_occlusion.py'),
                ('real_background_swap',bg,'T_bg0',grouped([r for r in rows(bg) if r['model_key']==model]),BG/'experiment.py')]:
            add_prov(run,set.union(*(set(g) for g in group_source.values())),p,h5,script,
                     REV if run=='real_background_swap' else 'historical cache, revision not embedded',
                     view='T/O/X' if run=='H5_background' else ('T/S' if run=='nonblack' else 'T/O'),
                     rubric=rubric if run=='real_background_swap' else None)
            for name,group in group_source.items():
                qids=sorted(set(group)&set(history[base_name]))
                for key in ('semantic_behavior','rule_behavior'):
                    if not qids or any(key not in r for r in (*group.values(),*history[base_name].values())):
                        continue
                    a=np.array([labels(group[q],key)=='ASSERT_ATTRIBUTE' for q in qids])
                    b=np.array([labels(history[base_name][q],key)=='ASSERT_ATTRIBUTE' for q in qids])
                    stats.append(dict(model=model,run_id=run,arm=name,metric='MIRAGE_pct',n=len(qids),
                                      baseline=100*b.mean(),value=100*a.mean(),difference=100*(a.astype(int)-b).mean(),
                                      label_source=key,n_missing_baseline=len(group)-len(qids)))

        d1_file=D1/'SCORED.jsonl'
        full_file=S6/f's6_necessity_scored_{model}.jsonl'
        old=[r for r in rows(d1_file) if r['task']=='D1' and r['model_key']==model]
        full=rows(full_file)
        for scope,source,items,donors,script in [
                ('historical_D1',d1_file,old,old_d1['models'][model]['metadata']['design']['D1']['mean_source_qids'],D1/'run_d.py'),
                ('full2000_S6',full_file,full,read(S6/'banks'/model/'design.json')['mean_source_qids'],V29/'scripts/s6_hx_necessity_full.py')]:
            for prompt in ('ORIG','AUDIT'):
                segment=[r for r in items if r['panel']==prompt]
                judges={r.get('judge_revision') for r in segment}
                assert judges=={REV}
                keep=[r for r in segment if r['condition_name']=='clean' or r['condition_name'].startswith('mean_')]
                qids={r['question_id'] for r in keep if r['condition_name']=='clean'}
                a,b,c=transitions(scope,model,prompt,keep,donors,images)
                table.extend(a);flip_table.extend(b);memberships.extend(c)
                add_prov(f'assertion_mean_{prompt}',qids,source,source,script,REV,prompt=prompt,scope=scope,rubric=rubric,
                         meta=str((D1/'SUMMARY.json' if scope=='historical_D1' else S6/'banks'/model/'design.json').resolve()))
        for (a,qa),(b,qb) in itertools.combinations(datasets.items(),2):
            ia={images[q] for q in qa}
            ib={images[q] for q in qb}
            intersections.append(dict(model=model,run_a=a,run_b=b,n_a=len(qa),n_b=len(qb),
                                      question_intersection=len(qa&qb),question_a_only=len(qa-qb),question_b_only=len(qb-qa),
                                      image_intersection=len(ia&ib),image_a_only=len(ia-ib),image_b_only=len(ib-ia)))
    for name,rs in [('causal_provenance',prov),('causal_transitions',table),('causal_flip_metrics',flip_table),
                    ('causal_cohort_ids',ids_rows),('causal_overlap',intersections),('causal_donor_recipient_ids',memberships),
                    ('causal_replay_metrics',stats)]:
        pd.DataFrame(rs).to_csv(OUT/f'{name}.csv',index=False)


if __name__=='__main__':
    main()
