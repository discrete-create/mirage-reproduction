"""Development-only extra supervision and predeclared circuit/feature ablations."""
import argparse
import json
import re
import hashlib
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from assets import ROOT,SHAM,LAYERS,load_frozen_manifest,read_jsonl,save_json,file_sha
from fit import VIEWS,read_condition,readouts,FEATURES,build_ridge,feature
from analysis import config


def read(path):return json.loads(Path(path).read_text())


def terms(name):
    return {re.sub(r'(?<=\w)s$','',s) for s in re.findall(r'[a-z]+',str(name).lower())} - {
        'a','an','the','of','one','other','s','and','in','on'}


def build_unrelated():
    inputs={split:read(ROOT/'inputs'/f'{split}.json') for split in ('fit','calibration')}
    geometry=read(ROOT/'inputs'/'development_geometry.json')
    allowed={q['question_id']:q for rows in inputs.values() for q in rows}
    goldpath=load_frozen_manifest('qwen3vl')['cfg']['gold_manifest']
    gold={r['question_id']:r for r in read_jsonl(goldpath) if r['question_id'] in allowed}
    inventory=defaultdict(set)
    sizes={}
    for row in read_jsonl(SHAM):
        q=row['question_id']
        if q not in allowed:continue
        im=allowed[q]['image_id']
        inventory[im].update(terms(gold[q]['object_name']))
        for r in row.get('question_referents',[]):inventory[im].update(terms(r.get('name','')))
        sizes[im]=row['source_dimensions']
    # One donor question for each fitting image, never a calibration/held-out donor.
    donors={}
    for row in inputs['fit']:
        donors.setdefault(row['image_id'],row['question_id'])
    images=sorted(donors)
    dims=np.log(np.array([sizes[im] for im in images]))
    dest=ROOT/'images/T_unrelated'
    dest.mkdir(exist_ok=True)
    def build(row):
        q,im=row['question_id'],row['image_id']
        distance=np.linalg.norm(dims-np.log(np.array(sizes[im])),axis=1)
        permitted=[images[i] for i in np.argsort(distance,kind='stable') if images[i]!=im
                   and not inventory[im]&inventory[images[i]]]
        assert permitted,(q,'No annotation-disjoint fitting donor')
        best_dist=np.linalg.norm(np.log(np.array(sizes[permitted[0]]))-np.log(np.array(sizes[im])))
        best=[di for di in permitted[:32] if np.linalg.norm(np.log(np.array(sizes[di]))-np.log(np.array(sizes[im])))<=best_dist+1e-12]
        chosen=min(best,key=lambda di:hashlib.sha256(f'{q}|{di}'.encode()).hexdigest())
        donor=donors[chosen]
        with Image.open(geometry[q]['T']) as img:
            target=np.array(img.convert('RGB'))
        height,width=target.shape[:2]
        x1,y1,x2,y2=geometry[q]['box']
        x1,y1,x2,y2=max(0,int(x1)),max(0,int(y1)),min(width,int(x2)),min(height,int(y2))
        with Image.open(geometry[donor]['O']) as src:
            replacement=np.array(src.convert('RGB').resize((width,height),Image.Resampling.BICUBIC))
        replacement[y1:y2,x1:x2]=target[y1:y2,x1:x2]
        assert np.all(replacement[y1:y2,x1:x2]==0)
        p=dest/f'{q}.png'
        tmp=p.with_suffix('.tmp')
        Image.fromarray(replacement).save(tmp,format='PNG')
        tmp.replace(p)
        return dict(question_id=q,image_id=im,donor_question_id=donor,donor_image_id=chosen,
                    annotation_overlap=0,donor_split='fit')
    records=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,row in enumerate(pool.map(build,allowed.values()),1):
            records.append(row)
            if i%1000==0:print('unrelated backgrounds',i,flush=True)
    save_json(ROOT/'images'/'unrelated_donors.json',records)


def primary(model):
    fit=ROOT/'fit'/model
    frozen=read(fit/'heldout_configs.json')
    candidate=next(c for c in frozen['selection'] if c['family']=='C3' and c['budget']==10)
    name=candidate['active_candidate']
    cal=read(fit/'calibration_configs.json')
    chosen=next(c for c in cal['configs'] if c['name']==name)
    assert chosen['kind']=='adaptive'
    return chosen,candidate


def fit_supervision(model):
    main,chosen=primary(model)
    out=ROOT/'fit'/model
    layer=main['layer']
    stat=next(r for r in read(out/'candidates.json') if r['tag']==main['tag'])
    with np.load(out/f"{main['tag']}.npz",allow_pickle=False) as f:
        heads=f['heads'].tolist()
    base={}
    for split in ('fit','calibration'):
        base[split]={v:read_condition(model,split,v,['c',f'r{layer}']) for v in VIEWS}
    train,cal=base['fit'],base['calibration']
    st,sc,_=readouts(train,cal,layer,out)
    feat_ix=FEATURES['all']
    xt={v:feature(train[v]['c'][:,heads],st[v],feat_ix) for v in VIEWS}
    xc={v:feature(cal[v]['c'][:,heads],sc[v],feat_ix) for v in VIEWS}
    new_candidates=[]
    for cond in ('T_AUDIT','X_AUDIT','T_unrelated'):
        a=read_condition(model,'fit',cond,['c'])
        b=read_condition(model,'calibration',cond,['c'])
        assert np.array_equal(a['qids'],train['T']['qids'])
        assert np.array_equal(b['qids'],cal['T']['qids'])
        yd=a['c'][:,heads]-train['T']['c'][:,heads]
        yc=b['c'][:,heads]-cal['T']['c'][:,heads]
        mu,sd,result=build_ridge(xt,yd,xc,yc,(stat['beta'],),(stat['eta'],))
        metric,coef=result[0]
        tag=f'L{layer}_SUP_{cond}'
        np.savez(out/f'{tag}.npz',heads=heads,features=feat_ix,mu=mu,sd=sd,coef=coef.astype(np.float32),
                 orth_seed=-1,readout_layer=layer,mean_target=yd.mean(0),target_rms=np.sqrt(np.mean(yd**2,axis=(0,2))))
        new_candidates.append(dict(tag=tag,map='SUP_'+cond,layer=layer,kind='adaptive',**metric))
    save_json(out/'supervision_candidates.json',new_candidates)


def configs(model,stage):
    main,status=primary(model)
    out=ROOT/'fit'/model
    layer=main['layer']
    strength=main['lambda']
    # All ablation choices are derived from frozen full-calibration selection.
    # No heldout outputs are opened.
    rows=[config('native','native',LAYERS[model][0]),main]
    candidates=[r for r in read(out/'candidates.json') if r['layer']==layer]
    for r in candidates:
        if r['map']=='DID':continue
        if r['tag']==main['tag']:continue
        rows.append(config('ablation_'+r['tag'],'adaptive',layer,r['tag'],strength,r['map']))
    for variant in ('scalar','fixed_norm'):
        rows.append(config('ablation_'+variant,variant,layer,main['tag'],strength,variant))
    for family in ('scene','did','did_dynamic','static_circuit'):
        rows.append(config('ablation_'+family,family,layer,family,strength,family))
    if (out/'supervision_candidates.json').exists():
        for r in read(out/'supervision_candidates.json'):
            rows.append(config('ablation_'+r['tag'],'adaptive',layer,r['tag'],strength,r['map']))
    spec=dict(model=model,stage=stage,configs=rows,selection_calibration=status,
              source_calibration_configs_sha256=file_sha(out/'calibration_configs.json'),
              source_primary_selection_sha256=file_sha(out/'heldout_configs.json'))
    if stage=='ablation':
        spec['pilot_ids']=read(out/'pilot_configs.json')['pilot_ids']
    else:
        spec['frozen']=True
        spec['map_sha256']={str(p):file_sha(p) for p in out.glob('*.npz')}
        for p in (out/'readout_metrics.json',out/'gate_thresholds.json',ROOT/'assets'/model/'basis.npz'):
            spec['map_sha256'][str(p)]=file_sha(p)
    save_json(out/f'{stage}_configs.json',spec)
    print(model,stage,'ablation configs',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='qwen3vl')
    p.add_argument('--action',choices=('build-unrelated','fit-supervision','configs'),required=True)
    p.add_argument('--stage',choices=('ablation','heldout_ablation'),default='ablation')
    a=p.parse_args()
    if a.action=='build-unrelated':build_unrelated()
    elif a.action=='fit-supervision':fit_supervision(a.model)
    else:configs(a.model,a.stage)
