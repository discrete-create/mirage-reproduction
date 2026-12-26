import json
import sys
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import argparse
import os

import numpy as np
from PIL import Image, ImageFilter
from safetensors.numpy import load_file

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'MIRAGE_ACL_main_push_supplements/scripts'))
from common import FORMAL, load_frozen_manifest

SHAM=FORMAL/'gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl'
MODELS=('qwen3vl','gemma3_4b')
LAYERS={'qwen3vl':(18,21),'gemma3_4b':(14,17)}
SEEDS=range(5)


def read_jsonl(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def save_json(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def file_sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def prepare_metadata():
    import torch
    sham={row['question_id']:row for row in read_jsonl(SHAM)}
    out={}
    reference=None
    for model in MODELS:
        manifest=load_frozen_manifest(model)
        cfg=manifest['cfg']
        requests={row['question_id']:row for row in read_jsonl(cfg['requests'])}
        dev=set(cfg['protocol']['candidate_qids'])
        cal_source=BASE/'MIRAGE_ACL_supp_v25_P0'/'P0_5_logit_margin_gate'/f'cal_prefill_{model}.pt'
        cal=set(torch.load(cal_source,map_location='cpu',weights_only=False)['cal_qids'])
        held=set(cfg['holdout_qids'])
        assert len(dev)==8000 and len(cal)==1469 and len(held)==2000 and cal<=dev
        assert not dev&held
        images={q:str(requests[q]['source_image_id']) for q in dev|held}
        cal_images={images[q] for q in cal}
        excluded={q for q in dev-cal if images[q] in cal_images}
        fit=dev-cal-excluded
        splits={'fit':sorted(fit),'calibration':sorted(cal),'heldout':sorted(held)}
        assert all(not {images[q] for q in a}&{images[q] for q in b} for a,b in combinations(splits.values(),2))
        if reference is None:
            reference=splits
            # Native inference file contains only inputs and IDs. Training-only geometric info is separate.
            inputs={}
            geometry={}
            for split,qids in splits.items():
                inputs[split]=[]
                for q in qids:
                    row=requests[q]
                    paths={v:row['paths'][v] for v in ('O','T')}
                    paths['S']=sham[q]['paths']['S']
                    inputs[split].append(dict(question_id=q,image_id=images[q],question=row['question'],
                                              property=row['property'],paths=paths,
                                              estimated_image_tokens=int(np.prod(row['image_grid_thw']))))
                    if split!='heldout':
                        geometry[q]=dict(box=row['target_box_xyxy'],O=paths['O'],T=paths['T'])
            for split,items in inputs.items():
                save_json(ROOT/'inputs'/f'{split}.json',items)
            save_json(ROOT/'inputs'/'development_geometry.json',geometry)
        else:
            assert reference==splits
        geom=cfg['geometry']
        hpl=geom['heads']; nh=geom['layers']*hpl
        original=load_file(str(manifest['basis_path']))
        source=BASE/'MIRAGE_ACL_supp_v25'/'E2_random_head_control'/f'all_head_X_rank4_{model}.safetensors'
        all_axes=load_file(str(source))
        ix=all_axes['head_indices'].astype(int)
        assert len(ix)==nh and set(ix)==set(range(nh))
        basis=np.empty_like(all_axes['X_axes'],dtype=np.float32)
        basis[ix]=all_axes['X_axes']
        basis[original['head_indices'].astype(int)]=original['X_axes']
        assert np.max(np.abs(np.einsum('hdi,hdj->hij',basis,basis)-np.eye(4)))<0.02
        hx=list(map(int,manifest['x_indices']))
        shared=list(map(int,manifest['shared_indices']))
        ortho=[]
        for seed in SEEDS:
            rng=np.random.default_rng(13000+seed)
            v=rng.normal(size=(len(hx),geom['head_dim'],4))
            u=basis[hx].astype(float)
            for j in range(len(hx)):
                q,_=np.linalg.qr(u[j])
                z=v[j]-q@(q.T@v[j])
                v[j],_=np.linalg.qr(z)
            ortho.append(v.astype(np.float32))
        dest=ROOT/'assets'/model
        dest.mkdir(parents=True,exist_ok=True)
        np.savez(dest/'basis.npz',basis=basis,hx=hx,shared=shared,orthogonal=np.stack(ortho),hpl=hpl)
        # Determine legal heads and matched controls without inspecting heldout outputs.
        rosters={}
        for readout in LAYERS[model]:
            legal=[h for h in hx if h//hpl>readout]
            shared_legal=[h for h in shared if h//hpl>readout]
            rosters[str(readout)]={'HX':legal,'shared':shared_legal}
            for seed in SEEDS:
                rng=np.random.default_rng(14000+seed)
                selected=[]
                for layer in sorted({h//hpl for h in legal}):
                    n=sum(h//hpl==layer for h in legal)
                    pool=[h for h in range(layer*hpl,(layer+1)*hpl) if h not in hx]
                    # Layer-matched controls may have unavoidable overlap for narrow heads.
                    use=rng.choice(pool,size=min(n,len(pool)),replace=False).tolist()
                    if len(use)<n:
                        pool2=[h for h in range(layer*hpl,(layer+1)*hpl) if h not in use]
                        use+=rng.choice(pool2,size=n-len(use),replace=False).tolist()
                    selected+=use
                other=[h for h in range((readout+1)*hpl,nh) if h not in hx]
                rosters[str(readout)][f'random_{seed}']=sorted(selected)
                rosters[str(readout)][f'other_{seed}']=sorted(rng.choice(other,size=len(legal),replace=False).tolist())
        save_json(dest/'rosters.json',rosters)
        out[model]=dict(model=cfg['model'],revision=cfg['revision'],geometry=geom,readout_layers=LAYERS[model],
                        fit_questions=len(fit),calibration_questions=len(cal),heldout_questions=len(held),
                        nominal_fit_questions=len(dev-cal),overlap_images_before_purge=len({images[q] for q in dev-cal}&cal_images),
                        excluded_fit_questions=sorted(excluded),
                        splits={k:dict(n=len(v),images=len({images[q] for q in v})) for k,v in splits.items()},
                        image_overlap={f'{a}_{b}':len({images[q] for q in splits[a]}&{images[q] for q in splits[b]}) for a,b in combinations(splits,2)},
                        original_component_use={'paper_basis_MAttr':'8000 development according to paper appendix; includes calibration',
                            'existing_probe':str(manifest['probe_npz']),'config_fit_n':len(cfg['fit_qids']),
                            'config_fit_cal_overlap':len(set(cfg['fit_qids'])&cal),'config_train_n':len(cfg['train_qids']),
                            'config_train_cal_overlap':len(set(cfg['train_qids'])&cal),'config_text_mattr_n':len(cfg['text_mattr_qids']),
                            'config_text_mattr_cal_overlap':len(set(cfg['text_mattr_qids'])&cal)},
                        rosters=rosters,basis_sha256=file_sha(manifest['basis_path']),all_head_basis_sha256=file_sha(source),
                        request_sha256=file_sha(cfg['requests']),calibration_source=str(cal_source),
                        prompt_orig=cfg['prompts']['M'],prompt_audit=cfg['prompts']['R'])
    save_json(ROOT/'asset_manifest.json',out)
    print({m:{k:d[k] for k in ('fit_questions','calibration_questions','heldout_questions','overlap_images_before_purge','image_overlap')} for m,d in out.items()},flush=True)


def build_one(item):
    q,row=item
    out=ROOT/'images'
    paths={k:out/k/f'{q}.png' for k in ('T_blur','O_blur')}
    with Image.open(row['O']) as img:
        orig=np.asarray(img.convert('RGB')).copy()
    with Image.open(row['T']) as img:
        target=np.asarray(img.convert('RGB')).copy()
    assert orig.shape==target.shape,(q,orig.shape,target.shape)
    h,w=orig.shape[:2]
    x1,y1,x2,y2=row['box']
    x1,y1,x2,y2=max(0,int(x1)),max(0,int(y1)),min(w,int(x2)),min(h,int(y2))
    assert x2>x1 and y2>y1
    mask=np.zeros((h,w),dtype=bool)
    mask[y1:y2,x1:x2]=True
    # Exact zero-edge-bleed procedure from S5. Use original T pixels inside the box.
    # T is a frozen PNG; O is JPEG. Different libjpeg builds can differ at
    # pixels outside the box. Record their actual discrepancies. S5 uses
    # the decoded O background for both blurred arms, before either target
    # fill is restored.
    assert np.all(target[mask]==0),q
    audit={'question_id':q,'masked_pixels':int(mask.sum()),'outside_pixels':int((~mask).sum())}
    if (~mask).any():
        outside_diff=np.abs(orig[~mask].astype(np.int16)-target[~mask].astype(np.int16))
        audit.update(outside_decode_mean_abs_diff=float(outside_diff.mean()),
                     outside_decode_max_abs_diff=int(outside_diff.max()))
    safe=orig.copy()
    safe[mask]=np.round(orig[~mask].mean(axis=0)).astype(np.uint8) if (~mask).any() else 128
    blur=np.array(Image.fromarray(safe).filter(ImageFilter.GaussianBlur(64)))
    a=blur.copy()
    a[mask]=target[mask]
    b=blur.copy()
    b[mask]=orig[mask]
    assert np.array_equal(a[mask],target[mask]) and np.array_equal(b[mask],orig[mask])
    assert np.array_equal(a[~mask],b[~mask])
    for k,arr in [('T_blur',a),('O_blur',b)]:
        dest=paths[k]
        if dest.exists():
            with Image.open(dest) as im:
                if np.array_equal(np.asarray(im.convert('RGB')),arr):
                    continue
        temp=dest.with_suffix('.tmp')
        Image.fromarray(arr).save(temp,format='PNG')
        temp.replace(dest)
    return audit


def build_images():
    items=json.loads((ROOT/'inputs'/'development_geometry.json').read_text())
    for k in ('T_blur','O_blur'):
        (ROOT/'images'/k).mkdir(parents=True,exist_ok=True)
    audit=[]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i,result in enumerate(pool.map(build_one,items.items()),1):
            audit.append(result)
            if i%500==0:
                print('images',i,flush=True)
    save_json(ROOT/'images'/'pixel_audit.json',audit)
    save_json(ROOT/'images'/'done.json',{'n_questions':len(items),'sigma':64,'source':'S5 E_clean_blur64_blackbox, O_clean_blur64_intact'})
    print('images finished',len(items),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--images',action='store_true')
    args=parser.parse_args()
    if args.images:build_images()
    else:prepare_metadata()
