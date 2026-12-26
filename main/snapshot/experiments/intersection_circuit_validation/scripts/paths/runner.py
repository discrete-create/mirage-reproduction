"""Shared-head path interventions using the original S7/P0 hooks and inputs."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parents[1]
P0 = BASE / 'experiments/p0_background_replacement_mediation'
S7 = BASE / 'MIRAGE_ACL_v29_full2000'
E2 = BASE / 'MIRAGE_ACL_supp_v25/E2_random_head_control'
E27 = BASE / 'MIRAGE_ACL_v27_causal/results'
OUT = ROOT / 'per_sample_results/paths'
CONFIG = ROOT / 'config/paths'

sys.dont_write_bytecode = True
for p in (S7/'scripts', P0, BASE/'MIRAGE_ACL_v28_revisions/expD_hx_necessity'):
    sys.path.insert(0, str(p))
import worker as legacy
legacy.imports()
from s7_path_blocking_2000 import load_holdout_reqs_and_gold, shard_qids_sorted
from common import load_frozen_manifest, load_model_stack
from run_h5_scene_counterfactual import reconstruct_exact_switch_params, patch_qwen_conv3d_to_linear, load_mid_readouts
from run_exp2_mediation import PathIntervention
from run_d import Experiment
from run_exp1_necessity import prepare_hooks
from run_exp3_h5_path import PrefillReadout, patch_heads
from exp2_gemma_qwen_disconnect_diag import get_none_token_id
from safetensors.numpy import load_file
import numpy as np
import torch

def read(p): return json.loads(Path(p).read_text())
def sha(p): return legacy.sha(p)
def atomic(p, obj): legacy.atomic(p, obj)

def axes(path):
    d = load_file(str(path))
    return dict(zip(d['head_indices'].tolist(), d['X_axes'].astype(np.float32)))

def roster_match(c, hpl, seed, protocol):
    rng = np.random.default_rng(seed)
    result = []
    for layer, count in sorted(Counter(h//hpl for h in c).items()):
        pool = list(range(layer*hpl, (layer+1)*hpl))
        if protocol != 'E6':
            pool = [h for h in pool if h not in c]
        n = min(len(pool),count)
        result.extend(rng.choice(pool,n,replace=False).tolist())
        if n < count:
            assert protocol == 'E4'
            result.extend(rng.choice([h for h in c if h//hpl==layer],count-n,replace=False).tolist())
        elif protocol == 'E4':
            # Original expand_random consumes this zero-size call as well.
            rng.choice([h for h in c if h//hpl==layer],0,replace=False)
    return sorted(result), rng

def configure(model):
    man = load_frozen_manifest(model)
    cfg = man['cfg']
    switch = reconstruct_exact_switch_params(model,man)
    c,hpl,*_ = switch
    hx = man['x_indices']
    assert set(c)==set(man['shared_indices']) and len(c)==(25 if model=='qwen3vl' else 22)
    frozen=axes(man['basis_path'])
    allpath=E2/f'all_head_X_rank4_{model}.safetensors'
    all_axes=axes(allpath)
    discrepancy=max(float(np.linalg.norm(frozen[h]@frozen[h].T-all_axes[h]@all_axes[h].T)) for h in hx)
    basis={**all_axes,**frozen}
    seed_lists={}
    folder=BASE/'MIRAGE_exp/formal/已完成模型结果_20261206'/('Qwen3-VL-8B' if model=='qwen3vl' else 'Gemma-3-4B')/'Disjoint'
    seed_hashes={}
    for seed, size in zip(range(1701,1704), (25,23,25) if model=='qwen3vl' else (23,20,23)):
        tops=[]
        for v in ('X','T'):
            p=folder/f'seed{seed}'/v/'TOP32.json'
            r=read(p)
            assert len(r)==32 and [x['rank'] for x in r]==list(range(1,33))
            tops.append({x['index'] for x in r})
            seed_hashes[str(p)]=sha(p)
        hs=sorted(tops[0]&tops[1]);assert len(hs)==size
        seed_lists[str(seed)]=hs
    layers={'E3':18 if model=='qwen3vl' else 14,'E4':21 if model=='qwen3vl' else 17}
    groups={}
    for exp in ('E3','E4','E5','E6'):
        layer=layers.get(exp,-1)
        downstream=lambda hs: [h for h in hs if h//hpl>layer]
        primary=downstream(c)
        groups[exp]={'C_r4':(primary,basis,'r4')}
        seeds=range(20261211,20261216) if exp=='E5' else range(5)
        for seed in seeds:
            hs,rng=roster_match(c,hpl,seed,exp)
            cbasis=all_axes
            if exp=='E5':
                # S7 blur control samples independent Gaussian QR subspaces.
                cbasis={h:np.linalg.qr(rng.standard_normal((cfg['geometry']['head_dim'],4)))[0].astype(np.float32) for h in hs}
            groups[exp][f'random_{seed}']=(downstream(hs),cbasis,'r4')
        if exp=='E6':
            for kind in ('orth','full'):
                groups[exp]['C_'+kind]=(primary,basis,kind)
            for seed,hs in seed_lists.items():
                missing=[h for h in hs if h not in basis]
                if not missing and (set(hs)<=frozen.keys() or discrepancy<0.01):
                    groups[exp]['split_'+seed]=(hs,basis,'r4')
    groups['E5_clean'] = dict(groups['E5'])
    groups['E5_clean']['HX_r4'] = (hx, basis, 'r4')
    for arms in groups.values():
        for hs,bs,_ in arms.values():
            assert len(hs)==len(set(hs))
            assert all(np.allclose(bs[h].T@bs[h],np.eye(4),atol=1e-3) for h in hs)
    receipt=dict(model=model,revision=man['revision'],model_path=str(man['model_path']),prompt=cfg['prompts']['M'],decoder=cfg['decoder'],HX=hx,C=c,heads_per_layer=hpl,upstream_layers=layers,compact_basis=str(man['basis_path']),compact_hash=sha(man['basis_path']),all_head_basis=str(allpath),all_head_hash=sha(allpath),max_HX_projector_difference=discrepancy,seed_rankings=seed_lists,seed_hashes=seed_hashes,arms={e:{k:dict(heads=v[0],kind=v[2],basis_hash=hashlib.sha256(np.stack([v[1][h] for h in v[0]]).tobytes()).hexdigest()) for k,v in a.items()} for e,a in groups.items()},source_hashes={str(p):sha(p) for p in [Path(__file__),S7/'scripts/s7_path_blocking_2000.py',P0/'worker.py',E27/f'exp2_mediation/directions_{model}.npz', E27/f'exp4_6_gaps/residuals_{model}.npz',S7/'s5_bg_semantic/design_2000.json']})
    path=CONFIG/f'{model}.json'
    if path.exists():
        # Source code may be repaired on retry; scientific configuration must agree.
        old=read(path)
        assert all(old[k]==receipt[k] for k in receipt if k not in ('source_hashes','arms')), 'Scientific configuration changed'
        assert all(receipt['arms'][k]==v for k,v in old['arms'].items())
        if old['arms'] != receipt['arms']:
            extension=CONFIG/f'{model}_extended.json'
            if extension.exists():
                existing=read(extension)
                assert all(existing[k]==receipt[k] for k in receipt if k!='source_hashes')
            else:atomic(extension,receipt)
    else: atomic(path,receipt)
    return man,switch,groups

def execute(args):
    model=args.model
    man,switch,groups=configure(model)
    cfg=man['cfg']; c,hpl,v,center,scale=switch
    held,req,gold=load_holdout_reqs_and_gold(man)
    design=read(S7/'s5_bg_semantic/design_2000.json')
    items=design['rows']
    assert set(held)==set(design['qids']) and len({items[q]['source_image_id'] for q in held})==1768
    ids=shard_qids_sorted(model,held,req,0,1)
    if args.phase=='e0': ids=ids[::max(1,len(ids)//8)][:8]
    torch.cuda.set_per_process_memory_fraction(76e9/torch.cuda.get_device_properties(0).total_memory,0)
    _,_,adapter,_=load_model_stack(model)
    engine=adapter.OneVisionAdapter.from_pretrained(cfg['model'],'cuda:0',torch.bfloat16,cfg['decoder']['attention_backend'])
    if model=='qwen3vl': patch_qwen_conv3d_to_linear(engine.model)
    none_id=get_none_token_id(engine.tokenizer)
    ro=PrefillReadout(engine.tokenizer)
    sl=[h//hpl for h in c];sc=[h%hpl for h in c]
    layer3=18 if model=='qwen3vl' else 14
    prior=read(E27/f'exp2_mediation/run_{model}.json')
    part=read(E27/f'exp2_mediation/part_a_{model}.json')
    delta=float(part['layer_metrics'][str(layer3)]['delta_md'])
    assert (prior['layer'],prior['alpha'],prior['delta_md'],prior['generation_cap'])==(layer3,4.,delta,16)
    with np.load(E27/f'exp2_mediation/directions_{model}.npz') as d:
        steer=torch.as_tensor((4.*delta*d[f'md_L{layer3}']).astype(np.float32),device=engine.device,dtype=torch.bfloat16)
    layer4,unit,_=load_mid_readouts(model,man)
    assert layer4==(21 if model=='qwen3vl' else 17)
    with np.load(E27/f'exp4_6_gaps/residuals_{model}.npz') as d:
        np.testing.assert_allclose(unit,d['d_md'],atol=2e-8,rtol=1e-6)
        unit=torch.as_tensor(d['d_md'],device=engine.device)
    p2=Experiment(engine,switch,none_id)
    def encode(qs,view,exp):
        if exp=='E6': paths=[items[q]['images'][view] for q in qs]
        elif exp in ('E5','E5_clean') and view=='blur':
            image_arm='T_blur64' if exp=='E5' else 'E_clean_blur64_blackbox'
            paths=[items[q]['images'][image_arm] for q in qs]
        else: paths=[req[q]['paths'][view] for q in qs]
        return engine.encode([dict(question=req[q]['question'],image_path=p) for q,p in zip(qs,paths)],cfg['prompts']['M'],'image')
    sha_basis=sha(man['basis_path'])
    implementation_sha=sha(Path(__file__))
    extended=CONFIG/f'{model}_extended.json'
    receipts={e:(extended if e=='E5_clean' and extended.exists() else CONFIG/f'{model}.json') for e in groups}
    receipt_hashes={e:sha(p) for e,p in receipts.items()}
    def row(q,arm,g,s,exp,heads):
        return dict(g,**s,model_key=model,experiment=exp,condition_name=arm,condition='T',question_id=q,source_image_id=items[q]['source_image_id'],question=req[q]['question'],property=req[q]['property'],gold=gold[q],patched_heads=heads,prompt='M',model_revision=man['revision'],configuration=str(receipts[exp]),configuration_sha256=receipt_hashes[exp],frozen_basis_sha256=sha_basis,implementation_sha256=implementation_sha)
    def run_batch(qs,exp,families,sanity):
        results=[]
        arms=groups[exp]
        hs=sorted(set().union(*(set(arms[k][0]) for k in families)))
        def emit(arm,gens,scores,heads=()):
            for i,(q,g) in enumerate(zip(qs,gens,strict=True)):
                results.append(row(q,arm,g,{k:vals[i] for k,vals in scores.items()},exp,list(heads)))
        with engine.image_cache(max_entries=2):
            if exp=='E3':
                ax={h:torch.as_tensor(arms[k][1][h],device=engine.device) for k in families for h in arms[k][0]}
                exp1=PathIntervention(engine,hpl,ax,c,v,center,scale,layer3,steer,none_id,16)
                enc=encode(qs,'T',exp)
                a,sa,da,fixed=exp1.run(enc,record=hs)
                b,sb,db,_=exp1.run(enc,steer=True,record=hs,baseline_id=fixed)
                emit('A',a,sa);emit('B',b,sb)
                for k in families:
                    heads,bs,_=arms[k]
                    exp1.axes={h:torch.as_tensor(bs[h],device=engine.device) for h in heads}
                    if sanity:
                        ia,isa,_,_=exp1.run(enc,patch=heads,mode='rank4',donor=da,baseline_id=fixed)
                        assert ia==a and isa==sa
                    for direction,st,donor in [('block',True,da),('rescue',False,db)]:
                        g,s,_,_=exp1.run(enc,steer=st,patch=heads,mode='rank4',donor=donor,baseline_id=fixed)
                        emit(k+'_'+direction,g,s,heads)
            elif exp=='E4':
                ea,es=encode(qs,'T',exp),encode(qs,'S',exp)
                capture={h//hpl for h in hs}
                a,da,ra=p2.run(ea,12,capture=capture,layers=[layer4])
                _,_,rs=p2.run(es,12,layers=[layer4])
                swap=(layer4,rs[layer4],unit)
                b,db,_=p2.run(ea,12,capture=capture,swap=swap)
                emit('A',a,{});emit('B',b,{})
                specs={k:(arms[k][0],np.stack([arms[k][1][h] for h in arms[k][0]]),False) for k in families}
                hooks,_=prepare_hooks(engine,specs,c)
                for k in families:
                    if sanity:
                        ia,_,_=p2.run(ea,12,patch=hooks[k],donor=da);assert ia==a
                    for direction,donor,edit in [('block',da,swap),('rescue',db,None)]:
                        g,_,_=p2.run(ea,12,patch=hooks[k],donor=donor,swap=edit)
                        emit(k+'_'+direction,g,{},arms[k][0])
            else:
                views=('T','blur') if exp in ('E5','E5_clean') else (legacy.A,legacy.B)
                ea,eb=[encode(qs,vw,exp) for vw in views]
                assert torch.equal(ea['input_ids'],eb['input_ids']) and torch.equal(ea['attention_mask'],eb['attention_mask'])
                def gen(enc,patch=None):
                    with torch.inference_mode(),ExitStack() as stack:
                        if patch:stack.enter_context(patch)
                        return engine.generate(enc,capture=True,audit=True,cap=16,measure=False)[:3]
                def save(arm,y,fixed=None,heads=()):
                    g,states,logits=y
                    z=torch.einsum('bhd,hd->b',states[:,sl,sc].float().cpu()-torch.from_numpy(center),torch.from_numpy(v))/scale
                    measures=ro.measure(logits,[dict(property=req[q]['property'],gold=gold[q]) for q in qs],prior=False)
                    other=logits.clone();other[:,ro.none_ids]=-torch.inf
                    ids=other.argmax(1);fixed=ids if fixed is None else fixed
                    for i,q in enumerate(qs):
                        results.append(row(q,arm,g[i],dict(z=float(z[i]),**measures[i],dynamic_competitor_id=int(ids[i]),fixed_A_competitor_id=int(fixed[i]),fixed_A_margin=float(measures[i]['logit_none']-logits[i,fixed[i]])),exp,list(heads)))
                    return fixed
                a,b=gen(ea),gen(eb);fixed=save('A',a);save('B',b,fixed)
                for k in families:
                    heads,bs,kind=arms[k];rec=[]
                    if sanity:
                        ident=gen(ea,legacy.audited_patch(engine,ea,a[1],heads,bs,kind,rec,True))
                        assert ident[0]==a[0] and torch.equal(ident[2],a[2])
                    for direction,enc,donor in [('block',eb,a),('rescue',ea,b)]:
                        y=gen(enc,legacy.audited_patch(engine,enc,donor[1],heads,bs,kind,rec,sanity));save(k+'_'+direction,y,fixed,heads)
                    if sanity:
                        assert rec
                        print(model,exp,k,'hook audit',json.dumps(dict(max_rounding=max(x['max_bf16_rounding'] for x in rec),max_projection_error=max(x['max_projection_error'] for x in rec),max_orthogonal_error=max(x['max_orthogonal_error'] for x in rec))),flush=True)
        assert len(results)==len(qs)*(2+2*len(families))
        return results
    try:
        experiment_order=('E6','E3','E4','E5','E5_clean') if args.phase=='secondary' else ('E3','E4','E5','E6','E5_clean')
        for exp in experiment_order:
            families=['C_r4'] if args.phase in ('e0','p0') else [k for k in groups[exp] if k!='C_r4']
            if args.phase=='e0' and exp=='E6':families=list(groups[exp])
            if exp=='E5_clean':
                if args.phase in ('e0','p0'):families=['C_r4','HX_r4']
                else:families=[k for k in families if k!='HX_r4']
            if not families:continue
            folder=OUT/model/args.phase/exp;folder.mkdir(parents=True,exist_ok=True)
            batch=4 if args.phase=='e0' else args.batch
            done=folder/'done.json'
            if done.exists():continue
            def retry(qs):
                try:return run_batch(qs,exp,families,args.phase=='e0')
                except torch.OutOfMemoryError:
                    if len(qs)==1:raise
                torch.cuda.empty_cache();mid=len(qs)//2
                return retry(qs[:mid])+retry(qs[mid:])
            for i in range(0,len(ids),batch):
                target=folder/f'{i:05}.jsonl'
                if target.exists():continue
                rows=retry(ids[i:i+batch])
                tmp=target.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows));tmp.replace(target)
                print(model,args.phase,exp,i+len(ids[i:i+batch]),len(ids),'peak',torch.cuda.max_memory_reserved(),flush=True)
            atomic(done,dict(n=len(ids),qids=ids,arms=['A','B']+[f'{k}_{d}' for k in families for d in ('block','rescue')],phase=args.phase,model=model,experiment=exp,peak_reserved=torch.cuda.max_memory_reserved(),config_sha256=receipt_hashes[exp],implementation_sha256=implementation_sha))
    finally:engine.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=legacy.MODELS);p.add_argument('--phase',required=True,choices=['config','e0','p0','secondary']);p.add_argument('--batch',type=int,required=True);a=p.parse_args()
    if a.phase=='config':configure(a.model)
    else:
        import fcntl
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        assert gpu.isdigit()
        with (ROOT/'logs/paths'/f'gpu{gpu}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            experiments=('E3','E4','E5','E6','E5_clean')
            if all((OUT/a.model/a.phase/e/'done.json').exists() for e in experiments):
                print(a.model,a.phase,'already complete',flush=True)
                sys.exit(0)
            if a.phase!='e0':
                assert (CONFIG/'input_audit.json').exists(), 'Missing successful frozen input audit'
                assert all((OUT/a.model/'e0'/exp/'done.json').exists() for exp in experiments[:-1])
            if a.phase=='p0' and not (OUT/a.model/'e0/E5_clean/done.json').exists():
                original=a.phase;a.phase='e0';execute(a);a.phase=original
            execute(a)
