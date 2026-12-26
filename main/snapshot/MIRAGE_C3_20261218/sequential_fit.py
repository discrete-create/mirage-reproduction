"""Fit each legal head layer to the remaining training blur target.

Earlier layers are corrected during the real single prefill used to collect
the next layer. Fit strength is 1, and the original held-out freeze is intact.
"""
import argparse
import json
import os
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def capture(args):
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      MIRAGE_MATTR_ALLOCATOR_BYTES='76000000000', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import numpy as np
    import torch
    from contextlib import ExitStack
    from assets import ROOT, LAYERS, save_json, file_sha
    from engine import load_engine, PrefillCapture, plan_batches, native_rows, peaks
    from intervene import Correction

    engine, manifest = load_engine(args.model)
    correction = Correction(engine,args.model)
    collector = PrefillCapture(engine,args.model)
    upstream = LAYERS[args.model][0]
    layer = args.target_layer
    assert layer > upstream
    independent = correction.load_npz(ROOT/'fit'/args.model/f'L{upstream}_HX_b1.npz')
    heads = independent['heads'][independent['heads']//correction.hpl==layer]
    assert len(heads)
    prior = correction.load_npz(args.prior) if args.prior else None
    if prior is not None:
        assert (prior['heads']//correction.hpl < layer).all()
        earlier = sorted(set((prior['heads']//correction.hpl).tolist()))
    else:
        earlier = []
    rows = read(ROOT/'inputs'/'fit.json')
    batches = plan_batches(rows,args.model,128,48000,args.shard,args.nshards)
    out = ROOT/'sequential'/args.model/f'L{layer}'/f'shard_{args.shard}_of_{args.nshards}'
    out.mkdir(parents=True,exist_ok=True)
    prior_hash = file_sha(args.prior) if args.prior else None

    def collect(batch,view):
        enc = engine.encode(native_rows(batch,view),manifest['cfg']['prompts']['M'],'image')
        state = {}
        def upstream_hook(_m,_a,value):
            residual=value[0] if isinstance(value,(tuple,list)) else value
            state['s']=correction.read_score(residual[:,-1],upstream)
        def patch_head(l):
            ix=torch.where(prior['heads']//correction.hpl==l)[0]
            hs=prior['heads'][ix]
            cols=(hs%correction.hpl).tolist()
            basis=correction.U['basis'][hs]
            def hook(_m,inputs):
                x=inputs[0]
                assert 's' in state and upstream<l<layer
                assert x.shape[1]==enc['input_ids'].shape[1]
                anchor=x[:,-1].reshape(len(batch),correction.hpl,correction.d)
                live=anchor[:,cols].float()
                coords=torch.einsum('bhd,hdk->bhk',live,basis)
                scores=state['s'][:,None,:].expand(-1,len(cols),-1)
                f=torch.cat((coords,scores),-1)[:,:,prior['features']]
                f=(f-prior['mu'][ix])/prior['sd'][ix]
                aug=torch.cat((f,torch.ones((*f.shape[:2],1),device=f.device)),dim=-1)
                delta=torch.einsum('bhi,hik->bhk',aug,prior['coef'][ix])
                change=torch.einsum('bhk,hdk->bhd',delta,basis)
                result=x.clone()
                result[:,-1].reshape_as(anchor)[:,cols]=(live+change).to(x.dtype)
                return (result,*inputs[1:])
            return hook
        try:
            with torch.inference_mode(), ExitStack() as stack:
                stack.callback(engine.layers[upstream].register_forward_hook(upstream_hook).remove)
                for l in earlier:
                    stack.callback(engine.layers[l].self_attn.o_proj.register_forward_pre_hook(patch_head(l)).remove)
                data=collector.run(enc,False)
            result=dict(qids=np.array([r['question_id'] for r in batch]),c=data['c'][:,heads.cpu().numpy()],s=state['s'].cpu().numpy())
            assert all(np.isfinite(x).all() for k,x in result.items() if k!='qids')
            return result
        except torch.OutOfMemoryError:
            if len(batch)<2:raise
        torch.cuda.empty_cache()
        mid=len(batch)//2
        a,b=collect(batch[:mid],view),collect(batch[mid:],view)
        return {k:np.concatenate((a[k],b[k])) for k in a}

    try:
        if not (out/'preflight.json').exists():
            smoke=collect(batches[0][:2],'T')
            assert smoke['c'].shape==(2,len(heads),4) and smoke['s'].shape==(2,2)
            save_json(out/'preflight.json',dict(passed=True,prior_sha256=prior_hash,layer=layer,fit_only=True))
        else:
            assert read(out/'preflight.json')['prior_sha256']==prior_hash
        for view in ('T','O','S'):
            (out/view).mkdir(exist_ok=True)
            for i,batch in enumerate(batches):
                path=out/view/f'{i:04d}.npz'
                if path.exists():continue
                result=collect(batch,view)
                with path.with_suffix('.tmp').open('wb') as f:np.savez(f,**result)
                path.with_suffix('.tmp').replace(path)
                if i%10==0 or i==len(batches)-1:print(args.model,layer,view,i+1,len(batches),flush=True)
        save_json(out/'done.json',dict(gpu=args.gpu,layer=layer,n=sum(map(len,batches)),prior_sha256=prior_hash,**peaks()))
    finally:
        engine.close()


def fit(args):
    import numpy as np
    from assets import ROOT, LAYERS, file_sha, save_json
    from analysis import config
    from fit import read_condition, feature, build_ridge, VIEWS
    from run_pipeline import parallel, semantic, run, log
    model=args.model
    upstream=LAYERS[model][0]
    folder=ROOT/'fit'/model
    base=folder/f'L{upstream}_HX_b1.npz'
    independent=dict(np.load(base,allow_pickle=False))
    hpl=read(ROOT/'asset_manifest.json')[model]['geometry']['heads']
    layers=sorted(set(independent['heads']//hpl))
    candidate=next(c for c in read(folder/'candidates.json') if c['tag']==base.stem)
    prior=None
    metadata=[]
    target=read_condition(model,'fit','T_blur',['c'])
    for layer in layers:
        dest=ROOT/'sequential'/model/f'L{layer}'
        partial=dest/'partial.npz'
        if not partial.exists():
            extra=['--action','capture','--target-layer',str(layer)]
            if prior:extra+=['--prior',str(prior)]
            parallel(model,f'seq_L{layer}','sequential_fit.py',dest,extra)
            heads=independent['heads'][independent['heads']//hpl==layer]
            train={}
            for v in VIEWS:
                blocks=[dict(np.load(p,allow_pickle=False)) for p in sorted(dest.glob(f'shard_*_of_*/{v}/*.npz'))]
                data={k:np.concatenate([b[k] for b in blocks]) for k in ('qids','c','s')}
                order=np.argsort(data['qids'])
                assert np.array_equal(data['qids'][order],target['qids'])
                train[v]={k:val[order] for k,val in data.items()}
            x={v:feature(train[v]['c'],train[v]['s'],independent['features']) for v in VIEWS}
            y=target['c'][:,heads]-train['T']['c']
            # The solution is trained on fitting data only; these metrics are training diagnostics.
            mu,sd,result=build_ridge(x,y,x,y,(candidate['beta'],),(candidate['eta'],))
            metrics,coef=result[0]
            chunk=dict(heads=heads,mu=mu,sd=sd,coef=coef.astype(np.float32),mean_target=y.mean(0),target_rms=np.sqrt(np.mean(y*y,axis=(0,2))))
            if prior:
                previous=dict(np.load(prior,allow_pickle=False))
                chunk={k:np.concatenate((previous[k],v)) for k,v in chunk.items()}
            with partial.with_suffix('.tmp').open('wb') as f:
                np.savez(f,**chunk,features=independent['features'],orth_seed=-1,readout_layer=upstream)
            save_json(dest/'fit_metrics.json',dict(layer=int(layer),n_fit=len(y),**metrics))
            partial.with_suffix('.tmp').replace(partial)
        prior=partial
        metadata.append(read(dest/'fit_metrics.json'))
    tag=f'L{upstream}_HX_sequential_b1'
    final=folder/f'{tag}.npz'
    if not final.exists():
        final.with_suffix('.tmp').write_bytes(prior.read_bytes())
        final.with_suffix('.tmp').replace(final)
    save_json(folder/'sequential_learning_curve.json',metadata)
    stage='sequential'
    spec=folder/f'{stage}_configs.json'
    if not spec.exists():
        prior_spec=read(folder/'heldout_configs.json')
        hashes=dict(prior_spec['map_sha256']);hashes[str(final)]=file_sha(final)
        configs=[config(f'{tag}__a{x:g}','adaptive',upstream,tag,x,'sequential') for x in (1,4)]
        configs.append(config(f'{base.stem}__a1','adaptive',upstream,base.stem,1.,'independent'))
        save_json(spec,dict(model=model,stage=stage,frozen=True,map_sha256=hashes,configs=configs,
                           reuse_calibration_methods=['native',f'{base.stem}__a4'],
                           calibration_scored_sha256=file_sha(ROOT/'evaluation'/model/'calibration'/'scored.jsonl'),
                           fit_strength=1,protocol='Fit-only layerwise remaining correction; calibration-only sensitivity analysis'))
    dest=ROOT/'evaluation'/model/stage
    parallel(model,stage,'eval.py',dest,['--stage',stage,'--configs',str(spec)])
    semantic(model,stage)
    if not (dest/'metrics.csv').exists():run('analysis.py','--model',model,'--stage',stage,'--action','analyze')
    log(f'{model} sequential fitting and calibration comparison complete')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--action',choices=('fit','capture'),default='fit')
    p.add_argument('--gpu')
    p.add_argument('--shard',type=int)
    p.add_argument('--nshards',type=int)
    p.add_argument('--target-layer',type=int)
    p.add_argument('--prior')
    a=p.parse_args()
    capture(a) if a.action=='capture' else fit(a)
