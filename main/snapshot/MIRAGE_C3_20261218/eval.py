import argparse
import os
import json
import time

p=argparse.ArgumentParser()
p.add_argument('--model',required=True)
p.add_argument('--gpu',required=True)
p.add_argument('--shard',type=int,required=True)
p.add_argument('--nshards',type=int,required=True)
p.add_argument('--stage',choices=('pilot','calibration','strength_scan','sequential','heldout','ablation','heldout_ablation','natural','uncertainty','nonblack'),required=True)
p.add_argument('--configs',required=True)
p.add_argument('--max-batch',type=int,default=128)
p.add_argument('--token-budget',type=int,default=48000)
args=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                  MIRAGE_MATTR_ALLOCATOR_BYTES='76000000000',HF_HUB_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
from pathlib import Path
from assets import ROOT, save_json, file_sha, read_jsonl
from engine import load_engine,plan_batches,native_rows,peaks
from intervene import Correction


def save_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    configfile=Path(args.configs)
    spec=json.loads(configfile.read_text())
    assert spec['model']==args.model
    assert spec['stage']==args.stage
    configs=spec['configs']
    assert len({c['name'] for c in configs})==len(configs)
    test_stages=('heldout','heldout_ablation','natural','uncertainty','nonblack')
    if args.stage in test_stages or args.stage in ('strength_scan','sequential'):
        assert spec['frozen'] is True and spec['map_sha256']
        for path,expected in spec['map_sha256'].items():
            assert file_sha(path)==expected
    split='heldout' if args.stage in test_stages else 'calibration'
    rows=json.loads((ROOT/'inputs'/f'{split}.json').read_text())
    if 'pilot_ids' in spec:
        ids=set(spec['pilot_ids'])
        rows=[r for r in rows if r['question_id'] in ids]
        assert len(rows)==len(ids)
    engine,m=load_engine(args.model)
    correction=Correction(engine,args.model)
    gold={r['question_id']:r['answer'] for r in read_jsonl(m['cfg']['gold_manifest'])}
    views=('T','O','S')
    out=ROOT/'evaluation'/args.model/args.stage/f'shard_{args.shard}_of_{args.nshards}'
    out.mkdir(parents=True,exist_ok=True)
    cap=m['cfg']['decoder']['max_new_tokens']
    t0=time.time()
    batch_stats=[]
    def run_batch(batch,view,config):
        # Inference only receives question + one native view image. Gold and evaluation
        # labels are added after forward and never passed to encoding or hooks.
        prompt=spec.get('prompt_override',m['cfg']['prompts']['R' if config['kind']=='audit' else 'M'])
        try:
            torch.cuda.synchronize()
            st=time.perf_counter()
            inputs=native_rows(batch,view)
            if args.stage=='nonblack' and view in ('T','S'):
                for r,source in zip(inputs,batch,strict=True):
                    r['image_path']=str(ROOT.parent/'MIRAGE_ACL_v29_full2000'/'s1_nonblack'/'imgs'/
                                        f'{view}_meanfill'/f"{source['question_id']}.png")
                    assert Path(r['image_path']).is_file()
            enc=engine.encode(inputs,prompt,'image')
            torch.cuda.synchronize()
            pre_ms=(time.perf_counter()-st)*1000
            image_tokens=((enc['input_ids']==engine.image_token_id)&enc['attention_mask'].bool()).sum(1).cpu().tolist()
            output=correction.generate(enc,config,cap)
            for i,(r,source) in enumerate(zip(output,batch,strict=True)):
                r.pop('input_ids')
                r.update(model_key=args.model,question_id=source['question_id'],image_id=source['image_id'],
                         condition=view,view=view,condition_name=config['name'],question=source['question'],
                         property=source['property'],gold=gold[source['question_id']],
                         preprocessing_batch_ms=pre_ms,vision_tokens=image_tokens[i])
            return output
        except torch.OutOfMemoryError:
            if len(batch)<2:raise
            print('OOM split',config['name'],view,len(batch),flush=True)
        torch.cuda.empty_cache()
        mid=len(batch)//2
        return run_batch(batch[:mid],view,config)+run_batch(batch[mid:],view,config)
    try:
        if args.stage in ('strength_scan','sequential','ablation','heldout_ablation','natural','uncertainty','nonblack'):
            # Validate each newly deployed intervention on a tiny batch before
            # committing any full-stage outputs. Failed assertions stop the shard.
            receipt=out/'preflight.json'
            if not receipt.exists():
                examples=sorted(rows,key=lambda r:r['estimated_image_tokens'])[:2]
                native=dict(name='native_preflight',kind='native',layer=correction.layers[0],tag='native',**{'lambda':0.})
                base=run_batch(examples,'T',native)
                checks=[]
                for cfg in configs:
                    actual=run_batch(examples,'T',{**cfg,'verify_untouched':True})
                    assert len(actual)==2
                    assert all(r['prefill_calls']==r['vision_calls']==r['vision_encoder_calls']==1 for r in actual)
                    assert all(np.isfinite(r['z']) and np.isfinite(r['correction_norm']) for r in actual)
                    if cfg['kind'] in ('adaptive','scalar','fixed_norm'):
                        assert all(r['n_write_layers']>0 for r in actual) if cfg['lambda'] else True
                    checks.append(dict(config=cfg['name'],n=2,z=[r['z'] for r in actual],norm=[r['correction_norm'] for r in actual]))
                adaptive=next((c for c in configs if c['kind']=='adaptive'),None)
                if adaptive:
                    zero=run_batch(examples,'T',{**adaptive,'lambda':0.,'verify_untouched':True})
                    assert all(a['output_token_ids']==b['output_token_ids'] and np.isclose(a['z'],b['z'],atol=1e-6,rtol=1e-6)
                               for a,b in zip(base,zero,strict=True))
                save_json(receipt,dict(config_sha256=file_sha(configfile),passed=True,checks=checks,lambda_zero_exact=bool(adaptive)))
            else:
                assert json.loads(receipt.read_text())['config_sha256']==file_sha(configfile)
        if args.stage=='pilot':
            # Verify lambda=0 against the same unmodified native execution.
            native=next(c for c in configs if c['kind']=='native')
            primary=next(c for c in configs if c['kind']=='adaptive')
            examples=sorted(rows,key=lambda r:r['estimated_image_tokens'])[:4]
            base=run_batch(examples,'T',native)
            zero=run_batch(examples,'T',{**primary,'lambda':0.,'verify_untouched':True})
            assert all(a['output_token_ids']==b['output_token_ids'] and a['response']==b['response']
                       and np.isclose(a['z'],b['z'],atol=1e-6,rtol=1e-6) for a,b in zip(base,zero,strict=True))
            checked=run_batch(examples,'T',{**primary,'verify_untouched':True})
            individually=[run_batch([r],'T',{**primary,'verify_untouched':True})[0] for r in examples]
            comparison=[dict(qid=a['question_id'],tokens_equal=a['output_token_ids']==b['output_token_ids'],
                             answer_equal=a['response']==b['response'],z_diff=a['z']-b['z'])
                        for a,b in zip(checked,individually,strict=True)]
            save_json(out/'smoke.json',dict(lambda_zero_exact=True,per_sample_vs_batch=comparison,
                                           single_pass=True,vision_calls=1,decoder_prefill_calls=1,
                                           dtype='bf16',untouched_tokens_and_heads_asserted=True))
            print('smoke',comparison,flush=True)
        tune_path=out/'batch_tuning.json'
        max_batch,token_budget=args.max_batch,args.token_budget
        if args.stage=='calibration' and not tune_path.exists():
            # On development images only, try increasing real generation
            # batches. Reject candidates that had to be split or exceed the
            # device cap. Keep the largest completed candidate and its token
            # budget for this shard.
            native=next(c for c in configs if c['kind']=='native')
            representative=sorted(rows,key=lambda r:r['estimated_image_tokens'])[args.shard::args.nshards]
            tried=[]
            for size in (64,96,128,192,256):
                if len(representative)<size:break
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t=time.monotonic()
                gen=run_batch(representative[:size],'T',native)
                stable=all(r['batch_size']==size for r in gen)
                peak=peaks()
                tried.append(dict(batch=size,stable=stable,seconds=time.monotonic()-t,**peak))
                if stable and peak['cuda_peak_reserved_bytes']<70_000_000_000:
                    max_batch=size
                    estimated=representative[size-1]['estimated_image_tokens']
                    token_budget=max(args.token_budget,size*((estimated//4 if args.model=='qwen3vl' else 256)+90))
                else:break
            save_json(tune_path,dict(max_batch=max_batch,token_budget=token_budget,attempts=tried))
        if (args.stage in test_stages or args.stage in ('strength_scan','sequential')) and not tune_path.exists():
            sources=sorted((ROOT/'evaluation'/args.model/'calibration').glob('shard_*/batch_tuning.json'))
            if sources:
                settings=[json.loads(p.read_text()) for p in sources]
                save_json(tune_path,dict(max_batch=min(r['max_batch'] for r in settings),
                                         token_budget=min(r['token_budget'] for r in settings),
                                         source='frozen calibration batch search',
                                         calibration_sources=[str(p) for p in sources]))
        if tune_path.exists():
            tuned=json.loads(tune_path.read_text())
            max_batch,token_budget=tuned['max_batch'],tuned['token_budget']
        batches=plan_batches(rows,args.model,max_batch,token_budget,args.shard,args.nshards)
        for cfg in configs:
            for view in views:
                for i,batch in enumerate(batches):
                    path=out/cfg['name']/view/f'{i:04d}.jsonl'
                    if not path.exists():
                        start=time.monotonic()
                        generated=run_batch(batch,view,cfg)
                        save_jsonl(path,generated)
                        batch_stats.append(dict(config=cfg['name'],view=view,n=len(batch),seconds=time.monotonic()-start))
                    if i%20==0 or i+1==len(batches):
                        print(args.model,args.stage,args.shard,cfg['name'],view,i+1,'/',len(batches),peaks(),flush=True)
        save_json(out/'done.json',dict(stage=args.stage,model=args.model,gpu=args.gpu,
                                      qids=sorted(r['question_id'] for batch in batches for r in batch),
                                      config_sha256=file_sha(configfile),config_names=[c['name'] for c in configs],
                                      frozen_vlm_parameters=sum(p.numel() for p in engine.model.parameters()),
                                      trainable_vlm_parameters=sum(p.numel() for p in engine.model.parameters() if p.requires_grad),
                                      seconds=time.time()-t0,batches=batch_stats,**peaks()))
    finally:
        engine.close()


if __name__=='__main__':
    main()
