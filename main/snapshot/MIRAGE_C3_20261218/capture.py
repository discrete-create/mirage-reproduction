import argparse
import os
import json
import time
from pathlib import Path

# Device selection precedes any Torch import.
p=argparse.ArgumentParser()
p.add_argument('--model',choices=('qwen3vl','gemma3_4b'),required=True)
p.add_argument('--gpu',required=True)
p.add_argument('--shard',type=int,required=True)
p.add_argument('--nshards',type=int,required=True)
p.add_argument('--max-batch',type=int,default=128)
p.add_argument('--token-budget',type=int,default=48000)
p.add_argument('--conditions',nargs='+',default=['T','O','S','T_blur','O_blur'])
p.add_argument('--splits',nargs='+',default=['fit','calibration'])
p.add_argument('--tag',default='')
args=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                  MIRAGE_MATTR_ALLOCATOR_BYTES='80000000000',HF_HUB_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
from assets import ROOT,save_json
from engine import load_engine,PrefillCapture,plan_batches, native_rows,peaks


def save_npz(path,result):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,**result)
    tmp.replace(path)


def main():
    engine,m=load_engine(args.model)
    capture=PrefillCapture(engine,args.model)
    dest=ROOT/'capture'/args.model/f'shard_{args.shard}_of_{args.nshards}'
    t0=time.time()
    stats=[]
    def run_batch(batch,condition):
        is_audit=condition.endswith('AUDIT')
        prompt=m['cfg']['prompts']['R' if is_audit else 'M']
        mode='text' if condition=='X_AUDIT' else 'image'
        try:
            enc=engine.encode(native_rows(batch,condition,development=True),prompt,mode)
            result=capture.run(enc,condition in ('T','O','S'))
            result['qids']=np.array([r['question_id'] for r in batch])
            return result
        except torch.OutOfMemoryError:
            if len(batch)<2:raise
            print('OOM; retry half batches',condition,len(batch),flush=True)
        torch.cuda.empty_cache()
        mid=len(batch)//2
        a,b=run_batch(batch[:mid],condition),run_batch(batch[mid:],condition)
        return {k:np.concatenate([a[k],b[k]],axis=0) for k in a}
    try:
        if args.tag:
            smoke_path=dest/f'preflight_{args.tag}.json'
            if not smoke_path.exists():
                rows=json.loads((ROOT/'inputs'/'fit.json').read_text())[:2]
                checked=[]
                for condition in args.conditions:
                    result=run_batch(rows,condition)
                    assert len(result['qids'])==2
                    assert all(np.isfinite(result[k]).all() for k in result if k!='qids')
                    assert (result['vision_tokens']==0).all() if condition=='X_AUDIT' else (result['vision_tokens']>0).all()
                    checked.append(dict(condition=condition,vision_tokens=result['vision_tokens'].tolist(),shape=list(result['c'].shape)))
                save_json(smoke_path,dict(passed=True,checks=checked))
        for split in args.splits:
            assert split in ('fit','calibration')
            rows=json.loads((ROOT/'inputs'/f'{split}.json').read_text())
            batches=plan_batches(rows,args.model,args.max_batch,args.token_budget,args.shard,args.nshards)
            for condition in args.conditions:
                # Images built in parallel with native forwards.
                if condition.endswith('_blur'):
                    while not (ROOT/'images'/'done.json').exists():
                        time.sleep(5)
                for i,batch in enumerate(batches):
                    path=dest/split/condition/f'{i:04d}.npz'
                    if not path.exists():
                        t=time.monotonic()
                        result=run_batch(batch,condition)
                        assert len(result['qids'])==len(batch)
                        assert all(np.isfinite(result[k]).all() for k in result if k!='qids')
                        save_npz(path,result)
                        stats.append(dict(split=split,condition=condition,batch=i,n=len(batch),
                                          max_input_tokens=int(result['input_tokens'].max()),
                                          seconds=time.monotonic()-t))
                    if i%10==0 or i+1==len(batches):
                        print(args.model,args.shard,split,condition,i+1,'/',len(batches),len(batch),peaks(),flush=True)
            suffix=f'_{args.tag}' if args.tag else ''
            save_json(dest/split/f'done{suffix}.json',{'qids':sorted(q['question_id'] for batch in batches for q in batch),
                                             'conditions':args.conditions})
        save_json(dest/f'runtime{suffix}.json',dict(model=args.model,gpu=args.gpu,shard=args.shard,seconds=time.time()-t0,
                                          batches=stats,**peaks()))
    finally:
        engine.close()


if __name__=='__main__':
    main()
