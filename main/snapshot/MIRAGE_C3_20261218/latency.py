import argparse
import os
import json
import time
from contextlib import ExitStack
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--model',required=True)
p.add_argument('--gpu',required=True)
p.add_argument('--shard',type=int,required=True)
p.add_argument('--nshards',type=int,required=True)
p.add_argument('--n-items',type=int,default=200)
args=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                  MIRAGE_MATTR_ALLOCATOR_BYTES='76000000000',HF_HUB_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false')
import torch
import numpy as np
from assets import ROOT,save_json,file_sha
from engine import load_engine,native_rows,peaks
from intervene import Correction


class EarlyGate(Exception):
    pass


@torch.inference_mode()
def hard_gate(engine,correction,enc,method,threshold,cap):
    if method=='existing_s_LR':
        layer=correction.old_lr_layer
    elif method=='existing_s_MD':
        layer=correction.old_md_layer
    else:raise ValueError(method)
    checked=False
    completed_last=False
    first=True
    prefill_gpu=None
    score=None
    start_event=torch.cuda.Event(enable_timing=True)
    finish_event=torch.cuda.Event(enable_timing=True)
    def before(_m,args):
        nonlocal first
        if first:start_event.record()
    def after(_m,args,out):
        nonlocal first,prefill_gpu
        if first:
            finish_event.record()
            first=False
            prefill_gpu=True
    def last(*args):
        nonlocal completed_last
        completed_last=True
    def cut(_m,args,out):
        nonlocal checked,score
        if checked:return
        checked=True
        h=(out[0] if isinstance(out,(tuple,list)) else out)[0,-1].float()
        if method=='existing_s_LR':
            q=correction.old_lr
            value=((h-q['mean'])/q['scale'])@q['weights']+q['bias'].reshape(())
        else:value=h@correction.old_md
        score=float(value.item())
        if score>=threshold:raise EarlyGate()
    start=time.perf_counter()
    with ExitStack() as stack:
        stack.callback(engine.model.register_forward_pre_hook(before).remove)
        stack.callback(engine.model.register_forward_hook(after).remove)
        stack.callback(engine.layers[layer].register_forward_hook(cut).remove)
        stack.callback(engine.layers[-1].register_forward_hook(last).remove)
        try:
            out,*_=engine.generate(enc,cap=cap)
            tokens=out[0]['generated_tokens']
            rejected=False
        except EarlyGate:
            finish_event.record()
            tokens=0
            rejected=True
    torch.cuda.synchronize()
    assert checked
    if rejected:assert not completed_last
    return dict(generated_tokens=tokens,early_return=rejected,decoder_last_layer_completed=completed_last,
                gate_score=score,prefill_gpu_batch_ms=start_event.elapsed_time(finish_event),
                inference_batch_ms=1000*(time.perf_counter()-start))


def main():
    fit=ROOT/'fit'/args.model
    frozen=json.loads((fit/'heldout_configs.json').read_text())
    assert frozen['frozen']
    for path,expected in frozen['map_sha256'].items():assert file_sha(path)==expected
    c3_names={s['chosen'] for s in frozen['selection'] if s['family']=='C3'}
    configs=[c for c in frozen['configs'] if c['name']=='native' or c['name'] in c3_names]
    gate_configs=[g for g in json.loads((fit/'gate_thresholds.json').read_text()) if g['score'] in ('existing_s_LR','existing_s_MD')]
    rows=json.loads((ROOT/'inputs'/'heldout.json').read_text())
    rng=np.random.default_rng(20261218)
    idx=rng.choice(len(rows),size=args.n_items,replace=False)
    chosen=[rows[i] for i in idx][args.shard::args.nshards]
    cal=json.loads((ROOT/'inputs'/'calibration.json').read_text())
    engine,m=load_engine(args.model)
    correction=Correction(engine,args.model)
    cap=m['cfg']['decoder']['max_new_tokens']
    dest=ROOT/'latency'/args.model/f'shard_{args.shard}_of_{args.nshards}'
    dest.mkdir(parents=True,exist_ok=True)
    output=dest/'items.jsonl'
    methods=[dict(method=c['name'],type='model',config=c) for c in configs]+[
        dict(method=c['name'],type='gate',config=c) for c in gate_configs]
    @torch.inference_mode()
    def call(row,view,method):
        c=method['config']
        torch.cuda.synchronize()
        t=time.perf_counter()
        enc=engine.encode(native_rows([row],view),m['cfg']['prompts']['M'],'image')
        torch.cuda.synchronize()
        preprocessing_ms=(time.perf_counter()-t)*1000
        if method['type']=='model':
            result=correction.generate(enc,c,cap)[0]
            fields=dict(generated_tokens=result['generated_tokens'],early_return=False,decoder_last_layer_completed=True,
                        prefill_gpu_batch_ms=result['prefill_gpu_batch_ms'],inference_batch_ms=result['inference_batch_ms'])
        else:
            fields=hard_gate(engine,correction,enc,c['score'],c['threshold'],cap)
        return dict(question_id=row['question_id'],image_id=row['image_id'],view=view,method=method['method'],
                    method_type=method['type'],gpu=args.gpu,batch_size=1,preprocessing_ms=preprocessing_ms,
                    end_to_end_ms=preprocessing_ms+fields['inference_batch_ms'],**fields)
    try:
        for r in cal[:5]:
            for method in methods:call(r,'T',method)
        torch.cuda.reset_peak_memory_stats()
        with output.with_suffix('.tmp').open('w') as f:
            for i,r in enumerate(chosen):
                for view in ('T','O','S'):
                    rotated=methods[i%len(methods):]+methods[:i%len(methods)]
                    for method in rotated:
                        f.write(json.dumps(call(r,view,method),allow_nan=False)+'\n')
                f.flush()
                if i%10==0:print(args.model,'latency',args.shard,i+1,'/',len(chosen),flush=True)
        output.with_suffix('.tmp').replace(output)
        save_json(dest/'done.json',dict(gpu=args.gpu,n_questions=len(chosen),question_ids=[r['question_id'] for r in chosen],
                                       warmup='five calibration T queries per method',sample_seed=20261218,
                                       methods=[m['method'] for m in methods],**peaks()))
    finally:
        engine.close()


if __name__=='__main__':main()
