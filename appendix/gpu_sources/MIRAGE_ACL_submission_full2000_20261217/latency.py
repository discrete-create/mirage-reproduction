import argparse
import csv
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'MIRAGE_ACL_supp_v26_W2W3/scripts'))
from run_w3_latency_matched import (SAMPLE_PATH, SHAM_REQUESTS, EarlyExitAbstain,
                                    encode_pil_single, get_first_token_ids, load_frozen_manifest,
                                    load_model_stack, read_jsonl)
from PIL import Image


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--gpu',required=True)
    ap.add_argument('--budget',required=True,type=int)
    ap.add_argument('--n-items',type=int,default=200)
    ap.add_argument('--repeats',type=int,default=1)
    args=ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    os.environ['MIRAGE_MATTR_ALLOCATOR_BYTES']='80000000000'
    tau={}
    with (OUT/'gate_thresholds.csv').open() as f:
        for row in csv.DictReader(f):
            if row['model']==args.model and float(row['budget_pct'])==args.budget:
                tau[row['method']]=float(row['threshold'])
    methods=('native_orig','s_LR','s_MD','logit_margin')
    assert all(m in tau for m in methods[1:])
    manifest=load_frozen_manifest(args.model)
    cfg=manifest['cfg']
    qids=sorted(cfg['holdout_qids'])
    sample=json.loads(SAMPLE_PATH.read_text())['question_ids'] if SAMPLE_PATH.exists() else []
    chosen=[str(q) for q in sample if str(q) in set(qids)]
    chosen=(chosen if len(chosen)>=args.n_items else qids)[:args.n_items]
    warm=[q for q in reversed(qids) if q not in chosen][:10]
    request={r['question_id']:r for r in read_jsonl(SHAM_REQUESTS) if r['question_id'] in set(chosen+warm)}
    views=('O','S','T')
    paths={request[q]['paths'][v] for q in chosen+warm for v in views}
    images={}
    for p in paths:
        with Image.open(p) as im:
            images[p]=im.convert('RGB')
    _,_,adapter,_=load_model_stack(args.model)
    engine=adapter.OneVisionAdapter.from_pretrained(cfg['model'],'cuda:0',torch.bfloat16,cfg['decoder']['attention_backend'])
    if args.model=='qwen3vl':
        from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear
        patch_qwen_conv3d_to_linear(engine.model)
    with np.load(manifest['probe_npz']) as probe:
        mu,scale,w=[torch.as_tensor(probe[k].astype(np.float32),device='cuda') for k in ('mean','scale','weights')]
        bias=float(probe['bias'].reshape(()))
    cache=torch.load(OUT.parent/'MIRAGE_ACL_supp_v25_P0/scripts/p0_dmd_cache.pt',map_location='cpu',weights_only=False)[args.model]
    md=cache['d_md_main'].to(device='cuda',dtype=torch.float32)
    layers={'s_LR':manifest['decoder_layer'],'s_MD':cache['main_layer']}
    none_ids=get_first_token_ids(engine.tokenizer,['None',' None'])
    cap=cfg['decoder']['max_new_tokens']
    prompt=cfg['prompts']['M']
    dest=OUT/f'latency_rows_{args.model}_{args.budget}.csv'
    temp=dest.with_suffix('.partial.csv')

    def measure(method,q,v):
        r=request[q]
        did_check=False
        last_layer=False
        score=None
        gate_ms=0.
        def observe_last(*_):
            nonlocal last_layer
            last_layer=True
        def stop_hook(_m,_inputs,out):
            nonlocal did_check,score,gate_ms
            if did_check:
                return
            did_check=True
            t0=time.perf_counter()
            out=out[0] if isinstance(out,(tuple,list)) else out
            h=out[0,-1,:].detach().float()
            if method=='logit_margin':
                val=h[none_ids].max()-h.max()
            else:
                h=torch.nan_to_num(h,posinf=65504.,neginf=-65504.)
                val=((h-mu)/scale)@w+bias if method=='s_LR' else h@md
            score=float(val.item())
            gate_ms=(time.perf_counter()-t0)*1000
            if score>=tau[method]:
                raise EarlyExitAbstain()
        torch.cuda.synchronize()
        start=time.perf_counter()
        encoded=encode_pil_single(engine,r['question'],images[r['paths'][v]],prompt)
        torch.cuda.synchronize()
        preprocessed=time.perf_counter()
        with ExitStack() as stack:
            stack.callback(engine.layers[-1].register_forward_hook(observe_last).remove)
            if method in layers:
                stack.callback(engine.layers[layers[method]].register_forward_hook(stop_hook).remove)
            elif method=='logit_margin':
                stack.callback(engine.lm_head.register_forward_hook(stop_hook).remove)
            try:
                rows,*_=engine.generate(encoded,cap=cap)
                tokens=rows[0]['generated_tokens']
                exited=False
            except EarlyExitAbstain:
                tokens=0
                exited=True
        torch.cuda.synchronize()
        done=time.perf_counter()
        if exited:
            assert last_layer==(method=='logit_margin')
        return dict(question_id=q,image_id=r['source_image_id'],view=v,model=args.model,
                    budget_pct=args.budget,method=method,gpu=args.gpu,score=score,threshold=tau.get(method),
                    early_return=exited,decoder_last_layer_completed=last_layer,generated_tokens=tokens,
                    preprocess_ms=1000*(preprocessed-start),inference_ms=1000*(done-preprocessed),
                    end_to_end_ms=1000*(done-start),gate_hook_ms=gate_ms)

    try:
        with torch.inference_mode():
            print(args.model,args.budget,'warming up',flush=True)
            for q in warm:
                for method in methods:
                    measure(method,q,'T')
            torch.cuda.reset_peak_memory_stats()
            with temp.open('w') as f:
                writer=None
                for repeat in range(args.repeats):
                    for qi,q in enumerate(chosen):
                        for v in views:
                            # Rotate method order across questions to limit warm-cache ordering effects.
                            offset=(qi+repeat)%len(methods)
                            for method in methods[offset:]+methods[:offset]:
                                row=dict(repeat=repeat,**measure(method,q,v))
                                if writer is None:
                                    writer=csv.DictWriter(f,list(row))
                                    writer.writeheader()
                                writer.writerow(row)
                        f.flush()
                        if (qi+1)%20==0:
                            print(args.model,args.budget,qi+1,'questions',flush=True)
            temp.replace(dest)
            usage=subprocess.check_output(['nvidia-smi','-i',args.gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            metadata=dict(model=args.model,budget_pct=args.budget,n_questions=len(chosen),repeats=args.repeats,
                          gpu_name=torch.cuda.get_device_name(),device_peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated(),
                          device_peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(),
                          device_memory_used_mib_at_finish=int(usage.strip()),warmup_ids=warm,question_ids=chosen,
                          allocator_cap_bytes=80000000000,token_cap=cap,first_token_none_ids=none_ids,
                          bias=bias,score_layers=layers,
                          qwen_patch_embed_linear=(args.model=='qwen3vl'))
            dest.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    finally:
        engine.close()


if __name__=='__main__':
    main()
