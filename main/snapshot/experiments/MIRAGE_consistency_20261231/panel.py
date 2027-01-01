from pathlib import Path
import sys, json, os, time
base = Path('@ROOT@')
sys.path.insert(0,str(base/'experiments/intersection_circuit_validation/scripts'))
import core_runner as core
m,gpu,part=sys.argv[1:]
gpu,part=int(gpu),int(part)
core.gpu_setup(gpu)
import torch, numpy as np
from run_exp4_6_gaps import device_peaks
folder=Path.cwd()/'per_sample_results/core'/m/'matched'
folder.mkdir(parents=True,exist_ok=True)
def run():
    roster=core.read_json(core.ROOT/'head_rosters.json')[m]
    man=core.load_frozen_manifest(m)
    cfg=man['cfg']
    req={r['question_id']:r for r in core.read_jsonl(cfg['requests'])}
    sham={r['question_id']:r for r in core.read_jsonl(base/'MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl')}
    for q in cfg['holdout_qids']:
        assert req[q]['paths']['T']==sham[q]['paths']['T'] and req[q]['question']==sham[q]['question']
        req[q]['paths']['S']=sham[q]['paths']['S']
        assert req[q]['paths']['S']
    gold={r['question_id']:r['answer'] for r in core.read_jsonl(cfg['gold_manifest'])}
    hold=sorted(cfg['holdout_qids'])
    assert len(set(hold))==2000
    primary=m in core.PRIMARY
    if not primary:hold.sort(key=lambda q:(int(np.prod(req[q].get('image_grid_thw',[1,20,20]))),q))
    cap=16 if primary else cfg['decoder']['max_new_tokens']
    size={'qwen3vl':48,'gemma3_4b':80,'qwen35_9b':48,'gemma4_12b':32}[m]
    C,H=roster['C'],roster['H_X']
    arms=[('native',[],None,None),('C_rank4',C,'r4',None),('HX_rank4',H,'r4',None),('C_full',C,'full',None),('HX_full',H,'full',None),('union_full',sorted(set(H+roster['H_T'])),'full',None)]
    old=base/'experiments/MIRAGE_v13_reproduction/work/experiments/intersection_circuit_validation/per_sample_results/core'/m
    reference={(r['condition_name'],r['question_id']):r for p in old.glob('E1*/scored.jsonl') for r in core.read_jsonl(p)}
    _,_,adapter,_=core.load_model_stack(m)
    if m=='qwen3vl':
        from verified_checkpoint import bind_qwen_checkpoint
        bind_qwen_checkpoint(adapter,cfg)
    e=adapter.OneVisionAdapter.from_pretrained(cfg['model'],'cuda:0',torch.bfloat16,cfg['decoder']['attention_backend'])
    try:
        if m=='qwen3vl':
            from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear
            patch_qwen_conv3d_to_linear(e.model)
        live=core.Live(m,man,e,roster)
        assert set(H)<=live.axes.keys()
        extra=[]
        if primary:
            for seed in range(5):
                hs=roster['controls'][f'layer_{seed}']['heads']
                extra.extend([(f'random_rank4_{seed}',hs,'r4',live.random_axes),(f'random_full_{seed}',hs,'full',None)])
            for seed,r in roster['disjoint'].items():
                if 'C' in r:extra.append((f'disjoint_{seed}_rank4',r['C'],'r4',None))
        for start in range(part*size,2000,2*size):
            path=folder/f'{start:05d}.jsonl'
            if path.exists():continue
            ids=hold[start:start+size]
            t=time.time()
            result=[]
            def generate(view,arm,hs,kind,override):
                rows,_,logits=live.generate(enc,cap,donor=donor,heads=hs,kind=kind,override=override,capture=not hs)
                for item,conf in zip(rows,logits.float().softmax(-1).amax(-1).tolist()):
                    item['max_probability']=conf
                result.extend(core.records(rows,ids,req,gold,m,'matched',arm,view,hs,kind,'M','X/R' if hs else 'none'))
            with e.image_cache(max_entries=2):
                donor=live.capture(live.encode(req,ids,'X',cfg['prompts']['R']))
                enc=live.encode(req,ids,'T',cfg['prompts']['M'])
                for arm in arms:generate('T',*arm)
                same=all(r['response']==reference[r['condition_name'],r['question_id']]['response'] and r['none_margin']==reference[r['condition_name'],r['question_id']]['none_margin'] for r in result if r['condition_name'] in ('native','C_rank4','C_full'))
                for arm in extra:generate('T',*arm)
                for view in ['O','X','S']:
                    enc=live.encode(req,ids,view,cfg['prompts']['M'])
                    generate(view,view,[],None,None)
            assert len(result)==len(ids)*(len(arms)+len(extra)+3)
            tmp=path.with_suffix('.tmp')
            core.write_jsonl(tmp,result)
            tmp.replace(path)
            print(m,start,len(ids),'matched',same,'elapsed',round(time.time()-t,1),flush=True)
    finally:e.close()
with device_peaks([gpu],folder/f'peak{part}.json'):run()
