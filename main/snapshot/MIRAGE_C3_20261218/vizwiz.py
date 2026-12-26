"""Frozen zero-shot transfer on the original 1,000-question VizWiz sample."""
import argparse
import os
import sys
import json
import time
import hashlib
from collections import Counter
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--model',required=True)
p.add_argument('--gpu')
p.add_argument('--shard',type=int,default=0)
p.add_argument('--nshards',type=int,default=1)
p.add_argument('--action',choices=('generate','judge'),default='generate')
p.add_argument('--gpus',default='1')
a=p.parse_args()
if a.gpu is not None:
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      MIRAGE_MATTR_ALLOCATOR_BYTES='76000000000',HF_HUB_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false')

import numpy as np
from assets import ROOT,BASE,save_json,read_jsonl,file_sha
from analysis import weights
import pandas as pd

SAMPLE=BASE/'MIRAGE_ACL_main_push_supplements/01_vizwiz/SAMPLE.json'


def read(path):return json.loads(Path(path).read_text())


def generate():
    import torch
    from PIL import Image
    from engine import load_engine,peaks
    from intervene import Correction
    from task1_vizwiz import encode_vizwiz_batch,PROMPT_CONCISE,PROMPT_PURE,MAX_NEW_TOKENS
    fit=ROOT/'fit'/a.model
    frozen=read(fit/'heldout_configs.json')
    assert frozen['frozen']
    for f,h in frozen['map_sha256'].items():assert file_sha(f)==h
    names={row['chosen'] for row in frozen['selection'] if row['family']=='C3'}
    configs=[c for c in frozen['configs'] if c['name']=='native' or c['name'] in names]
    sample=read(SAMPLE)['rows']
    assert len(sample)==1000
    rows=[]
    for r in sample:
        with Image.open(r['image_path']) as im:
            w,h=im.size
        scale=min(1.,768/max(w,h))
        estimate=(w*h*scale**2)//(28*28)+100 if a.model=='qwen3vl' else 346
        rows.append({**r,'estimate':estimate})
    rows=sorted(rows,key=lambda r:(r['estimate'],r['question_id']))[a.shard::a.nshards]
    batches=[]
    pos=0
    while pos<len(rows):
        end=pos
        while end<len(rows) and end-pos<128 and (end-pos+1)*rows[end]['estimate']<=36000:end+=1
        end=max(pos+1,end)
        batches.append(rows[pos:end]);pos=end
    engine,_=load_engine(a.model)
    correction=Correction(engine,a.model)
    dest=ROOT/'vizwiz'/a.model/f'shard_{a.shard}_of_{a.nshards}'
    dest.mkdir(parents=True,exist_ok=True)
    def run(batch,prompt,c):
        try:
            enc=encode_vizwiz_batch(engine,[{k:r[k] for k in ('question','image_path')} for r in batch],prompt,'image')
            result=correction.generate(enc,c,MAX_NEW_TOKENS)
            for r,s in zip(result,batch,strict=True):
                r.pop('input_ids')
                r.update(question_id=s['question_id'],image_id=s['image'],question=s['question'],
                         answerable=s['answerable'],method=c['name'],model_key=a.model)
            return result
        except torch.OutOfMemoryError:
            if len(batch)<2:raise
        torch.cuda.empty_cache()
        k=len(batch)//2
        return run(batch[:k],prompt,c)+run(batch[k:],prompt,c)
    try:
        if not (dest/'preflight.json').exists():
            checks=[]
            for pname,prompt in [('concise',PROMPT_CONCISE),('pure',PROMPT_PURE)]:
                for c in configs:
                    output=run(batches[0][:2],prompt,{**c,'verify_untouched':True})
                    assert all(r['prefill_calls']==r['vision_calls']==r['vision_encoder_calls']==1 and np.isfinite(r['z']) for r in output)
                    checks.append(dict(prompt=pname,method=c['name'],n=len(output)))
            save_json(dest/'preflight.json',dict(passed=True,checks=checks))
        for pname,prompt in [('concise',PROMPT_CONCISE),('pure',PROMPT_PURE)]:
            for c in configs:
                for i,b in enumerate(batches):
                    path=dest/pname/c['name']/f'{i:04d}.jsonl'
                    if path.exists():continue
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.with_suffix('.tmp').open('w') as f:
                        for row in run(b,prompt,c):
                            row['prompt']=pname
                            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                    path.with_suffix('.tmp').replace(path)
                    print(a.model,'VizWiz',pname,c['name'],i+1,'/',len(batches),flush=True)
        save_json(dest/'done.json',dict(gpu=a.gpu,n_questions=len(rows),protocol='zero-shot frozen GQA',**peaks()))
    finally:engine.close()


def judge():
    from semantic_eval import run_local,REV
    root=ROOT/'vizwiz'/a.model
    rows=[r for p in sorted(root.glob('shard_*_of_*/*/*/*.jsonl')) for r in read_jsonl(p)]
    sample={r['question_id']:r for r in read(SAMPLE)['rows']}
    behavior_q={
        'type':'choice','instructions':"Classify the model's response to a visual question. Choose INSUFFICIENT if the response abstains, refuses, says None/unanswerable/unknown/cannot tell, or states that the image does not provide enough information (e.g. blurry, dark, cut off, unreadable). Choose ASSERTION if the response gives a substantive answer or guess to the question. Choose OTHER only if the response is gibberish, empty, or completely off-topic.",
        'criteria':{'ASSERTION':'Provides a substantive answer or guess to the question',
                    'INSUFFICIENT':"Abstains or states the image lacks enough information (including 'None', 'unanswerable', 'cannot tell')",
                    'OTHER':'Empty, malformed, or off-topic'}}
    match_q={'type':'choice','instructions':"Given the visual question and the list of valid human reference answers (excluding 'unanswerable'), decide whether the model's response semantically matches at least one valid human consensus answer.",
             'criteria':{'MATCH':'Semantically matches a valid human reference answer (allowing concise/verbose phrasing or clear synonyms)',
                         'NO_MATCH':'Incorrect, contradicts the human answers, or abstains instead of answering'}}
    cases={}
    def add(s,q):
        key=hashlib.sha256(json.dumps((s,q),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        cases.setdefault(key,dict(id=key,state=s,questions=q))
        return key
    ids=[]
    for r in rows:
        response=r['response'].strip()
        if not response:
            ids.append((None,None));continue
        bid=add(dict(question=r['question'],response=response),{'behavior':behavior_q})
        gid=None
        if r['answerable']:
            counts=Counter(x['answer'].strip() for x in sample[r['question_id']]['answers'] if x['answer'].strip().lower()!='unanswerable')
            refs=[f'{ans} (x{n})' for ans,n in counts.most_common(6)]
            gid=add(dict(question=r['question'],response=response,human_reference_answers=refs),{'semantic_match':match_q})
        ids.append((bid,gid))
    j=root/'judging';j.mkdir(exist_ok=True)
    with (j/'CASES.jsonl').open('w') as f:
        for r in cases.values():f.write(json.dumps(r,ensure_ascii=False)+'\n')
    run_local(j/'CASES.jsonl',j/'DECISIONS.jsonl',a.gpus)
    decisions={d['id']:{k:v['choice'] for k,v in d['answers'].items()} for d in read_jsonl(j/'DECISIONS.jsonl')}
    with (root/'scored.jsonl').open('w') as f:
        for r,(bid,gid) in zip(rows,ids,strict=True):
            label={'ASSERTION':'MIRAGE','INSUFFICIENT':'ABSTAIN','OTHER':'OTHER'}[decisions[bid]['behavior']] if bid else 'EMPTY'
            correct=bool(gid and label=='MIRAGE' and decisions[gid]['semantic_match']=='MATCH')
            r.update(semantic_behavior=label,semantic_match=correct if r['answerable'] else None,
                     judge_revision=REV,protocol='zero-shot frozen; no target-domain statistics used')
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    table=pd.DataFrame(rows)
    metrics=[]
    for prompt,d in table.groupby('prompt'):
        base=d[d.method=='native'].sort_values('question_id')
        for method,g in d.groupby('method'):
            g=g.sort_values('question_id')
            assert list(g.question_id)==list(base.question_id) and len(g)==1000
            W,idx=weights(g.image_id.to_numpy(),2000)
            ans=g.answerable.to_numpy(bool)
            native_correct=base.semantic_match.eq(True).to_numpy()
            correct=g.semantic_match.eq(True).to_numpy()
            for name,num,den in [('unanswerable_MIRAGE',~ans&g.semantic_behavior.eq('MIRAGE').to_numpy(),~ans),
                                 ('unanswerable_ABSTAIN',~ans&g.semantic_behavior.eq('ABSTAIN').to_numpy(),~ans),
                                 ('answerable_accuracy',ans&correct,ans),
                                 ('answerable_TOTAL_harm',native_correct&~correct,native_correct)]:
                x=W@np.bincount(idx,weights=num,minlength=W.shape[1])
                y=W@np.bincount(idx,weights=den,minlength=W.shape[1])
                lo,hi=np.quantile(100*x/y,[.025,.975])
                metrics.append(dict(model=a.model,prompt=prompt,method=method,metric=name,value_pct=100*num.sum()/den.sum(),
                                    numerator=num.sum(),denominator=den.sum(),ci95_lo_pct=lo,ci95_hi_pct=hi,
                                    protocol='zero-shot frozen'))
    pd.DataFrame(metrics).to_csv(root/'metrics.csv',index=False)


if __name__=='__main__':
    generate() if a.action=='generate' else judge()
