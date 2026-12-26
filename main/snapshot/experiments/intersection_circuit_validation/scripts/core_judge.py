"""Pinned local Torchcast scoring, reusing exact case hashes from archived decisions."""
from __future__ import annotations
import argparse, os, sys, subprocess, json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parents[1]
TC=BASE/'torchcast_decision_deploy'; REV='004acea2e23056bc79415cfa69b9f3ea4254e6d0'
sys.path[:0]=[str(BASE/'MIRAGE_ACL_main_push_supplements/scripts'),str(BASE/'MIRAGE_ACL_rebuttal_W123')]
from common import read_json,read_jsonl,write_jsonl,write_json,sha256_file


def cache_sources(model):
    paths=[BASE/f'MIRAGE_ACL_supp_v25/E2_random_head_control/judging/{model}/DECISIONS.jsonl',BASE/f'MIRAGE_ACL_v29_full2000/s6_hx_necessity/judging/{model}/DECISIONS.jsonl',BASE/f'MIRAGE_ACL_v26_ARR_revisions/results/exp5_natprompt_deep/judging/{model}/DECISIONS.jsonl',BASE/'MIRAGE_ACL_v28_revisions/expD_hx_necessity/judging/DECISIONS.jsonl',BASE/'MIRAGE_ACL_v27_causal/results/exp4_6_gaps/judging/DECISIONS.jsonl']
    paths+=list((ROOT/'per_sample_results/core'/model).glob('*/judging/DECISIONS.jsonl'))
    paths+=list((ROOT/'per_sample_results/core'/model).glob('judging_batches/*/DECISIONS.jsonl'))
    return [p for p in paths if p.is_file()]


def run_cached(cases,output,gpus,model):
    work=Path(output).parent; needed={r['id']:r for r in read_jsonl(cases)}; decisions={}; sources={}
    for p in cache_sources(model):
        if p==Path(output):continue
        count=0
        for line in p.open():
            row=json.loads(line); cid=row.get('id'); meta=row.get('_torchcast',{})
            if cid in needed and cid not in decisions and meta.get('revision')==REV and row.get('state')==needed[cid]['state'] and row.get('questions')==needed[cid]['questions']:
                decisions[cid]=row;count+=1
        if count:sources[str(p)]=count
    pending=[v for k,v in needed.items() if k not in decisions];write_jsonl(work/'PENDING_CASES.jsonl',pending)
    if pending:
        env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
        env.pop('CUDA_VISIBLE_DEVICES',None)
        memory={int(a):int(b)*1024**2 for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines() for a,b in [line.split(',')]}
        caps={str(g):min(26_000_000_000,80_000_000_000-memory[int(g)]-2_000_000_000) for g in str(gpus).split(',')}
        assert min(caps.values())>=20_000_000_000,caps
        env['INTERSECTION_TORCHCAST_CAPS']=json.dumps(caps)
        p=work/'PENDING_DECISIONS.jsonl'
        cmd=[str(TC/'.venv/bin/python'),'-Bu',str(ROOT/'scripts/torchcast_capped.py'),'--input',str(work/'PENDING_CASES.jsonl'),'--output',str(p),'--gpus',str(gpus),'--overwrite']
        staged=Path('@ROOT@/.optional-cache/mirage_torchcast_decision_004acea2e')
        if (staged/'READY').is_file() and (staged/'READY').read_text().strip()==REV and (staged/'SHA256SUMS').read_bytes()==(TC/'model/SHA256SUMS').read_bytes():
            cmd.extend(['--model',str(staged)])
        subprocess.run(cmd,cwd=ROOT,env=env,check=True)
        for r in read_jsonl(p):
            assert r['_torchcast']['revision']==REV and r['id'] in needed and r['id'] not in decisions
            decisions[r['id']]=r
    assert set(decisions)==set(needed)
    write_jsonl(output,[decisions[k] for k in needed])
    write_json(work/'cache_receipt.json',{'n_cases':len(needed),'new':len(pending),'reused':len(needed)-len(pending),'sources':sources,'revision':REV})
    return output


def main(model,gpus):
    import tc_judge_helper
    from unittest.mock import patch
    root=ROOT/'per_sample_results/core'/model
    combined=[];pending_folders=[]
    for f in sorted(root.glob('*/done.json')):
        d=read_json(f);folder=f.parent;out=folder/'scored.jsonl'
        if (folder/'score_receipt.json').is_file() and out.is_file():
            receipt=read_json(folder/'score_receipt.json');assert receipt['sha256']==sha256_file(out);continue
        raw=[r for p in d['files'] for r in read_jsonl(p)];assert len(raw)==d['n_rows'] and len({(r['question_id'],r['condition_name']) for r in raw})==len(raw)
        pending_folders.append((folder,len(raw)));combined.extend(raw)
    if not combined:return
    batch=hashlib.sha256('|'.join(f.name for f,_ in pending_folders).encode()).hexdigest()[:12]
    work=root/'judging_batches'/batch
    with patch.object(tc_judge_helper,'run_torchcast',lambda a,b,gpus='0':run_cached(a,b,gpus,model)):
        tc_judge_helper.score_rows_with_torchcast(combined,work,gpus=gpus,default_condition='T')
    offset=0
    for folder,n in pending_folders:
        raw=combined[offset:offset+n];offset+=n;out=folder/'scored.jsonl'
        for r in raw:r.update(judge='Torchcast Decision 4B v1.3',judge_revision=REV)
        write_jsonl(out,raw);write_json(folder/'score_receipt.json',{'n_rows':len(raw),'judge_revision':REV,'sha256':sha256_file(out),'judge_cache':str(work/'cache_receipt.json')})
        print(model,folder.name,'judged',len(raw),flush=True)
    assert offset==len(combined)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--gpus',required=True);a=p.parse_args();main(a.model,a.gpus)
