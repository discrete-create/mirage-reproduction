import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from assets import ROOT,BASE,read_jsonl,file_sha

sys.path.insert(0,str(BASE/'MIRAGE_ACL_rebuttal_W123'))
import tc_judge_helper

TC=BASE/'torchcast_decision_deploy'
REV='004acea2e23056bc79415cfa69b9f3ea4254e6d0'


def run_local(cases,output,gpus):
    cases,output=Path(cases),Path(output)
    stage=output.parent.parent.name
    model_dir=output.parent.parent.parent
    prior_stages={'pilot':(), 'calibration':('pilot',), 'strength_scan':('pilot','calibration'), 'sequential':('pilot','calibration','strength_scan'), 'heldout':('pilot','calibration'),
                  'ablation':('pilot','calibration'),
                  'heldout_ablation':('pilot','calibration','heldout','ablation'),
                  'natural':('pilot','calibration','heldout'),
                  'uncertainty':('pilot','calibration','heldout','natural'),
                  'nonblack':('pilot','calibration','heldout','natural','uncertainty')}
    requested=list(read_jsonl(cases))
    lookup={r['id']:r for r in requested}
    ready={}
    for earlier in prior_stages.get(stage,()):
        old=model_dir/earlier/'judging'/'DECISIONS.jsonl'
        if not old.is_file():continue
        for row in read_jsonl(old):
            case=lookup.get(row['id'])
            if case and row['_torchcast']['revision']==REV and all(row[k]==v for k,v in case.items()):
                ready[row['id']]=row
    pending=[r for r in requested if r['id'] not in ready]
    print('Torchcast cases',len(requested),'exact cache hits',len(ready),flush=True)
    if pending:
        work=output.parent/'PENDING_CASES.jsonl'
        decision=output.parent/'PENDING_DECISIONS.jsonl'
        with work.open('w') as f:
            for row in pending:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        subprocess.run([str(TC/'.venv/bin/python'),str(ROOT/'torchcast_local.py'),
                        '--input',str(work),'--output',str(decision),'--gpus',gpus,'--overwrite'],
                       cwd=TC,check=True)
        for row in read_jsonl(decision):
            assert row['_torchcast']['revision']==REV
            case=lookup[row['id']]
            assert all(row[k]==v for k,v in case.items())
            ready[row['id']]=row
    assert len(ready)==len(requested)
    temporary=output.with_suffix('.tmp')
    with temporary.open('w') as f:
        for r in requested:f.write(json.dumps(ready[r['id']],ensure_ascii=False)+'\n')
    temporary.replace(output)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--stage',required=True)
    ap.add_argument('--gpus',required=True)
    args=ap.parse_args()
    base=ROOT/'evaluation'/args.model/args.stage
    dest=base/'scored.jsonl'
    if dest.is_file():
        print('reuse',dest)
        return
    folders=sorted(base.glob('shard_*_of_*'))
    assert folders and all((p/'done.json').exists() for p in folders)
    assert len(folders)==int(folders[0].name.rsplit('_',1)[1])
    data=[]
    for d in folders:
        for p in sorted(d.glob('*/*/*.jsonl')):
            data.extend(read_jsonl(p))
    keys=[(r['condition_name'],r['question_id'],r['view']) for r in data]
    assert len(keys)==len(set(keys))
    work=base/'judging'
    print('judging',args.model,args.stage,len(data),'rows',flush=True)
    with patch.object(tc_judge_helper,'run_torchcast',run_local):
        tc_judge_helper.score_rows_with_torchcast(data,work,args.gpus)
    if args.stage in ('strength_scan','sequential'):
        # Reuse the exact already-judged calibration baseline and operating points.
        spec=json.loads((ROOT/'fit'/args.model/f'{args.stage}_configs.json').read_text())
        prior=base.parent/'calibration'/'scored.jsonl'
        assert file_sha(prior)==spec['calibration_scored_sha256']
        reuse=set(spec['reuse_calibration_methods'])
        data.extend(r for r in read_jsonl(prior) if r['condition_name'] in reuse)
        keys=[(r['condition_name'],r['question_id'],r['view']) for r in data]
        assert len(keys)==len(set(keys))
    temp=dest.with_suffix('.tmp')
    with temp.open('w') as f:
        for r in data:
            r.update(judge_model='torchcast-decision-4b-v1.3',judge_revision=REV)
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(dest)


if __name__=='__main__':
    main()
