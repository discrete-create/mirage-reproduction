from pathlib import Path
import sys, json
sys.path[:]=[s for s in sys.path if Path(s).resolve()!=Path.cwd()]
base=Path('@ROOT@')
sys.path.insert(0,str(base/'experiments/intersection_circuit_validation/scripts'))
import core_judge as j
j.ROOT=Path.cwd()
import tc_judge_helper as tc
from unittest.mock import patch
sys.path.insert(0,str(base/'MIRAGE_ACL_v27_causal/scripts'))
from run_exp4_6_gaps import device_peaks
from collections import Counter
for m in ('qwen3vl','gemma3_4b'):
    root=Path('per_sample_results/core')/m
    target=root/'scene'
    out=target/'scored.jsonl'
    prev=target/'initial_labels.jsonl'
    if not prev.exists():prev.hardlink_to(out)
    rows=j.read_jsonl(prev)
    sham=[r for r in rows if r['condition_name'].startswith('S')]
    assert Counter(r['condition_name'] for r in sham)=={'S':2000,'S_graynoise':2000,'S_meanfill':2000}
    for r in sham:r['condition']='S'
    with device_peaks([0,1,2,3],target/'sham_peak.json'):
        with patch.object(tc,'run_torchcast',lambda a,b,gpus='0':j.run_cached(a,b,gpus,m)):
            tc.score_rows_with_torchcast(sham,root/'judging_batches'/'sham',gpus='0,1,2,3')
    reference={r['question_id']:r for r in j.read_jsonl(root/'matched/scored.jsonl') if r['condition_name']=='S'}
    assert all(r['semantic_behavior']==reference[r['question_id']]['semantic_behavior'] and r['response']==reference[r['question_id']]['response'] for r in sham if r['condition_name']=='S')
    tmp=target/'corrected.tmp'
    j.write_jsonl(tmp,rows)
    tmp.replace(out)
    receipt=j.read_json(target/'score_receipt.json')
    receipt.update(sha256=j.sha256_file(out),sham_cache=str(root/'judging_batches/sham/cache_receipt.json'))
    j.write_json(target/'score_receipt.json',receipt)
    print(m,'verified',len(sham),flush=True)
