from pathlib import Path
import sys
sys.path[:]=[s for s in sys.path if Path(s).resolve()!=Path.cwd()]
base=Path('@ROOT@')
sys.path.insert(0,str(base/'experiments/intersection_circuit_validation/scripts'))
import core_judge as j
j.ROOT=Path.cwd()
cache=j.cache_sources
def sources(m):
    files=cache(m)
    orig=base/'experiments/MIRAGE_v13_reproduction'
    files.extend((orig/'work/experiments/intersection_circuit_validation/per_sample_results/core'/m).glob('judging_batches/*/DECISIONS.jsonl'))
    files.extend((orig/'extra/s5_bg_semantic/judging').glob(f'**/{m}/**/DECISIONS.jsonl'))
    for rel in ['MIRAGE_v13_blackbox_replacement_mediation','MIRAGE_latex_black_rescue']:
        files.extend((base/'experiments'/rel/'judging').glob(f'**/{m}/**/DECISIONS.jsonl'))
    for p in (base/'MIRAGE_exp/formal').glob(f'mattr_{m}_*mainline*/results'):
        files.extend((p/'Native').glob('**/DECISIONS.jsonl'))
    return files
j.cache_sources=sources
m,stage,gpus=sys.argv[1:]
folder=j.ROOT/'per_sample_results/core'/m/stage
paths=sorted(folder.glob('[0-9]*.jsonl'))
assert len(paths) in (25,42,63)
ids=set()
n=0
for p in paths:
    for row in j.read_jsonl(p):
        key=row['condition_name'],row['question_id']
        assert key not in ids
        ids.add(key)
        n+=1
assert n==2000*(28 if stage=='scene' else 22 if m in ('qwen3vl','gemma3_4b') else 9)
j.write_json(folder/'done.json',dict(n_rows=n,files=list(map(str,paths))))
sys.path.insert(0,str(base/'MIRAGE_ACL_v27_causal/scripts'))
from run_exp4_6_gaps import device_peaks
with device_peaks(list(map(int,gpus.split(','))),folder/'judge_peak.json'):
    j.main(m,gpus)
