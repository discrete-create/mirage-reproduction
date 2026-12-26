"""Read-only progress counters from atomic batches and whole-card samples."""
import json
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
out=ROOT/'per_sample_results/paths'
result={}
for model in ('qwen3vl','gemma3_4b'):
    result[model]={}
    for phase in ('e0','p0','secondary'):
        result[model][phase]={}
        for e in ('E3','E4','E5','E6','E5_clean'):
            p=out/model/phase/e
            files=sorted(p.glob('[0-9]*.jsonl'))
            if not files:continue
            count=0;rows=0
            for f in files:
                with f.open() as fh:
                    for line in fh:
                        rows+=1
                        if '"condition_name": "A"' in line or '"condition_name":"A"' in line:count+=1
            result[model][phase][e]=dict(n_questions=count,n_rows=rows,done=(p/'done.json').exists(),scored=(p/'scored.jsonl').exists())
memory=ROOT/'logs/paths/device_memory.csv'
peak={}
if memory.exists():
    with memory.open() as f:
        for row in csv.reader(f):
            try:g=row[1].strip();peak[g]=max(peak.get(g,0),int(row[2]))
            except (ValueError,IndexError):continue
p=ROOT/'logs/paths/progress.json';tmp=p.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(models=result,peak_device_mib=peak,supervisor=json.loads((ROOT/'logs/path_status.json').read_text())),indent=2));tmp.replace(p)
print(json.dumps(dict(models={m:{ph:{e:r['n_questions'] for e,r in d.items()} for ph,d in md.items()} for m,md in result.items()},peak=peak),indent=2))
