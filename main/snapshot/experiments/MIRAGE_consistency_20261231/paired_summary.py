from data import *
from paths import field,stats
def load_rows(folder):
    d=defaultdict(dict)
    for f in sorted(folder.glob('[0-9]*.jsonl')):
        for row in jsonl(f):
            key,q=row['condition_name'],row['question_id']
            assert q not in d[key]
            d[key][q]=row
    return aligned(d)
result={}
for m in models[:2]:
    result[m]={}
    root=Path('per_sample_results/core')/m/'paired_paths'
    for e in ('E3','E4','E5','E5_clean','E6'):
        if e=='E5_clean':d=aligned(groups(raw/f'paths/{m}/p0/{e}/scored.jsonl'))
        else:d=load_rows(root/e)
        original=aligned(groups(raw/f'paths/{m}/p0/{e}/scored.jsonl'))
        assert all(len(d[k])==len(ids) for k in d)
        for key,rs in original.items():
            for i,(r,v) in enumerate(zip(rs,d[key],strict=True)):
                assert r['response']==v['response'] and np.isclose(field([r],'margin')[0],field([v],'margin')[0]) and r['question_id']==v['question_id'],(m,e,key,i)
        metric=stats(d,'margin')
        x={k:field(v,'margin') for k,v in d.items()}
        v={}
        for dr in ('block','rescue'):
            a,b=[x['B']-x[k+'_block'] if dr=='block' else x[k+'_rescue']-x['A'] for k in ('C_r4','HX_r4')]
            v[dr]=ratio(a,b)
        print(m,e,v,flush=True)
        result[m][e]=dict(paired=v,head=metric,margin=metric)
save('paired_summary',result)
