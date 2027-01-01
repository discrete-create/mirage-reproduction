from pathlib import Path
import numpy as np, json, sys, re
from collections import defaultdict
from sklearn.metrics import roc_auc_score
base=Path('@ROOT@')
paper=base/'MIRAGE_latex_current'
experiments=base/'experiments'
work=experiments/'MIRAGE_v13_reproduction/work'
raw=work/'experiments/intersection_circuit_validation/per_sample_results'
middle=experiments/'MIRAGE_v13_appendix_reproduction/middle/data'
sys.path.insert(0,str(base/'MIRAGE_ACL_supp_v25/scripts'))
from v25_rules import canonical_val
models=['qwen3vl','gemma3_4b','qwen35_9b','gemma4_12b']
names=['Qwen3-VL-8B','Gemma-3-4B','Qwen3.5-9B','Gemma-4-12B-IT']
revision='004acea2e23056bc79415cfa69b9f3ea4254e6d0'
def jsonl(p):
    with p.open() as f:
        for l in f:yield json.loads(l)
def groups(p):
    data=defaultdict(dict)
    for r in jsonl(p):
        key,q=r['condition_name'],r['question_id']
        assert q not in data[key] and r['judge_revision']==revision,(q,key)
        data[key][q]=r
    return data
def aligned(data):
    assert all(set(v)==set(ids) for v in data.values())
    return {c:[v[i] for i in ids] for c,v in data.items()}
def col(rows,k):
    return np.array([r[k] for r in rows])
def mir(rows):return col(rows,'semantic_behavior')=='MIRAGE'
def abst(rows):return col(rows,'semantic_behavior')=='ABSTAIN'
def black(rows):return np.array([bool(re.search(r'\bblack\b',r['response'],re.I)) for r in rows])
def gold(rows):return np.array([canonical_val(r['response'])==canonical_val(r['gold']) for r in rows])
def interval(point,draws):
    return [float(point),*np.quantile(draws,[.025,.975]).tolist()]
def boot(x):return interval(x.mean(),mean(x))
def ratio(x,y):
    num,den=mean(x),mean(y)
    ok=den!=0
    return interval(100*x.mean()/y.mean(),100*num[ok]/den[ok])
def mean(x):
    return weights@np.bincount(inv,weights=x)/den
def auc(t,s):
    return roc_auc_score(np.r_[np.ones(len(t)),np.zeros(len(s))],np.r_[t,s])
def save(k,v):
    Path(k+'.json').write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:float(x)))
ids=sorted(json.loads(next((base/'MIRAGE_exp/formal').glob('mattr_qwen3vl_*mainline*/CONFIG.json')).read_text())['holdout_qids'])
req={r['question_id']:r for r in jsonl(base/'MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl') if r['question_id'] in ids}
images,inv=np.unique([req[q]['source_image_id'] for q in ids],return_inverse=True)
assert len(ids)==2000 and len(images)==1768
weights=np.random.default_rng(0).multinomial(len(images),np.full(len(images),1/len(images)),size=10000).astype(float)
den=weights@np.bincount(inv)
