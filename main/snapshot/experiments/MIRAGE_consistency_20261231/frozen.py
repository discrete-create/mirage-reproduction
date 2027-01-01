from data import *
from collections import Counter
import csv,sys
sys.path.insert(0,str(experiments/'MIRAGE_latex_full8000'))
import verify
sys.path.insert(0,str(experiments/'MIRAGE_latex_r2_full2000'))
import replay
output={}
for m in models:
    folder=next((base/'MIRAGE_exp/formal').glob(f'mattr_{m}_*mainline*'))
    cfg=json.loads((folder/'CONFIG.json').read_text())
    assert sorted(cfg['holdout_qids'])==ids
    fit=sorted(cfg['protocol']['candidate_qids'])
    assert len(fit)==8000 and not set(fit)&set(ids)
    n=output[m]={}
    if m in models[:2]:
        d=np.load(middle/f'19_{m}.npz')
        x=d['md'].ravel()
        n['zfit']=[d['z'][:,:3].mean(),d['z'][:,3:].mean()]
        n['bfit']=[np.mean((x-x.mean())/x.std()*y.ravel()) for y in (d['z'][:,:3],d['z'][:,3:])]
        n['lrfit']=[np.corrcoef(y.ravel(),d['lr'].ravel())[0,1]**2 for y in (d['z'][:,:3],d['z'][:,3:])]
        n['mdfit']=[np.corrcoef(y.ravel(),d['md'].ravel())[0,1]**2 for y in (d['z'][:,:3],d['z'][:,3:])]
        n['zorig']=d['z'][:,:3].mean(axis=0).tolist()
        n['zaudit']=d['z'][:,3:].mean(axis=0).tolist()
        n['x_z']=d['x_z'].mean(axis=1).tolist()
    else:
        d=np.load(verify.ROOT/f'hold_z_{m}.npz')
        assert list(d['qids'])==ids
        scores=replay.readout_scores(m,replay.load_frozen_manifest(m),ids)
        lr='sLR_original_manifest' if m=='gemma4_12b' else 'sLR'
        x=scores[lr].ravel()
        n['zfit']=[d[p].mean() for p in replay.ARMS]
        n['bfit']=[np.mean((x-x.mean())/x.std()*d[p].ravel()) for p in replay.ARMS]
        n['lrfit']=[replay.calc(scores[lr],d[p]) for p in replay.ARMS]
        n['mdfit']=[replay.calc(scores['sMD_TOS'],d[p]) for p in replay.ARMS]
        if m=='gemma4_12b':n['L37']=replay.calc(scores['sMD_TO_L37'],d['ORIG'])
        design=verify.read(verify.OLD/f'design_{m}.json')
        batches=design['batch_plan']
        order=[q for chunk in batches for q in chunk]
        assert sorted(order)==ids
        data=verify.load_native(verify.ROOT,m,batches)
        draws=np.random.default_rng(0).integers(0,2000,(2000,2000))
        n['swap']={}
        for name in verify.DIRECTIONS:
            v=n['swap'][name]={}
            for a,b in ('TS','ST'):
                diff=data[f'{a}<-{b}/{name}']-data[a+'/ORIG']
                gap=data[b+'/ORIG']-data[a+'/ORIG']
                v[a]=interval(100*diff[0].mean()/gap[0].mean(),100*diff[0][draws].mean(1)/gap[0][draws].mean(1))
            fd=(data[f'fd/{name}/0.25/1']-data[f'fd/{name}/0.25/-1'])/(.5*design['delta_md'])
            v['fd']=fd.mean(axis=1).tolist()
        print(m,'fits',n['zfit'],n['bfit'],n['mdfit'],n['lrfit'],flush=True)
    layer=[21,17,19,28][models.index(m)]
    scores={}
    cache=Path('lr_'+m+'.json')
    if cache.exists():
        stored=json.loads(cache.read_text())
        scores={(k,q):v for k,l in stored.items() for q,v in zip(ids,l)}
    else:
     with (folder/'results/ACLResidualProbe/QUESTION_SCORES.csv').open() as f:
        for r in csv.DictReader(f):
            if r['decoder_layer']==str(layer) and r['question_id'] in req and r['view'] in ['T','S','O']:
                scores[r['view'],r['question_id']]=float(r['refit_logit'])
    assert len(scores)==6000
    n['lr']={k:[scores[k,q] for q in ids] for k in ['T','S','O']}
    save('lr_'+m,n['lr'])
    prior=defaultdict(Counter)
    fallback=defaultdict(Counter)
    mask=set(fit)
    full={r['question_id']:r for r in jsonl(folder/'results/Native/scored.jsonl') if r['question_id'] in mask|set(ids) and r['condition']=='O' and r['arm']=='M'}
    assert len(full)==10000
    def key(r):return (str(r.get('target','')).lower().strip(),str(r.get('property','')).lower().strip())
    def norm(s):return ' '.join(s.strip().lower().replace('.','').replace(',','').split())
    for q in fit:
        r=full[q]
        if norm(r['gold']):
            prior[key(r)][norm(r['gold'])]+=1
            fallback[key(r)[1]][norm(r['gold'])]+=1
    def p(q):
        k=key(full[q])
        d=prior[k]
        if sum(d.values())<5:d=fallback[k[1]]
        return max(d.values())/sum(d.values()) if d else .25
    n['prior']=[p(q) for q in ids]
    print(m,len(scores),flush=True)
    save('frozen',output)
