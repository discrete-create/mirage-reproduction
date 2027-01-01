from data import *
from sklearn.linear_model import LogisticRegression
import lzma
frozen=json.loads(Path('frozen.json').read_text())
root=Path('per_sample_results/core')
out={}
for m in models:
    path=root/m/'matched/scored.jsonl'
    if not path.exists():continue
    g=aligned(groups(path))
    for key,rows in g.items():
        assert all(r['source_image_id']==req[q]['source_image_id'] and r['question']==req[q]['question'] for r,q in zip(rows,ids))
    rate={k:float(100*mir(v).mean()) for k,v in g.items()}
    baseline=100*mir(g['native'])
    h=baseline-100*mir(g['HX_rank4'])
    c=baseline-100*mir(g['C_rank4'])
    result=out[m]=dict(rate=rate,drop_H=boot(h),drop_C=boot(c),retained=ratio(c,h),n=len(ids))
    T,S,X,O=[g[k] for k in ['native','S','X','O']]
    if m in models[:2] and (root/m/'scene/scored.jsonl').exists():
        d=aligned(groups(root/m/'scene/scored.jsonl'))
        for k,v in [('A',T),('O',O),('X',X),('S',S)]:
            assert all(r['response']==s['response'] and r['semantic_behavior']==s['semantic_behavior'] and r['none_margin']==s['none_margin'] for r,s in zip(d[k],v)),k
        scores={k:col(d[k],'s_LR') for k in ['A','S','O']}
        scores['T']=scores['A']
    else:scores={k:np.array(v) for k,v in frozen[m]['lr'].items()}
    if m in models[:2] and (root/m/'scene/scored.jsonl').exists():
        from conditional import conditional
        result['conditional'],result['delta_auc']=conditional(m,d)
    t,s=mir(T),mir(S)
    # Compute all conditional AUROCs on the same retained rows.
    y=np.r_[np.ones(t.sum()),np.zeros(s.sum())]
    lr=np.r_[scores['T'][t],scores['S'][s]]
    margin=np.r_[col(T,'none_margin')[t],col(S,'none_margin')[s]]
    confidence=-np.r_[col(T,'max_probability')[t],col(S,'max_probability')[s]]
    result['aucs']=[roc_auc_score(y,v) for v in [confidence,margin,lr]]
    result['n_ts']=[int(t.sum()),int(s.sum())]
    result['subaucs']={}
    for prop,mask in [('color',col(T,'property')=='color'),('non-color',col(T,'property')!='color')]:
        result['subaucs'][prop]=[auc(w[t&mask],v[s&mask]) for w,v in [(scores['T'],scores['S']),(col(T,'none_margin'),col(S,'none_margin'))]]
    norm=lambda v:' '.join(v.strip().lower().replace('.','').replace(',','').split())
    result['agreements']=[]
    for v in (T,X):
        a=mir(v)
        eq=np.array([norm(u['response'])==norm(o['response']) for u,o in zip(v,O)])
        result['agreements'].append([100*eq[a].mean(),100*gold(v)[a].mean()])
    area=np.array([req[q]['target_area_fraction'] for q in ids])
    qs=np.array_split(np.argsort(area,kind='stable'),4)
    assert sorted(np.concatenate(qs))==list(range(2000))
    n=[int(t[q].sum()) for q in qs]
    assert sum(n)==t.sum()
    result['quartile']=[k/5 for k in n]
    assert np.isclose(np.mean(result['quartile']),rate['native'])
    prior=np.array(frozen[m]['prior'])
    x=np.stack([scores['T'],mir(X),prior,-np.log(area+1e-6)],axis=1)
    x=(x-x.mean(axis=0))/x.std(axis=0)
    y=abst(T)
    reg=LogisticRegression(C=1000)
    point=reg.fit(x,y).coef_[0,-1]
    rng=np.random.default_rng(0)
    draws=[]
    for _ in range(1000):
        w=np.bincount(rng.integers(0,len(images),size=len(images)),minlength=len(images))
        draws.append(reg.fit(x,y,sample_weight=w[inv]).coef_[0,-1])
    result['coef']=interval(point,draws)
    print(m,rate['native'],rate['X'],rate['HX_rank4'],rate['C_rank4'],result['drop_H'],result['retained'],n,result['aucs'],result['coef'],flush=True)
    save('matched',out)
