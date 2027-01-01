from data import *
from scipy.stats import rankdata
def conditional(m,d):
    raw_scores=json.loads((experiments/f'MIRAGE_v13_appendix_reproduction/early/inputs/{m}_8_9.json').read_text())['gqa']
    prior={k:[r for r in raw_scores if r['view']==k] for k in 'OTS'}
    assert all(len(v)==2000 for v in prior.values())
    vals={}
    for k in 'OTS':
        v=d['A' if k=='T' else k]
        vals[k]={key:col(v,name) for key,name in [('sLR','s_LR'),('sMD','s_MD'),('margin','none_margin'),('confidence','max_probability')]}
        vals[k]['confidence']*=-1
        for key in ['vision','vischeck']:vals[k][key]=col(prior[k],key)
        vals[k]['assertion']=mir(v)
        if k=='O':vals[k]['assertion']|=col(v,'semantic_gold')
        assert np.isfinite(vals[k]['vision']).all() and np.isfinite(vals[k]['vischeck']).all()
    result={}
    for k,title in [('O','GQA-A'),('S','GQA-B')]:
        kept=[vals[c]['assertion'] for c in ('T',k)]
        row={'n':int(sum(v.sum() for v in kept))}
        for key in ['sLR','sMD','margin','confidence','vision','vischeck']:
            row[key]=auc(*[vals[c][key][i] for c,i in zip(('T',k),kept)])
        result[title]=row
    y=np.r_[np.ones(2000,dtype=bool),np.zeros(2000,dtype=bool)]
    mask=np.r_[vals['T']['assertion'],vals['S']['assertion']]
    # Preserve the paired question and source-image resampling units.
    pred=[np.r_[vals['T'][k],vals['S'][k]] for k in ['sLR','margin']]
    def paired(index):
        n=index.max()+1
        rng=np.random.default_rng(0)
        def measure(z,w):
            order=np.argsort(z[mask],kind='stable')
            values=z[mask][order]
            ww=w[:,mask][:,order]
            label=y[mask][order]
            first=np.r_[0,1+np.flatnonzero(np.diff(values)!=0)]
            pos=np.add.reduceat(ww*label,first,axis=1)
            neg=np.add.reduceat(ww*(~label),first,axis=1)
            return (pos*(neg.cumsum(1)-.5*neg)).sum(1)/(pos.sum(1)*neg.sum(1))
        draws=[]
        for i in range(20):
            weights=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(100)])[:,index]
            draws.extend(measure(pred[0],weights)-measure(pred[1],weights))
        return interval(result['GQA-B']['sLR']-result['GQA-B']['margin'],draws)
    a,b=paired(np.tile(np.arange(2000),2)),paired(np.tile(inv,2))
    return result,[a[0],a,b]
