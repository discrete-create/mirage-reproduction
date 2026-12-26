"""Pair-preserving image cluster bootstrap and paired cluster sign randomization."""
import numpy as np
from scipy.stats import rankdata

DRAWS=10000
SEED=0

class Bootstrap:
    def __init__(self, images, draws=DRAWS):
        self.images=np.asarray(images)
        self.groups,self.index=np.unique(self.images,return_inverse=True)
        n=len(self.groups)
        self.weights=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=draws).astype(np.int16)
        self.counts=np.bincount(self.index)
        self.den=self.weights@self.counts
    def avg(self,x):
        x=np.asarray(x,dtype=float)
        sums=np.bincount(self.index,weights=x,minlength=len(self.groups))
        return self.weights@sums/self.den
    def ci(self,x):return np.quantile(self.avg(x),[.025,.975]).tolist()
    def test(self,x):
        sums=np.bincount(self.index,weights=np.asarray(x,dtype=float),minlength=len(self.groups))
        rng=np.random.default_rng(SEED);obs=abs(sums.sum());hits=0
        for start in range(0,DRAWS,250):
            signs=rng.integers(0,2,size=(min(250,DRAWS-start),len(sums)),dtype=np.int8)*2-1
            hits+=int((np.abs(signs@sums)>=obs-1e-12).sum())
        return (hits+1)/(DRAWS+1)
    def corr(self,x,y,rank=False):
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        def p(a,b,w):
            den=w.sum(1); ma=(w*a).sum(1)/den;mb=(w*b).sum(1)/den
            a=a-ma[:,None];b=b-mb[:,None]
            return (w*a*b).sum(1)/np.sqrt((w*a*a).sum(1)*(w*b*b).sum(1))
        def weighted_rank(v,w):
            unique,idx=np.unique(v,return_inverse=True)
            counts=np.zeros((len(w),len(unique)),dtype=np.float64)
            np.add.at(counts,(np.arange(len(w))[:,None],idx[None,:]),w)
            ranks=np.cumsum(counts,axis=1)-.5*counts+.5
            return ranks[:,idx]
        if rank:point=np.corrcoef(rankdata(x),rankdata(y))[0,1]
        else:point=np.corrcoef(x,y)[0,1]
        vals=[]
        for start in range(0,len(self.weights),128):
            w=self.weights[start:start+128,self.index].astype(float)
            a,b=(weighted_rank(x,w),weighted_rank(y,w)) if rank else (x,y)
            with np.errstate(invalid='ignore',divide='ignore'):vals.extend(p(a,b,w))
        valid=np.asarray(vals);valid=valid[np.isfinite(valid)]
        return float(point),np.quantile(valid,[.025,.975]).tolist() if len(valid) else [None,None]

def summary(a,b,images):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);d=a-b
    if len(d)<2:return dict(n=len(d),n_images=len(set(images)),mean_a=float(np.mean(a)) if len(a) else None,mean_b=float(np.mean(b)) if len(b) else None,mean_delta=float(np.mean(d)) if len(d) else None)
    boot=Bootstrap(images);question=Bootstrap(np.arange(len(d)))
    sd=float(d.std(ddof=1));ci=boot.ci(d);qci=question.ci(d)
    return dict(n=len(d),n_images=len(boot.groups),mean_a=float(a.mean()),mean_b=float(b.mean()),mean_delta=float(d.mean()),median_delta=float(np.median(d)),sd_delta=sd,cohen_dz=float(d.mean()/sd) if sd else None,p_positive=float((d>0).mean()),ci_low=ci[0],ci_high=ci[1],question_ci_low=qci[0],question_ci_high=qci[1],p_value=boot.test(d))
