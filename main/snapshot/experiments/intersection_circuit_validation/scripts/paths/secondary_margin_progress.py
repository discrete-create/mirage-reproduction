"""Complete-cohort secondary margin results as each real-forward experiment finishes."""
import json
import numpy as np
import pandas as pd
from analyze import OUT,SUMMARY,MODELS,EXPS,read_jsonl,historical,metric_frame,Bootstrap,stat,ratio,ci,clean
import worker

result=[]
for m in MODELS:
    for e in EXPS:
        folder=OUT/m/'secondary'/e
        if not (folder/'done.json').exists():continue
        data=pd.DataFrame([r for p in sorted(folder.glob('[0-9]*.jsonl')) for r in read_jsonl(p)])
        primary=pd.DataFrame(read_jsonl(OUT/m/'p0'/e/'scored.jsonl'))
        hx=historical(m,e)
        ids=sorted(data.question_id.unique())
        image_ids=data.drop_duplicates('question_id').set_index('question_id').loc[ids,'source_image_id']
        assert len(ids)==2000 and image_ids.nunique()==1768
        boot=Bootstrap(image_ids.to_numpy())
        for metric in ('margin','fixed_margin'):
            w=metric_frame(data,metric);c=metric_frame(primary,metric);h=metric_frame(hx,metric)
            if w is None:continue
            free=(w.B-w.A).to_numpy()
            effects={}
            for arm in w.columns:
                if arm in ('A','B'):continue
                family,direction=arm.rsplit('_',1)
                effects[family,direction]=(w.B-w[arm] if direction=='block' else w[arm]-w.A).to_numpy()
            for direction in ('block','rescue'):
                arr=[v for (f,d),v in effects.items() if f.startswith('random_') and d==direction]
                if arr:effects['random_mean',direction]=np.mean(arr,axis=0)
            for (family,direction),n in effects.items():
                row=dict(model=m,experiment='E8' if family.startswith('split_') else e,metric=metric,family=family,direction=direction,n=2000,n_images=1768,**stat(boot,n,free))
                cn=(c.B-c.C_r4_block if direction=='block' else c.C_r4_rescue-c.A).to_numpy()
                cf=(c.B-c.A).to_numpy()
                row.update(C_minus_control=float((cn-n).mean()),C_minus_control_ci=boot.ci(cn-n),C_minus_control_ratio=clean(ratio(100*cn.mean(),cf.mean())-ratio(100*n.mean(),free.mean())),C_minus_control_ratio_ci=ci(ratio(100*boot.avg(cn),boot.avg(cf))-ratio(100*boot.avg(n),boot.avg(free))))
                if h is not None:
                    hn=(h.B-h.HX_block if direction=='block' else h.HX_rescue-h.A).to_numpy()
                    row.update(HX_absolute_effect=float(hn.mean()),retention=clean(ratio(abs(n.mean()),abs(hn.mean()))),retention_ci=ci(ratio(abs(boot.avg(n)),abs(boot.avg(hn)))))
                result.append(row)
worker.atomic(SUMMARY/'secondary_margin_progress.json',dict(note='Only complete 2000-question secondary cohorts, before their semantic scoring',draws=10000,seed=0,results=result))
print('Complete-cohort secondary margin statistics:',len(result),flush=True)
