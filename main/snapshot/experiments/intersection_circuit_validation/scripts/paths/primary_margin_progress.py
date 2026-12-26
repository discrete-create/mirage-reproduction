"""Early complete-cohort primary margin estimates before semantic scoring."""
import json
import pandas as pd
from analyze import OUT,SUMMARY,MODELS,EXPS,read_jsonl,historical,metric_frame,Bootstrap,stat,ratio,ci,clean
import numpy as np
import worker

result=[]
for m in MODELS:
    for e in EXPS:
        p=OUT/m/'p0'/e
        if not (p/'done.json').exists():continue
        d=pd.DataFrame([r for f in sorted(p.glob('[0-9]*.jsonl')) for r in read_jsonl(f)])
        qids=sorted(d.question_id.unique())
        img=d.drop_duplicates('question_id').set_index('question_id').loc[qids,'source_image_id']
        assert len(qids)==2000 and img.nunique()==1768
        boot=Bootstrap(img.to_numpy())
        h=d.rename(columns={'condition_name':'original_arm'}).assign(condition_name=lambda x:x.original_arm.str.replace('HX_r4_','HX_')) if e=='E5_clean' else historical(m,e)
        if e=='E5_clean':h=h[h.condition_name.isin(['A','B','HX_block','HX_rescue'])]
        for metric in ('margin','fixed_margin'):
            w=metric_frame(d,metric);old=metric_frame(h,metric)
            if w is None:continue
            free=(w.B-w.A).to_numpy()
            for direction in ('block','rescue'):
                n=(w.B-w.C_r4_block if direction=='block' else w.C_r4_rescue-w.A).to_numpy()
                row=dict(model=m,experiment=e,metric=metric,direction=direction,n=2000,n_images=1768,**stat(boot,n,free))
                if old is not None:
                    hd=(old.B-old.A).to_numpy();hn=(old.B-old.HX_block if direction=='block' else old.HX_rescue-old.A).to_numpy()
                    row.update(HX_absolute_effect=float(hn.mean()),HX_free=float(hd.mean()),HX_ratio_pct=clean(ratio(100*hn.mean(),hd.mean())),retention=clean(ratio(abs(n.mean()),abs(hn.mean()))),retention_ci=ci(ratio(abs(boot.avg(n)),abs(boot.avg(hn)))),difference_vs_HX=float((n-hn).mean()),difference_vs_HX_ci=boot.ci(n-hn))
                result.append(row)
worker.atomic(SUMMARY/'primary_margin_progress.json',dict(note='Only complete 2000-question primary cohorts, before semantic scoring',draws=10000,seed=0,results=result))
print(json.dumps([{k:r[k] for k in ('model','experiment','metric','direction','free','ratio_pct','HX_ratio_pct')} for r in result if r.get('HX_ratio_pct') is not None and r['metric']=='margin'],indent=2))
