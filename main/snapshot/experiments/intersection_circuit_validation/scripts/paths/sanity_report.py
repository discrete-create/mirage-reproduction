"""Summarize verified E0 generation receipts, historical baseline parity and complete-C z checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from analyze import OUT,ROOT,MODELS,EXPS,read_jsonl,historical

def main():
    results={}
    for model in MODELS:
        results[model]={}
        for exp in EXPS:
            path=OUT/model/'e0'/exp
            if not (path/'done.json').exists():continue
            done=json.loads((path/'done.json').read_text())
            rows=[r for f in sorted(path.glob('[0-9]*.jsonl')) for r in read_jsonl(f)]
            d=pd.DataFrame(rows)
            assert len(d)==len(done['qids'])*len(done['arms'])
            assert not d.duplicated(['question_id','condition_name']).any()
            assert set(d.question_id)==set(done['qids']) and set(d.condition_name)==set(done['arms'])
            result=dict(n=len(done['qids']),arms=done['arms'],identity_checks='passed in runner',peak_reserved=done['peak_reserved'])
            if exp!='E5_clean':
                h=historical(model,exp)
                field='none_logit_margin' if exp=='E4' else 'none_margin'
                for arm in ('A','B'):
                    x=d[d.condition_name==arm].set_index('question_id').sort_index()
                    y=h[h.condition_name==arm].set_index('question_id').loc[x.index]
                    result[arm]=dict(historical_response_exact=int((x.response==y.response).sum()),margin_mean_delta=float((x[field]-y[field]).mean()),max_abs_margin_delta=float((x[field]-y[field]).abs().max()))
            if exp=='E6':
                z=d.pivot(index='question_id',columns='condition_name',values='z')
                result['full_complete_C_z_block_max_abs_error']=float((z.C_full_block-z.A).abs().max())
                result['full_complete_C_z_rescue_max_abs_error']=float((z.C_full_rescue-z.B).abs().max())
                assert max(result['full_complete_C_z_block_max_abs_error'],result['full_complete_C_z_rescue_max_abs_error'])<1e-5
                result['rank4_complete_C_z_block_max_abs_error']=float((z.C_r4_block-z.A).abs().max())
                result['rank4_complete_C_z_rescue_max_abs_error']=float((z.C_r4_rescue-z.B).abs().max())
            results[model][exp]=result
    target=ROOT/'config/paths/e0_report.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(results,indent=2));tmp.replace(target)
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
