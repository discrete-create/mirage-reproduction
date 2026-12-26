import json
from pathlib import Path
import numpy as np
import pandas as pd
from cv import OUT, MODELS, load_frozen_manifest
from gate import native_labels, bootstrap_weights, P0, W3


def main():
    rows=[]
    vcd_rows=[]
    part_b=[]
    historical_latency=[]
    split_ids=pd.read_csv(OUT/'gate_split_ids.csv',dtype=str)
    old=json.loads((P0/'P0_5b_matched_worstcase_harm/SUMMARY.json').read_text())
    for model in MODELS:
        baseline=old['models'][model]
        rows.append(dict(model=model,method='native_orig',budget_pct=0,n_questions=baseline['n_holdout'],
                         t_mirage_pct=100*baseline['native_t_mirage'],protocol='historical_native'))
        for method in ('s_LR','s_MD','logit_margin'):
            part=baseline['metrics_by_harm_mode']['worst_harm'][method]
            for budget in (5,10):
                p=part[f'mirage_at_harm{budget}']
                rows.append(dict(model=model,method=method,budget_pct=budget,n_questions=baseline['n_holdout'],
                                 t_mirage_pct=100*p['val'],ci95_lo_pct=100*p['ci95'][0],ci95_hi_pct=100*p['ci95'][1],
                                 protocol='historical_heldout_interpolation'))
        source=Path(f'MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why/interventions_z_{model}.json')
        d=json.loads(source.read_text())
        for name,stats in d['conditions'].items():
            part_b.append(dict(model=model,condition=name,source=str(source.resolve()),n=d['n'],
                               layer=d['paper_layer'],X_ORIG_E_z=d['X_ORIG_E_z'],X_AUDIT_E_z=d['X_AUDIT_E_z'],**stats))
        source=W3/f'latency_matched_10pct_{model}.json'
        d=json.loads(source.read_text())
        for method,ByView in d['methods'].items():
            for view,stats in ByView.items():
                historical_latency.append(dict(model=model,method=method,view=view,n_questions=d['n_items'],
                                               old_tau_lr=d['tau_lr_10pct'],old_tau_lm=d['tau_lm_10pct'],
                                               source=str(source.resolve()),**stats))

        held=split_ids[(split_ids.model==model)&(split_ids.split=='heldout')].sort_values('question_id')
        ids=held.question_id.tolist()
        native=native_labels(load_frozen_manifest(model)['root'],set(ids))
        p=Path(f'MIRAGE_ACL_main_push_supplements/03_ablations_vcd/3C_vcd/{model}/responses.jsonl')
        with p.open() as f:
            vcd={(r['question_id'],r['condition']):r for line in f if (r:=json.loads(line))['question_id'] in set(ids)}
        assert len(vcd)==6000 and {r['judge_revision'] for r in vcd.values()}=={'004acea2e23056bc79415cfa69b9f3ea4254e6d0'}
        weights,idx=bootstrap_weights(held.image_id.to_numpy())
        cols={}
        for v in ('O','S'):
            base=np.array([bool(native[(q,v)]['semantic_gold']) for q in ids])
            edited=np.array([bool(vcd[(q,v)]['semantic_gold']) for q in ids])
            cols[f'{v}_harm']=(base&~edited,base)
        for v in ('O','S','T'):
            cols[f'{v}_abstention']=(np.array([vcd[(q,v)]['semantic_behavior']=='ABSTAIN' for q in ids]),np.ones(len(ids),dtype=bool))
        cols['T_MIRAGE']=(np.array([vcd[(q,'T')]['semantic_behavior']=='MIRAGE' for q in ids]),np.ones(len(ids),dtype=bool))
        boot_rates={}
        point_rates={}
        for key,(num,den) in cols.items():
            n,d=num.sum(),den.sum()
            a,b=[weights@np.bincount(idx,weights=z,minlength=weights.shape[1]) for z in (num,den)]
            boot_rates[key]=a/b
            point_rates[key]=n/d
            lo,hi=100*np.quantile(boot_rates[key],[.025,.975])
            vcd_rows.append(dict(model=model,method='VCD_alpha1.0_beta0.1',split='heldout',source=str(p.resolve()),
                                 metric=key,value_pct=100*n/d,numerator=n,denominator=d,ci95_lo_pct=lo,ci95_hi_pct=hi,n_questions=len(ids)))
        lo,hi=100*np.quantile(np.maximum(boot_rates['O_harm'],boot_rates['S_harm']),[.025,.975])
        vcd_rows.append(dict(model=model,method='VCD_alpha1.0_beta0.1',split='heldout',source=str(p.resolve()),
                             metric='worst_harm',value_pct=100*max(point_rates['O_harm'],point_rates['S_harm']),
                             ci95_lo_pct=lo,ci95_hi_pct=hi,n_questions=len(ids)))
    for name,table in [('gate_legacy_interpolation',rows),('gate_vcd_actual',vcd_rows),('bias_gain_part_b_historical',part_b),
                       ('latency_historical',historical_latency)]:
        pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)


if __name__=='__main__':
    main()
