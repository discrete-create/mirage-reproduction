from data import *
from collections import Counter
def readpath(m,e):
    if e=='E6_black':
        if (Path(f'per_sample_results/core/{m}/scene/scored.jsonl')).exists():
            d=groups(Path(f'per_sample_results/core/{m}/scene/scored.jsonl'))
            return aligned({k:v for k,v in d.items() if k in ('A','B') or k.endswith(('_block','_rescue'))}),None
        p=groups(experiments/f'MIRAGE_v13_blackbox_replacement_mediation/scored_{m}.jsonl')
        extra=groups(experiments/f'MIRAGE_latex_black_rescue/scored_{m}.jsonl')
        return aligned({**p,**extra}),None
    return tuple(aligned(groups(raw/f'paths/{m}/{part}/{e}/scored.jsonl')) for part in ['p0','secondary'])
def field(rows,metric):
    if metric=='abst':return 100*abst(rows)
    keys={'margin':['none_margin','none_logit_margin'],'fixed':['fixed_A_margin','none_margin_vs_clean_top_non_none']}[metric]
    for key in keys:
        if key in rows[0]:return col(rows,key)
def stats(d,metric):
    x={k:field(v,metric) for k,v in d.items()}
    a,b=x['A'],x['B']
    if a is None:return {}
    free=b-a
    effects={k:b-v if k.endswith('_block') else v-a for k,v in x.items() if k.endswith(('block','rescue'))}
    for direction in ['block','rescue']:
        rand=[v for k,v in effects.items() if k.startswith('random_') and k.endswith(direction)]
        if rand:
            assert len(rand)==5
            effects['rand_'+direction]=np.mean(rand,axis=0)
    return dict(A=a.mean(),B=b.mean(),free=boot(free),**{k:dict(effect=boot(v),ratio=ratio(v,free)) for k,v in effects.items()})
def head_only(m,e,p):
    if e=='E5_clean':return p,'HX_r4'
    if e=='E6':
        import pandas as pd
        d=pd.read_parquet(work/'experiments/p0_background_replacement_mediation/per_sample_results.parquet',filters=[('model_key','==',m)])
        rows=d.to_dict('records')
        keys=['A','B','HX_block','HX_rescue']
    else:
        L=21 if m=='qwen3vl' else 17
        folder={'E3':'p1_upstream','E4':'p2_swap','E5':'p3_blur'}[e]
        rows=jsonl(work/f'MIRAGE_ACL_v29_full2000/s7_path_blocking/{folder}/scored_{m}.jsonl')
        keys={'E3':['clean','steer_free','steer_block_HX_r4','rescue_HX_r4'],'E4':['T_clean',f'T_L{L}_swap',f'T_L{L}_clamp_HX',f'T_L{L}_replay_HX'],'E5':['T_native','T_blur64_free','T_blur64_block_HX_r4','T_native_rescue_HX_r4']}[e]
    data=defaultdict(dict)
    for r in rows:
        k=r['condition_name']
        if k in keys:
            assert r['judge_revision']==revision and r['question_id'] not in data[k]
            data[k][r['question_id']]=r
    return aligned(dict(zip(['A','B','HX_block','HX_rescue'],[data[k] for k in keys]))),'HX'
if __name__=="__main__":
    out={}
    for m in models[:2]:
        out[m]={}
        for e in ('E3','E4','E5','E5_clean','E6_black','E6'):
            p,s=readpath(m,e)
            r=out[m][e]={}
            for metric in ('margin','abst','fixed'):
                z=stats(p,metric)
                if s is not None:
                    v=stats(s,metric)
                    z.update({k:i for k,i in v.items() if k.startswith(('random_','rand_','split_','C_orth','C_full'))})
                    if v:z['random_baseline']=[v['A'],v['B']]
                r[metric]=z
            if e!='E6_black':
                h,prefix=head_only(m,e,p)
                r['head']=stats(h,'margin')
                r['prefix']=prefix
                r['same']={k:sum(a['response']!=b['response'] or field([a],'margin')[0]!=field([b],'margin')[0] for a,b in zip(p[k],h[k])) for k in ('A','B')}
            else:r['guess']=[100*mir(p[k]).mean() for k in ['A','B']]
            print(m,e,[(k,round(r[k]['free'][0],4),*[round(r[k]['C_r4_'+d]['ratio'][0],3) for d in ['block','rescue']]) for k in ('abst','margin','fixed') if r[k]],r.get('same'),r.get('guess'),flush=True)
        for prompt in ['ORIG','AUDIT']:
            d={}
            for part in ['p0','p1']:
                v=groups(raw/f'core/{m}/E2_{prompt}_{part}/scored.jsonl')
                d.update(v)
            qids=set(d['C_rank4'])
            assert all(set(a)==qids for a in d.values())
            out[m]['E2_'+prompt]={k:100*mir(list(a.values())).mean() for k,a in d.items()}
            out[m]['E2_'+prompt]['n']=len(qids)
    save('paths',out)
