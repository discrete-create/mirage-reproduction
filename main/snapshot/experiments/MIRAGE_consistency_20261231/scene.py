from data import *
out={}
for m in models[:2]:
    current=Path('per_sample_results/core')/m/'scene/scored.jsonl'
    assert current.exists()
    if current.exists():
        new=aligned(groups(current))
        s={**new,'T_bg0':new['A'],'O_bg0':new['O'],'X_ORIG':new['X']}
        fill={**new,'T_meanfill':new['A_orig_bg_meanfill']}
    a,b,o,t,x,blur='A_orig_bg_meanfill','B_unrelated_real_bg','O_bg0','T_bg0','X_ORIG','E_clean_blur64_blackbox'
    s={k:v for k,v in s.items() if 's_LR' in v[0]}
    z={k:col(v,'z') for k,v in s.items()}
    md={k:col(v,'s_MD') for k,v in s.items()}
    base_md=np.r_[md[o],md[t]]
    slope=np.cov(base_md,np.r_[z[o],z[t]],ddof=0)[0,1]/base_md.std()
    intercept={k:(z[k]-slope*(md[k]-base_md.mean())/base_md.std()).mean() for k in s}
    stats={}
    for k,v in s.items():
        y=mir(v)
        if k.startswith('O'):y |=col(v,'semantic_gold')
        stats[k]=dict(z=boot(z[k]),a=intercept[k],dz=(z[k]-z[a]).mean(),da=intercept[k]-intercept[a],guess=boot(100*y),gold=100*(gold(v)&y).mean(),black=100*black(v).mean(),drop=boot(100*(mir(s[a]).astype(float)-y)))
    rec=ratio(z[blur]-z[t],z[x]-z[t])
    sub={}
    for cname,mask in [('color',col(s[t],'property')=='color'),('non-color',col(s[t],'property')!='color')]:
        assert mask.sum() in (1748,252)
        sub[cname]=dict(n=int(mask.sum()),z=z[t][mask].mean(),guess=100*mir(s[t])[mask].mean(),black=100*black(s[t])[mask].mean(),blur=z[blur][mask].mean(),rec=100*(z[blur]-z[t])[mask].mean()/(z[x]-z[t])[mask].mean(),delta=100*(mir(s[blur]).astype(float)-mir(s[t]))[mask].mean())
    for key in ['z','guess','black']:
        assert np.isclose(sum(v[key]*v['n'] for v in sub.values())/2000,stats[t][key][0] if key!='black' else stats[t][key])
    controls={}
    for f in ['graynoise','meanfill']:
        tr,sr=fill['T_'+f],fill['S_'+f]
        controls[f]=dict(z=col(tr,'z').mean(),guess=100*mir(tr).mean(),black=100*black(tr).mean(),sblack=100*black(sr).mean(),aucs=[auc(col(tr,k)[mir(tr)],col(sr,k)[mir(sr)]) for k in ['s_LR','none_margin']])
    assert all(v[0]['condition']=='S' for k,v in fill.items() if k.startswith('S'))
    for k in controls:controls[k]['delta']=controls[k]['z']-z[x].mean()
    if current.exists():
        controls['black']={'sblack':100*black(new['S']).mean()}
    out[m]=dict(stats=stats,controls=controls,sub=sub,rec=rec,matched=current.exists())
    print(m,'S5',[(k,round(stats[k]['z'][0],6),stats[k]['guess'][0],stats[k]['black']) for k in (o,t,x,a,b,blur,'T_bg100')],rec,sub,controls,flush=True)
save('scene',out)
