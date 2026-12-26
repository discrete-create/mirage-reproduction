"""Integrate verified core and path data into paper-ready tables, figures and a Chinese report."""
from __future__ import annotations
import json, sys, os, fcntl
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from core_stats import Boot, ci, safe_ratio, finite, ROOT, BASE, read_json, read_jsonl, write_json, write_csv, label

SUM=ROOT/'summary';FIG=ROOT/'figures';TABLE=ROOT/'paper_tables';PATHS=ROOT/'per_sample_results/paths';S7=BASE/'MIRAGE_ACL_v29_full2000/s7_path_blocking';P0=BASE/'experiments/p0_background_replacement_mediation'
MODELS=('qwen3vl','gemma3_4b','qwen35_9b','gemma4_12b');DISPLAY={'qwen3vl':'Qwen3-VL-8B','gemma3_4b':'Gemma-3-4B','qwen35_9b':'Qwen3.5-9B','gemma4_12b':'Gemma-4-12B'}
BLUE='#2874b2';ORANGE='#e38c38';GRAY='#8a919a'


def path_old(model,exp,mode='rank4'):
    if exp=='E6':
        d=pd.read_parquet(P0/'per_sample_results.parquet',filters=[('model_key','==',model)]);names=['A','B','HX_block','HX_rescue'] if mode=='rank4' else ['A','B',mode+'_block',mode+'_rescue']
    elif exp=='E5_clean':
        d=pd.DataFrame(read_jsonl(PATHS/model/'p0'/exp/'scored.jsonl'));names=['A','B','HX_r4_block','HX_r4_rescue']
    else:
        source={'E3':'p1_upstream','E4':'p2_swap','E5':'p3_blur'}[exp];l=21 if model=='qwen3vl' else 17
        names={'E3':['clean','steer_free','steer_block_HX_r4','rescue_HX_r4'],'E4':['T_clean',f'T_L{l}_swap',f'T_L{l}_clamp_HX',f'T_L{l}_replay_HX'],'E5':['T_native','T_blur64_free','T_blur64_block_HX_r4','T_native_rescue_HX_r4']}[exp]
        d=pd.DataFrame([r for r in read_jsonl(S7/source/f'scored_{model}.jsonl') if r['condition_name'] in names])
    d=d[d.condition_name.isin(names)].copy();d['condition_name']=d.condition_name.map(dict(zip(names,['A','B','HX_block','HX_rescue'])));return d


def frame(d,metric):
    if metric in ('MIRAGE','ABSTAIN','OTHER'):
        lbl=d.semantic_behavior.map(lambda x:'MIRAGE' if x in ('MIRAGE','ASSERT_ATTRIBUTE','ASSERTION') else x if x=='ABSTAIN' else 'OTHER');d=d.assign(value=100*lbl.eq(metric).astype(float))
    else:
        names={'margin':('none_margin','none_logit_margin'),'fixed_margin':('fixed_A_margin','none_margin_vs_clean_top_non_none')}[metric]
        field=next((x for x in names if x in d and d[x].notna().all()),None)
        if field is None:return None
        d=d.assign(value=d[field])
    return d.pivot(index='question_id',columns='condition_name',values='value').sort_index()


def path_stats():
    result=[];conditions=[];checks=[]
    for model in MODELS[:2]:
        for experiment in ('E3','E4','E5','E5_clean','E6'):
            p=PATHS/model/'p0'/experiment/'scored.jsonl'
            if not p.exists():continue
            data=pd.DataFrame(read_jsonl(p));old=path_old(model,experiment);ids=sorted(data.question_id.unique());assert len(ids)==2000 and set(ids)==set(old.question_id)
            groups=data.drop_duplicates('question_id').set_index('question_id').loc[ids,'source_image_id'];assert groups.nunique()==1768;boot=Boot(groups.to_numpy())
            p2=PATHS/model/'secondary'/experiment/'scored.jsonl'; secondary=pd.DataFrame(read_jsonl(p2)) if p2.is_file() else None
            for phase,d in [('p0',data),('secondary',secondary)]:
                if d is None:continue
                assert set(d.question_id)==set(ids)
                for arm,g in d.groupby('condition_name'):
                    assert len(g)==len(ids)
            for metric in ('margin','fixed_margin','MIRAGE','ABSTAIN','OTHER'):
                current=frame(data,metric); hist=frame(old,metric)
                if current is None:continue
                for phase,w in [('p0',current),('secondary',frame(secondary,metric) if secondary is not None else None),('historical',hist)]:
                    if w is None:continue
                    for arm in w.columns:
                        conditions.append({'model':model,'experiment':experiment,'phase':phase,'arm':arm,'n':len(ids),'metric':metric,**boot.estimate(w[arm].to_numpy())})
                matched_hist={k:frame(path_old(model,experiment,k),metric) for k in ('orth','full')} if experiment=='E6' else {}
                sec=frame(secondary,metric) if secondary is not None else None
                for direction in ('block','rescue'):
                    effects={};c_free=(current.B-current.A).to_numpy();h_free=(hist.B-hist.A).to_numpy() if hist is not None else None
                    def effect(w,arm):return (w.B-w[arm] if direction=='block' else w[arm]-w.A).to_numpy()
                    hn=effect(hist,'HX_'+direction) if hist is not None else None
                    hboot=boot.avg(hn) if hn is not None else None;hfb=boot.avg(h_free) if h_free is not None else None
                    effects['C_r4']=(effect(current,'C_r4_'+direction),c_free)
                    if experiment=='E5_clean':effects['HX_r4']=(effect(current,'HX_r4_'+direction),c_free)
                    if sec is not None:
                        sf=(sec.B-sec.A).to_numpy()
                        for arm in sec.columns:
                            if arm.endswith('_'+direction):effects[arm.removesuffix('_'+direction)]=(effect(sec,arm),sf)
                        controls=[v[0] for k,v in effects.items() if k.startswith('random_')]
                        if controls:effects['random_mean']=(np.mean(controls,axis=0),sf)
                    for family,(numerator,free) in effects.items():
                        nb,db=boot.avg(numerator),boot.avg(free);n=float(numerator.mean());d=float(free.mean());n_ci=ci(nb);d_ci=ci(db)
                        row={'model':model,'experiment':experiment,'family':family,'direction':direction,'metric':metric,'n':len(ids),'n_images':len(boot.groups),'free_effect':d,'free_ci95':d_ci,'shared_effect':n,'shared_ci95':n_ci,'normalized_pct':finite(safe_ratio(100*n,d)),'normalized_ci95':ci(safe_ratio(100*nb,db)),'near_zero_denominator':d_ci[0]<=0<=d_ci[1]}
                        # Use the mode-matched historical HX arms for replacement full and orthogonal.
                        h=matched_hist.get(family.removeprefix('C_'),hist)
                        hn=effect(h,'HX_'+direction) if h is not None else None
                        h_free=(h.B-h.A).to_numpy() if h is not None else None
                        hboot=boot.avg(hn) if hn is not None else None
                        hfb=boot.avg(h_free) if h_free is not None else None
                        if hn is not None:
                            row['HX_mode']=family.removeprefix('C_') if family in ('C_full','C_orth') else 'rank4'
                            row['near_zero_HX']=ci(hboot)[0]<=0<=ci(hboot)[1]
                            row.update(HX_effect=float(hn.mean()),HX_effect_ci95=ci(hboot),HX_free_effect=float(h_free.mean()),HX_normalized_pct=finite(safe_ratio(100*hn.mean(),h_free.mean())),HX_normalized_ci95=ci(safe_ratio(100*hboot,hfb)),retention=finite(safe_ratio(n,hn.mean())),retention_ci95=ci(safe_ratio(nb,hboot)),difference_vs_HX=float((numerator-hn).mean()),difference_vs_HX_ci95=ci(boot.avg(numerator-hn)))
                        if 'random_mean' in effects and family=='C_r4':
                            r,rf=effects['random_mean'];rb=boot.avg(r);row.update(matched_random_effect=float(r.mean()),matched_random_ci95=ci(rb),matched_random_normalized_pct=finite(safe_ratio(100*r.mean(),rf.mean())),difference_vs_random=float((numerator-r).mean()),difference_vs_random_ci95=ci(boot.avg(numerator-r)),matched_random_normalized_ci95=ci(safe_ratio(100*rb,boot.avg(rf))))
                        row['valid_ratio_draws']=int(np.sum(np.abs(db)>1e-12))
                        result.append(row)
                for arm in ('A','B'):
                    if hist is not None:checks.append({'model':model,'experiment':experiment,'metric':metric,'baseline':arm,'replay':float(current[arm].mean()),'historical':float(hist[arm].mean()),'paired_delta':float((current[arm]-hist[arm]).mean()),'paired_delta_ci95':ci(boot.avg((current[arm]-hist[arm]).to_numpy()))})
    worker=[r for phase in ('p0','secondary') for r in read_json(SUM/'paths'/f'{phase}.json')['results']]
    def key(r):return (r['model'],'E6' if r['experiment']=='E8' else r['experiment'],r['family'],r['direction'],r['metric'])
    w={key(r):r for r in worker}
    assert len(w)==len(result)==792 and set(w)=={key(r) for r in result}
    for r in result:
        ref=w[key(r)]
        assert np.isclose(r['shared_effect'],ref['absolute_effect'],atol=1e-10)
        assert np.isclose(r['free_effect'],ref['free'],atol=1e-10)
        assert np.allclose(r['shared_ci95'],ref['absolute_ci'],atol=1e-10)
    return result,conditions,checks


def pct(x):return '—' if x is None or not np.isfinite(x) else f'{x:.2f}'
def intv(v):return '—' if not v or v[0] is None else f'[{v[0]:.2f}, {v[1]:.2f}]'
def tex(s):return str(s).replace('_','\\_').replace('%','\\%').replace('−','-').replace('—','--')

def table_file(path,headers,rows,caption):
    col='l'*2+'r'*(len(headers)-2)
    text=['% Generated from actual paired results. Requires booktabs and graphicx.']
    # Several tables contain more rows than fit on a single paper page.
    for offset in range(0,len(rows),20):
        part=rows[offset:offset+20]
        text.extend([r'\begin{table*}[t]',r'\centering',r'\small',r'\resizebox{\textwidth}{!}{%',rf'\begin{{tabular}}{{{col}}}',r'\toprule',' & '.join(map(tex,headers))+r' \\',r'\midrule'])
        text.extend(' & '.join(tex(x) for x in row)+r' \\' for row in part)
        text.extend([r'\bottomrule',r'\end{tabular}}',r'\caption{'+caption+f' (Part {offset//20+1} of {(len(rows)+19)//20}).'+'}',r'\end{table*}'])
    path.write_text('\n'.join(text)+'\n')


def render():
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    core=read_json(SUM/'core_results.json') if (SUM/'core_results.json').exists() else {'effects':[],'conditions':[],'scored_stages':{}}
    path,conditions,checks=path_stats();write_json(SUM/'path_results_signed_retention.json',{'draws':10000,'seed':0,'effects':path,'conditions':conditions,'baseline_checks':checks})
    if path:write_csv(SUM/'path_effects.csv',path)
    # Main paper comparison uses the actual native / historic pair and the intervention effect direction.
    combined=[]
    for r in core['effects']:
        if r['arm']=='archived_C_full':continue
        combined.append({'model':DISPLAY[r['model']],'experiment':r['experiment']+' '+r['arm'],'metric':r['metric'],'original_HX_effect':r['HX_effect'],'shared_C_effect':r['shared_effect'],'matched_random_effect':r['matched_random_effect'],'effect_retention':r['retention'],'retention_ci95':r['retention_ci95'],'C_effect_ci95':r['shared_ci95'],'C_observed':r['C_value'],'native_observed':r['native_value'],'n':r['n'],'unit':'logits' if r['metric']=='margin' else 'pp','normalized_C':None,'normalized_HX':None,'HX_effect_ci95':r['HX_effect_ci95'],'random_effect_ci95':r['matched_random_ci95'],'difference_vs_HX':r['difference_vs_HX'],'difference_vs_HX_ci95':r['difference_vs_HX_ci95'],'difference_vs_random':r['difference_vs_matched_random'],'difference_vs_random_ci95':r['difference_vs_random_ci95'],'near_zero_HX':r['near_zero_HX']})
    for r in path:
        if r['family'].startswith('random_') and r['family']!='random_mean':continue
        combined.append({'model':DISPLAY[r['model']],'experiment':('E8 E6' if r['family'].startswith('split_') else r['experiment'])+' '+r['family']+' '+r['direction'],'metric':r['metric'],'original_HX_effect':r.get('HX_effect'),'shared_C_effect':r['shared_effect'],'matched_random_effect':r.get('matched_random_effect'),'effect_retention':r.get('retention'),'retention_ci95':r.get('retention_ci95'),'C_effect_ci95':r['shared_ci95'],'C_observed':None,'native_observed':None,'n':r['n'],'unit':'logits' if 'margin' in r['metric'] else 'pp','normalized_C':r['normalized_pct'],'normalized_HX':r.get('HX_normalized_pct'),'HX_effect_ci95':r.get('HX_effect_ci95'),'random_effect_ci95':r.get('matched_random_ci95'),'difference_vs_HX':r.get('difference_vs_HX'),'difference_vs_HX_ci95':r.get('difference_vs_HX_ci95'),'difference_vs_random':r.get('difference_vs_random'),'difference_vs_random_ci95':r.get('difference_vs_random_ci95'),'near_zero_HX':r.get('near_zero_HX'),'near_zero_free':r['near_zero_denominator'],'normalized_C_ci95':r['normalized_ci95']})
    if combined:write_csv(SUM/'CORE_COMPARISON.csv',combined);write_json(SUM/'CORE_COMPARISON.json',combined)
    t1=[]
    for model in MODELS:
        for exp in ('E1','E1_extension','E2_ORIG','E2_AUDIT'):
            d={r['arm']:r for r in core['conditions'] if r['model']==model and r['experiment']==exp}
            if 'C_rank4' not in d:continue
            for arm in ('native','historical_native','HX_full','C_full','HX_rank4','C_rank4','HX_orth','C_orth'):
                if arm in d:
                    r=d[arm];t1.append([DISPLAY[model],exp,arm,str(r['n']),pct(r['MIRAGE']),pct(r['ABSTAIN']),pct(r['OTHER']),intv(r['MIRAGE_ci95']),pct(r.get('literal_none')),pct(r.get('margin'))])
    if t1:table_file(TABLE/'Table1_shared.tex',['Model','Test','Arm','N','MIRAGE','ABSTAIN','OTHER','MIRAGE CI','Literal None','Margin'],t1,'Shared-head sufficiency and necessity. Rates are percentages; image-cluster paired bootstrap intervals use 10,000 draws.')
    contrasts=[]
    for model in MODELS[:2]:
        for exp in ('E2_ORIG','E2_AUDIT'):
            d={r['arm']:r for r in core['conditions'] if r['model']==model and r['experiment']==exp}
            rv=[r['MIRAGE'] for a,r in d.items() if a.startswith('random_rank4_')]
            pair=next(r for r in core['paired_checks'] if r['model']==model and r['experiment']==exp and r['contrast']=='C_rank4_minus_orth')
            contrasts.append([DISPLAY[model],exp,pair['n'],f'{min(rv):.2f}--{max(rv):.2f}',pct(d['C_orth']['MIRAGE']),pct(d['C_rank4']['MIRAGE']),pct(pair['estimate']),intv(pair['ci95'])])
    table_file(TABLE/'Table1_necessity_contrast_shared.tex',['Model','Prompt','N','Random range','Orth','Rank-4','Excess (pp)','95% CI'],contrasts,'Paired necessity contrast and five-seed matched random range.')
    def path_table(exps,file,caption):
        rows=[]
        for r in path:
            if r['experiment'] not in exps or r['family'] not in (('C_r4','C_orth','C_full','random_mean') if file=='Table28_shared.tex' else ('C_r4',)) or r['metric'] not in ('margin','ABSTAIN','MIRAGE','fixed_margin'):continue
            rows.append([DISPLAY[r['model']],r['experiment']+' '+r['family']+' '+r['direction']+' '+r['metric'],pct(r['free_effect']),pct(r.get('HX_normalized_pct')),pct(r['normalized_pct']) if not r['near_zero_denominator'] else '—',intv(r['normalized_ci95']) if not r['near_zero_denominator'] else '—',pct(r.get('matched_random_normalized_pct')),pct(100*r['retention']) if r.get('retention') is not None and not r.get('near_zero_HX') else '—',pct(r['shared_effect']),intv(r['shared_ci95'])])
        if rows:table_file(TABLE/file,['Model','Path / outcome','Free','HX (%)','C (%)','CI','Random (%)','Retained (%)','Abs. effect','Abs. CI'],rows,caption)
    path_table(('E5','E5_clean','E6'),'Table3B_shared.tex','Scene path blocking and rescue using the shared Rank-4 heads.')
    path_table(('E3','E4','E5','E6'),'Table13_shared.tex','Signed path effects and effect retention of the shared heads.')
    path_table(('E6',),'Table28_shared.tex','Background replacement: dynamic and fixed competitor margin and semantic behavior.')
    dis=[]
    audit=read_json(SUM/'final_audit.json')
    for r in core['effects']:
        if r['arm'].startswith('disjoint_') and r['metric']=='MIRAGE':
            seed=r['arm'].split('_')[1];meta=audit['models'][r['model']]['split_seeds'][seed]
            dis.append([DISPLAY[r['model']],r['experiment'],seed,meta['n'],meta['overlap_with_main'],str(r['n']),pct(r['C_value']),pct(r['shared_effect']),intv(r['shared_ci95']),pct(100*r['retention']) if r['retention'] is not None else '—'])
    for r in path:
        if r['family'].startswith('split_') and r['metric'] in ('margin','fixed_margin','ABSTAIN','MIRAGE'):
            seed=r['family'].split('_')[1];meta=audit['models'][r['model']]['split_seeds'][seed]
            dis.append([DISPLAY[r['model']],r['experiment']+' '+r['direction']+' '+r['metric'],seed,meta['n'],meta['overlap_with_main'],str(r['n']),pct(r['normalized_pct']),pct(r['shared_effect']),intv(r['shared_ci95']),pct(100*r['retention']) if r['retention'] is not None else '—'])
    if dis:table_file(TABLE/'Table_disjoint_shared.tex',['Model','Test / outcome','Seed','Heads','Main overlap','N','Rate or ratio','Effect','Effect CI','Retained (%)'],dis,'Three disjoint MAttr localization splits; original frozen X/AUDIT subspaces were reused.')
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    # Sufficiency and necessity in absolute MIRAGE rate.
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,exp,title in zip(axes,['E1','E2_ORIG','E2_AUDIT'],['Cross-modal sufficiency','ORIG clean abstention','AUDIT clean abstention']):
        for j,m in enumerate(MODELS[:2]):
            d={r['arm']:r for r in core['conditions'] if r['model']==m and r['experiment']==exp}
            names=['native' if exp=='E1' else 'historical_native','HX_rank4','C_rank4'];cols=[GRAY,BLUE,ORANGE]
            for k,(arm,color) in enumerate(zip(names,cols)):
                if arm not in d:continue
                rr=d[arm];val=rr['MIRAGE'];lo,hi=rr['MIRAGE_ci95'];ax.bar(j+(k-1)*.25,val,.23,color=color,label=arm if j==0 else None);ax.errorbar(j+(k-1)*.25,val,yerr=[[max(0,val-lo)],[max(0,hi-val)]],fmt='none',ecolor='black',capsize=2,lw=.8)
        ax.set_title(title);ax.set_xticks([0,1],['Qwen3-VL','Gemma3']);ax.set_ylim(0,105);ax.set_ylabel('MIRAGE (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    if handles:fig.legend(handles,['Native','Original HX Rank-4','Shared C Rank-4'],loc='outside upper center',ncol=3,frameon=False)
    fig.savefig(FIG/'sufficiency_necessity.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),sharey=True,constrained_layout=True)
    for ax,direction in zip(axes,('block','rescue')):
        for i,exp in enumerate(('E3','E4','E5','E6')):
            for j,model in enumerate(MODELS[:2]):
                r=next((x for x in path if x['model']==model and x['experiment']==exp and x['direction']==direction and x['metric']=='margin' and x['family']=='C_r4'),None)
                if r is None:continue
                y=i*2+j;v=r['normalized_pct'];lo,hi=r['normalized_ci95'];hx=r.get('HX_normalized_pct');ax.errorbar(v,y-.12,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt='o',color=ORANGE,capsize=2,label='Shared C' if i==j==0 else None)
                if hx is not None:
                    hl,hh=r['HX_normalized_ci95'];ax.errorbar(hx,y+.12,xerr=[[max(0,hx-hl)],[max(0,hh-hx)]],fmt='s',color=BLUE,capsize=2,label='Original HX' if i==j==0 else None)
                rv=r.get('matched_random_normalized_pct')
                if rv is not None:ax.scatter(rv,y,color=GRAY,marker='o',facecolors='none',label='Matched random' if i==j==0 else None)
        ax.axvline(0,color='black',lw=.7);ax.axvline(100,color='gray',ls='--',lw=.7);ax.set_xlabel('Signed fraction of free margin effect (%)');ax.set_title(direction.capitalize());ax.set_yticks(range(8),[f'{p} · {m}' for p in ('Steering','1D swap','Blur','Replacement') for m in ('Qwen','Gemma')]);ax.set_ylim(7.6,-.6)
    handles,labels=axes[0].get_legend_handles_labels()
    if handles:fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
    fig.savefig(FIG/'Figure3_shared_paths.pdf');plt.close(fig)
    # Sanity receipts are archived separately; report precisely which checks have completed.
    checks_core={}
    for f in (ROOT/'config').glob('core_sanity_*.json'):
        r=read_json(f);checks_core[r['model']]={'passed':r['passed'],'n':r['n'],'basis_sha256':r['basis_sha256'],'max_z_error':max((x['max_z_error'] for x in r['checks'] if x['max_z_error'] is not None),default=None),'receipt':str(f)}
        if r['model'] not in MODELS[:2]:checks_core[r['model']]['z_note']='No previously persisted extension z vector loaded; per-head projector verified.'
    path_sanity=ROOT/'config/paths/e0_report.json';write_json(ROOT/'sanity_check_report.json',{'core':checks_core,'paths':read_json(path_sanity) if path_sanity.exists() else None})
    from final_report import write_report
    write_report(core,path,conditions,checks,checks_core)
    print('published',len(combined),'core rows',len(path),'path rows',flush=True)

if __name__=='__main__':
    with (SUM/'publish.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX);render()
