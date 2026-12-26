"""Paired mediation inference on complete, identically ordered question cohorts."""
import argparse,json,sys,subprocess,os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from worker import OUT,BASE,S5,A,B,MODELS,rows,atomic,read,imports
sys.path.insert(0,str(OUT.parent/'p0_asserted_circuit_response'))
from paired_stats import Bootstrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REV='004acea2e23056bc79415cfa69b9f3ea4254e6d0'
BLUR=BASE/'MIRAGE_ACL_v29_full2000/s7_path_blocking/p3_blur/P3_BLUR_2000_SUMMARY.json'
PY=BASE/'torchcast_decision_deploy/.venv/bin/python'

def judge(model,gpus,smoke=False):
 imports();import tc_judge_helper
 folder=OUT/('smoke' if smoke else 'shards')/model;dest=OUT/('smoke_judging' if smoke else 'judging')/model;dest.mkdir(parents=True,exist_ok=True)
 target=dest/'scored.jsonl'
 if target.exists():return
 shards=sorted(folder.glob('shard_*_of_*'));assert shards and len(shards)==int(shards[0].name.rsplit('_',1)[1]);assert all((p/'done.json').exists() for p in shards)
 data=[r for p in shards for f in sorted(p.glob('*.jsonl')) for r in rows(f)];ids=set(read(shards[0]/'done.json')['qids']) if smoke else set(read(S5/'design_2000.json')['qids']);arms=set(read(shards[0]/'done.json')['arms']);keys=[(r['question_id'],r['condition_name']) for r in data];assert len(keys)==len(set(keys)) and set(keys)=={(q,a) for q in ids for a in arms}
 def local(cases,output,gpus):
  case_list=rows(cases);wanted={x['id']:x for x in case_list};ready={}
  # Reuse only bit-for-bit matching judge cases, official revision, same rubric.
  previous=S5/'judging'/model/'DECISIONS.jsonl'
  for prior in (previous,dest/'PENDING_DECISIONS.jsonl'):
   if not prior.exists():continue
   for r in rows(prior):
    item=wanted.get(r['id']);meta=r.get('_torchcast',{})
    if item and meta.get('revision')==REV and all(r.get(k)==v for k,v in item.items()):ready[r['id']]=r
  pending=[r for r in case_list if r['id'] not in ready];print(model,'judge cases',len(case_list),'cache hits',len(ready),flush=True)
  if pending:
   p=dest/'PENDING_CASES.jsonl';p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in pending));q=dest/'PENDING_DECISIONS.jsonl'
   subprocess.run([str(PY),str(BASE/'MIRAGE_C3_20261218/torchcast_local.py'),'--input',str(p),'--output',str(q),'--gpus',gpus,'--overwrite'],check=True,cwd=BASE/'torchcast_decision_deploy')
   for r in rows(q):assert r['_torchcast']['revision']==REV;ready[r['id']]=r
  assert set(ready)==set(wanted)
  output.write_text(''.join(json.dumps(ready[r['id']],ensure_ascii=False)+'\n' for r in case_list))
 with patch.object(tc_judge_helper,'run_torchcast',local):tc_judge_helper.score_rows_with_torchcast(data,dest,gpus)
 tmp=target.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(dict(r,judge_revision=REV),ensure_ascii=False,allow_nan=False)+'\n' for r in data));tmp.replace(target)
 print(model,'judged',len(data),flush=True)

def pair_stats(boot,delta,free=None):
 delta=np.asarray(delta,float);d=boot.avg(delta);mean=float(delta.mean());ci=np.quantile(d,[.025,.975]);r=dict(absolute_effect=mean,absolute_ci_low=float(ci[0]),absolute_ci_high=float(ci[1]),paired_p=boot.test(delta))
 if free is not None:
  f=np.asarray(free,float);fb=boot.avg(f);fmean=float(f.mean());fci=np.quantile(fb,[.025,.975]);valid=np.abs(fb)>1e-12;ratios=100*d[valid]/fb[valid]; unstable=bool(fci[0]<=0<=fci[1] or abs(fmean)<1e-12)
  r.update(free_effect=fmean,free_ci_low=float(fci[0]),free_ci_high=float(fci[1]),normalized_pct=100*mean/fmean if abs(fmean)>1e-12 else None,ratio_ci_low=float(np.quantile(ratios,.025)) if len(ratios) else None,ratio_ci_high=float(np.quantile(ratios,.975)) if len(ratios) else None,valid_bootstrap=int(valid.sum()),unstable_ratio=unstable)
 return r

def final():
 (OUT/'figures').mkdir(exist_ok=True)
 data=pd.concat([pd.read_json(OUT/'judging'/m/'scored.jsonl',lines=True,dtype={'question_id':str,'image_id':str}) for m in MODELS],ignore_index=True);data['semantic_label']=np.where(data.semantic_behavior.isin(['MIRAGE','ASSERT_ATTRIBUTE','ASSERTION']),'ASSERT_ATTRIBUTE',np.where(data.semantic_behavior=='ABSTAIN','ABSTAIN','OTHER'));data.to_parquet(OUT/'per_sample_results.parquet',index=False)
 allstats=[];seedstats=[];transitions=[];conditions=[];diffs=[];historical=[];margin_dist=[]
 for m,d in data.groupby('model_key'):
  w=d.pivot(index='question_id',columns='condition_name',values=['semantic_label','none_margin','fixed_A_margin','z']);assert len(w)==2000 and not w.isna().any().any();img=d.drop_duplicates('question_id').set_index('question_id').loc[w.index].image_id.to_numpy();boot=Bootstrap(img)
  behaviors=w['semantic_label'];hist=pd.DataFrame(rows(S5/f's5_2000_scored_{m}.jsonl'));hist=hist[hist.condition_name.isin([A,B])]
  for arm in w['semantic_label'].columns:
   l=behaviors[arm];conditions.append(dict(model=m,arm=arm,n=len(w),n_images=len(set(img)),mirage_pct=100*l.eq('ASSERT_ATTRIBUTE').mean(),abstain_pct=100*l.eq('ABSTAIN').mean(),other_pct=100*l.eq('OTHER').mean(),mean_z=w['z',arm].astype(float).mean(),mean_margin=w['none_margin',arm].astype(float).mean()))
  for arm,source in [('A',A),('B',B)]:
   h=hist[hist.condition_name==source].set_index('question_id').loc[w.index];assert len(h)==2000
   historical.append(dict(model=m,arm=arm,historical_mirage_pct=100*h.semantic_behavior.eq('MIRAGE').mean(),fresh_mirage_pct=100*behaviors[arm].eq('ASSERT_ATTRIBUTE').mean(),historical_z=h.z.mean(),fresh_z=w['z',arm].astype(float).mean(),answer_exact_pct=100*(h.response.to_numpy()==d[d.condition_name==arm].set_index('question_id').loc[w.index].response.to_numpy()).mean()))
  out={'margin':w['none_margin'].astype(float),'fixed_margin':w['fixed_A_margin'].astype(float),'z':w['z'].astype(float),'abstention':100*behaviors.eq('ABSTAIN').astype(float),'MIRAGE':-100*behaviors.eq('ASSERT_ATTRIBUTE').astype(float)}
  families=['HX','orth','full','style']+[f'{n}_{i}' for n in ('layer_matched','norm_matched') for i in range(5)]
  group={'layer_matched':[f'layer_matched_{i}' for i in range(5)],'norm_matched':[f'norm_matched_{i}' for i in range(5)]}
  for metric,values in out.items():
   free=(values.B-values.A).to_numpy();free_p=boot.test(free);effects={}
   for family in families:
    for direction in ('block','rescue'):
     y=values[f'{family}_{direction}'];delta=(values.B-y if direction=='block' else y-values.A).to_numpy();effects[family,direction]=delta
     stats=pair_stats(boot,delta,free);entry=dict(model=m,metric=metric,family=family,direction=direction,n=len(w),n_images=len(set(img)),free_p=free_p,**stats);allstats.append(entry)
     if family.startswith(('layer_matched_','norm_matched_')):seedstats.append(dict(**entry,seed=int(family[-1]),overlap=read(OUT/'config'/'design_audit.json')['models'][m]['overlap'][family]))
   for family,keys in group.items():
    for direction in ('block','rescue'):
     arr=np.stack([effects[k,direction] for k in keys]);stats=pair_stats(boot,arr.mean(0),free);means=arr.mean(1);allstats.append(dict(model=m,metric=metric,family=family,direction=direction,n=len(w),n_images=len(set(img)),seed_mean=float(means.mean()),seed_sd=float(means.std(ddof=1)),seed_min=float(means.min()),seed_max=float(means.max()),seed_ratio_sd=float(100*means.std(ddof=1)/abs(free.mean())) if abs(free.mean())>1e-12 else None,seed_ratio_min=float(np.min(100*means/free.mean())) if abs(free.mean())>1e-12 else None,seed_ratio_max=float(np.max(100*means/free.mean())) if abs(free.mean())>1e-12 else None,free_p=free_p,**stats));effects[family,direction]=arr.mean(0)
   for family in ('layer_matched','norm_matched','orth','full','style'):
    for direction in ('block','rescue'):
     diff=effects['HX',direction]-effects[family,direction];diffs.append(dict(model=m,metric=metric,comparison='HX - '+family,direction=direction,**pair_stats(boot,diff,free)))
   if metric=='margin':
    for direction in ('block','rescue'):
     x=effects['HX',direction];margin_dist.append(dict(model=m,direction=direction,mean=float(x.mean()),median=float(np.median(x)),sd=float(x.std(ddof=1)),q01=float(np.quantile(x,.01)),q99=float(np.quantile(x,.99)),trimmed_1_99_mean=float(np.sort(x)[20:-20].mean())))
  trans=np.char.add(np.char.add(behaviors.A.to_numpy(str),'→'),behaviors.B.to_numpy(str))
  for tr in sorted(set(trans)):
   mask=trans==tr;b=Bootstrap(img[mask]);
   for family in families:
    for direction,label in [('block','ASSERT_ATTRIBUTE'),('rescue','ABSTAIN')]:
     val=behaviors[f'{family}_{direction}'].eq(label).to_numpy()[mask].astype(float)*100
     lo,hi=b.ci(val);transitions.append(dict(model=m,transition=tr,family=family,direction=direction,outcome=label,n=int(mask.sum()),n_images=len(set(img[mask])),rate_pct=float(val.mean()),ci_low=lo,ci_high=hi))
 t=pd.DataFrame(allstats);t.to_csv(OUT/'mediation_summary.csv',index=False);pd.DataFrame(seedstats).to_csv(OUT/'random_seed_results.csv',index=False);pd.DataFrame(transitions).to_csv(OUT/'behavior_transition_results.csv',index=False);pd.DataFrame(conditions).to_csv(OUT/'condition_summary.csv',index=False);pd.DataFrame(diffs).to_csv(OUT/'paired_control_differences.csv',index=False);pd.DataFrame(historical).to_csv(OUT/'baseline_parity.csv',index=False);pd.DataFrame(margin_dist).to_csv(OUT/'margin_distribution.csv',index=False)
 (OUT/'bootstrap_results.json').write_text(json.dumps(dict(draws=10000,seed=0,ratio='ratio of paired bootstrap means, no clipping',test='two-sided cluster sign randomization',results=t.replace({np.nan:None}).to_dict('records'),paired_differences=diffs),indent=2,allow_nan=False))
 blur=read(BLUR);comparison=[]
 for m in MODELS:
  old=blur['models'][m]['part_A']
  for metric,key in [('margin','none_margin'),('abstention','abstain')]:
   for direction,field,arm in [('block','attenuation_pct','T_blur64_block_HX_r4'),('rescue','rescue_pct','T_native_rescue_HX_r4')]:
    v=old[field][arm][key] if direction=='block' else old[field][key];comparison.append(dict(model=m,background='blur',metric=metric,direction=direction,normalized_pct=v['mean'],ratio_ci_low=v['ci95'][0],ratio_ci_high=v['ci95'][1],free_effect=old['blur_restoration']['T_blur64_free'][key]['mean'],protocol='Historical black mask; archived question-bootstrap CI'))
    r=t[(t.model==m)&(t.metric==metric)&(t.family=='HX')&(t.direction==direction)].iloc[0];comparison.append(dict(model=m,background='replacement',metric=metric,direction=direction,normalized_pct=r.normalized_pct,ratio_ci_low=r.ratio_ci_low,ratio_ci_high=r.ratio_ci_high,free_effect=r.free_effect,protocol='Meanfill mask; image-cluster CI'))
 pd.DataFrame(comparison).to_csv(OUT/'blur_comparison.csv',index=False)
 def save(fig,name):
  for ext in ('pdf','png'):fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=350,bbox_inches='tight')
  plt.close(fig)
 colors=['#4477AA','#EE8866'];c=pd.DataFrame(conditions);fig,ax=plt.subplots(figsize=(5.5,3));c=c[c.arm.isin(['A','B','HX_block','HX_rescue'])];c.pivot(index='arm',columns='model',values='mirage_pct').loc[['A','B','HX_block','HX_rescue']].plot.bar(ax=ax,color=colors);ax.set_ylabel('MIRAGE (%)');ax.set_xlabel('');fig.tight_layout();save(fig,'A_mirage')
 fig,axes=plt.subplots(1,2,figsize=(7,3));compar=pd.DataFrame(comparison)
 for ax,metric in zip(axes,('margin','abstention')):
  q=compar[compar.metric==metric].reset_index(drop=True)
  for i,r in q.iterrows():ax.errorbar(r.normalized_pct,i,xerr=[[max(0,r.normalized_pct-r.ratio_ci_low)],[max(0,r.ratio_ci_high-r.normalized_pct)]],fmt='o',color=colors[MODELS.index(r.model)]) if np.isfinite(r.normalized_pct) else None
  ax.set_yticks(range(len(q)),[f'{r.model} {r.background} {r.direction}' for r in q.itertuples()],fontsize=6);ax.axvline(0,color='gray',ls=':');ax.set_title(metric);ax.set_xlabel('Percentage of free effect')
 fig.tight_layout();save(fig,'B_blur_comparison')
 fig,axes=plt.subplots(1,2,figsize=(7,3));
 for ax,m in zip(axes,MODELS):
  q=t[(t.model==m)&(t.metric=='margin')&t.family.isin(['HX','orth','full','layer_matched','norm_matched','style'])];q.pivot(index='family',columns='direction',values='normalized_pct').plot.bar(ax=ax,color=colors);ax.set_title(m);ax.set_ylabel('Margin mediation (%)');ax.tick_params(axis='x',labelsize=7)
 fig.tight_layout();save(fig,'C_control_comparison')
 main=t[(t.family=='HX')&t.metric.isin(['margin','abstention','MIRAGE'])];lines=['# 真实照片替换因果中介','严格保留 Table 19 的 mean-filled box 与原始背景配对。干预 H_X 全部 32 heads；读出 H_T∩H_X。原 Table 13 动态 max-None margin，另存固定 A 竞争 token 的敏感性数据。所有干预作用于 live pre-WO t*，保留干预后的 prefill cache。','|模型|指标|方向|自由效应|绝对效应|归一化比率%|95% CI|','|---|---|---|---:|---:|---:|---|'];tex=['\\begin{tabular}{llrrr}\\toprule Model & Outcome & Free & Block & Rescue \\\\ \\midrule'];english=[]
 for r in main.itertuples():
  lines.append(f'|{r.model}|{r.metric}|{r.direction}|{r.free_effect:.3f}|{r.absolute_effect:.3f}|{r.normalized_pct:.1f}|[{r.ratio_ci_low:.1f}, {r.ratio_ci_high:.1f}]|');english.append(f'{r.model} {r.metric} {r.direction} recovered/blocked {r.normalized_pct:.1f}% of the free effect (95% CI [{r.ratio_ci_low:.1f}, {r.ratio_ci_high:.1f}])')
 for (m,k),g in main.groupby(['model','metric']):
  a=g.set_index('direction');tex.append(f'{m.replace("_"," ")} & {k} & {a.loc["block","free_effect"]:.2f} & {a.loc["block","normalized_pct"]:.1f} & {a.loc["rescue","normalized_pct"]:.1f} \\\\')
 lines+=['## 对照与科学判断']
 for r in pd.DataFrame(diffs).query("metric in ['margin','abstention'] and comparison in ['HX - layer_matched','HX - orth']").itertuples():lines.append(f'- {r.model} {r.metric} {r.direction} {r.comparison}: {r.absolute_effect:+.3f} [{r.absolute_ci_low:.3f}, {r.absolute_ci_high:.3f}]，cluster paired p={r.paired_p:.4g}。')
 for model in MODELS:
  main_m=main[main.model==model].set_index(['metric','direction'])
  lines.append(f"- {model}: margin block/rescue 分别为 {main_m.loc[('margin','block'),'normalized_pct']:.1f}% / {main_m.loc[('margin','rescue'),'normalized_pct']:.1f}%；实际弃答的 block/rescue 分别为 {main_m.loc[('abstention','block'),'normalized_pct']:.1f}% / {main_m.loc[('abstention','rescue'),'normalized_pct']:.1f}%。")
  ddf=pd.DataFrame(diffs);check=ddf[(ddf.model==model)&(ddf.metric=='margin')&(ddf.comparison=='HX - layer_matched')];orth=ddf[(ddf.model==model)&(ddf.metric=='margin')&(ddf.comparison=='HX - orth')]
  lines.append('  margin 的双方向 matched-random 配对差均显著为正。' if (check.absolute_ci_low>0).all() else '  matched-random 比较至少有一个方向无法确认优势。')
  lines.append('  rank-4 双方向均显著强于正交补。' if (orth.absolute_ci_low>0).all() else '  rank-4 与正交补比较至少一个方向未显示明确优势。')
  tr=pd.DataFrame(transitions);tr=tr[(tr.model==model)&(tr.transition=='ASSERT_ATTRIBUTE→ABSTAIN')&(tr.family=='HX')]
  for row in tr.itertuples():lines.append(f'  A 断言、B 弃答样本，{row.direction} 的描述性翻转比例 {row.rate_pct:.2f}% (n={row.n})。')
 core=main[(main.metric=='margin')];lines.append('两个模型的 margin block 和 rescue 绝对效应均为正且 CI 排除零，支持真实背景替换与 blur 共享部分弃答通路。' if (core.absolute_ci_low>0).all() else '两模型未在全部主 margin 方向得到同向且可靠的因果证据，不能直接推广 blur 的通路结论。')
 lines+=['## 一致性及结论边界','baseline_parity.csv 与原 Table 19 对照；生成 batch 的 BF16 舍入及不同重放可能造成输出差异。行为分层为描述性，不用于主因果估计。归一化比例不作截断，若自由效应 CI 包含零则以绝对效应解释。Random 的跨 seed CI 使用每题五 seed 平均后按图像重采样。Blur 的历史统计使用黑遮罩与其原协议，不能将两种比例解释为完全相同的机制强度。','## English results','; '.join(english)+'. The control contrasts and their paired intervals delimit circuit specificity.','## English appendix','We interchange only the development-fitted rank-four subspace at the final prompt position on every selected head, sequentially during the actual generation prefill. The free, blocking and rescue effects are paired over 2,000 original image/question pairs. Intervals are image-cluster bootstrap ratio-of-means estimates (10,000 draws; seed 0), with paired image-cluster sign randomization tests.']
 (OUT/'report.md').write_text('\n\n'.join(lines)+'\n');(OUT/'paper_table.tex').write_text('\n'.join(tex+['\\bottomrule\\end{tabular}'])+'\n');print('Mediation complete',len(data),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--judge',choices=MODELS);p.add_argument('--gpus');p.add_argument('--smoke',action='store_true');a=p.parse_args();judge(a.judge,a.gpus,a.smoke) if a.judge else final()
