import json,sys,itertools,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import rankdata
from paired_stats import Bootstrap,summary
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent; BASE=OUT.parents[1]
sys.path.insert(0,str(BASE/'MIRAGE_ACL_main_push_supplements/scripts'))
from common import load_frozen_manifest
MODELS=('qwen3vl','gemma3_4b'); VIEWS=('O','S','T','X'); PAIRS=(('T','O'),('T','S'),('S','O'),('T','X'))
E1=BASE/'MIRAGE_ACL_supp_v25/E1_bridge/per_item_scores.parquet'; P0=BASE/'MIRAGE_ACL_supp_v25_P0/scripts'; S5=BASE/'MIRAGE_ACL_v29_full2000/s5_bg_semantic'; S1=BASE/'MIRAGE_ACL_v29_full2000/s1_nonblack'

def read(p):return [json.loads(l) for l in open(p)]
def label(s):return 'ASSERT_ATTRIBUTE' if s in ('MIRAGE','ASSERTION','ASSERT_ATTRIBUTE') else 'ABSTAIN' if s=='ABSTAIN' else 'OTHER'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load():
 e=pd.read_parquet(E1);md=torch.load(P0/'p0_dmd_cache.pt',map_location='cpu',weights_only=False); design=json.load(open(S5/'design_2000.json'))['rows']; records=[];audit={};robust=[]
 for m in MODELS:
  man=load_frozen_manifest(m); qids=set(man['cfg']['holdout_qids']); assert len(qids)==2000
  native_path=man['root']/'results/Native/scored.jsonl';native={(r['question_id'],r['condition']):r for r in read(native_path) if r['question_id'] in qids and r['arm']=='M'}
  sham_path=man['root']/'results/NativeSExpanded/SCORED.jsonl';native.update({(r['question_id'],'S'):r for r in read(sham_path) if r['question_id'] in qids and r['arm']=='M'})
  orig=e[(e.model==m)&(e.prompt=='ORIG')]; cached={(r.id,r.view):r for r in orig.itertuples()}; assert set(cached)==set(itertools.product(qids,('O','S','T')))
  s5_path=S5/f's5_2000_scored_{m}.jsonl';s5={(r['question_id'],r['condition_name']):r for r in read(s5_path)}
  margin_path=P0/f'prefill_cache_{m}.pt'; margins=torch.load(margin_path,map_location='cpu',weights_only=False)['gqa_out']
  s1_path=S1/f'nonblack_2000_scored_{m}.jsonl';nonblack={(r['question_id'],r['condition_name']):r for r in read(s1_path)}
  disagreements=[]; zerr=[]
  for q in sorted(qids):
   item=design[q];box=item['target_box_xyxy'];im=Image.open(item['images']['O_bg0']);w,h=im.size;im.close();area=(min(w,box[2])-max(0,box[0]))*(min(h,box[3])-max(0,box[1])); assert area>0
   for v in VIEWS:
    if v!='X':
     a=cached[q,v];n=native[q,v];p=md[m]['gqa_holdout_scores'][q,v]; sem=label(a.behavior); assert sem==label(n['semantic_behavior']),(m,q,v,sem,n['semantic_behavior']); z=a.z; lr=a.s; assert abs(lr-p['s_LR'])<1e-5
     r=dict(z=z,sMD=p['s_MD'],sLR=lr,None_margin=margins[q,v]['none_logit_margin'],generated_answer=n['response'],semantic_label=sem,z_source='E1',score_source='P0 frozen MD and LR; P0 cached margin',judge_revision=n.get('judge_revision',n.get('semantic_revision')))
     if v in ('O','T'):
      other=s5[q,v+'_bg0'];zerr.append(z-other['z']);disagreements.append(sem!=label(other['semantic_behavior']))
    else:
     x=s5[q,'X_ORIG'];r=dict(z=x['z'],sMD=x['s_MD'],sLR=x['s_LR'],None_margin=x['none_logit_margin'],generated_answer=x['response'],semantic_label=label(x['semantic_behavior']),z_source='S5',score_source='S5 E3 direction and max-None margin; X scores not mixed in mechanism correlations',judge_revision=x['judge_revision'])
    shared=dict(model=m,question_id=q,image_id=item['source_image_id'],attribute_type=item['property'],target_box_area=area,target_box_fraction=area/(w*h),view=v)
    records.append(dict(**shared,**r))
   for fill in ('meanfill','graynoise'):
    for v in ('O','S','T'):
     if v=='O':rr=s5[q,'O_bg0']
     else:rr=nonblack[q,f'{v}_{fill}']
     robust.append(dict(model=m,question_id=q,image_id=item['source_image_id'],attribute_type=item['property'],fill=fill,view=v,z=rr['z'],semantic_label=label(rr['semantic_behavior'])))
  audit[m]=dict(revision=man['revision'],basis=str(man['basis_path']),shared_heads=man['shared_indices'],source_hashes={str(p):sha(p) for p in (E1,native_path,sham_path,s5_path,s1_path,margin_path,P0/'p0_dmd_cache.pt')},E1_vs_S5_OT_z_mean_delta=float(np.mean(zerr)),E1_vs_S5_OT_z_max_abs=float(np.max(np.abs(zerr))),E1_vs_S5_OT_behavior_disagreements=int(sum(disagreements)),native_E1_behavior_exact=True)
 df=pd.DataFrame(records); assert not df.duplicated(['model','question_id','view']).any() and len(df)==16000
 df.to_parquet(OUT/'per_sample_results.parquet',index=False);pd.DataFrame(robust).to_parquet(OUT/'nonblack_results.parquet',index=False)
 (OUT/'provenance.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False));return df,pd.DataFrame(robust),audit

def masks(w):
 a={v:w['semantic_label',v].eq('ASSERT_ATTRIBUTE') for v in w['semantic_label'].columns}
 return {'C0':np.ones(len(w),bool),'C1':a['T'],'C2':a['T']&a['O'],'C3':a['T']&a['S'],'C4':a['T']&a['S']&a['O'],'C5':w['semantic_label','T'].eq('ABSTAIN'),'C6':a['O']&a['S']&a['T']&a['X'] if 'X' in a else np.zeros(len(w),bool)}

def analyze(df,robust,audit):
 stats=[];decomp=[];corr=[];strata=[]; consistency=[];distributions=[]
 for (model,fill),d in pd.concat([df.assign(fill='black'),robust],ignore_index=True).groupby(['model','fill']):
  values=['z','semantic_label']+(['sMD','sLR','None_margin'] if fill=='black' else [])
  w=d.pivot(index='question_id',columns='view',values=values);m=d.drop_duplicates('question_id').set_index('question_id').loc[w.index]; imgs=m.image_id.to_numpy(); ms=masks(w)
  if fill=='black':
   for v in VIEWS:consistency.append(dict(model=model,view=v,mean_z=float(w['z',v].mean()),assert_pct=100*float(w['semantic_label',v].eq('ASSERT_ATTRIBUTE').mean()),abstain_pct=100*float(w['semantic_label',v].eq('ABSTAIN').mean())))
  for sub,keep in ms.items():
   if fill!='black' and sub=='C6':continue
   for a,b in PAIRS:
    if b not in w['z'].columns:continue
    k=np.asarray(keep);r=summary(w['z',a][k],w['z',b][k],imgs[k]);stats.append(dict(model=model,fill=fill,subset=sub,contrast=a+'-'+b,**r))
  if fill!='black':continue
  for a,b in PAIRS[:2]:
   delta=(w['z',a]-w['z',b]).to_numpy(float);final=w['semantic_label','T'].to_numpy();initial=w['semantic_label',b].to_numpy()
   for family,groups in [('final_T',final),('transition',np.char.add(np.char.add(initial.astype(str),'→'),final.astype(str)))]:
    contributions=[]
    for g in sorted(set(groups)):
     k=groups==g;contribution=float(delta[k].sum()/len(delta));contributions.append(contribution)
     decomp.append(dict(model=model,contrast=a+'-'+b,family=family,group=g,n=int(k.sum()),n_images=len(set(imgs[k])),mean_delta=float(delta[k].mean()),weight=float(k.mean()),weighted_contribution=contribution,overall_delta=float(delta.mean()),share_pct=100*contribution/delta.mean() if abs(delta.mean())>1e-5 and (delta.mean()*contribution)>=0 else None))
    assert np.isclose(sum(contributions),delta.mean(),atol=1e-12)
   for x,y in zip(np.char.add(np.char.add(initial.astype(str),'→'),final.astype(str)),delta):distributions.append(dict(model=model,contrast=a+'-'+b,transition=x,delta=y))
  for sub,a,b in [('C2','T','O'),('C3','T','S'),('C4','T','S'),('C4','T','O')]:
   k=np.asarray(ms[sub]);boot=Bootstrap(imgs[k]);metrics={name:(w[name,a]-w[name,b]).to_numpy(float)[k] for name in ('sMD','sLR','z','None_margin')}
   for name,x in metrics.items():
    lo,hi=boot.ci(x);corr.append(dict(model=model,subset=sub,contrast=a+'-'+b,kind='mean_delta',x=name,y='',estimate=float(x.mean()),ci_low=lo,ci_high=hi,n=len(x)))
   for (x,xx),(y,yy) in itertools.combinations(metrics.items(),2):
    for rank in (False,True):
     point,ci=boot.corr(xx,yy,rank);corr.append(dict(model=model,subset=sub,contrast=a+'-'+b,kind='Spearman' if rank else 'Pearson',x=x,y=y,estimate=point,ci_low=ci[0],ci_high=ci[1],n=len(xx)))
   for key,group in [('baseline_margin',pd.qcut(w['None_margin',b].astype(float),4,labels=False,duplicates='drop')),('box_fraction',pd.qcut(m.target_box_fraction,4,labels=False,duplicates='drop')),('attribute',np.where(m.attribute_type=='color','color','noncolor'))]:
    for level in sorted(set(group)):
     kk=k&(np.asarray(group)==level);r=summary(w['z',a][kk],w['z',b][kk],imgs[kk]);strata.append(dict(model=model,subset=sub,contrast=a+'-'+b,stratum=key,level=level,**r))
 table=pd.DataFrame(stats);primary=(table.fill=='black')&(((table.subset=='C2')&(table.contrast=='T-O'))|((table.subset.isin(['C3','C4']))&(table.contrast=='T-S')))
 ix=table[primary].sort_values('p_value').index; ps=table.loc[ix,'p_value'].to_numpy();table.loc[ix,'holm_p']=np.minimum(1,np.maximum.accumulate(ps*np.arange(len(ps),0,-1)))
 table.to_csv(OUT/'subgroup_statistics.csv',index=False);pd.DataFrame(decomp).to_csv(OUT/'effect_decomposition.csv',index=False);pd.DataFrame(corr).to_csv(OUT/'mechanism_correlations.csv',index=False);pd.DataFrame(strata).to_csv(OUT/'stratified_statistics.csv',index=False);pd.DataFrame(consistency).to_csv(OUT/'consistency.csv',index=False)
 (OUT/'statistical_tests.json').write_text(json.dumps(dict(test='two-sided image-cluster sign randomization, 10000 draws seed 0; Holm across 6 primary endpoints',bootstrap='paired image cluster 10000 and question bootstrap 10000, seed 0',primary=table[primary].to_dict('records')),indent=2))
 figdir=OUT/'figures';figdir.mkdir(exist_ok=True);colors=['#4477AA','#EE8866']
 fig,ax=plt.subplots(figsize=(7,4.2)); dd=table[(table.fill=='black')&(table.contrast.isin(['T-O','T-S']))];dd=dd.reset_index(drop=True)
 for i,r in dd.iterrows():ax.errorbar(r.mean_delta,i,xerr=[[r.mean_delta-r.ci_low],[r.ci_high-r.mean_delta]],fmt='o',color=colors[MODELS.index(r.model)],ms=3)
 ax.set_yticks(range(len(dd)),[f'{r.model} {r.subset} {r.contrast}' for r in dd.itertuples()],fontsize=6);ax.axvline(0,color='gray',ls='--');ax.set_xlabel('Paired Δz (95% image CI)');fig.tight_layout();save(fig,'A_forest')
 dd=pd.DataFrame(distributions);fig,ax=plt.subplots(1,2,figsize=(7,3))
 for axis,model in zip(ax,MODELS):
  for j,t in enumerate(('ASSERT_ATTRIBUTE→ASSERT_ATTRIBUTE','ASSERT_ATTRIBUTE→ABSTAIN')):
   x=np.sort(dd[(dd.model==model)&(dd.contrast=='T-O')&(dd.transition==t)].delta);axis.step(x,np.arange(1,len(x)+1)/len(x),label=t.replace('ASSERT_ATTRIBUTE','Assert').replace('ABSTAIN','Abstain'),color=colors[j]);axis.axvline(0,color='gray',ls=':')
  axis.set(title=model,xlabel='Δz (T−O)',ylabel='ECDF');axis.legend(fontsize=7)
 fig.tight_layout();save(fig,'B_ecdf')
 d=pd.DataFrame(decomp);d=d[(d.family=='transition')&(d.contrast=='T-O')];fig,ax=plt.subplots(figsize=(7,3.8));p=d.pivot(index='group',columns='model',values='weighted_contribution').fillna(0);p.plot.bar(ax=ax,color=colors);ax.set_ylabel('Weighted contribution to Δz');ax.tick_params(axis='x',labelsize=7);fig.tight_layout();save(fig,'C_decomposition')
 main=table[primary];lines=['# Asserted circuit response','使用原 E1 的 O/S/T 分数、Native Torchcast 标签以及 S5 X；不重新拟合。以下为输出条件筛选下的描述性内部响应，存在 post-treatment selection bias。','## 主终点','|模型|子集|对比|n|Δz|95% CI|Holm p|','|---|---|---|---:|---:|---|---:|']
 english=[];tex=['\\begin{tabular}{llrrr}\\toprule Model & Contrast & $n$ & $\\Delta z$ & 95\\% CI \\\\ \\midrule']
 for r in main.itertuples():
  lines.append(f'|{r.model}|{r.subset}|{r.contrast}|{r.n}|{r.mean_delta:.3f}|[{r.ci_low:.3f}, {r.ci_high:.3f}]|{r.holm_p:.4g}|');english.append(f'{r.model}, {r.subset} {r.contrast}: {r.mean_delta:+.3f} (95% image-cluster CI [{r.ci_low:.3f}, {r.ci_high:.3f}], n={r.n})');tex.append(f'{r.model.replace("_", " ")} & {r.subset} {r.contrast} & {r.n} & {r.mean_delta:.3f} & [{r.ci_low:.3f}, {r.ci_high:.3f}] \\\\')
 lines+=['## 效应分解']
 for r in pd.DataFrame(decomp).query("family=='final_T' and group=='ASSERT_ATTRIBUTE'").itertuples():lines.append(f'- {r.model} {r.contrast}: 最终仍断言的样本加权贡献 {r.weighted_contribution:+.3f}，整体 {r.overall_delta:+.3f}；组内样本 {r.n}。')
 lines+=['## 一致性、限制','全样本统计见 consistency.csv。E1 与 S5 O/T 为不同重放，差异及标签变化见 provenance.json。X 的 sMD 与 margin 来源为 S5，不用于 O/S/T 机制相关性的混合计算。其他填充使用 S1 与 S5 O 对照。扩展模型目前仅找到非完整 held-out 的相关缓存，未伪造 2,000 题 z。','全部主要 CI 下限大于零。' if (main.ci_low>0).all() else '部分主要 CI 包含零或效应方向相反，应按表逐项解释。','## English results','; '.join(english)+'. These conditional estimates characterize internal responses among failed generations and do not identify the population causal effect.','## English appendix','We retain the original development-fitted circuit axes, centering and scale, and condition on native semantic output labels. Image-level paired cluster bootstrap and cluster sign randomization use 10,000 draws, seed 0; Holm correction covers six primary endpoints.']
 (OUT/'report.md').write_text('\n\n'.join(lines)+'\n');(OUT/'paper_table.tex').write_text('\n'.join(tex+['\\bottomrule\\end{tabular}'])+'\n')

def save(fig,name):
 for ext in ('pdf','png'):fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=350,bbox_inches='tight')
 plt.close(fig)

if __name__=='__main__':analyze(*load())
