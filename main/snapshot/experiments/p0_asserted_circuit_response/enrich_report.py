"""Add concise interpretation of the reproducible tables to the report."""
from pathlib import Path
import pandas as pd
import json
p=Path(__file__).resolve().parent
s=pd.read_csv(p/'subgroup_statistics.csv');d=pd.read_csv(p/'effect_decomposition.csv');c=pd.read_csv(p/'mechanism_correlations.csv');par=pd.read_csv(p/'consistency.csv');a=json.load(open(p/'provenance.json'))
report=p/'report.md';text=report.read_text().split('\n## 详细结果核对')[0];text=text.replace('\n\n|','\n|')
lines=['## 详细结果核对','两模型 2,000 题全样本 E1 O/T 均值与原稿三位小数一致。X 使用同一冻结 z 的 S5 文本回放，和 Table 19 的参考行一致。Table 2 遮挡 MIRAGE 报告 86.0%/88.0%，E1 对应未四舍五入的 86.00%/87.95%。原稿无图 MIRAGE 为 21.7%/69.4%，S5 文本重放为 21.70%/69.65%，Gemma 相差 +0.25 pp。X 标签与 z 均来自 S5 同一次运行，以保持行为与分数配对。E1 与 S5 O/T 的逐样本差异来自两份实际历史推理缓存，原始资产并存；未对齐到期待数字。']
for m in ('qwen3vl','gemma3_4b'):
 r=par[par.model==m].set_index('view');lines.append(f'- {m}: O/T/X z = {r.loc["O","mean_z"]:.4f}/{r.loc["T","mean_z"]:.4f}/{r.loc["X","mean_z"]:.4f}; T MIRAGE {r.loc["T","assert_pct"]:.2f}%，ABSTAIN {r.loc["T","abstain_pct"]:.2f}%，OTHER {100-r.loc["T","assert_pct"]-r.loc["T","abstain_pct"]:.2f}%。E1 与 S5 O/T 标签差异 {a[m]["E1_vs_S5_OT_behavior_disagreements"]}/4000。')
 for contrast in ('T-O','T-S'):
  row=d[(d.model==m)&(d.contrast==contrast)&(d.family=='final_T')&(d.group=='ASSERT_ATTRIBUTE')].iloc[0];lines.append(f'- {contrast} 最终断言样本贡献 {row.weighted_contribution:+.3f}，约为总效应的 {row.share_pct:.1f}%。所有行为组的贡献之和精确重构总体均值。')
 lines.append(f'对 {m} 的 C2 T−O，')
 sub=c[(c.model==m)&(c.subset=='C2')&(c.contrast=='T-O')];vals=sub[sub.kind=='mean_delta'].set_index('x').estimate
 lines[-1]+=f'ΔsMD={vals.sMD:+.3f}，ΔsLR={vals.sLR:+.3f}，ΔNone margin={vals.None_margin:+.3f}。'
 for x,y in [('sMD','z'),('sLR','z'),('z','None_margin')]:
  r=sub[(sub.kind=='Pearson')&(sub.x==x)&(sub.y==y)].iloc[0];lines.append(f'- {x} 与 {y} 变化相关 r={r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]。')
 r=s[(s.model==m)&(s.subset=='C4')&(s.contrast=='T-S')];lines.append('非黑色填充 C4 T−S：'+', '.join(f'{x.fill} {x.mean_delta:+.3f} [{x.ci_low:.3f}, {x.ci_high:.3f}]' for x in r.itertuples())+'。')
lines+=['这些结果支持目标证据遮挡即使在最终仍作答的样本里也会推动弃答电路，但响应强度并不保证输出弃答。相关性不是中介因果证据。固定输出行为筛选可能形成 collider/post-treatment selection bias；不由该条件效果估计总体因果效应。','扩展模型旧 bridge 文件 `bridge_4model_qwen35_9b.json` 和 `bridge_4model_gemma4_12b.json` 对应 n_hold=1000，未找到同一全 2,000 题的 O/T/S/X 分数缓存，因此本次不补算额外模型。','统计检验为对图像聚类的 paired sign randomization，10000 次 Monte Carlo，所以最小原始 p=1/10001。效应量、样本数及 question-bootstrap 敏感性见 subgroup_statistics.csv；非黑色条件同样依照各自输出行为筛选。']
report.write_text(text.rstrip()+'\n\n'+'\n\n'.join(lines)+'\n')
