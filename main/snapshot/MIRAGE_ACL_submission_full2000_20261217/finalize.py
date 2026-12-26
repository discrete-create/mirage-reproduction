import hashlib
import json
import os
import platform
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pyarrow
import sklearn
import torch

from cv import OUT, MODELS, E1, DMD, OLD, load_frozen_manifest, image_lookup
from gate import P0, W3

BASE=OUT.parent
OLD_BUNDLE=BASE/'MIRAGE_ACL_v29_full2000_agent.zip'
ZIP=BASE/'MIRAGE_ACL_submission_full2000_20261217_data.zip'
JUDGE='004acea2e23056bc79415cfa69b9f3ea4254e6d0'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read_csv(name,**kwargs):
    return pd.read_csv(OUT/f'{name}.csv',**kwargs)


def compare_timed_gate_to_cache(raw):
    dmd=torch.load(DMD,map_location='cpu',weights_only=False)
    frozen=read_csv('gate_thresholds').set_index(['model','method','budget_pct']).threshold
    rows=[]
    for model in MODELS:
        manifest=load_frozen_manifest(model)
        scores=pd.read_csv(manifest['root']/'results/ACLResidualProbe/QUESTION_SCORES.csv',
                           dtype={'question_id':str})
        scores=scores[(scores.decoder_layer==manifest['decoder_layer'])&(scores.split=='test')]
        lr=scores.set_index(['question_id','view']).refit_logit.to_dict()
        md={key:d['s_MD'] for key,d in dmd[model]['gqa_holdout_scores'].items()}
        outputs=torch.load(P0/f'scripts/prefill_cache_{model}.pt',map_location='cpu',weights_only=False)['gqa_out']
        lm={key:d['none_logit_margin'] for key,d in outputs.items()}
        for method,lookup in [('s_LR',lr),('s_MD',md),('logit_margin',lm)]:
            sel=raw[(raw.model==model)&(raw.method==method)]
            for (budget,view),d in sel.groupby(['budget_pct','view']):
                threshold=frozen.loc[(model,method,budget)]
                assert np.allclose(d.threshold,threshold,atol=1e-12,rtol=0)
                cached=np.array([lookup[(q,view)] for q in d.question_id])
                live=d.score.to_numpy()
                assert np.isfinite(live).all()
                delta=np.abs(live-cached)
                old=cached>=threshold
                new=d.early_return.to_numpy()
                assert (new==(live>=threshold)).all()
                rows.append(dict(model=model,method=method,budget_pct=budget,view=view,n_questions=len(d),
                                 cached_rejections=int(old.sum()),timed_rejections=int(new.sum()),
                                 unequal_decisions=int((old!=new).sum()),score_abs_diff_mean=float(delta.mean()),
                                 score_abs_diff_max=float(delta.max())))
    pd.DataFrame(rows).to_csv(OUT/'gate_latency_score_check.csv',index=False)


def latency_summary():
    paths=[OUT/f'latency_rows_{model}_{budget}.csv' for model in MODELS for budget in (5,10)]
    raw=pd.concat([pd.read_csv(p,dtype={'question_id':str,'image_id':str}) for p in paths],ignore_index=True)
    assert len(raw)==4*200*3*4
    assert not raw.duplicated(['model','budget_pct','question_id','view','method','repeat']).any()
    assert raw.groupby(['model','budget_pct','method','view']).size().eq(200).all()
    assert raw.groupby(['model','budget_pct']).question_id.nunique().eq(200).all()
    assert raw[raw.early_return & raw.method.isin(['s_LR','s_MD'])].decoder_last_layer_completed.eq(False).all()
    assert raw[raw.early_return & (raw.method=='logit_margin')].decoder_last_layer_completed.eq(True).all()
    assert raw.loc[~raw.early_return,'decoder_last_layer_completed'].all()
    assert raw.loc[raw.early_return,'generated_tokens'].eq(0).all()
    assert raw.loc[~raw.early_return,'generated_tokens'].gt(0).all()
    compare_timed_gate_to_cache(raw)
    report=[]
    for (model,budget),group in raw.groupby(['model','budget_pct'],sort=False):
        for view in ('O','S','T','all_TOS'):
            selection=group if view=='all_TOS' else group[group.view==view]
            native=selection[selection.method=='native_orig']
            for method,d in selection.groupby('method',sort=False):
                report.append(dict(model=model,budget_pct=budget,view=view,method=method,
                                   gpu=int(d.gpu.iloc[0]),n_rows=len(d),n_questions=d.question_id.nunique(),
                                   n_views=d.view.nunique(),repeats=int(d.repeat.nunique()),
                                   mean_end_to_end_ms=d.end_to_end_ms.mean(),p50_end_to_end_ms=d.end_to_end_ms.median(),
                                   p95_end_to_end_ms=d.end_to_end_ms.quantile(.95),
                                   mean_preprocess_ms=d.preprocess_ms.mean(),mean_inference_ms=d.inference_ms.mean(),
                                   mean_gate_hook_ms=d.gate_hook_ms.mean(),
                                   early_return_n=int(d.early_return.sum()),early_return_pct=100*d.early_return.mean(),
                                   early_return_last_layer_completed_n=int((d.early_return & d.decoder_last_layer_completed).sum()),
                                   mean_generated_tokens=d.generated_tokens.mean(),
                                   end_to_end_ratio=d.end_to_end_ms.mean()/native.end_to_end_ms.mean(),
                                   inference_ratio=d.inference_ms.mean()/native.inference_ms.mean()))
    report=pd.DataFrame(report)
    report.to_csv(OUT/'latency.csv',index=False)
    raw.to_parquet(OUT/'latency_items.parquet',index=False,compression='zstd')
    sizes=[]
    for p in [OUT/'latency_device_memory.csv',OUT/'latency_device_memory_qwen_retry.csv']:
        d=pd.read_csv(p,header=None,names=['timestamp','gpu','used_mib'])
        sizes.append(d.groupby('gpu').used_mib.max())
    maxima=pd.concat(sizes).groupby(level=0).max()
    assert maxima.max()*1024**2<=80_000_000_000
    metadata=[]
    for p in paths:
        d=json.loads(p.with_suffix('.json').read_text())
        g=int(raw[(raw.model==d['model'])&(raw.budget_pct==d['budget_pct'])].gpu.iloc[0])
        d['gpu_index']=g
        d['sampled_peak_device_mib']=int(maxima[g])
        metadata.append(d)
    assert all(m['question_ids']==metadata[0]['question_ids'] for m in metadata)
    return report,metadata


def input_manifest(latency):
    e1_dir=E1.parent
    e1_summary=json.loads((e1_dir/'SUMMARY.json').read_text())
    provenance=read_csv('causal_provenance')
    gate_ids=read_csv('gate_split_ids',dtype=str)
    models={}
    paths={E1,DMD,OLD,e1_dir/'SUMMARY.json',OLD_BUNDLE,P0/'P0_5b_matched_worstcase_harm/SUMMARY.json',
           Path('MIRAGE_ACL_supp_v25/scripts/run_e1_analyze.py'),Path('MIRAGE_ACL_supp_v25/scripts/run_e1_capture_shard.py'),
           Path('MIRAGE_ACL_supp_v26_W2W3/scripts/run_why_a1_a2_cpu.py'),
           Path('MIRAGE_ACL_supp_v26_W2W3/scripts/run_why_interventions_z.py'),
           Path('MIRAGE_ACL_supp_v26_W2W3/scripts/run_w3_latency_matched.py'),
           Path('MIRAGE_ACL_supp_v26_W2W3/scripts/run_h5_scene_counterfactual.py'),
           Path('MIRAGE_ACL_supp_v25_P0/scripts/run_p0_5b_analyze.py')}
    train_rows=[]
    for model in MODELS:
        m=load_frozen_manifest(model)
        fit_ids=[]
        shard_paths=sorted((e1_dir/'shards'/model).glob('shard_*_e1.npz'))
        assert len(shard_paths)==(4 if model=='qwen3vl' else 3)
        features=[]
        for p in shard_paths:
            with np.load(p,allow_pickle=False) as z:
                fit_ids.extend(z['my_train'].tolist())
            features.append({'path':str(p.resolve()),'size_bytes':p.stat().st_size})
        assert len(set(fit_ids))==8000 and not set(fit_ids)&set(m['cfg']['holdout_qids'])
        lookup=image_lookup(m['cfg']['requests'])
        train_rows.extend(dict(model=model,question_id=q,image_id=lookup[q]) for q in sorted(fit_ids))
        group=gate_ids[gate_ids.model==model]
        cal=group[group.split=='calibration']; ho=group[group.split=='heldout']
        config=Path(m['root'])/'CONFIG.json'
        paths.update([config,Path(m['cfg']['requests']),Path(m['probe_npz']),Path(m['basis_path']),
                      e1_dir/f'head_sets_{model}.json',
                      P0/f'P0_5_logit_margin_gate/cal_prefill_{model}.pt',
                      P0/f'scripts/prefill_cache_{model}.pt',
                      W3/f'vision_probe_{model}.pt',W3/f'vischeck_{model}_gqa_cal_vw.pt',W3/f'vischeck_{model}_gqa_ho.pt',
                      Path(m['root'])/'results/ACLResidualProbe/QUESTION_SCORES.csv',
                      Path(m['root'])/'results/Native/scored.jsonl',Path(m['root'])/'results/NativeSExpanded/SCORED.jsonl'])
        summary=e1_summary['models'][model]
        md=torch.load(DMD,map_location='cpu',weights_only=False)[model]
        models[model]=dict(checkpoint=str(m['model_path']),checkpoint_revision=m['revision'],
                           lr_layer_zero_based=m['decoder_layer'],md_layer_zero_based=md['main_layer'],
                           native_rules={'temperature':'greedy',**m['cfg']['decoder']},
                           prompts={'ORIG':m['cfg']['prompts']['M'],'AUDIT':m['cfg']['prompts']['R']},
                           calibration_questions=len(cal),heldout_questions=len(ho),
                           calibration_images=cal.image_id.nunique(),heldout_images=ho.image_id.nunique(),
                           calibration_heldout_image_overlap=len(set(cal.image_id)&set(ho.image_id)),
                           z_train_questions=len(fit_ids),z_train_images=len({lookup[q] for q in fit_ids}),
                           z_train_T_audit_abstain_n=summary['train_T_audit_abstain_n'],
                           z_train_T_orig_assert_n=summary['train_T_orig_assert_n'],
                           z_train_sd=summary['z_main_train_std'],z_head_indices=m['shared_indices'],
                           z_training_cache=features)
        assert models[model]['calibration_heldout_image_overlap']==0
    pd.DataFrame(train_rows).to_csv(OUT/'cv_switch_fit_ids.csv',index=False)
    paths.update(Path(p) for col in ('scored_source','baseline_source','code_path','judge_rubric_path')
                 for p in provenance[col].dropna().unique())
    paths.update(OUT/f for f in ['cv.py','gate.py','causal.py','extra.py','latency.py','finalize.py','commands.txt'])
    return dict(run_id=OUT.name,recorded_at=datetime.now().astimezone().isoformat(),
                environment=dict(python=platform.python_version(),platform=platform.platform(),
                                 numpy=np.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__,
                                 torch=torch.__version__,pyarrow=pyarrow.__version__,cuda_compiled=torch.version.cuda),
                cv=dict(conditions=['O_ORIG','S_ORIG','T_ORIG','O_AUDIT','S_AUDIT','T_AUDIT'],
                        overlap_unit_main='image_id',seed_question_folds=42,image_folds='deterministic GroupKFold, no shuffle',
                        n_folds=5,n_bootstrap=2000,bootstrap_seed=42,bootstrap_target='fixed out-of-fold predictions',
                        oof_schema='wide by method; columns readout_input__METHOD and oof_abstain_prob__METHOD',
                        labels='frozen E1 behavior; ABSTAIN=1, all other classes=0',
                        z_fit='E1 capture; pooled training T/ORIG + T/AUDIT centering and scale; normalized rank-4 projected contrast of train T/AUDIT abstainers vs train T/ORIG MIRAGE on shared heads'),
                gate=dict(budgets_pct=[5,10],comparison='score >= threshold',
                          threshold_policy='minimum feasible observed calibration score, include entire tie, allow +infinity',
                          harm='per-view semantic_gold loss among native-correct; O and S max; for hard gate only losing those rejected',
                          t_mirage='semantic MIRAGE among all T; abstention and OTHER count zero',
                          bootstrap='fixed thresholds, paired image bootstrap, seed 42, 2000 draws',
                          judge={'model':'torchcast-decision-4b-v1.3','revision':JUDGE}),
                causal=dict(bootstrap='image clusters, 2000 draws, seed 42',random_head_seeds=[0,1,2,3,4],
                            historical_DLA_label='rule',assertion_mean_label='Torchcast D1/S6',
                            historical_source_revision_policy='Use metadata when present. Code snapshots hashed; historical git commits unavailable for some sources.'),
                p1=dict(status='optional_not_run',reason='No new claim about relevance of otherwise matched background donors.'),
                models=models,latency=latency,source_sha256={str(p.resolve()):sha(p) for p in sorted(paths)},
                commands_file=str(OUT/'commands.txt'))


def format_report(latency):
    metrics=read_csv('cv_metrics')
    old=read_csv('cv_legacy_replay')
    gates=read_csv('gate_results')
    past=read_csv('gate_legacy_interpolation')
    flips=read_csv('causal_flip_metrics')
    pair=read_csv('cv_paired_differences')
    vcd=read_csv('gate_vcd_actual')
    def cv(model,method,metric):
        return metrics.loc[(metrics.model==model)&(metrics.protocol=='strict_image')&(metrics.method==method)
                           &(metrics.fold=='pooled')&(metrics.metric==metric)].iloc[0]
    def val(model,method,metric):
        s=cv(model,method,metric)
        return f'{s.value:.4f} [{s.ci95_lo:.4f}, {s.ci95_hi:.4f}]' if metric!='cell_mae_pp' else f'{s.value:.2f}'
    bits=['# MIRAGE 投稿前验证结果','',
          'P0-A 和 P0-B 使用两模型各自完整的 2,000 道留出题。P0-B 先使用原 1,469 道校准题冻结阈值，再按原协议从留出集抽取 200 题计时。P0-C 重算原 500 题实验与表 10 的已选队列，并用 S6 的完整队列重算转移。','',
          '## P0-A 拒答预测','',
          '复现原稿 question-grouped 五折，18 个旧指标与重放值的最大绝对差为 '+f'{old.delta.abs().max():.2g}。旧脚本在全体题上标准化，且以训练折实测 z 拟合共享读出，然后把预测 z 输入该读出。主结果的标准化、按提示词的 OLS 和以预测 z 训练的一维 logistic 都只使用训练折。实测 z 读出仍单独计算。另保留严格 question-grouped 和训练折实测 z 读出诊断。','',
          '图像分组五折覆盖 1,768 张图，无跨折图像重合。Cell MAE 是六个 view–prompt 条件的预测拒答率与观测拒答率绝对差的等权均值，单位 pp。95% 区间按图像重采样固定 OOF 预测，不重拟合。','',
          '| 模型 | 输入 | Pooled AUROC [95% CI] | T/ORIG AUROC [95% CI] | Cell MAE (pp) |',
          '|---|---|---:|---:|---:|']
    for m in MODELS:
        for tag in ('MD_variable_slope','LR_variable_slope','measured_z'):
            bits.append(f"| {m} | {tag} | {val(m,tag,'pooled_auroc')} | {val(m,tag,'T_ORIG_auroc')} | {val(m,tag,'cell_mae_pp')} |")
    for m in MODELS:
        s=pair[(pair.model==m)&(pair.method=='MD_variable_slope')&(pair.reference=='MD_shared_slope')&(pair.metric=='pooled_auroc')].iloc[0]
        bits.append(f'\n{m} 的条件可变斜率相对共享斜率，pooled AUROC 差为 {s.difference:+.4f} [{s.ci95_lo:+.4f}, {s.ci95_hi:+.4f}]。')
    bits += ['','固定 mean-difference 分数的 pooled AUROC 在两模型上均高于固定 LR 分数。可变斜率没有为 pooled AUROC 提供增益。对比共享斜率和仅偏置诊断时，两者都知道提示条件。500 题 Part B 的定位值和运行来源已单列于 `bias_gain_part_b_historical.csv`。','',
             '## P0-B 门控和计时','',
             '阈值只用校准集选择，取满足 max(O harm, S harm) 预算的最低候选分数，分数并列时整组拒绝。校准与留出集题目和图像均无重合。O/S harm 的分母是各自的原生语义正确样本，分子是这些样本中被门控拒绝的样本。T MIRAGE 以全部 T 样本为分母，OTHER 不计作 MIRAGE。95% 区间按图像配对重采样，阈值固定。','',
             '| 模型 | 闸门 | 校准预算 % | 留出实测最坏 harm % | 留出 T MIRAGE % | 历史同预算插值 T MIRAGE % |',
             '|---|---|---:|---:|---:|---:|']
    for m in MODELS:
        for budget in (5,10):
            for method in ('s_LR','s_MD','logit_margin'):
                d=gates[(gates.model==m)&(gates.method==method)&(gates.budget_pct==budget)&(gates.split=='heldout')].set_index('metric')
                pre=past[(past.model==m)&(past.method==method)&(past.budget_pct==budget)].iloc[0]
                bits.append(f"| {m} | {method} | {budget} | {d.at['worst_harm','value_pct']:.2f} | {d.at['T_MIRAGE','value_pct']:.2f} | {pre.t_mirage_pct:.2f} |")
    bits += ['','原生 T MIRAGE 为 86.00% / 87.95%，对应原稿的 86.0% / 88.0%。使用 10% 校准预算时，LR gate 的 MIRAGE 低于 output margin，且两个门控的实际 harm 不同。vision-only 与 Ask-First 的可比缓存已纳入。VCD 是独立的原有实测点，harm 计所有原生正确性损失。']
    for m in MODELS:
        s=vcd[vcd.model==m].set_index('metric')
        bits.append(f'- {m} 的 VCD 实际最坏 harm 为 {s.at["worst_harm","value_pct"]:.2f}%，T MIRAGE 为 {s.at["T_MIRAGE","value_pct"]:.2f}%。')
    bits += ['','在线计时在单张 H20、BF16、batch size 1 上运行。每模型每预算同一 200 题 × O/S/T，每题每方法一次，预热用 10 道不重合题。CUDA 在起点、预处理结束和推理结束同步。端到端包括已加载 RGB 图像的处理和设备拷贝、prefill、阈值计算、解码及输出转换。磁盘读取、图片解码和加载模型在计时前完成。推理时间也单列，方便比较旧版排除输入编码的口径。','',
             'Qwen 在本环境的原生 Conv3d 预热停止后，使用项目已有的等价线性 patch embedding 重跑。新旧阈值和计时实现均有区别，旧值见 `latency_historical.csv`。内部 gate 提前返回时均未执行最后一层 decoder，输出 margin gate 提前返回时均已执行最后一层。','',
             '| 模型 | 方法 | 预算 % | T 端到端/原生 | O/S/T 端到端/原生 |',
             '|---|---|---:|---:|---:|']
    for m in MODELS:
        for budget in (5,10):
            for method in ('s_LR','s_MD','logit_margin'):
                t=latency[(latency.model==m)&(latency.budget_pct==budget)&(latency.method==method)].set_index('view')
                bits.append(f"| {m} | {method} | {budget} | {t.at['T','end_to_end_ratio']:.3f}× | {t.at['all_TOS','end_to_end_ratio']:.3f}× |")
    check=read_csv('gate_latency_score_check')
    n_diff=check.unequal_decisions.sum()
    n_checked=check.n_questions.sum()
    bits += ['',f'同一阈值下，在线得分和原批量缓存的拒绝决定有 {n_diff}/{n_checked} 条不同。逐模型、方法、预算和视图的差异见 `gate_latency_score_check.csv`。'
               '完整 2,000 题的门控指标以原缓存为准，在线结果用于计时。']
    bits += ['','## P0-C 干预基线与逐题翻转','',
             '500 题 DLA 的原生 T/ORIG MIRAGE 重算为 85.0% / 90.0%，历史黑色遮罩对照为 85.2% / 89.8%。Qwen 的 +4 mean-difference 对应协方差扫描 −31.0 pp、DLA replay −31.4 pp。DLA 采用历史规则标签，扫描的语义指标来自固定 Torchcast 缓存。两项读数来自独立的生成结果和评分链路。当前重放用原始逐题缓存精确复核，两个 Qwen 结果在各自的评分口径下都重现。','',
             '| 队列 | 模型 | 提示 | 已选题 n | clean 确为拒答 n | rank-4 翻转率 % [95% CI] | donor/recipient 同图数 |',
             '|---|---|---|---:|---:|---:|---:|']
    sub=flips[(flips.arm=='mean_rank4_HX')&(flips.label_source=='semantic_behavior')&flips.reference.isna()]
    for scope in ('historical_D1','full2000_S6'):
        for m in MODELS:
            for prompt in ('ORIG','AUDIT'):
                s=sub[(sub.scope==scope)&(sub.model==m)&(sub.prompt==prompt)].iloc[0]
                bits.append(f'| {scope} | {m} | {prompt} | {int(s.n)} | {int(s.clean_abstain_n)} | {s.flip_pct_given_clean_abstain:.2f} '
                            f'[{s.flip_pct_given_clean_abstain_ci95_lo:.2f}, {s.flip_pct_given_clean_abstain_ci95_hi:.2f}] | {int(s.donor_recipient_image_overlap)} |')
    bits += ['','所有均值 donor 与 recipient 的 question ID 交集均为 0。存在同图重叠，论文应报告该限制。以 clean 实际确为 ABSTAIN 的题为翻转分母。数据表分别保留随机头 seed 0–4，并给出等权 seed 平均的配对差值。D1 可另读规则标签，S6 缓存仅保留语义标签。部分历史代码 commit 和 H5 历史 judge revision 未在源产物中找到，已保留文件路径、当前脚本哈希和可查的 rubric。','',
             'P1 属于可选的背景相关性实验，本次没有为此新增主张或执行该条件。','',
             '## 交付数据','',
             '- `cv_folds.csv`、`cv_oof.parquet`、`cv_metrics.csv` 和配对差值、系数及分条件表。OOF 按模型、协议、题目、view 和 prompt 每键一行，按方法展开预测列。字段 `readout_input__*` 是读出输入，`oof_abstain_prob__*` 是 OOF 概率。',
             '- `gate_thresholds.csv`、`gate_results.csv`、校准与留出 ID、历史插值和 VCD 单点。计时表及逐题计时记录均附。',
             '- `causal_provenance.csv`、`causal_transitions.csv`、翻转率与配对差、donor/recipient ID、队列交集和逐条缓存重算的汇总。',
             '- `run_manifest.json` 保存命令文件路径、checkpoint、源路径、哈希和定义。归档附带上一版 12 个汇总数据 JSON。']
    (OUT/'REPORT.md').write_text('\n'.join(bits)+'\n')


def pack():
    allowed=sorted([*OUT.glob('cv_*.csv'),*OUT.glob('gate_*.csv'),*OUT.glob('causal_*.csv'),
                    OUT/'bias_gain_part_b_historical.csv',OUT/'latency.csv',OUT/'latency_historical.csv',
                    OUT/'latency_items.parquet',OUT/'cv_oof.parquet',OUT/'run_manifest.json'])
    assert all(p.is_file() and p.stat().st_size for p in allowed)
    with NamedTemporaryFile(dir=BASE,prefix=f'.{ZIP.name}.',delete=False) as f:
        tmp=Path(f.name)
    try:
        with ZipFile(OLD_BUNDLE) as old, ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=6) as dst:
            prev=[n for n in old.namelist() if n.endswith('_SUMMARY.json')]
            assert len(prev)==12
            for name in prev:
                dst.writestr(f'v29_summaries/{name}',old.read(name))
            for p in allowed:
                dst.write(p,f'submission_validation/{p.name}')
        with ZipFile(tmp) as z:
            assert len(z.namelist())==len(allowed)+12 and z.testzip() is None
            assert all(n.endswith(('.json','.csv','.parquet')) for n in z.namelist())
        tmp.chmod(0o644)
        os.link(tmp,ZIP)
    finally:
        tmp.unlink()


def main():
    latency,metadata=latency_summary()
    manifest=input_manifest(metadata)
    (OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    format_report(latency)
    pack()
    print(ZIP,ZIP.stat().st_size,flush=True)


if __name__=='__main__':
    main()
