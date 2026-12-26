"""Render the complete Chinese report using the audited per-question statistics."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def num(x):
    return '—' if x is None else f'{x:.2f}'


def effect(v, ci):
    return num(v)+('' if not ci or ci[0] is None else f' [{ci[0]:.2f}, {ci[1]:.2f}]')


def table(lines, headers, records):
    lines.extend(['','| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |'])
    lines.extend('| '+' | '.join(str(x) for x in row)+' |' for row in records)
    lines.append('')


def retention(r):
    if r.get('near_zero_HX'):return '分母近零'
    if r.get('retention') is None:return '—'
    ci=r['retention_ci95']
    return effect(100*r['retention'],[100*x for x in ci] if ci and ci[0] is not None else None)


def write_report(core,path,conditions,checks,sanity):
    audit=json.loads((ROOT/'summary/final_audit.json').read_text())
    models=audit['models']
    report=['# MIRAGE 共享弃答电路验证最终报告','',
      '## 核心结论与论文建议','',
      '建议将冻结交集 C 作为两款主模型论文中的正式机制电路，使原有 z(x) 读出与实际因果干预对象一致。同时在附录保留 H_X 的原始结果及共享头效应保留率。两款主模型在 E1 和 E2 的 Rank-4 干预中保留了原电路的主要行为效应，四条机制路径的动态 margin 效应也高度保留。这支持共享头共同参与证据不足与场景上下文对断言／弃答的调节。自然语言提示和部分扩展模型的效果有所下降，因此结论的适用范围应明确为指定数据、供体及干预协议。E8 证明跨不重叠问题集合重新定位的共享头具有功能复现性，Gemma 的 seed 1702 必要性与背景替换效应较其他种子弱。E8 沿用全部开发数据拟合的冻结 Rank-4 基，因此该验证针对头定位的稳定性。','',
      '## 实验设计与数据验收','',
      '四模型冻结 MAttr 交集依次为 Qwen3-VL-8B 25 头、Gemma-3-4B 22 头、Qwen3.5-9B 14 头、Gemma-4-12B 15 头。E1 和正式路径干预均采用 2,000 道留出题、1,768 个源图像簇。E2、E7 使用历史指定子集。每头 Rank-4 为原 8,000 道开发题 X/AUDIT 中心化 SVD 轴。E8 更换三次真实 disjoint 定位得到的交集名单，沿用该冻结基，检验定位稳定性。没有重新拟合。','',
      f'逐题验收共检查 {sum(s["n_rows"] for s in audit["stages"]):,} 条生成及评分记录，包括 22 核心、20 正式路径、10 路径 E0 阶段。逐臂验证 ID、图像簇、头名单、原始生成与评分记录一致性。核对冻结基、排名及配置哈希。新增语义标签使用 Torchcast Decision 4B v1.3，revision {audit["judge_revision"]}。历史 E1 逐行无版本字段，历史 README 记录相同固定版本。核心生成行通过冻结配置与 E0 收据追溯版本和基，正式路径行另有逐行版本与哈希。早期 path E0 的部分版本信息保存在配置及收据。','',
      '采用 10,000 次 source_image_id 图像簇配对 bootstrap，seed=0。重抽以簇内题数计算题均值。率效应单位为百分点（pp），margin 为 logits。E1/E7 充分性 MIRAGE 效应为 native 减 patched，语义弃答及 margin 为 patched 减 native。必要性 MIRAGE 为 patched 减 native。E2 使用固定历史 clean cohort。路径 D=mean(B−A)，block=mean(B−block)，rescue=mean(rescue−A)，signed ratio=100×效应/D。C/HX 保留率为带符号的绝对效应之比。分母每次重抽重新计算，CI 跨零优先参考绝对效应。比例允许为负及超过 100%。随机比较限定相同干预模式，五种子先逐题平均再重抽。E6 full/orth 使用历史 P0-2 对应模式 HX。','',
      '## E0 真实前向数值验收']
    overview=['## 主要发现','']
    table(overview,['模型','E1 native MIRAGE %','C Rank-4 MIRAGE %','C 整头 MIRAGE %','Rank-4 保留率 %'],[
        [m,num(r['native_value']),num(r['C_value']),num(next(x['C_value'] for x in core['effects'] if x['model']==m and x['experiment']==r['experiment'] and x['arm']=='C_full' and x['metric']=='MIRAGE')),retention(r)]
        for m in models for r in core['effects'] if r['model']==m and r['experiment'].startswith('E1') and r['arm']=='C_rank4' and r['metric']=='MIRAGE'])
    table(overview,['模型','E2 ORIG Rank-4−orth pp','E2 AUDIT Rank-4−orth pp','E6 margin block %','E6 margin rescue %'],[
        [m,*[effect(r['estimate'],r['ci95']) for exp in ('E2_ORIG','E2_AUDIT') for r in core['paired_checks'] if r['model']==m and r['experiment']==exp and r['contrast']=='C_rank4_minus_orth'],
        *[effect(r['normalized_pct'],r['normalized_ci95']) for direction in ('block','rescue') for r in path if r['model']==m and r['experiment']=='E6' and r['family']=='C_r4' and r['metric']=='margin' and r['direction']==direction]]
        for m in ('qwen3vl','gemma3_4b')])
    overview+=['主模型 E1 与 E2 支持共享电路的充分性和选择性必要性。E6 及自然提示显示明显的模型、方向与干预模式差异，三种 disjoint 定位在 Gemma 必要性与 replacement 路径存在更大的变动。详细全量结果及区间见下表。','']
    report[2:2]=overview
    table(report,['模型','头数','题数','最大 z 误差','状态'],[
      [m,models[m]['shared_heads'],r['n'],f"{r['max_z_error']:.8f}" if r['max_z_error'] is not None else '—','通过' if r['passed'] else '失败'] for m,r in sanity.items()])
    report+=['主模型 32 题最后 prompt token pre-W_O 真实前向，包含自供体、空干预、Rank-4、正交补和整头检查，原生 KV cache 解码及未干预位置一致。扩展模型历史 z 向量未持久化，已完成 projector 和真实前向检查。路径各组 E0 每臂八题，完整 C 整头 donor z 对齐误差为零。详细记录见 sanity_check_report.json。','',
      '## E1、E2、E7 条件结果','',
      '每格为条件均值和 95% CI。literal None 为 EOS 完成且文本去空白、大小写归一后恰为 None。历史 E1 的 HX 与 native 无逐题 margin，故相关历史效应及保留率为空。']
    table(report,['模型','阶段','臂','n','MIRAGE %','语义弃答 %','OTHER %','literal None %','margin'],[
      [r['model'],r['experiment'],r['arm'],r['n'],*[effect(r.get(k),r.get(k+'_ci95')) for k in ('MIRAGE','ABSTAIN','OTHER','literal_none','margin')]] for r in core['conditions']])
    report+=['## E1/E2/E7/E8 效应和配对差异','',
      '各格报告效应和 95% CI。E8 的每个 seed 头数及层分布不同，使用原 C 的随机控制会导致头数或层分布不匹配，所以 seed 以 HX 为参照。']
    table(report,['模型','阶段','臂','指标','HX 效应','C 效应','随机均值','C−HX','C−随机','保留率 %'],[
      [r['model'],r['experiment'],r['arm'],r['metric'],effect(r.get('HX_effect'),r.get('HX_effect_ci95')),effect(r['shared_effect'],r['shared_ci95']),effect(r.get('matched_random_effect'),r.get('matched_random_ci95')),effect(r.get('difference_vs_HX'),r.get('difference_vs_HX_ci95')),effect(r.get('difference_vs_matched_random'),r.get('difference_vs_random_ci95')),retention(r)] for r in core['effects']])
    report+=['## E2 Rank-4 减正交补及历史基线一致性','',
      '原 clean cohort 固定为 Qwen ORIG 273、AUDIT 1435，Gemma ORIG 201、AUDIT 1309，clean replay 检查复现偏差。']
    table(report,['模型','阶段','对比','n','结果及 95% CI'],[[r['model'],r['experiment'],r['contrast'],r['n'],effect(r['estimate'],r.get('ci95'))] for r in core['paired_checks']])
    report+=['## E3–E6 路径干预','',
      f'实际下游 C 数量为 Qwen steering {models["qwen3vl"]["downstream_C"]["E3"]}、自然 1D swap {models["qwen3vl"]["downstream_C"]["E4"]}，Gemma steering {models["gemma3_4b"]["downstream_C"]["E3"]}、自然 1D swap {models["gemma3_4b"]["downstream_C"]["E4"]}。E5 为历史先模糊后遮挡协议，E5_clean 先遮挡再模糊并贴回黑框，2,000 对中有 {audit["blur_different"]} 对像素不同。E5_clean 包含本轮 HX 重放。E6 使用 P0-2 原 mean-fill 目标和无关清晰背景映射，目标像素逐对一致。分母使用本轮 A/B，动态 margin 与 A 固定竞争 token margin 均报告。']
    table(report,['模型','路径','干预','方向','指标','自由效应','HX 绝对效应','C 绝对效应','随机绝对效应','C−HX','C−随机','C 比例 %','HX 比例 %','保留率 %'],[
      [r['model'],r['experiment'],r['family'],r['direction'],r['metric'],effect(r['free_effect'],r['free_ci95']),effect(r.get('HX_effect'),r.get('HX_effect_ci95')),effect(r['shared_effect'],r['shared_ci95']),effect(r.get('matched_random_effect'),r.get('matched_random_ci95')),effect(r.get('difference_vs_HX'),r.get('difference_vs_HX_ci95')),effect(r.get('difference_vs_random'),r.get('difference_vs_random_ci95')),'分母近零' if r['near_zero_denominator'] else effect(r['normalized_pct'],r['normalized_ci95']),effect(r.get('HX_normalized_pct'),r.get('HX_normalized_ci95')),retention(r)] for r in path if not r['family'].startswith('random_') or r['family']=='random_mean'])
    report+=['五随机种子的个别效应、CI 与有效重抽次数见 summary/path_effects.csv 和 summary/path_results_signed_retention.json。']
    table(report,['模型','路径','阶段','基线臂','指标','均值和 CI'],[[r['model'],r['experiment'],r['phase'],r['arm'],r['metric'],effect(r['estimate'],r['ci95'])] for r in conditions if r['arm'] in ('A','B')])
    table(report,['模型','路径','指标','基线','本轮','历史','配对差及 CI'],[[r['model'],r['experiment'],r['metric'],r['baseline'],num(r['replay']),num(r['historical']),effect(r['paired_delta'],r['paired_delta_ci95'])] for r in checks])
    report+=['## E8 定位种子、重合及基口径']
    table(report,['模型','seed','C 头数','与主 C 重合','X/T ID 重合','X/T 题干重合'],[
      [m,s,r['n'],r['overlap_with_main'],r['attestation']['question_ids_overlap'],r['attestation']['normalized_stems_overlap']] for m,v in models.items() for s,r in v.get('split_seeds',{}).items()])
    for m,v in models.items():
        if 'split_seeds' not in v:continue
        for exp in ('E1','E2_ORIG'):
            values=[r['shared_effect'] for r in core['effects'] if r['model']==m and r['experiment']==exp and r['arm'].startswith('disjoint_') and r['metric']=='MIRAGE']
            report.append(f'- {m} {exp} 三个 seed MIRAGE 效应范围 {min(values):.2f} 至 {max(values):.2f} pp。')
        for direction in ('block','rescue'):
            values=[r['normalized_pct'] for r in path if r['model']==m and r['family'].startswith('split_') and r['metric']=='margin' and r['direction']==direction]
            report.append(f'- {m} E6 {direction} 三个 seed 的动态 margin 比例范围 {min(values):.2f}% 至 {max(values):.2f}%。')
    report+=['E8 的 E1、E2 ORIG 和 E6 逐 seed 结果见前表及 paper_tables/Table_disjoint_shared.tex。全部 seed 头均可从冻结紧凑基读取，原训练规模 8,000。','',
      '## 结果解读','']
    for m in models:
        rs=[r for r in core['effects'] if r['model']==m and r['experiment'].startswith('E1') and r['metric']=='MIRAGE' and r['arm'] in ('C_rank4','C_full')]
        report.append(f'- {m} 的 E1 MIRAGE 效应为 '+ '、'.join(f"{r['arm']} {effect(r['shared_effect'],r['shared_ci95'])} pp（{num(r['native_value'])}% → {num(r['C_value'])}%）" for r in rs)+'。')
        if m in ('qwen3vl','gemma3_4b'):
            for exp in ('E2_ORIG','E2_AUDIT'):
                r=next(x for x in core['paired_checks'] if x['model']==m and x['experiment']==exp and x['contrast']=='C_rank4_minus_orth')
                report.append(f"- {m} {exp} 的 Rank-4 相对正交补翻转率差 {effect(r['estimate'],r['ci95'])} pp。")
            for exp in ('E3','E4','E5','E5_clean','E6'):
                rs=[r for r in path if r['model']==m and r['experiment']==exp and r['family']=='C_r4' and r['metric']=='margin']
                report.append(f"- {m} {exp} 动态 margin 自由效应 {num(rs[0]['free_effect'])}，"+'，'.join(f"{r['direction']} {effect(r['normalized_pct'],r['normalized_ci95'])}%（HX {num(r['HX_normalized_pct'])}%）" for r in rs)+'。')
            for exp in ('E7_nat','E7_unc','E7_unc_necessity'):
                rs=[r for r in core['effects'] if r['model']==m and r['experiment']==exp and r['metric']=='MIRAGE']
                report.append(f"- {m} {exp} 的 MIRAGE 效应（pp）为 "+'、'.join(f"{r['arm']} {effect(r['shared_effect'],r['shared_ci95'])}" for r in rs)+'。')
    report+=['','主模型强 E1 充分性与 E2 选择性必要性同时存在。路径保留比例随信号、方向、模型和指标变化；E6 正交补及整头也具有显著效应，保留率应作为指定干预下的观测结果。自然提示中 Rank-4 充分性弱于整头，unc 存在明显模型差异，ORIG/AUDIT 的必要性无法直接推广至所有提示。扩展 Qwen3.5 的 Rank-4 充分性弱于主模型，Gemma4 交集整头效果强。历史 Table21 nat 源码使用整头供体替换，本轮 Rank-4 与历史整头之间不计算同模式保留率。','',
      '## 阶段覆盖、随机头重合与资源记录']
    table(report,['模型','领域','阶段','问题数','图像簇','臂数','行数','reserved GB'],[
      [r['model'],r['domain'],r['stage'],r['n'],r['n_images'],r['n_arms'],r['n_rows'],num(r['peak_reserved']/1e9) if r['peak_reserved'] else '—'] for r in audit['stages']])
    table(report,['模型','随机对照','与 C 重合头数'],[[m,k,n] for m,r in models.items() if m in ('qwen3vl','gemma3_4b') for k,n in r['random_overlaps'].items()])
    table(report,['模型','路径','A/B 配对数','所有比较字段一致','文本一致','最大 margin 差'],[[r['model'],r['experiment'],r['n'],r['exact'],r['response_exact'],num(r['max_margin_delta'])] for r in audit['path_phase_parity']])
    table(report,['模型','路径','随机种子','与本路径 C 重合头数'],[[m,e,k,n] for m,v in models.items() for e,rs in v.get('path_random_overlaps',{}).items() for k,n in rs.items()])
    report.append('全卡显存采样峰值（MiB）为 '+', '.join(f'{k}={v}' for k,v in audit.get('sampled_whole_device_peak_MiB',{}).items())+'。采样值均低于 80 GB；每阶段 allocator reserved 峰见前表。')
    report.append('GPU6 的 Qwen E1 并行生成日志保存初始全卡占用与 allocator cap（两者合计低于 80 GB），连续整卡峰值 telemetry 未存档。部分 core done 收据在恢复时重新写出，因此 GPU 字段与累积 reserved 峰反映最后恢复进程。已核对可用 core allocator cap 和 Torchcast judge peak 日志；详细证据见 summary/final_audit.json 的 core_resource_receipts。')
    report.append('从原始路径逐题数据独立重算的 792 个效应、自由效应及绝对效应 CI 与路径 Worker 汇总逐项一致。原 Worker 保留率使用绝对值比，本报告按指定带符号比重新计算，并对 E6 full/orth 采用同模式历史 HX。')
    report.append('本轮随机对照遵循用户指定的头数及逐层数量匹配，每类五种子。历史 E1/P0-2 另含跨层范数分层随机及固定 style 对照，本轮的随机基线采用逐层匹配版本；对应的全头与 Rank-4 分开统计。')
    report+=['## 范围及缺失项','',
      '- 扩展模型原论文报告了较小规模的 1D z gap 交换，现有路径套件及扩展模型归档未发现对应 E3–E6 block/rescue 结果。扩展模型验收范围为 E0 与原规模 E1。','- 历史扩展模型 z 读出向量未持久化，记录 projector 和真实解码验收，z 差留空。历史 E1 margin 未保存，报告本轮绝对 margin 效应及 CI。','- E7 nat 和 unc 充分性无原同协议五随机套件，历史 D2 paired/unrelated Rank-4 各有五匹配随机，mean、full、orth 无同模式随机。','- 缺失历史量在 JSON 中为 null、表格中为破折号。完整逐题产物及路径 Worker 报告保留在原目录。','',
      '## 产物与复现','',
      'summary/CORE_COMPARISON.csv 与 JSON 汇总实际效应和 CI。summary/core_conditions.csv、core_effects.csv、core_results.json、path_results_signed_retention.json 包含全部条件及配对差异。summary/final_audit.json 记录逐阶段验证与哈希。LaTeX 表及两张矢量 PDF 位于 paper_tables/、figures/。运行 bash run_all.sh audit 可从既有逐题产物重新生成验收、统计与最终报告。']
    (ROOT/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
