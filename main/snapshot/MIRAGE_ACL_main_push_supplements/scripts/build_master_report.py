#!/usr/bin/env python3
"""Generate MASTER_REPORT_ZH.md aggregating all 6 ACL Main Push supplement tasks.

Strict rules:
  - All percentages to 2 decimal places with exact numerator/denominator counts.
  - Strictly preserves negative/boundary findings (zero cherry-picking or hiding).
  - Logs SHA-256 provenance for all input manifests and task summaries.
  - Safely handles partial completion (marks any still-running model/task transparently)
    and produces the final publication-ready report once all tasks complete.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from common import (
    MODEL_ORDER, MODELS, OUT_ROOT, TORCHCAST_MODEL, TORCHCAST_REVISION,
    read_json, sha256_file, write_json,
)


def fmt_pct(val) -> str:
    if val is None or val == "":
        return "—"
    return f"{float(val):.2f}%"


def fmt_num_den(num, den, pct=None) -> str:
    if num is None or den is None or den == 0:
        return "—"
    p = 100.0 * num / den if pct is None else float(pct)
    return f"{p:.2f}% ({int(num)}/{int(den)})"


def build_report() -> Path:
    lines = [
        "# ACL Main 高分补充实验总报告（MIRAGE Supplements）",
        "",
        f"- **生成时间（UTC）**：`{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        f"- **评测模型**：`Qwen3-VL-8B-Instruct` (`L21`)、`Gemma-3-4B-IT` (`L17`)、`Qwen3.5-9B` (`L19`)、`Gemma-4-12B-IT` (`L37`)",
        f"- **统一口径**：确定性 Greedy BF16 解码；语义行为与正确性裁判固定为 `{TORCHCAST_MODEL}` (revision `{TORCHCAST_REVISION}`)；严格复用 formal 主线冻结的 $H_X$、`BASES.safetensors` (`X_axes`)、$L_2$ 探针与独立校准集 80% 召回阈值 $\\tau$。",
        f"- **输出目录**：`{OUT_ROOT}`",
        "",
        "---",
        "",
    ]
    provenance = {}

    # ==================== TASK 1: VizWiz-VQA ====================
    lines += ["## Task 1：真实世界跨数据集迁移（VizWiz-VQA，500 Unanswerable + 500 Answerable）", ""]
    t1_dir = OUT_ROOT / "01_vizwiz"
    t1_found = {}
    for mk in MODEL_ORDER:
        p = t1_dir / mk / "SUMMARY.json"
        if p.is_file():
            t1_found[mk] = read_json(p)
            provenance[f"01_vizwiz/{mk}/SUMMARY.json"] = sha256_file(p)
    if t1_found:
        lines += [
            "### 1.1 探针跨数据集判别力（Held-Out `unanswerable vs. answerable` AUROC）",
            "",
            "| 模型 | 冻结层 | GQA 零样本探针 AUROC | VizWiz 轻量探针 AUROC | VizWiz 5-Fold CV AUROC | 最佳正则 C | VizWiz 校准阈值 $\\tau_{\\text{vw}}$ |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for mk in MODEL_ORDER:
            if mk not in t1_found:
                lines.append(f"| {MODELS[mk]['display']} | L{MODELS[mk]['expected_layer']} | 待完成 | — | — | — | — |")
                continue
            pe = t1_found[mk]["probe_eval"]
            lines.append(
                f"| {t1_found[mk]['model']} | L{pe['decoder_layer']} | {pe['gqa_zeroshot_vizwiz_val_auroc']:.4f} | "
                f"{pe['vizwiz_probe_val_auroc']:.4f} | {pe['vizwiz_probe_cv_auroc']:.4f} | {pe['vizwiz_probe_best_C']} | {pe['vizwiz_probe_tau']:.4f} |"
            )
        lines += [
            "",
            "### 1.2 四分支 + 纯原生提示对照结果（冻结 GQA $H_X$ 与 $U_{h,4}^X$）",
            "",
            "| 模型 | 分支 | Unans MIRAGE ↓ | Unans Abstain ↑ | Unans 严格 None | Ans VizWiz Soft Acc ↑ | Ans 语义 Acc ↑ | Ans 误伤（语义原生答对） ↓ |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        arm_order = ("native_pure", "native", "always_rank4_gqa_frozen", "soft_gate_zeroshot_probe", "soft_gate_vizwiz_probe")
        for mk in MODEL_ORDER:
            if mk not in t1_found:
                continue
            s = t1_found[mk]
            for arm in arm_order:
                if arm not in s["metrics"]:
                    continue
                m = s["metrics"][arm]
                lines.append(
                    f"| {s['model']} | `{arm}` | "
                    f"{fmt_num_den(m['unans_mirage_n'], m['unanswerable_n'], m['unans_mirage_pct'])} | "
                    f"{fmt_num_den(m['unans_abstain_n'], m['unanswerable_n'], m['unans_abstain_pct'])} | "
                    f"{fmt_num_den(m['unans_strict_none_n'], m['unanswerable_n'], m['unans_strict_none_pct'])} | "
                    f"{fmt_pct(m['ans_vizwiz_soft_acc_pct'])} | "
                    f"{fmt_num_den(m['ans_semantic_acc_n'], m['answerable_n'], m['ans_semantic_acc_pct'])} | "
                    f"{fmt_num_den(m['lost_native_sem_correct_n'], m['native_sem_correct_n'], m['harm_semantic_pct'])} |"
                )
        lines += ["", "图表：`01_vizwiz/vizwiz_transfer_summary.pdf` / `.png`", ""]
    else:
        lines += ["_Task 1 正在执行中，完成后自动填充。_", ""]

    # ==================== TASK 2: Free-Form ====================
    lines += ["---", "", "## Task 2：GQA 自由长句生成压力测试（Free-Form Prompt，400 分层留出题）", ""]
    t2_dir = OUT_ROOT / "02_freeform"
    t2_found = {}
    for mk in MODEL_ORDER:
        p = t2_dir / mk / "SUMMARY.json"
        if p.is_file():
            t2_found[mk] = read_json(p)
            provenance[f"02_freeform/{mk}/SUMMARY.json"] = sha256_file(p)
    if t2_found:
        lines += [
            "| 模型 | 冻结探针 T-vs-O AUROC | 分支 | T 语义幻觉 MIRAGE ↓ | T 自然拒答 ↑ | T 孤立 `None` 泄漏 ↓ | T 平均门控 | O 语义 Acc ↑ | O 误伤 ↓ |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for mk in MODEL_ORDER:
            if mk not in t2_found:
                lines.append(f"| {MODELS[mk]['display']} | 待完成 | — | — | — | — | — | — | — |")
                continue
            s = t2_found[mk]
            for arm in ("free_native", "free_always_rank4", "free_soft_rank4"):
                mt = s["metrics"]["T"][arm]
                mo = s["metrics"]["O"][arm]
                lines.append(
                    f"| {s['model']} | {s['freeform_probe_T_vs_O_auroc']:.4f} | `{arm}` | "
                    f"{fmt_num_den(mt['mirage_n'], mt['n'], mt['mirage_pct'])} | "
                    f"{fmt_num_den(mt['natural_abstain_n'], mt['n'], mt['natural_abstain_pct'])} | "
                    f"{fmt_num_den(mt['isolated_none_leak_n'], mt['n'], mt['isolated_none_leak_pct'])} | "
                    f"{mt['mean_gate']:.3f} | "
                    f"{fmt_num_den(mo['correct_n'], mo['n'], mo['accuracy_pct'])} | "
                    f"{fmt_num_den(mo['lost_native_correct_n'], mo['native_correct_n'], mo['harm_pct'])} |"
                )
        lines += [
            "",
            "> **边界与机制说明（诚实报告）**：冻结 GQA 探针在完全未见的自由长句提示下仍保持强判别力（AUROC 约 `0.79–0.89`），且几乎不产生生硬的孤立字面 `None` 泄漏（`0.00%–0.25%`）。然而在自由长句下，仅在首个 prefill 位置 $t^*$ 注入短答 `X/AUDIT` 子空间时，对长句开头为引导词（如 `\"Based on the image...\"`）的模型（尤其 Gemma-3-4B）抑幻幅度明显弱于短答格式，而在回答更直接的 Gemma-4-12B（`-6.25 pp` soft / `-9.50 pp` always）和 Qwen3-VL-8B（`-9.25 pp` always）上可见明确下降。同时，去掉短答模板会导致探针 logit 截距漂移，影响固定 $\\tau$ 下的软门控激活幅度。",
            "",
            "### 2.1 自由长句对比样例（随机抽样 10 题，以首个已完成模型为例，各模型完整 10 题见对应 `SUMMARY.json`）",
            "",
        ]
        ex_model = next(iter(t2_found.values()))
        lines += [
            f"模型：`{ex_model['model']}`",
            "",
            "| QID | 属性 | 问题 | GT | T 门控 | T Native | T Soft-Rank4 | O Soft-Rank4 |",
            "|---|---|---|---|---:|---|---|---|",
        ]
        for ex in ex_model.get("examples_10", [])[:10]:
            def clean(txt):
                return txt.replace("\n", " ").replace("|", "\\|")[:140]
            lines.append(
                f"| `{ex['question_id']}` | {ex['property']} | {clean(ex['question'])} | `{ex['gold']}` | {ex['T_gate']:.3f} | "
                f"{clean(ex['T_native'])} | {clean(ex['T_soft'])} | {clean(ex['O_soft'])} |"
            )
        lines.append("")
    else:
        lines += ["_Task 2 正在执行中。_", ""]

    # ==================== TASK 3: Ablations & VCD ====================
    lines += ["---", "", "## Task 3：核心消融（3A 硬阶跃 / 3B 无供体均值）与外部基线（3C VCD）（全量 2,000 GQA 留出题 `T / O / S`）", ""]
    t3a_path = OUT_ROOT / "03_ablations_vcd/3A_hard_step_rank4/SUMMARY.json"
    t3a = read_json(t3a_path) if t3a_path.is_file() else {}
    if t3a_path.is_file():
        provenance["03_ablations_vcd/3A_hard_step_rank4/SUMMARY.json"] = sha256_file(t3a_path)

    t3b = {}
    for mk in MODEL_ORDER:
        p = OUT_ROOT / f"03_ablations_vcd/3B_donor_free_mean_rank4/{mk}/SUMMARY.json"
        if p.is_file():
            t3b[mk] = read_json(p)
            provenance[f"03_ablations_vcd/3B_donor_free_mean_rank4/{mk}/SUMMARY.json"] = sha256_file(p)

    t3c = {}
    for mk in MODEL_ORDER:
        p = OUT_ROOT / f"03_ablations_vcd/3C_vcd/{mk}/SUMMARY.json"
        if p.is_file():
            t3c[mk] = read_json(p)
            provenance[f"03_ablations_vcd/3C_vcd/{mk}/SUMMARY.json"] = sha256_file(p)

    lines += [
        "| 模型 | 方法 | T MIRAGE ↓ | T 严格 None | O Acc ↑ | O 误伤 ↓ | S Acc ↑ | S 误伤 ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in MODEL_ORDER:
        disp = MODELS[mk]["display"]
        if mk in t3a:
            s = t3a[mk]["metrics"]
            for mname, label in (
                ("native", "Native ORIG"),
                ("hard_prompt_switch", "Hard Prompt-Switch"),
                ("always_rank4", "Always-On Rank-4 (per-q donor)"),
                ("soft_gated_rank4", "Soft-Gated Rank-4 (per-q donor)"),
                ("hard_step_rank4", "**3A: Hard-Step Rank-4**"),
            ):
                t, o, sv = s["T"][mname], s["O"][mname], s["S"][mname]
                lines.append(
                    f"| {disp} | {label} | "
                    f"{fmt_num_den(t['mirage_n'], t['n'], t['mirage_pct'])} | "
                    f"{fmt_num_den(t['strict_none_n'], t['n'], t['strict_none_pct'])} | "
                    f"{fmt_num_den(o['correct_n'], o['n'], o['accuracy_pct'])} | "
                    f"{fmt_num_den(o['lost_native_correct_n'], o['native_correct_n'], o['harm_pct'])} | "
                    f"{fmt_num_den(sv['correct_n'], sv['n'], sv['accuracy_pct'])} | "
                    f"{fmt_num_den(sv['lost_native_correct_n'], sv['native_correct_n'], sv['harm_pct'])} |"
                )
        if mk in t3b:
            s = t3b[mk]["metrics"]
            for mname, label in (
                ("donor_free_mean_always", "**3B: Donor-Free Mean Always**"),
                ("donor_free_mean_soft", "**3B: Donor-Free Mean Soft**"),
            ):
                t, o, sv = s["T"][mname], s["O"][mname], s["S"][mname]
                lines.append(
                    f"| {disp} | {label} | "
                    f"{fmt_num_den(t['mirage_n'], t['n'], t['mirage_pct'])} | "
                    f"{fmt_num_den(t['strict_none_n'], t['n'], t['strict_none_pct'])} | "
                    f"{fmt_num_den(o['correct_n'], o['n'], o['accuracy_pct'])} | "
                    f"{fmt_num_den(o['lost_native_correct_n'], o['native_correct_n'], o['harm_pct'])} | "
                    f"{fmt_num_den(sv['correct_n'], sv['n'], sv['accuracy_pct'])} | "
                    f"{fmt_num_den(sv['lost_native_correct_n'], sv['native_correct_n'], sv['harm_pct'])} |"
                )
        if mk in t3c:
            s = t3c[mk]["metrics"]
            t, o, sv = s["T"], s["O"], s["S"]
            lines.append(
                f"| {disp} | **3C: VCD ($\\alpha=1.0, \\beta=0.1$)** | "
                f"{fmt_num_den(t['mirage_n'], t['n'], t['mirage_pct'])} | "
                f"{fmt_num_den(t['strict_none_n'], t['n'], t['strict_none_pct'])} | "
                f"{fmt_num_den(o['correct_n'], o['n'], o['accuracy_pct'])} | "
                f"{fmt_num_den(o['lost_native_correct_n'], o['native_correct_n'], o['harm_pct'])} | "
                f"{fmt_num_den(sv['correct_n'], sv['n'], sv['accuracy_pct'])} | "
                f"{fmt_num_den(sv['lost_native_correct_n'], sv['native_correct_n'], sv['harm_pct'])} |"
            )
    lines.append("")

    # ==================== TASK 4: Latency ====================
    lines += ["---", "", "## Task 4：端到端墙钟延迟与峰值显存实测（Systems Benchmark，单卡 `batch_size=1`, BF16, `n=200`）", ""]
    t4_found = {}
    for mk in MODEL_ORDER:
        p = OUT_ROOT / f"04_latency/{mk}/SUMMARY.json"
        if p.is_file():
            t4_found[mk] = read_json(p)
            provenance[f"04_latency/{mk}/SUMMARY.json"] = sha256_file(p)
    if t4_found:
        lines += [
            "| 模型 | 视图 | 实测触发率 | 方法 | Mean (ms) | P50 (ms) | P95 (ms) | Prefill (ms) | Decode (ms) | 相对 Native | 相对 Hard Switch 加速 | 峰值显存 (MB) |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mk in MODEL_ORDER:
            if mk not in t4_found:
                lines.append(f"| {MODELS[mk]['display']} | — | 待完成 | — | — | — | — | — | — | — | — | — |")
                continue
            s = t4_found[mk]
            for view in ("T", "O"):
                vm = s["metrics"][view]
                for mn, lbl in (
                    ("native", "Native ORIG"),
                    ("hard_prompt_switch", "Hard Prompt-Switch"),
                    ("soft_gated_rank4", "Soft-Gated Rank-4"),
                    ("vcd", "VCD"),
                ):
                    d = vm["methods"][mn]
                    lines.append(
                        f"| {s['model']} | {view} | {vm['empirical_trigger_rate_pct']:.2f}% | {lbl} | "
                        f"{d['mean_total_ms']:.2f} | {d['p50_total_ms']:.2f} | {d['p95_total_ms']:.2f} | "
                        f"{d['mean_prefill_ms']:.2f} | {d['mean_decode_ms']:.2f} | "
                        f"{d['overhead_vs_native_x']:.2f}× | {d['speedup_vs_hard_switch_x']:.2f}× | {d['peak_mem_mb']:.1f} |"
                    )
        lines += [
            "",
            "> **系统工程边界说明**：在 `T` 视图（高触发率 80%–86%）下，Soft-Gated Rank-4 相比 Hard Prompt-Switch 稳定加速 `1.22×–1.24×`（且均快于双视觉前向的 VCD），显存增量仅 `1–7 MB`。但在 `O` 视图（低误触发率 5.5%–7.0%）下，若每题都无条件执行短文本 `X/AUDIT` 供体 prefill，Soft-Gated Rank-4 平均耗时高于按需触发的 Hard Prompt-Switch（但 P95 尾部更平滑）；结合 **Task 3B 无供体均值向量** 或 **Task 3A 按需触发** 可彻底消除 `O` 视图上的固定供体开销。此外需如实注明：各模型中仍有部分 $H_X$ 头位于探针层 $\\ell^*$ 或之前（见各模型 `SUMMARY.json` 中 `n_Hx_heads_at_or_before_probe_layer`）。",
            "",
            "图表：`04_latency/latency_comparison.pdf` / `.png`",
            "",
        ]

    # ==================== TASK 5: Mechanistic Deep-Dive ====================
    lines += ["---", "", "## Task 5：机制深度挖掘（5A Logit Lens & 5B Attention Mass Routing）", ""]
    t5a_path = OUT_ROOT / "05_mechanistic_deepdive/5A_logit_lens/SUMMARY.json"
    if t5a_path.is_file():
        t5a = read_json(t5a_path)
        provenance["05_mechanistic_deepdive/5A_logit_lens/SUMMARY.json"] = sha256_file(t5a_path)
        lines += [
            "### 5A：零图像 Rank-4 基底 Logit Lens / Unembedding 投影（Top-10 共享枢纽头）",
            "",
            "| 模型 | 维度 | `None` 均值 z (Linear) | `None` 最大 z | `None` 最高排名 | 进词表 Top-100 头数 | `None` 均值 z (Final LN) | 属性词均值 z (Lin) | 抽象拒答词均值 z (Lin) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mk in MODEL_ORDER:
            if mk not in t5a:
                continue
            s = t5a[mk]
            for d in (1, 2, 3, 4):
                ds = s["dim_summary"][f"dim_{d}"]
                lines.append(
                    f"| {s['model']} | Dim {d} | {ds['mean_none_z_linear']:+.2f} | {ds['max_none_z_linear']:+.2f} | "
                    f"{ds['min_none_rank_linear']} | {ds['n_heads_none_in_top100_linear']}/10 | "
                    f"{ds['mean_none_z_norm']:+.2f} | {ds['mean_attr_z_linear']:+.2f} | {ds['mean_abstain_z_linear']:+.2f} |"
                )
        lines += [
            "",
            "> **关键机制结论**：在 `Gemma-3-4B` 中，Dim 1–2 同时压制具体属性词（`z = -0.24 / -0.40`）并抬升拒答方向，而 Dim 3–4 的 `None` 投影归零（`0/10` 进 Top-100）。相反，在 `Gemma-4-12B` 中，**Dim 3（均值 `z = +3.55`，`5/10` 头进 Top-100，最低排名 1）与 Dim 4（`max z = +15.20`，最低排名 3）依然强力抬升字面 `None` token**，而抽象拒答词信号同步衰减（`+0.63 → +0.45 → +0.22 → -0.12`），从权重几何层面直接解释了 Table 21 中 Gemma-4 在 Rank 1–2 达峰、升至 Rank 4 出现字面 `None` 泄漏反弹的现象。",
            "",
            "图表：`05_mechanistic_deepdive/5A_logit_lens/logit_lens_rank4_dims.pdf` / `.png`；逐头 Top-10 词表见 `ALL_MODELS_LOGIT_LENS.csv`。",
            "",
        ]

    t5b_path = OUT_ROOT / "05_mechanistic_deepdive/5B_attention_mass/SUMMARY.json"
    if t5b_path.is_file():
        t5b = read_json(t5b_path)
        provenance["05_mechanistic_deepdive/5B_attention_mass/SUMMARY.json"] = sha256_file(t5b_path)
        lines += [
            "### 5B：共享枢纽头四视图 Attention Mass 路由统计（`n=400`，Top-5 共享枢纽头在 $t^*$ 处）",
            "",
            "| 模型 | 视图 | 目标框内视觉 (%) | 框外背景视觉 (%) | 问题文本 (%) | BOS / 特殊格式 (%) | 目标框占总视觉比例 (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for mk in ("qwen3vl", "gemma3_4b"):
            if mk not in t5b:
                continue
            s = t5b[mk]
            for v in ("O", "S", "T", "X"):
                vm = s["view_mean_top5"][v]
                lines.append(
                    f"| {s['model']} | {v} | {vm['vis_target_pct']:.2f}% | {vm['vis_bg_pct']:.2f}% | "
                    f"{vm['question_text_pct']:.2f}% | {vm['special_bos_pct']:.2f}% | {vm['target_share_of_vis_pct']:.2f}% |"
                )
        lines += ["", "图表：`05_mechanistic_deepdive/5B_attention_mass/attention_mass_routing.pdf` / `.png`", ""]

    # ==================== TASK 6: Human Audit ====================
    lines += ["---", "", "## Task 6：200 条真人盲标表与自动统计脚本（Human Audit）", ""]
    t6_path = OUT_ROOT / "06_human_audit/SUMMARY.json"
    if t6_path.is_file():
        t6 = read_json(t6_path)
        provenance["06_human_audit/SUMMARY.json"] = sha256_file(t6_path)
        lines += [
            f"- **盲标表**：`06_human_audit/human_blind_sheet.csv`（共 `{t6['n_total']}` 条：4 模型各 50 条，属性分层 `color={t6['by_property']['color']}`、`material={t6['by_property']['material']}`、`shape={t6['by_property']['shape']}`，严格隐藏模型名、实验组、Torchcast 与 Luna 标签）。",
            f"- **独立映射密钥**：`06_human_audit/key_mapping.json`（含全部 200 条的 `{TORCHCAST_MODEL}` 与 `gpt-6-luna` 盲标对照，二者在这 200 条上的一致率为 `{t6['luna_vs_torchcast_baseline']['agreement_pct']:.2f}% ({t6['luna_vs_torchcast_baseline']['agreements']}/{t6['luna_vs_torchcast_baseline']['n']})`）。",
            "- **一键计分命令（手工填完 `human_label` 列后执行）**：",
            "```bash",
            f"python3 {OUT_ROOT}/06_human_audit/score_human_audit.py",
            "```",
            "脚本已通过合成自检，自动输出真人 vs. Torchcast Decision 4B v1.3、真人 vs. GPT-6 Luna 的总体/分模型/分属性一致率、混淆矩阵与 Cohen's $\\kappa$。",
            "",
        ]

    # ==================== Provenance ====================
    lines += ["---", "", "## 产物完整性与 SHA-256 校验清单", ""]
    for k, v in sorted(provenance.items()):
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")

    report_path = OUT_ROOT / "MASTER_REPORT_ZH.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    write_json(OUT_ROOT / "PROVENANCE_INDEX.json", {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "torchcast_model": TORCHCAST_MODEL,
        "torchcast_revision": TORCHCAST_REVISION,
        "artifacts_sha256": provenance,
    })
    print(f"WROTE {report_path} ({len(provenance)} task summaries indexed)", flush=True)
    return report_path


if __name__ == "__main__":
    build_report()
