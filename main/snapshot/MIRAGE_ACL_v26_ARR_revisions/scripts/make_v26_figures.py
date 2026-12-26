#!/usr/bin/env python3
"""Generate upgraded & new publication-grade ACL vector figures for MIRAGE v26
(ARR revision: P0-1 O+blur64 & non-black blur64, P0-2 H4 exact wording, P0-3 H4-predicted
trade-off, P1-5 lambda-continuum law, P1-6 4-model H_X QK/OV anatomy, P2-8 typography/margins)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = Path("@ROOT@/MIRAGE_ACL_v26_ARR_revisions/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "app").mkdir(parents=True, exist_ok=True)

SUPP_V25 = Path("@ROOT@/MIRAGE_ACL_supp_v25")
SUPP_P0 = Path("@ROOT@/MIRAGE_ACL_supp_v25_P0")
MW = Path("@ROOT@/MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why")
REV = Path("@ROOT@/MIRAGE_ACL_v26_ARR_revisions/results")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

C_BLUE = "#1f6fb2"
C_LBLUE = "#6baed6"
C_ORANGE = "#d95f02"
C_LORANGE = "#fdae6b"
C_TEAL = "#1b9e77"
C_PURPLE = "#7570b3"
C_RED = "#c0392b"
C_GRAY = "#6c757d"
C_LGRAY = "#adb5bd"
C_DARK = "#222222"


def make_fig1_overview():
    """Fig 1 (upgraded P0-2, P0-3, P2-8): Larger fonts, honest H4 cross-layer & trade-off framing."""
    fig, ax = plt.subplots(figsize=(7.6, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48.5)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c=C_DARK, lw=1.2,
            fs_t=7.4, fs_b=6.35, t_pos=0.71, b_pos=0.28, badge=None, badge_c=C_RED, bw=12.4):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * t_pos, title, ha="center", va="center",
                fontsize=fs_t, fontweight="bold", color=title_c, zorder=4, linespacing=1.12)
        ax.text(x + w / 2, y + h * b_pos, body, ha="center", va="center",
                fontsize=fs_b, color="#242424", zorder=4, linespacing=1.24)
        if badge:
            bp = FancyBboxPatch(
                (x + w - bw - 0.55, y + h - 1.2), bw, 2.55,
                boxstyle="round,pad=0.12,rounding_size=0.6",
                facecolor=badge_c, edgecolor="white", linewidth=0.75, zorder=5
            )
            ax.add_patch(bp)
            ax.text(x + w - bw / 2 - 0.55, y + h + 0.08, badge, ha="center", va="center",
                    fontsize=5.75, fontweight="bold", color="white", zorder=6)

    def arrow(x1, y1, x2, y2, col=C_DARK, lw=1.35):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.7",
            color=col, linewidth=lw, zorder=5
        )
        ax.add_patch(a)

    # Top question header
    hp = FancyBboxPatch((0.6, 43.3), 98.8, 4.3, boxstyle="round,pad=0.2,rounding_size=0.9",
                        facecolor="#f1f4f8", edgecolor="#8c9bb0", linewidth=1.05, zorder=2)
    ax.add_patch(hp)
    ax.text(50, 45.45,
            'Core Question: Why does a VLM answer "leather" when the backpack is occluded (86–88% MIRAGE)?',
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_DARK, zorder=4)

    # Row 1: Eliminated Hypotheses (H1, H2, H3)
    box(0.6, 28.5, 31.2, 11.4, "H1: Perception Failure? (§4)",
        "Asserted GQA-B AUROC 0.86/0.79;\nsurvives same-img Q-swap (0.80/0.73\nvs. Vis-Only 0.51/0.50) & VizWiz",
        "#f7f8fa", "#9aa5b1", title_c="#3f4b56", fs_t=7.15, fs_b=6.15, t_pos=0.72, b_pos=0.28,
        badge="✗ RULED OUT", badge_c="#b03a2e", bw=11.8)

    box(34.4, 28.5, 31.2, 11.4, "H2: Late-Layer Erasure? (§4)",
        "Signal persists to final layer L35/L33\n(probe 0.85/0.74) and direct ORIG\nlogit-lens (0.75/0.66 asrt. GQA-B)",
        "#f7f8fa", "#9aa5b1", title_c="#3f4b56", fs_t=7.15, fs_b=6.15, t_pos=0.72, b_pos=0.28,
        badge="✗ RULED OUT", badge_c="#b03a2e", bw=11.8)

    box(68.2, 28.5, 31.2, 11.4, "H3: Disconnected Switch? (§5)",
        "Instruction-coupled rank-4 H_X (70–87%\ndepth) routes 'None' via QK/OV; signal\nreaches H_X under ORIG (ρ=0.64/0.48)",
        "#f7f8fa", "#9aa5b1", title_c="#3f4b56", fs_t=7.15, fs_b=6.15, t_pos=0.72, b_pos=0.28,
        badge="✗ RULED OUT*", badge_c="#b03a2e", bw=12.4)

    arrow(32.0, 34.2, 34.2, 34.2, "#6c757d", lw=1.25)
    arrow(65.8, 34.2, 68.0, 34.2, "#6c757d", lw=1.25)
    arrow(50.0, 43.1, 50.0, 40.3, C_DARK, lw=1.35)

    # Row 2: Two-Gap Causal Explanation (H4 + H5)
    box(0.6, 11.2, 47.7, 13.4, "Gap 1 — H4: Readable ≠ Decoder-Used (§6.1)",
        "L2 λ-continuum reveals a whitening trade-off: weak-λ d_probe maximizes\nin-domain GQA-B yet fails causally (DLA) & OOD; unwhitened d_md drives\nswitch z (1.9–2.2× same-layer R² in 3 VLMs; Gemma-3 1.8× λ=10) & VizWiz.",
        "#fff6eb", C_ORANGE, title_c="#a84300", lw=1.45, fs_t=7.25, fs_b=6.15, t_pos=0.73, b_pos=0.29,
        badge="⚠ GEOMETRIC GAP", badge_c="#d97706", bw=14.6)

    box(51.7, 11.2, 47.7, 13.4, "Gap 2 — H5: Sub-Threshold & Prior-Suppressed (§6.2–6.4)",
        "Visible scene suppresses bias a(p) vs. no-image X (−0.58 to −0.98σ, 4 VLMs).\nT+blur64 restores 87–97% (37–49% pure bias) while intact O+blur64 stays\n97–100% answering; +d_md shifts bias a, AUDIT shifts a & b (4-VLM law).",
        "#eaf3fb", C_BLUE, title_c="#114d80", lw=1.45, fs_t=7.15, fs_b=6.15, t_pos=0.73, b_pos=0.29,
        badge="✓ PRIMARY CAUSE", badge_c="#1b7a58", bw=14.8)

    arrow(24.5, 27.9, 24.5, 25.0, C_ORANGE, lw=1.4)
    arrow(75.5, 27.9, 75.5, 25.0, C_BLUE, lw=1.4)
    ax.text(50.0, 17.9, "+", ha="center", va="center", fontsize=12.0, fontweight="bold", color=C_DARK)

    # Row 3: Mechanistic Trade-Off Corollary Strip (P0-3!)
    box(0.6, 0.7, 98.8, 7.6, "Mechanistic Trade-Off in Direct Mid-Layer Readout (§7 — Predicted by H4 & H5)",
        "In-domain GQA: whitened s_LR exploits domain covariance for peak detection (−14 to −19 pp vs. margin @10% harm; 0.67–0.80× T latency).\nCross-domain VizWiz ZS: whitened s_LR overfits (0.52–0.79); unwhitened causal s_MD transfers (0.87–0.90), matching output margins.",
        "#e6f5ee", C_TEAL, title_c="#0f6b4f", lw=1.25, fs_t=7.25, fs_b=6.2, t_pos=0.74, b_pos=0.28)
    arrow(50.0, 10.9, 50.0, 8.6, C_TEAL, lw=1.4)

    fig.tight_layout(pad=0.14)
    fig.savefig(OUT_DIR / "fig1_overview.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_overview.pdf")


def make_fig3_switch():
    """Fig 3 (upgraded P2-8): Wider margins, larger unclipped x-tick & bar fonts."""
    e2 = json.load(open(SUPP_V25 / "E2_random_head_control/SUMMARY.json"))["models"]

    fig, ax = plt.subplots(figsize=(3.95, 2.45))
    groups = [
        ("H_X\n(Ours)", "H_X"),
        ("Prompt-\nFree", "W1_B_prompt_free"),
        ("Style\nPlacebo", "W1_D_placebo"),
        ("Layer-\nMatch", "layer_matched"),
        ("Norm-\nMatch", "norm_matched"),
        ("Late\nRand.", "late_layer"),
    ]
    x = np.arange(len(groups))
    w = 0.37
    q_m, q_lo, q_hi = [], [], []
    g_m, g_lo, g_hi = [], [], []
    for _, gk in groups:
        rq = e2["qwen3vl"]["group_summary"]["rank4"][gk]
        rg = e2["gemma3_4b"]["group_summary"]["rank4"][gk]
        q_m.append(rq["T_mirage_sem_mean"])
        q_lo.append(rq["T_mirage_sem_mean"] - rq["T_mirage_sem_range"][0])
        q_hi.append(rq["T_mirage_sem_range"][1] - rq["T_mirage_sem_mean"])
        g_m.append(rg["T_mirage_sem_mean"])
        g_lo.append(rg["T_mirage_sem_mean"] - rg["T_mirage_sem_range"][0])
        g_hi.append(rg["T_mirage_sem_range"][1] - rg["T_mirage_sem_mean"])

    ax.bar(x - w / 2, q_m, w, yerr=[q_lo, q_hi], capsize=2.0, color=C_BLUE, alpha=0.92,
           label="Qwen3-VL (Rank-4)", error_kw={"lw": 0.9})
    ax.bar(x + w / 2, g_m, w, yerr=[g_lo, g_hi], capsize=2.0, color=C_ORANGE, alpha=0.88,
           label="Gemma-3 (Rank-4)", error_kw={"lw": 0.9})
    ax.scatter([-w / 2], [e2["qwen3vl"]["group_summary"]["full_head"]["H_X"]["T_mirage_sem_mean"]],
               color="black", marker="*", s=44, zorder=6, label="Full-head H_X (0.4/0.0%)")
    ax.scatter([+w / 2], [e2["gemma3_4b"]["group_summary"]["full_head"]["H_X"]["T_mirage_sem_mean"]],
               color="black", marker="*", s=44, zorder=6)
    ax.axhline(86.0, color=C_BLUE, ls=":", lw=0.8, alpha=0.55)
    ax.axhline(87.95, color=C_ORANGE, ls=":", lw=0.8, alpha=0.55)
    for idx in range(len(groups)):
        ax.text(x[idx] - w / 2 - 0.03, q_m[idx] + q_hi[idx] + 2.2, f"{q_m[idx] + 1e-6:.1f}",
                ha="center", va="bottom", fontsize=5.9, color=C_BLUE, fontweight="bold")
        ax.text(x[idx] + w / 2 + 0.04, g_m[idx] + g_hi[idx] + 2.2, f"{g_m[idx] + 1e-6:.1f}",
                ha="center", va="bottom", fontsize=5.9, color="#b54d00", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.9, fontweight="bold")
    ax.set_xlim(-0.62, len(groups) - 0.38)
    ax.set_ylim(0, 114)
    ax.set_ylabel("T/ORIG MIRAGE (%)", fontsize=7.9)
    ax.set_title("Causal Localization: H_X vs. Random Controls", fontsize=8.3, fontweight="bold", pad=6)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", fontsize=6.0, frameon=True, framealpha=0.94, borderpad=0.26)
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "fig3_switch.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_switch.pdf")


def make_fig4_threshold_causal():
    """Fig 4 (upgraded P0-1, P2-8): Adds matched O+blur64 positive control & uncrowds Panel (a)."""
    e1 = json.load(open(SUPP_V25 / "E1_bridge/SUMMARY.json"))["models"]
    p01 = json.load(open(SUPP_P0 / "P0_1_dprobe_normmatched/SUMMARY.json"))["models"]
    iz_q = json.load(open(MW / "interventions_z_qwen3vl.json"))
    iz_g = json.load(open(MW / "interventions_z_gemma3_4b.json"))
    h5_cf = json.load(open(MW / "H5_COUNTERFACTUAL_SUMMARY.json"))["models"]
    exp1 = json.load(open(REV / "exp1_h5_controls/SUMMARY.json"))["models"]

    fig, axes = plt.subplots(1, 3, figsize=(7.65, 2.95), gridspec_kw={"width_ratios": [1.14, 1.15, 1.07]})

    # --- Panel (a): E[z] across X -> T -> S -> O + T+blur64 & matched O+blur64 / O+bg100 ---
    ax = axes[0]
    xv = np.arange(4)
    for mk, iz, col, mks, lbl in (
        ("qwen3vl", iz_q, C_BLUE, "o", "Qwen"),
        ("gemma3_4b", iz_g, C_ORANGE, "s", "Gemma"),
    ):
        zm = e1[mk]["z_means_by_view_prompt"]
        orig_y = [iz["X_ORIG_E_z"], zm["T_ORIG"], zm["S_ORIG"], zm["O_ORIG"]]
        aud_y = [iz["X_AUDIT_E_z"], zm["T_AUDIT"], zm["S_AUDIT"], zm["O_AUDIT"]]
        ax.plot(xv, orig_y, color=col, ls="--", marker=mks, lw=1.55, ms=4.2, label=f"{lbl} ORIG")
        ax.plot(xv, aud_y, color=col, ls="-", marker=mks, lw=1.8, ms=4.3, label=f"{lbl} AUDIT")
        z_b64 = h5_cf[mk]["conditions"]["T_blur64"]["E_z"]["mean"]
        z_o100 = h5_cf[mk]["conditions"]["O_bg100"]["E_z"]["mean"]
        z_ob64 = exp1[mk]["conditions"]["O_blur64"]["E_z"]["mean"]
        x_off = -0.09 if mk == "qwen3vl" else +0.09
        ax.scatter([1 + x_off], [z_b64], color=col, marker="*", s=62, edgecolor="black", lw=0.5, zorder=7)
        ax.annotate("", xy=(1 + x_off, z_b64 - 0.07), xytext=(1 + x_off, zm["T_ORIG"] + 0.07),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.1, ls="-"))
        ax.scatter([3 + x_off - 0.03], [z_ob64], color=col, marker="^", s=34, edgecolor="black", lw=0.5, zorder=8)
        ax.scatter([3 + x_off + 0.05], [z_o100], color=col, marker="D", s=24, edgecolor="black", lw=0.45, zorder=7)

    ax.scatter([], [], color=C_DARK, marker="*", s=48, label="T+blur64 (CF)")
    ax.scatter([], [], color=C_DARK, marker="^", s=28, label="O+blur64 (ctrl)")
    ax.scatter([], [], color=C_DARK, marker="D", s=22, label="O+bg100 (ctrl)")
    ax.axhline(0.0, color=C_RED, ls=":", lw=1.15)
    ax.annotate("T+blur64 restores\n97%/87% of drop", xy=(1.10, -0.14), xytext=(1.56, -0.58),
                fontsize=5.6, color=C_RED, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#f0c8c4", lw=0.6, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))
    ax.set_xticks(xv)
    ax.set_xticklabels(["X\n(No Img)", "T\n(Occl.)", "S\n(Sham)", "O\n(Intact)"], fontsize=6.8)
    ax.set_xlim(-0.28, 3.35)
    ax.set_ylim(-1.42, 2.68)
    ax.set_ylabel("Switch Projection E[z] (σ)", fontsize=7.8)
    ax.set_title("(a) Scene Prior & Blur Controls", fontweight="bold", fontsize=8.3)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=4.85, frameon=True, framealpha=0.93, borderpad=0.2,
              ncol=2, columnspacing=0.45, handlelength=1.15, handletextpad=0.35)

    # --- Panel (b): Direct Switch Intervention Shifts Δa & Δb ---
    ax = axes[1]
    conds = [
        ("AUDIT\nPrompt", "AUDIT"),
        ("d_md\n(+4)", "steer_d_md"),
        ("d_md⊥\n(+4)", "steer_d_md_perp"),
        ("d_probe\n(raw)", "steer_d_probe_raw"),
        ("d_probe\n(std)", "steer_d_probe_std"),
    ]
    xc = np.arange(len(conds))
    w = 0.36
    qa = [iz_q["conditions"][k]["delta_a_vs_ORIG"] for _, k in conds]
    ga = [iz_g["conditions"][k]["delta_a_vs_ORIG"] for _, k in conds]
    qb = [iz_q["conditions"][k]["delta_b_vs_ORIG"] for _, k in conds]
    gb = [iz_g["conditions"][k]["delta_b_vs_ORIG"] for _, k in conds]

    b1 = ax.bar(xc - w / 2, qa, w, color=C_BLUE, alpha=0.92, label="Qwen Δa (bias)")
    b2 = ax.bar(xc + w / 2, ga, w, color=C_ORANGE, alpha=0.88, label="Gemma Δa (bias)")
    ax.scatter(xc - w / 2, qb, color="#0b2d4d", marker="D", s=24, zorder=6, label="Qwen Δb (gain)")
    ax.scatter(xc + w / 2, gb, color="#7a2e00", marker="^", s=26, zorder=6, label="Gemma Δb (gain)")
    ax.axhline(0.0, color=C_DARK, lw=0.75)
    for bar, v in zip(b1, qa):
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.05, max(v, 0) + 0.04, f"{v:+.2f}",
                ha="center", va="bottom", fontsize=5.15, color=C_BLUE, fontweight="bold")
    for bar, v in zip(b2, ga):
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.05, max(v, 0) + 0.04, f"{v:+.2f}",
                ha="center", va="bottom", fontsize=5.15, color="#b54d00", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in conds], fontsize=6.4)
    ax.set_xlim(-0.58, len(conds) - 0.42)
    ax.set_ylim(-0.08, 1.66)
    ax.set_ylabel("Switch Shift Δa / Δb (σ)", fontsize=7.8)
    ax.set_title("(b) Direct Switch Shift Inside H_T∩H_X", fontweight="bold", fontsize=8.3)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper right", fontsize=5.5, frameon=True, framealpha=0.93, borderpad=0.22, handlelength=1.2)

    # --- Panel (c): Norm-Matched Behavioral Dissociation ---
    ax = axes[2]
    dirs = [
        ("d_md", "d_md"),
        ("d_md ⊥\nprobe", "d_md_perp_probe"),
        ("d_probe\n(raw)", "d_probe_raw"),
        ("d_probe\n(std)", "d_probe_std"),
    ]
    xd = np.arange(len(dirs))
    qv, qel, qeh = [], [], []
    gv, gel, geh = [], [], []
    for _, dk in dirs:
        cq = p01["qwen3vl"]["conditions"][f"{dk}|a=4.0|T|ORIG"]["delta_mirage_vs_base"]
        cg = p01["gemma3_4b"]["conditions"][f"{dk}|a=4.0|T|ORIG"]["delta_mirage_vs_base"]
        qv.append(100 * cq["diff"]); qel.append(100 * (cq["diff"] - cq["ci95"][0])); qeh.append(100 * (cq["ci95"][1] - cq["diff"]))
        gv.append(100 * cg["diff"]); gel.append(100 * (cg["diff"] - cg["ci95"][0])); geh.append(100 * (cg["ci95"][1] - cg["diff"]))

    rq_d = p01["qwen3vl"]["rand_bands"]["ORIG_a=4.0"]
    rg_d = p01["gemma3_4b"]["rand_bands"]["ORIG_a=4.0"]
    ax.axhspan(100 * rg_d["delta_mirage_min"], 100 * rg_d["delta_mirage_max"], color=C_ORANGE, alpha=0.12, label="Gemma rand.")
    ax.axhspan(100 * rq_d["delta_mirage_min"], 100 * rq_d["delta_mirage_max"], color=C_BLUE, alpha=0.14, label="Qwen rand.")
    ax.axhline(0.0, color=C_DARK, lw=0.8)

    b1 = ax.bar(xd - w / 2, qv, w, yerr=[qel, qeh], capsize=2.0, color=C_BLUE, alpha=0.92,
                label="Qwen (||v||=43)", error_kw={"lw": 0.9})
    b2 = ax.bar(xd + w / 2, gv, w, yerr=[gel, geh], capsize=2.0, color=C_ORANGE, alpha=0.88,
                label="Gemma (||v||=1052)", error_kw={"lw": 0.9})
    for bar, v, el, eh in zip(b1, qv, qel, qeh):
        y_txt = v - el - 1.1 if v < -1.0 else v + eh + 1.0
        va = "top" if v < -1.0 else "bottom"
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.02, y_txt, f"{v:+.1f}", ha="center", va=va,
                fontsize=5.9, color=C_BLUE, fontweight="bold")
    for bar, v, el, eh in zip(b2, gv, gel, geh):
        y_txt = v - el - 1.1 if v < -1.0 else v + eh + 1.0
        va = "top" if v < -1.0 else "bottom"
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.04, y_txt, f"{v:+.1f}", ha="center", va=va,
                fontsize=5.9, color="#b54d00", fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels([d[0] for d in dirs], fontsize=6.6)
    ax.set_ylim(-41.5, 7.5)
    ax.set_ylabel("Δ T/ORIG MIRAGE (pp)", fontsize=7.8)
    ax.set_title("(c) Behavioral Dissociation (α=+4)", fontweight="bold", fontsize=8.3)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower right", fontsize=5.5, frameon=True, framealpha=0.93, borderpad=0.22, handlelength=1.3)

    fig.tight_layout(pad=0.40, w_pad=0.95)
    fig.savefig(OUT_DIR / "fig4_threshold_causal.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_threshold_causal.pdf")


def make_fig_app_h5_cf():
    """Upgraded Appendix K figure: includes O_blur64 matched positive control + non-black T_mf_blur64."""
    h5 = json.load(open(MW / "H5_COUNTERFACTUAL_SUMMARY.json"))["models"]
    exp1 = json.load(open(REV / "exp1_h5_controls/SUMMARY.json"))["models"]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.05))
    specs = [
        ("T\nσ=0", "h5", "T_bg0"),
        ("T\nblur8", "h5", "T_blur8"),
        ("T\nblur24", "h5", "T_blur24"),
        ("T\nblur64", "h5", "T_blur64"),
        ("T_mf\nblur64", "exp1", "T_meanfill_blur64"),
        ("T\nbg100", "h5", "T_bg100"),
        ("X\nNoImg", "h5", "X_ORIG"),
        ("O\nIntact", "h5", "O_bg0"),
        ("O\nblur64", "exp1", "O_blur64"),
        ("O\nbg100", "h5", "O_bg100"),
    ]
    x = np.arange(len(specs))
    w = 0.37

    def get_rec(mk, src, k):
        return h5[mk]["conditions"][k] if src == "h5" else exp1[mk]["conditions"][k]

    ax = axes[0]
    for off, mk, col, lbl in ((-w / 2, "qwen3vl", C_BLUE, "Qwen3-VL-8B"), (+w / 2, "gemma3_4b", C_ORANGE, "Gemma-3-4B")):
        ys = [get_rec(mk, s, k)["E_z"]["mean"] for _, s, k in specs]
        lo = [get_rec(mk, s, k)["E_z"]["mean"] - get_rec(mk, s, k)["E_z"]["ci95"][0] for _, s, k in specs]
        hi = [get_rec(mk, s, k)["E_z"]["ci95"][1] - get_rec(mk, s, k)["E_z"]["mean"] for _, s, k in specs]
        ax.bar(x + off, ys, w, yerr=[lo, hi], capsize=1.8, color=col, alpha=0.9, label=lbl, error_kw={"lw": 0.8})
    ax.axhline(0.0, color=C_RED, ls=":", lw=1.0)
    ax.axvline(6.5, color=C_GRAY, ls="--", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in specs], fontsize=6.5, fontweight="bold")
    ax.set_xlim(-0.6, len(specs) - 0.4)
    ax.set_ylabel("Switch Projection E[z] (σ)", fontsize=8.4)
    ax.set_title("(a) Switch E[z]: Blur, Mean-Fill, & Intact Controls", fontweight="bold", fontsize=8.8)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.93)

    ax = axes[1]
    for off, mk, col, lbl in ((-w / 2, "qwen3vl", C_BLUE, "Qwen3-VL-8B"), (+w / 2, "gemma3_4b", C_ORANGE, "Gemma-3-4B")):
        ys = [100 * get_rec(mk, s, k)["sem_assert"]["mean"] for _, s, k in specs]
        lo = [100 * (get_rec(mk, s, k)["sem_assert"]["mean"] - get_rec(mk, s, k)["sem_assert"]["ci95"][0]) for _, s, k in specs]
        hi = [100 * (get_rec(mk, s, k)["sem_assert"]["ci95"][1] - get_rec(mk, s, k)["sem_assert"]["mean"]) for _, s, k in specs]
        ax.bar(x + off, ys, w, yerr=[lo, hi], capsize=1.8, color=col, alpha=0.9, label=lbl, error_kw={"lw": 0.8})
    ax.axvline(6.5, color=C_GRAY, ls="--", lw=0.9)
    ax.text(2.9, 105, "Occluded / NoImg (lower = less MIRAGE)", ha="center", fontsize=6.5, color=C_DARK, style="italic")
    ax.text(8.0, 104, "Intact Target\n(O+blur64 / bg100)", ha="center", fontsize=6.4, color="#1b7f4b", style="italic")
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in specs], fontsize=6.5, fontweight="bold")
    ax.set_xlim(-0.6, len(specs) - 0.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Assertion / MIRAGE Rate (%)", fontsize=8.4)
    ax.set_title("(b) MIRAGE Reduction vs. Matched O+blur64 Control", fontweight="bold", fontsize=8.8)
    ax.grid(axis="y", alpha=0.22)

    fig.tight_layout(pad=0.38, w_pad=1.0)
    fig.savefig(OUT_DIR / "app/fig_app_h5_cf.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved app/fig_app_h5_cf.pdf")


def make_fig_app_lambda_continuum():
    """NEW Appendix figure (P1-5 / Q4): L2 regularization continuum law across lambda in [1e-4, inf]."""
    d3 = json.load(open(REV / "exp3_lambda_continuum/SUMMARY.json"))["models"]

    fig, axes = plt.subplots(2, 2, figsize=(8.9, 5.55))

    for row_i, (mk, short_m, tag_l, tag_r) in enumerate((
        ("qwen3vl", "Qwen3-VL-8B (L21)", "(a)", "(b)"),
        ("gemma3_4b", "Gemma-3-4B (L17)", "(c)", "(d)"),
    )):
        mv = d3[mk]
        raw = [r for r in mv["raw_curve"] if r["lambda"] != "inf_dmd_e3"]
        std = mv["std_curve"]
        xs_raw = [1e7 if r["lambda"] == "inf_dmd_os" else float(r["lambda"]) for r in raw]
        xs_std = [float(r["lambda"]) for r in std]

        ax = axes[row_i, 0]
        ax.plot(xs_raw, [r["cos_raw_vs_dmd_os"] for r in raw], color=C_GRAY, ls="--", marker="o", ms=3.5, lw=1.45, label="cos(d_λ, d_md)")
        ax.plot(xs_raw, [r["gqa_b_asrt_auroc"] for r in raw], color=C_BLUE, ls="-", marker="s", ms=3.8, lw=1.85, label="GQA-B Asrt. AUROC")
        ax.plot(xs_raw, [r["vizwiz_zs_auroc"] for r in raw], color=C_TEAL, ls="-", marker="^", ms=4.0, lw=1.85, label="VizWiz ZS (raw L2)")
        ax.plot(xs_raw, [r["r2_z_orig"] for r in raw], color=C_ORANGE, ls="-", marker="D", ms=3.8, lw=1.75, label="Switch R²(z) ORIG (raw)")
        if mk == "gemma3_4b":
            ax.plot(xs_std, [r["vizwiz_zs_auroc"] for r in std], color=C_TEAL, ls=":", marker="v", ms=3.6, lw=1.45, alpha=0.9, label="VizWiz ZS (std L2)")
            ax.plot(xs_std, [r["r2_z_orig"] for r in std], color=C_RED, ls=":", marker="x", ms=4.2, lw=1.45, alpha=0.9, label="Switch R²(z) ORIG (std)")
        else:
            ax.plot(xs_raw, [r["r2_z_audit"] for r in raw], color=C_RED, ls=":", marker="x", ms=4.2, lw=1.45, alpha=0.9, label="Switch R²(z) AUDIT (raw)")

        ax.set_xscale("log")
        ax.set_xticks([1e-4, 1e-2, 1e0, 1e2, 1e4, 1e6, 1e7])
        ax.set_xticklabels(["1e-4", "1e-2", "1", "1e2", "1e4", "1e6", "∞\n(d_md)"], fontsize=7.6)
        ax.set_ylim(-0.02, 1.07)
        ax.set_ylabel("Score / Cosine / R²", fontsize=8.4)
        if row_i == 1:
            ax.set_xlabel("L2 Regularization λ  (weak whitening  →  unwhitened d_md)", fontsize=8.2)
        ax.set_title(f"{tag_l} {short_m}: Readability vs. Transfer", fontweight="bold", fontsize=8.9, pad=5)
        ax.grid(alpha=0.24)
        if mk == "qwen3vl":
            ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.94, borderpad=0.22)
        else:
            ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=6.1, frameon=True, framealpha=0.94, borderpad=0.20)

        ax = axes[row_i, 1]
        ls_map = mv["live_steering"]
        pts = [
            (1e-3, "raw_l2_0.001"),
            (1e-1, "raw_l2_0.1"),
            (1e1, "raw_l2_10"),
            (1e3, "raw_l2_1000"),
            (1e5, "raw_l2_100000"),
            (1e7, "inf_dmd_os"),
        ]
        lx = [p[0] for p in pts]
        dm = [-ls_map[p[1]]["delta_mirage_pp"]["mean"] for p in pts]
        dm_lo = [(-ls_map[p[1]]["delta_mirage_pp"]["ci95"][1]) for p in pts]
        dm_hi = [(-ls_map[p[1]]["delta_mirage_pp"]["ci95"][0]) for p in pts]
        yerr = [[max(0, y - lo) for y, lo in zip(dm, dm_lo)], [max(0, hi - y) for y, hi in zip(dm, dm_hi)]]
        dz = [ls_map[p[1]]["delta_z"]["mean"] for p in pts]

        l1 = ax.errorbar(lx, dm, yerr=yerr, color=C_BLUE if mk == "qwen3vl" else C_ORANGE,
                         marker="o", ms=5.0, lw=2.0, capsize=3.0)
        ax.axhline(0.0, color=C_DARK, lw=0.75, ls="--")
        ax.set_xscale("log")
        ax.set_xticks([1e-3, 1e-1, 1e1, 1e3, 1e5, 1e7])
        ax.set_xticklabels(["1e-3", "0.1", "10", "1e3", "1e5", "∞\n(d_md)"], fontsize=7.6)
        ax.set_ylim(-3.0, 38.5 if mk == "qwen3vl" else 26.5)
        ax.set_ylabel("MIRAGE Reduction −ΔM (pp)", fontsize=8.4, color=C_BLUE if mk == "qwen3vl" else "#b54d00")
        if row_i == 1:
            ax.set_xlabel("L2 Regularization λ  (norm-matched steering, α=+4)", fontsize=8.2)
        ax.set_title(f"{tag_r} {short_m}: Live Steering (n=500)", fontweight="bold", fontsize=8.9, pad=5)
        ax.grid(alpha=0.24)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        l2 = ax2.plot(lx, dz, color=C_PURPLE, ls="--", marker="D", ms=4.5, lw=1.6)
        ax2.set_ylim(-0.08, 0.52 if mk == "qwen3vl" else 0.68)
        ax2.set_ylabel("Switch Shift ΔE[z] (σ)", fontsize=8.3, color=C_PURPLE)

        ax.legend([l1, l2[0]], ["−Δ T/ORIG MIRAGE (pp)", "Switch Shift ΔE[z] (σ)"],
                  loc="upper left", fontsize=6.7, frameon=True, framealpha=0.94)

    fig.suptitle("L2 Regularization Continuum (H4): Whitening Trades In-Domain Readability Against Causal Efficacy & OOD Transfer",
                 fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.05, w_pad=1.5)
    fig.savefig(OUT_DIR / "app/fig_app_lambda_continuum.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved app/fig_app_lambda_continuum.pdf")


def make_fig_app_hx_anatomy():
    """NEW Appendix figure (P1-6 / W5): 4-model H_X layer depth + QK routing + OV direct None write."""
    d4l = json.load(open(REV / "exp4_hx_anatomy/layer_distributions_4models.json"))
    aq = json.load(open(REV / "exp4_hx_anatomy/anatomy_qwen3vl.json"))
    ag = json.load(open(REV / "exp4_hx_anatomy/anatomy_gemma3_4b.json"))

    q35_full_idx = [3, 7, 11, 15, 19, 23, 27, 31]

    fig, axes = plt.subplots(1, 3, figsize=(9.1, 3.22), gridspec_kw={"width_ratios": [1.10, 1.15, 1.10]})

    ax = axes[0]
    models_a = [
        ("Qwen3-VL-8B\n(25 sh, L=36)", "qwen3vl", C_BLUE, None),
        ("Gemma-3-4B\n(22 sh, L=34)", "gemma3_4b", C_ORANGE, None),
        ("Qwen3.5-9B*\n(14 sh, L=32)", "qwen35_9b", C_TEAL, q35_full_idx),
        ("Gemma-4-12B\n(15 sh, L=48)", "gemma4_12b", C_PURPLE, None),
    ]
    y_pos = np.arange(len(models_a))
    for yi, (lbl, mk, col, lmap) in enumerate(models_a):
        L = d4l[mk]["n_layers"]
        lc = d4l[mk]["shared"]["layer_counts"]
        depths = []
        for l_str, cnt in lc.items():
            li = int(l_str)
            true_l = lmap[li] if lmap is not None else li
            depths.extend([true_l / (L - 1)] * cnt)
        depths = np.array(depths)
        mean_d = depths.mean()
        top_half = 100 * np.mean(depths >= 0.5)
        q25, q75 = np.percentile(depths, [25, 75])
        ax.plot([q25, q75], [yi, yi], color=col, lw=4.5, alpha=0.35, solid_capstyle="round")
        rng = np.random.default_rng(42 + yi)
        jitter = rng.uniform(-0.13, 0.13, size=len(depths))
        ax.scatter(depths, yi + jitter, color=col, s=22, alpha=0.82, edgecolor="white", lw=0.4, zorder=4)
        ax.scatter([mean_d], [yi], color="black", marker="D", s=34, zorder=6)
        ax.text(0.03, yi + 0.27, f"mean {100*mean_d:.0f}% | {top_half:.0f}% upper half",
                fontsize=6.1, color=col, fontweight="bold")

    ax.axvline(0.5, color=C_GRAY, ls="--", lw=0.95)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([m[0] for m in models_a], fontsize=6.8, fontweight="bold")
    ax.set_ylim(3.55, -0.45)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Relative Decoder Depth  l / (L − 1)", fontsize=8.0)
    ax.set_title("(a) Shared Switch Heads (4 VLMs)", fontweight="bold", fontsize=8.6)
    ax.grid(axis="x", alpha=0.22)

    ax = axes[1]
    conds = ["O_ORIG", "O_blur64", "T_ORIG", "T_blur64", "T_AUDIT", "X_AUDIT"]
    clbls = ["O\nORIG", "O\nblur64", "T\nORIG", "T\nblur64", "T\nAUDIT", "X\nAUDIT"]
    x = np.arange(len(conds))
    w = 0.21
    q_sh = [aq["attention_routing"][c]["shared_pct"]["none_token"] for c in conds]
    q_ct = [aq["attention_routing"][c]["ctrl_matched_pct"]["none_token"] for c in conds]
    g_sh = [ag["attention_routing"][c]["shared_pct"]["none_token"] for c in conds]
    g_ct = [ag["attention_routing"][c]["ctrl_matched_pct"]["none_token"] for c in conds]

    ax.bar(x - 1.5 * w, q_sh, w, color=C_BLUE, alpha=0.95, label="Qwen Shared")
    ax.bar(x - 0.5 * w, q_ct, w, color=C_LBLUE, alpha=0.80, hatch="//", edgecolor=C_BLUE, lw=0.4, label="Qwen Ctrl")
    ax.bar(x + 0.5 * w, g_sh, w, color=C_ORANGE, alpha=0.92, label="Gemma Shared")
    ax.bar(x + 1.5 * w, g_ct, w, color=C_LORANGE, alpha=0.80, hatch="//", edgecolor=C_ORANGE, lw=0.4, label="Gemma Ctrl")
    ax.set_xticks(x); ax.set_xticklabels(clbls, fontsize=6.7, fontweight="bold")
    ax.set_ylim(0, 30.0)
    ax.set_ylabel("Attention Weight to 'None' Token (%)", fontsize=7.9)
    ax.set_title("(b) QK Routing to 'None' Instruction Token", fontweight="bold", fontsize=8.6)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", fontsize=6.1, frameon=True, framealpha=0.92, ncol=2, columnspacing=0.6, handlelength=1.2)

    ax = axes[2]
    q_ov = [aq["ov_write_semantics"][c]["mean_direct_logit_none_shared"] for c in conds]
    q_ovc = [aq["ov_write_semantics"][c]["mean_direct_logit_none_ctrl_matched"] for c in conds]
    g_ov = [ag["ov_write_semantics"][c]["mean_direct_logit_none_shared"] for c in conds]
    g_ovc = [ag["ov_write_semantics"][c]["mean_direct_logit_none_ctrl_matched"] for c in conds]

    ax.bar(x - 1.5 * w, q_ov, w, color=C_BLUE, alpha=0.95, label="Qwen Shared")
    ax.bar(x - 0.5 * w, q_ovc, w, color=C_LBLUE, alpha=0.80, hatch="//", edgecolor=C_BLUE, lw=0.4, label="Qwen Ctrl")
    ax.bar(x + 0.5 * w, g_ov, w, color=C_ORANGE, alpha=0.92, label="Gemma Shared")
    ax.bar(x + 1.5 * w, g_ovc, w, color=C_LORANGE, alpha=0.80, hatch="//", edgecolor=C_ORANGE, lw=0.4, label="Gemma Ctrl")
    ax.set_xticks(x); ax.set_xticklabels(clbls, fontsize=6.7, fontweight="bold")
    ax.set_ylim(0, 38.5)
    ax.set_ylabel("Direct OV Write to logit('None')", fontsize=7.9)
    ax.set_title("(c) OV Unembedding Write (8–24× Ctrl)", fontweight="bold", fontsize=8.6)
    ax.grid(axis="y", alpha=0.22)
    ax.text(0.03, 0.96, "T+blur64 surges QK & OV;\nO+blur64 stays at O_ORIG",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.3, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", fc="#f8f9fa", ec=C_LGRAY, lw=0.7))

    fig.tight_layout(pad=0.38, w_pad=0.95)
    fig.savefig(OUT_DIR / "app/fig_app_hx_anatomy.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved app/fig_app_hx_anatomy.pdf")


if __name__ == "__main__":
    make_fig1_overview()
    make_fig3_switch()
    make_fig4_threshold_causal()
    make_fig_app_h5_cf()
    make_fig_app_lambda_continuum()
    make_fig_app_hx_anatomy()
    print("ALL V26 FIGURES GENERATED SUCCESSFULLY!")
