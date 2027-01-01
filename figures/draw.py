"""Regenerate all main-paper and appendix figures in a unified publication style.
Requires matplotlib, numpy, and pypdf.
Source values come from the paper tables and extracted vector series in app_plot_data.json and shared_plot_data.json.
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np

dest = Path(__file__).resolve().parent

shared = json.loads((dest / "shared_plot_data.json").read_text())
models = ("qwen3vl", "gemma3_4b")
DEFAULT_PROMPT = r"\mathcal{O}"
VISIBILITY_PROMPT = r"\mathcal{A}"


def path_bars(model, path):
    vals = shared[model][path][:3]
    return [v[0] for v in vals], [v[1:] for v in vals]


QWEN = "#1B6CA8"
QWEN_LIGHT = "#E6F2FA"
QWEN_DARK = "#124E7A"
GEMMA = "#C85A2B"
GEMMA_LIGHT = "#FDF0E8"
GEMMA_DARK = "#8F3C18"
TEAL = "#0F766E"
CYAN = "#0284C7"
PLUM = "#7C3AED"
CRIMSON = "#B91C1C"
AMBER = "#D97706"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"
INK = "#1E293B"
MUTED = "#52606D"
GRID = "#E2E8F0"
BORDER = "#CBD5E1"
CARD_BG = "#F8FAFC"
STRIPE = "#F4F7FA"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.7,
    "xtick.major.size": 2.4,
    "xtick.major.width": 0.6,
    "ytick.major.size": 2.4,
    "ytick.major.width": 0.6,
})


def save_pdf(fig, rel_name):
    fig.savefig(dest / f"{rel_name}.pdf", dpi=300, metadata={"CreationDate": None})
    plt.close(fig)


def build_fig_prompt_fits(preview_path=None):
    fits = {
        "Qwen3-VL": ((-1.021, 0.275), (0.296, 0.592)),
        "Gemma3": ((-0.897, 0.267), (0.401, 0.563)),
    }
    prompts = (
        (DEFAULT_PROMPT, "#2A5CBE", "v"),
        (VISIBILITY_PROMPT, "#C43D35", "^"),
    )
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7.5,
                         "mathtext.fontset": "stix", "text.color": "black",
                         "axes.labelcolor": "black"}):
        fig, axes = plt.subplots(1, 2, figsize=(3.03, 2.08))
        fig.subplots_adjust(left=0.118, right=0.985, bottom=0.30, top=0.805,
                            wspace=0.30)
        fig.supylabel(r"Fitted circuit score $z$", x=0.014, y=0.55,
                      fontsize=7.5)
        fig.supxlabel(r"Standardized missing-evidence score $\tilde{s}_{\mathrm{MD}}$",
                      x=0.55, y=0.175, fontsize=7.5)
        x = np.linspace(-1, 1, 101)
        for ax, (model, coefficients) in zip(axes, fits.items()):
            ax.set_box_aspect(1)
            for (intercept, slope), (_, color, marker) in zip(coefficients, prompts):
                ax.plot(x, intercept + slope * x, color=color, linewidth=1.2,
                        marker=marker, markevery=[len(x) // 2], markersize=3.7,
                        markeredgewidth=0.35, solid_capstyle="round")
            ax.set(xlim=(-1.1, 1.1), ylim=(-1.48, 1.1), xticks=[-1, 0, 1],
                   yticks=[-1, 0, 1])
            ax.set_axisbelow(True)
            ax.grid(True, color="#CDD1D6", linewidth=0.42, linestyle=(0, (2.5, 2.2)))
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#59616B")
                spine.set_linewidth(0.43)
            ax.tick_params(axis="both", length=2.1, width=0.5, pad=2.0,
                           color="#59616B", labelcolor="black", labelsize=7.2)
            ax.set_title(model, fontsize=8.4, fontweight="normal", pad=4.5)
            panel = ax.get_position()
            center = panel.x0 + panel.width / 2
            for y, (intercept, slope), (symbol, color, _) in zip(
                    (0.091, 0.026), coefficients, prompts):
                sign = "+" if intercept >= 0 else "-"
                equation = rf"${symbol}:\; z = {slope:.3f}\,\tilde{{s}}_{{\mathrm{{MD}}}} {sign} {abs(intercept):.3f}$"
                fig.text(center, y, equation, color=color, ha="center",
                         va="bottom", fontsize=7.2)
        legend_handles = [
            Line2D([0], [0], color=color, linewidth=1.2, marker=marker,
                   markersize=3.7, markeredgewidth=0.35, label=rf"${symbol}$")
            for symbol, color, marker in prompts
        ]
        fig.legend(handles=legend_handles, loc="upper center",
                   bbox_to_anchor=(0.55, 0.987), ncol=2, frameon=False,
                   fontsize=8, handlelength=1.4, handletextpad=0.45,
                   columnspacing=1.5, borderaxespad=0)
        if preview_path is not None:
            fig.savefig(preview_path, dpi=250, facecolor="white")
        save_pdf(fig, "fig_prompt_fits")


def style_axes(ax, grid_axis="y"):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def build_fig1_panels():
    from pypdf import PdfReader
    reader = PdfReader(dest / "fig1_overview.pdf")
    imgs = [np.asarray(im.image) for im in reader.pages[0].images]
    W, H = 6.30, 1.66
    fig = plt.figure(figsize=(W, H))
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, W); ax_bg.set_ylim(0, H); ax_bg.axis("off")

    ax_bg.add_patch(FancyBboxPatch((0.05, 1.40), 6.20, 0.225, boxstyle="round,pad=0.0,rounding_size=0.055", fc=CARD_BG, ec=BORDER, lw=0.7))
    ax_bg.add_patch(FancyBboxPatch((1.62, 1.445), 0.185, 0.135, boxstyle="round,pad=0.0,rounding_size=0.032", fc=INK, ec="none"))
    ax_bg.text(1.7125, 1.5125, "Q", color="white", fontsize=7.4, weight="bold", ha="center", va="center")
    ax_bg.text(1.89, 1.5125, "What is the color of the trash can?", color=INK, fontsize=8.7, weight="bold", ha="left", va="center")

    panel_w = 1.80; panel_h = panel_w * (576.0 / 862.0); gap = 0.40
    x0_list = [0.05, 0.05 + panel_w + gap, 0.05 + 2 * (panel_w + gap)]
    y_img = 0.165
    labels = [("(a)", "Intact target"), ("(b)", "Hidden target, original scene"), ("(c)", "Hidden target, unrelated scene")]
    border_colors = ["#94A3B8", QWEN, GEMMA]

    for idx, (x0, img, (tag, txt)) in enumerate(zip(x0_list, imgs, labels)):
        ax_im = fig.add_axes([x0 / W, y_img / H, panel_w / W, panel_h / H])
        ax_im.imshow(img, interpolation="lanczos")
        ax_im.set_xticks([]); ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_edgecolor(border_colors[idx]); sp.set_linewidth(1.05 if idx > 0 else 0.8)
        ax_bg.text(x0 + panel_w / 2.0, 0.082, f"{tag} {txt}", fontsize=7.7, color=INK, weight="bold", ha="center", va="center")

    y_mid = y_img + panel_h / 2.0
    for xa, xb, label_txt, col in [(x0_list[0] + panel_w, x0_list[1], "Hide\ntarget", QWEN),
                                   (x0_list[1] + panel_w, x0_list[2], "Swap\nscene", GEMMA)]:
        xm = 0.5 * (xa + xb)
        ax_bg.annotate("", xy=(xb - 0.035, y_mid), xytext=(xa + 0.035, y_mid),
                       arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=col, lw=1.35))
        ax_bg.text(xm, y_mid + 0.17, label_txt, fontsize=6.7, color=col, weight="bold", ha="center", va="center", linespacing=1.10)
    save_pdf(fig, "fig1_panels")


def build_paired_effects():
    # Palette local to this figure. Use deeper tones for small labels.
    QWEN, GEMMA = "#087E93", "#D35840"
    ink = ("#006276", "#AD3A27")
    QWEN_LIGHT, GEMMA_LIGHT = "#E6F5F6", "#FFF0E9"
    outline = ("#80BFC7", "#EDAC98")
    INK, MUTED = "#192C42", "#52657A"
    CARD_BG, BORDER, GRID = "white", "#BDC9D3", "#DFE6EA"
    W, H = 6.30, 1.375
    fig = plt.figure(figsize=(W, H))
    ax_bg = fig.add_axes([0, 0, 1, 1]); ax_bg.set_xlim(0, W); ax_bg.set_ylim(0, H); ax_bg.axis("off")
    for cx, cy, cw, ch in [(0.05, 0.025, 3.04, 1.155), (3.21, 0.025, 3.04, 1.155)]:
        ax_bg.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.0,rounding_size=0.055", fc=CARD_BG, ec=BORDER, lw=0.6))
    legend_handles = [
        Line2D([0], [0], color=QWEN, lw=2.0, marker="o", ms=4.7, mfc=QWEN, mec=QWEN, label="Qwen3-VL"),
        Line2D([0], [0], color=GEMMA, lw=2.0, marker="s", ms=4.5, mfc=GEMMA, mec=GEMMA, label="Gemma3"),
        Line2D([0], [0], color=MUTED, lw=0, marker="o", ms=4.7, mfc="white", mec=MUTED, mew=1.2, label="Baseline"),
        Line2D([0], [0], color=MUTED, lw=0, marker=">", ms=4.9, mfc=MUTED, mec=MUTED, label="After change"),
    ]
    ax_bg.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.035),
                 ncol=4, frameon=False, fontsize=7.65, handlelength=1.5, columnspacing=1.65, handletextpad=0.45)

    panel_meta = [
        dict(rect=[0.103, 0.233, 0.376, 0.413], xlim=(-1.44, -0.46), xticks=[-1.3, -1.1, -0.9, -0.7, -0.5],
             pts=[(-1.136, -0.808, '+0.328'), (-0.96, -0.744, '+0.216')],
             title="Covering the target raises score", sub="Intact  $\\rightarrow$  Black mask",
             xlabel="Mean abstention score (z)", fmt=lambda v: f"{v:.3f}".replace("-", "\u2212"), card_cx=1.57),
        dict(rect=[0.605, 0.233, 0.376, 0.413], xlim=(10, 115), xticks=[20, 40, 60, 80, 100],
             pts=[(83.75, 41.5, '−42.25 pp'), (89.1, 70.6, '−18.50 pp')],
             title="Changing the scene reduces guessing", sub="Original  $\\rightarrow$  Unrelated photo",
             xlabel="Guessing / MIRAGE rate (%)", fmt=lambda v: f"{v:.2f}%", card_cx=4.73),
    ]
    for m in panel_meta:
        ax_bg.text(m["card_cx"], 1.079, m["title"], ha="center", va="center", fontsize=8.1, weight="bold", color=INK)
        ax_bg.text(m["card_cx"], 0.953, m["sub"], ha="center", va="center", fontsize=7.1, color=MUTED)
        ax = fig.add_axes(m["rect"])
        ax.set_facecolor("none"); ax.set_xlim(*m["xlim"]); ax.set_ylim(-0.48, 1.58)
        ax.set_xticks(m["xticks"]); ax.set_yticks([1, 0])
        ax.set_yticklabels(["Qwen3-VL", "Gemma3"], fontsize=7.6, fontweight="bold")
        ax.tick_params(axis="x", labelsize=7.1, pad=1.8); ax.tick_params(axis="y", pad=4, length=0)
        for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(BORDER)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.6, zorder=0)
        ax.set_xlabel(m["xlabel"], fontsize=7.4, labelpad=1.45, color=INK)
        for y_row in [0, 1]: ax.axhline(y_row, color="#EBF0F3", lw=1.9, solid_capstyle="round", zorder=1)
        for i, (a, b, delta_str) in enumerate(m["pts"]):
            c = [QWEN, GEMMA][i]; fc_pill = [QWEN_LIGHT, GEMMA_LIGHT][i]; y = 1 - i; sign = 1 if b > a else -1
            ax.plot([a, b], [y, y], color=c, lw=2.1, solid_capstyle="butt", zorder=3)
            ax.plot(a, y, marker=["o", "s"][i], color=c, mfc="white", mec=c, ms=4.8, mew=1.35, zorder=4)
            ax.plot(b, y, marker=">" if sign == 1 else "<", color=c, mfc=c, mec=c, ms=5.4, zorder=5)
            for val, direction in [(a, -sign), (b, sign)]:
                ax.annotate(m["fmt"](val), (val, y), xytext=(4.8 * direction, 0), textcoords="offset points",
                            va="center", ha="left" if direction > 0 else "right", color=ink[i], fontsize=7.1, weight="normal", zorder=6,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.55))
            ax.text(0.5 * (a + b), y + 0.38, delta_str, ha="center", va="center", fontsize=6.7, weight="bold", color=ink[i],
                    bbox=dict(boxstyle="round,pad=0.12,rounding_size=0.22", fc=fc_pill, ec=outline[i], lw=0.45), zorder=7)
    save_pdf(fig, "paired_effects")


def build_path_test():
    W, H = 3.05, 1.78
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.03, 0.03), 2.99, 1.72, boxstyle="round,pad=0.0,rounding_size=0.055", fc="white", ec=BORDER, lw=0.75))
    ax.add_patch(FancyBboxPatch((0.09, 1.505), 2.87, 0.19, boxstyle="round,pad=0.0,rounding_size=0.035", fc=CARD_BG, ec="none"))
    for xb, lbl, desc, fc, ec, dc in [(0.20, "A", "Baseline run", QWEN_LIGHT, QWEN, QWEN_DARK), (1.52, "B", "Intervened run", GEMMA_LIGHT, GEMMA, GEMMA_DARK)]:
        ax.add_patch(FancyBboxPatch((xb, 1.535), 0.21, 0.13, boxstyle="round,pad=0.0,rounding_size=0.028", fc=fc, ec=ec, lw=0.7))
        ax.text(xb + 0.105, 1.60, lbl, color=dc, fontsize=7.2, weight="bold", ha="center", va="center")
        ax.text(xb + 0.26, 1.60, desc, color=INK, fontsize=7.2, va="center")
    for x, s, ha in [(0.14, "Condition", "left"), (1.18, "Rest of net", "center"), (2.02, r"Rank-4 $C$", "center"), (2.74, "Margin", "center")]:
        ax.text(x, 1.385, s, ha=ha, va="center", fontsize=7.2, weight="bold", color=MUTED)
    ax.plot([0.10, 2.95], [1.31, 1.31], color=GRID, lw=0.75)
    ax.add_patch(FancyBboxPatch((0.09, 0.26), 2.87, 0.54, boxstyle="round,pad=0.0,rounding_size=0.04", fc="#F5F8FC", ec="#D5E1EC", lw=0.65))
    rows = [("Baseline", None, "A", "A", r"$m_A$", 1.18, False), ("Change", None, "B", "B", r"$m_B$", 0.935, False),
            ("Block", "necessity", "B", "A", r"$m_{\mathrm{block}}$", 0.655, True), ("Rescue", "sufficiency", "A", "B", r"$m_{\mathrm{rescue}}$", 0.395, True)]
    for label, sub, src, head, mout, y, is_swap in rows:
        if sub:
            ax.text(0.14, y + 0.042, label, ha="left", va="center", fontsize=7.7, weight="bold", color=INK)
            ax.text(0.14, y - 0.058, sub, ha="left", va="center", fontsize=6.1, style="italic", color=MUTED)
        else:
            ax.text(0.14, y, label, ha="left", va="center", fontsize=7.6, color=INK)
        for xc, run, is_head in [(1.18, src, False), (2.02, head, True)]:
            c = QWEN if run == "A" else GEMMA; c_dark = QWEN_DARK if run == "A" else GEMMA_DARK
            fc = QWEN_LIGHT if run == "A" else GEMMA_LIGHT
            ec = c if (is_head and is_swap) else ("#B8D6EC" if run == "A" else "#F2CBB6")
            ax.add_patch(FancyBboxPatch((xc - 0.245, y - 0.0925), 0.49, 0.185, boxstyle="round,pad=0.0,rounding_size=0.04",
                                        fc=fc, ec=ec, lw=1.2 if (is_head and is_swap) else 0.65))
            ax.text(xc, y, run, ha="center", va="center", color=c_dark, fontsize=7.9, weight="bold")
        for xa, xb in [(1.455, 1.745), (2.295, 2.51)]:
            ax.annotate("", xy=(xb, y), xytext=(xa, y),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.17", color=INK if is_swap else MUTED, lw=0.9))
        ax.text(2.74, y, mout, ha="center", va="center", fontsize=7.7, color=INK, weight="bold" if is_swap else "normal")
    ax.text(1.525, 0.135, r"Block $= \mathbb{E}[m_B - m_{\mathrm{block}}]/D$   $\cdot$   Rescue $= \mathbb{E}[m_{\mathrm{rescue}} - m_A]/D$",
            ha="center", va="center", fontsize=6.4, color=MUTED)
    save_pdf(fig, "path_test")


def build_path_effects():
    paths = ("E3", "E4", "E5", "E6_black")
    qwen_data, gemma_data = [[shared[m][p] for p in paths] for m in models]
    row_labels = [("Upstream steering", r"L18 / L14  ($\Delta m > 0$)"),
                  ("Sham swap (1D)",    r"L21 / L17  ($\Delta m < 0$)"),
                  ("Scene blur",        r"$\sigma=64$  ($\Delta m > 0$)"),
                  ("Replacement",       r"Photo  ($\Delta m > 0$)")]
    W, H = 6.30, 2.40
    fig = plt.figure(figsize=(W, H))
    ax_bg = fig.add_axes([0, 0, 1, 1]); ax_bg.set_xlim(0, W); ax_bg.set_ylim(0, H); ax_bg.axis("off")
    handles = [
        Line2D([0], [0], color=QWEN, lw=0, marker="o", ms=5.2, mfc=QWEN, mec=QWEN, label=r"Qwen3-VL (Rank-4 $C$)"),
        Line2D([0], [0], color=GEMMA, lw=0, marker="s", ms=4.8, mfc=GEMMA, mec=GEMMA, label=r"Gemma3 (Rank-4 $C$)"),
        Line2D([0], [0], color=MUTED, lw=0, marker="o", ms=4.6, mfc="white", mec=MUTED, mew=1.15, label="Matched random heads"),
    ]
    ax_bg.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 1.02), ncol=3, frameon=False, fontsize=7.5, columnspacing=1.45, handletextpad=0.35)
    for p, (title, rect) in enumerate([("A.  Margin shift blocked (%)", [0.215, 0.17, 0.365, 0.66]),
                                       ("B.  Margin shift rescued (%)", [0.612, 0.17, 0.365, 0.66])]):
        ax = fig.add_axes(rect); ax.set_xlim(-23, 90); ax.set_ylim(-0.52, 3.52)
        ax.set_xticks([0, 20, 40, 60, 80]); ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=7.3)
        ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels(["", "", "", ""]); ax.tick_params(axis="y", length=0)
        for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(BORDER)
        for row_idx in [3, 2, 1, 0]: ax.axhspan(row_idx - 0.48, row_idx + 0.48, fc=STRIPE if row_idx % 2 == 0 else "white", ec="none", zorder=0)
        for sep_y in [0.5, 1.5, 2.5]: ax.axhline(sep_y, color=GRID, lw=0.65, zorder=1)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.6, zorder=1)
        ax.axvline(0, color="#94A3B8", lw=0.95, zorder=2)
        ax.set_title(title, fontsize=8.3, weight="bold", color=INK, pad=5, loc="left")
        if p == 0:
            for j, (tl, sl) in enumerate(row_labels):
                ax.text(-27, 3 - j + 0.12, tl, ha="right", va="center", fontsize=7.8, weight="bold", color=INK, clip_on=False)
                ax.text(-27, 3 - j - 0.18, sl, ha="right", va="center", fontsize=6.6, color=MUTED, clip_on=False)
        for i, (series, col, mark) in enumerate([(qwen_data, QWEN, "o"), (gemma_data, GEMMA, "s")]):
            dy = 0.19 if i == 0 else -0.19
            for j, stats in enumerate(series):
                y = (3 - j) + dy
                if stats[1 + 2*p] is not None:
                    rm, rlo, rhi = stats[1 + 2*p]
                    ax.errorbar(rm, y, xerr=[[rm - rlo], [rhi - rm]], fmt=mark, mfc="white", mec=col, color=col, capsize=2.1, elinewidth=1.0, ms=4.1, mew=1.1, zorder=4)
                m, lo, hi = stats[0 if p == 0 else 2]
                ax.plot([0, m], [y, y], color=col, lw=2.5, alpha=0.25, solid_capstyle="butt", zorder=3)
                ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=mark, mfc=col, mec="white", color=col, capsize=2.4, elinewidth=1.3, ms=5.1, mew=0.6, zorder=5)
                ax.text(hi + 2.4, y, f"{m:.1f}%", va="center", ha="left", color=col, fontsize=7.3, weight="bold", zorder=6)
        ax.set_xlabel("Share of intervention effect (%)", fontsize=7.2, color=MUTED, labelpad=2.5)
    save_pdf(fig, "path_effects")


def load_app_data():
    return json.load(open(dest / "app_plot_data.json", encoding="utf-8"))


def build_fig2_knows(app_data):
    W, H = 6.30, 2.38
    fig = plt.figure(figsize=(W, H))
    ax_bg = fig.add_axes([0, 0, 1, 1]); ax_bg.set_xlim(0, W); ax_bg.set_ylim(0, H); ax_bg.axis("off")
    handles = [
        Line2D([0], [0], color=QWEN, lw=5.5, solid_capstyle="butt", label="Qwen3-VL"),
        Line2D([0], [0], color=GEMMA, lw=5.5, solid_capstyle="butt", label="Gemma3"),
        Line2D([0], [0], color=MUTED, lw=1.4, ls="--", label="T vs. O (dashed)"),
        Line2D([0], [0], color=MUTED, lw=1.7, ls="-", label="T vs. S (solid)"),
        Line2D([0], [0], color=MUTED, lw=0, marker="D", ms=4.5, mfc=MUTED, mec=INK, mew=0.6, label="Final logit-lens"),
    ]
    ax_bg.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 1.015),
                 ncol=5, frameon=False, fontsize=7.0, columnspacing=1.0, handlelength=1.45, handletextpad=0.35)

    ax1 = fig.add_axes([0.072, 0.21, 0.275, 0.61]); style_axes(ax1, "y")
    labels_a = ["1st-Tok\nConf.", "Vis.-Only\nProbe", "None\nMargin", "$s_{\\mathrm{MD}}$\n(Mean)", "$s_{\\mathrm{LR}}$\n(Probe)"]
    q_a = [0.5871428865955091, 0.6669480867557315, 0.7623924978205037, 0.7892350557244173, 0.8598003699253081]; g_a = [0.5589701528713146, 0.6588462226531167, 0.6667245200048476, 0.6457129377953983, 0.7873472873853753]
    x = np.arange(len(labels_a)); bw = 0.36
    ax1.axhline(0.5, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax1.bar(x - bw/2, q_a, bw, color=QWEN, edgecolor="white", lw=0.5, zorder=3)
    ax1.bar(x + bw/2, g_a, bw, color=GEMMA, edgecolor="white", lw=0.5, zorder=3)
    for i in range(len(x)):
        ax1.text(x[i] - bw/2, q_a[i] + 0.012, f"{q_a[i]:.2f}", ha="center", va="bottom", fontsize=6.3, weight="bold", color=QWEN_DARK)
        ax1.text(x[i] + bw/2, g_a[i] + 0.012, f"{g_a[i]:.2f}", ha="center", va="bottom", fontsize=6.3, weight="bold", color=GEMMA_DARK)
    ax1.set_ylim(0.45, 0.96); ax1.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax1.set_xticks(x); ax1.set_xticklabels(labels_a, fontsize=6.5); ax1.tick_params(axis="y", labelsize=7.0)
    ax1.set_ylabel("Conditional AUROC", fontsize=7.4, labelpad=3)
    ax1.set_title("(a) Asserted GQA-Occ (T vs. S)", fontsize=7.8, weight="bold", color=INK, pad=11)
    ax1.text(0.5, 1.03, "asserted trials only", transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.5, color=MUTED)

    ax2 = fig.add_axes([0.402, 0.21, 0.275, 0.61]); style_axes(ax2, "y")
    labels_b = ["Vis.-Only\n(Q-swap)", "1st-Tok\nConf.", "None\nMargin", "$s_{\\mathrm{MD}}$\n(Mean)", "$s_{\\mathrm{LR}}$\n(Probe)"]
    q_b = [0.5058247973545187, 0.5662806992781385, 0.7092440617816671, 0.7504587248457474, 0.8033465069699293]; g_b = [0.4955628475365318, 0.5527584701926808, 0.6323120069830597, 0.647766875727402, 0.7276930040087934]
    ax2.axhline(0.5, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    ax2.bar(x - bw/2, q_b, bw, color=QWEN, edgecolor="white", lw=0.5, zorder=3)
    ax2.bar(x + bw/2, g_b, bw, color=GEMMA, edgecolor="white", lw=0.5, zorder=3)
    ax2.errorbar(x[-1] - bw/2, 0.8033465069699293, yerr=[[0.02298080715116646], [0.02141552556695414]], fmt="none", color=INK, elinewidth=1.0, capsize=2.2, zorder=5)
    ax2.errorbar(x[-1] + bw/2, 0.7276930040087934, yerr=[[0.025031663034852825], [0.02353871699025878]], fmt="none", color=INK, elinewidth=1.0, capsize=2.2, zorder=5)
    for i in range(len(x)):
        qy = (q_b[i] + 0.012) if i == 4 else (q_b[i] + 0.012)
        gy = (g_b[i] + 0.012) if i == 4 else (g_b[i] + 0.012)
        ax2.text(x[i] - bw/2, qy, f"{q_b[i]:.2f}", ha="center", va="bottom", fontsize=6.3, weight="bold", color=QWEN_DARK)
        ax2.text(x[i] + bw/2, gy, f"{g_b[i]:.2f}", ha="center", va="bottom", fontsize=6.3, weight="bold", color=GEMMA_DARK)
    ax2.set_ylim(0.45, 0.96); ax2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9]); ax2.set_yticklabels(["", "", "", "", ""])
    ax2.set_xticks(x); ax2.set_xticklabels(labels_b, fontsize=6.5)
    ax2.set_title("(b) Same-Image Q-Swap ($n=837$)", fontsize=7.8, weight="bold", color=INK, pad=11)
    ax2.text(0.5, 1.03, "identical pixels, asserted", transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.5, color=MUTED)

    ax3 = fig.add_axes([0.742, 0.21, 0.238, 0.61]); style_axes(ax3, "both")
    c_data = app_data["fig2_c"]
    q_to = np.array(c_data["qwen_tvso"]); q_ts = np.array(c_data["qwen_tvss"])
    g_to = np.array(c_data["gemma_tvso"]); g_ts = np.array(c_data["gemma_tvss"])
    ax3.plot(q_to[:,0], q_to[:,1], color=QWEN, ls="--", lw=1.35, alpha=0.72, zorder=3)
    ax3.plot(g_to[:,0], g_to[:,1], color=GEMMA, ls="--", lw=1.35, alpha=0.72, zorder=3)
    ax3.plot(q_ts[:,0], q_ts[:,1], color=QWEN, ls="-", lw=1.8, zorder=4)
    ax3.plot(g_ts[:,0], g_ts[:,1], color=GEMMA, ls="-", lw=1.8, zorder=4)
    ax3.scatter([21/35], [q_ts[21,1]], color=QWEN, edgecolor="white", s=34, lw=0.8, zorder=5)
    ax3.scatter([17/33], [g_ts[17,1]], color=GEMMA, edgecolor="white", s=34, lw=0.8, zorder=5)
    ax3.scatter([1.0], [0.8008], marker="D", color=QWEN, edgecolor=INK, s=34, lw=0.75, zorder=6, clip_on=False)
    ax3.scatter([1.0], [0.6827], marker="D", color=GEMMA, edgecolor=INK, s=34, lw=0.75, zorder=6, clip_on=False)
    ax3.annotate("Logit-lens\n(0.80 / 0.68)", xy=(0.98, 0.678), xytext=(0.45, 0.565),
                 ha="center", va="center", fontsize=6.4, weight="bold", color=INK,
                 bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.2", fc=CARD_BG, ec=BORDER, lw=0.6),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.18", color=MUTED, lw=0.9))
    ax3.set_xlim(-0.03, 1.05); ax3.set_ylim(0.50, 0.99)
    ax3.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax3.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax3.tick_params(labelsize=6.8)
    ax3.set_xlabel("Relative depth ($l / L$)", fontsize=7.2, labelpad=3)
    ax3.set_ylabel("Held-out AUROC", fontsize=7.2, labelpad=2)
    ax3.set_title("(c) Layerwise & Logit-Lens", fontsize=7.8, weight="bold", color=INK, pad=11)
    ax3.text(0.5, 1.03, "full held-out sample", transform=ax3.transAxes, ha="center", va="bottom", fontsize=6.5, color=MUTED)
    save_pdf(fig, "fig2_knows")


def build_fig_app_vizwiz(app_data):
    W, H = 3.10, 2.22
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.175, 0.19, 0.79, 0.64]); style_axes(ax, "y")
    vw = app_data["vizwiz"]
    q_vals = [b["val"] for b in vw["qwen"]]
    q_err = [[b["val"] - b["lo"] for b in vw["qwen"]], [b["hi"] - b["val"] for b in vw["qwen"]]]
    g_vals = [b["val"] for b in vw["gemma"]]
    g_err = [[b["val"] - b["lo"] for b in vw["gemma"]], [b["hi"] - b["val"] for b in vw["gemma"]]]
    cats = ["Shuffled\nQ", "Generic\nQ", "Real Q\n(All)", "Real Q\n(Clean)"]
    x = np.arange(len(cats)); bw = 0.34
    ax.bar(x - bw/2, q_vals, bw, color=QWEN, edgecolor="white", lw=0.6, label="Qwen3-VL (L23)", zorder=3)
    ax.bar(x + bw/2, g_vals, bw, color=GEMMA, edgecolor="white", lw=0.6, label="Gemma3 (L21)", zorder=3)
    ax.errorbar(x - bw/2, q_vals, yerr=q_err, fmt="none", color=INK, elinewidth=1.05, capsize=2.5, zorder=4)
    ax.errorbar(x + bw/2, g_vals, yerr=g_err, fmt="none", color=INK, elinewidth=1.05, capsize=2.5, zorder=4)
    for i in range(len(cats)):
        ax.text(x[i] - bw/2, vw["qwen"][i]["hi"] + 0.015, f"{q_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.8, weight="bold", color=QWEN_DARK)
        ax.text(x[i] + bw/2, vw["gemma"][i]["hi"] + 0.015, f"{g_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.8, weight="bold", color=GEMMA_DARK)
    ax.set_ylim(0.50, 1.04); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.2); ax.tick_params(axis="y", labelsize=7.2)
    ax.set_ylabel(r"Zero-shot $\mathbf{d}_{\mathrm{md}}$ AUROC", fontsize=7.8, labelpad=4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=2, frameon=False, fontsize=7.0, columnspacing=0.9, handlelength=1.2)
    save_pdf(fig, "app/fig_app_vizwiz")


def build_fig3_switch():
    W, H = 6.00, 2.28
    fig = plt.figure(figsize=(W, H))
    ax1 = fig.add_axes([0.088, 0.21, 0.39, 0.61]); style_axes(ax1, "y")
    cats_a = ["Shared\n$C$", "$H_X$", "Matched\nrandom", "Native"]
    x = np.arange(len(cats_a)); bw = 0.35
    for model, label, col, dx in zip(models, ["Qwen3-VL","Gemma3"], [QWEN,GEMMA], [-bw/2,bw/2]):
        row = shared[model]["E1"]
        rnd = [row[f"random_rank4_{i}"] for i in range(5)]
        vals = [row["C_rank4"], row["HX_rank4"], np.mean(rnd), row["native"]]
        ax1.bar(x + dx, vals, bw, color=col, edgecolor="white", lw=0.6, label=label, zorder=3)
        ax1.errorbar(2+dx, vals[2], yerr=[[vals[2]-min(rnd)], [max(rnd)-vals[2]]], fmt="none", color=INK, elinewidth=1.05, capsize=2.6, zorder=4)
        for i in (0,1):
            ax1.text(i+dx*1.3, vals[i]+2, f"{vals[i]:.2f}", ha="center", va="bottom", fontsize=6.6, weight="bold", color=col)
    ax1.set_ylim(0, 108); ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticks(x); ax1.set_xticklabels(cats_a, fontsize=6.9); ax1.tick_params(axis="y", labelsize=7.1)
    ax1.set_ylabel(f"T/${DEFAULT_PROMPT}$ MIRAGE (%)", fontsize=7.5, labelpad=3)
    ax1.set_title("(a) Sufficiency: Rank-4 Patching", fontsize=8.0, weight="bold", color=INK, pad=12)
    ax1.text(0.5, 1.03, rf"X/${VISIBILITY_PROMPT}$ $\rightarrow$ T/${DEFAULT_PROMPT}$ ($n=2{{,}}000$)", transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.6, color=MUTED)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95, fontsize=6.8, borderpad=0.35)

    ax2 = fig.add_axes([0.575, 0.21, 0.40, 0.61]); style_axes(ax2, "y")
    cats_b = [f"Qwen3-VL ${DEFAULT_PROMPT}$\n($n=273$)", f"Qwen3-VL ${VISIBILITY_PROMPT}$\n($n=1{{,}}435$)",
              f"Gemma3 ${DEFAULT_PROMPT}$\n($n=201$)", f"Gemma3 ${VISIBILITY_PROMPT}$\n($n=1{{,}}309$)"]
    rows = [shared[m][p] for m in models for p in ("E2_ORIG","E2_AUDIT")]
    c_r4 = [r["C_rank4"] for r in rows]
    orth = [r["C_orth"] for r in rows]
    rand_max = [max(r[f"random_rank4_{i}"] for i in range(5)) for r in rows]
    xb = np.arange(len(cats_b)); bw2 = 0.26
    ax2.bar(xb - bw2, c_r4, bw2, color=TEAL, edgecolor="white", lw=0.6, label=r"Rank-4 $C$", zorder=3)
    ax2.bar(xb, orth, bw2, color=SLATE, edgecolor="white", lw=0.6, label="Orthogonal complement", zorder=3)
    ax2.bar(xb + bw2, rand_max, bw2, color=SLATE_LIGHT, edgecolor="#94A3B8", lw=0.5, label="Random r4 (max of 5 seeds)", zorder=3)
    for i in range(len(xb)):
        ax2.text(xb[i] - bw2, c_r4[i] + 1.6, f"{c_r4[i]:.1f}", ha="center", va="bottom", fontsize=6.9, weight="bold", color=TEAL)
        ax2.text(xb[i], orth[i] + 1.6, f"{orth[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax2.set_ylim(0, 98); ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_xticks(xb); ax2.set_xticklabels(cats_b, fontsize=6.0); ax2.tick_params(axis="y", labelsize=7.1)
    ax2.set_ylabel("Clean abstentions flipped (%)", fontsize=7.5, labelpad=3)
    ax2.set_title("(b) Native Abstention: Assertion-Mean Ablation", fontsize=8.0, weight="bold", color=INK, pad=12)
    ax2.text(0.5, 1.03, "clean abstention cohorts", transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.6, color=MUTED)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95, fontsize=6.5, borderpad=0.35)
    save_pdf(fig, "fig3_switch")


def build_fig_steering_mediation():
    W, H = 6.00, 2.26
    fig = plt.figure(figsize=(W, H))
    ax1 = fig.add_axes([0.095, 0.20, 0.39, 0.62]); style_axes(ax1, "y")
    dirs = [r"$\mathbf{d}_{\mathrm{md}}$", r"$\mathbf{d}_{\mathrm{md}}^{\perp}$", r"$\mathbf{d}_{\mathrm{probe}}^{\mathrm{raw}}$", r"$\mathbf{d}_{\mathrm{probe}}^{\mathrm{std}}$"]
    q_v = [-31.75, -31.95, 0.1, -0.1]; q_ci = [(-33.801249999999996, -29.7), (-34.051249999999996, -29.85), (-0.4, 0.7), (-0.6, 0.45)]
    g_v = [-13.05, -12.7, -5.45, -1.9]; g_ci = [(-14.55, -11.6), (-14.2, -11.2), (-6.5, -4.45), (-2.6, -1.3)]
    x = np.arange(len(dirs)); bw = 0.35
    ax1.axhline(0, color="#94A3B8", lw=0.9, zorder=2)
    ax1.bar(x - bw/2, q_v, bw, color=QWEN, edgecolor="white", lw=0.6, label="Qwen3-VL (L21)", zorder=3)
    ax1.bar(x + bw/2, g_v, bw, color=GEMMA, edgecolor="white", lw=0.6, label="Gemma3 (L17)", zorder=3)
    ax1.errorbar(x - bw/2, q_v, yerr=[[v - lo for v,(lo,hi) in zip(q_v, q_ci)], [hi - v for v,(lo,hi) in zip(q_v, q_ci)]], fmt="none", color=INK, elinewidth=1.0, capsize=2.4, zorder=4)
    ax1.errorbar(x + bw/2, g_v, yerr=[[v - lo for v,(lo,hi) in zip(g_v, g_ci)], [hi - v for v,(lo,hi) in zip(g_v, g_ci)]], fmt="none", color=INK, elinewidth=1.0, capsize=2.4, zorder=4)
    for i in range(len(dirs)):
        if q_v[i] < -1.0:
            ax1.text(x[i] - bw/2, q_ci[i][0] - 1.4, f"{q_v[i]:.1f}", ha="center", va="top", fontsize=6.7, weight="bold", color=QWEN_DARK)
        else:
            ax1.text(x[i] - bw/2, q_ci[i][1] + 1.1, f"{q_v[i]:+.1f}".replace("+0.1", "0.1"), ha="center", va="bottom", fontsize=6.7, weight="bold", color=QWEN_DARK)
        ax1.text(x[i] + bw/2, g_ci[i][0] - 1.3, f"{g_v[i]:.1f}", ha="center", va="top", fontsize=6.7, weight="bold", color=GEMMA_DARK)
    ax1.set_ylim(-41, 6.5); ax1.set_yticks([-40, -30, -20, -10, 0])
    ax1.set_xticks(x); ax1.set_xticklabels(dirs, fontsize=8.0); ax1.tick_params(axis="y", labelsize=7.1)
    ax1.set_ylabel(rf"$\Delta$ T/${DEFAULT_PROMPT}$ MIRAGE (pp)", fontsize=7.5, labelpad=2)
    ax1.set_title(r"(a) Norm-Matched Steering ($\alpha=+4$)", fontsize=8.0, weight="bold", color=INK, pad=12)
    ax1.text(0.5, 1.03, r"Rule-scored ($n=2{,}000$)", transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.6, color=MUTED)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95, fontsize=6.6, borderpad=0.35)

    ax2 = fig.add_axes([0.585, 0.20, 0.39, 0.62]); style_axes(ax2, "y")
    cats_b = [r"Rank-4 $C$" + "\nBlock", "Random\nBlock", r"Rank-4 $C$" + "\nRescue"]
    (q_m, q_mci), (g_m, g_mci) = [path_bars(m, "E3") for m in models]
    xb = np.arange(len(cats_b))
    ax2.axhline(0, color="#94A3B8", lw=0.9, zorder=2)
    ax2.bar(xb - bw/2, q_m, bw, color=QWEN, edgecolor="white", lw=0.6, label="Qwen3-VL (L18)", zorder=3)
    ax2.bar(xb + bw/2, g_m, bw, color=GEMMA, edgecolor="white", lw=0.6, label="Gemma3 (L14)", zorder=3)
    ax2.errorbar(xb - bw/2, q_m, yerr=[[v - lo for v,(lo,hi) in zip(q_m, q_mci)], [hi - v for v,(lo,hi) in zip(q_m, q_mci)]], fmt="none", color=INK, elinewidth=1.0, capsize=2.4, zorder=4)
    ax2.errorbar(xb + bw/2, g_m, yerr=[[v - lo for v,(lo,hi) in zip(g_m, g_mci)], [hi - v for v,(lo,hi) in zip(g_m, g_mci)]], fmt="none", color=INK, elinewidth=1.0, capsize=2.4, zorder=4)
    for i in range(len(xb)):
        if q_m[i] >= 0:
            ax2.text(xb[i] - bw/2, q_mci[i][1] + 2.0, f"{q_m[i]:.1f}%", ha="center", va="bottom", fontsize=6.8, weight="bold", color=QWEN_DARK)
        else:
            ax2.text(xb[i] - bw/2, q_mci[i][0] - 2.2, f"{q_m[i]:.1f}%", ha="center", va="top", fontsize=6.8, weight="bold", color=QWEN_DARK)
        ax2.text(xb[i] + bw/2, g_mci[i][1]+2 if g_m[i]>=0 else g_mci[i][0]-1, f"{g_m[i]:.1f}%", ha="center", va="bottom" if g_m[i]>=0 else "top", fontsize=6.8, weight="bold", color=GEMMA_DARK)
    ax2.set_ylim(-30, 86); ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_xticks(xb); ax2.set_xticklabels(cats_b, fontsize=7.0); ax2.tick_params(axis="y", labelsize=7.1)
    ax2.set_ylabel("% of abstention-margin shift", fontsize=7.5, labelpad=3)
    ax2.set_title(r"(b) Upstream Steering Mediation via $C$", fontsize=8.0, weight="bold", color=INK, pad=12)
    ax2.text(0.5, 1.03, r"margin block / rescue ($n=2{,}000$)", transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.6, color=MUTED)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95, fontsize=6.5, columnspacing=0.9, borderpad=0.35)
    save_pdf(fig, "fig_steering_mediation")


def build_fig4_threshold_causal():
    W, H = 6.30, 2.42
    fig = plt.figure(figsize=(W, H))
    ax1 = fig.add_axes([0.078, 0.20, 0.275, 0.60]); style_axes(ax1, "y")
    cats_a = ["Unrelated\nphoto", "Clean\nblur64"]
    q_bg, g_bg = [[-42.25, -52.3], [-18.5, -15.6]]
    x = np.arange(len(cats_a)); bw = 0.35
    ax1.axhline(0, color="#94A3B8", lw=0.9, zorder=2)
    ax1.bar(x - bw/2, q_bg, bw, color=QWEN, edgecolor="white", lw=0.6, label="Qwen3-VL", zorder=3)
    ax1.bar(x + bw/2, g_bg, bw, color=GEMMA, edgecolor="white", lw=0.6, label="Gemma3", zorder=3)
    for i in range(len(cats_a)):
        for offset, val, col in [(-bw/2, q_bg[i], QWEN_DARK), (bw/2, g_bg[i], GEMMA_DARK)]:
            ax1.text(x[i] + offset, val - 1.8, f"{val:.1f}", ha="center", va="top", fontsize=6.6, weight="bold", color=col)
    ax1.text(0.5, 0.04, r"Blur64 closes 96.4% / 91.9% of X$\to$T gap" "\nIntact blur preserves 96.9% / 98.9% asrt.",
             transform=ax1.transAxes, ha="center", va="bottom", fontsize=5.8, color=MUTED,
             bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.2", fc=CARD_BG, ec=BORDER, lw=0.55))
    ax1.set_ylim(-82, 18); ax1.set_yticks([-60, -40, -20, 0])
    ax1.set_xticks(x); ax1.set_xticklabels(cats_a, fontsize=6.8); ax1.tick_params(axis="y", labelsize=6.9)
    ax1.set_ylabel(r"$\Delta$ Guessing vs. baseline A (pp)", fontsize=7.2, labelpad=2)
    ax1.set_title("(a) Background Interventions", fontsize=7.8, weight="bold", color=INK, pad=15)
    ax1.text(0.5, 1.015, "baseline A: 83.75% / 89.10% mean-fill", transform=ax1.transAxes, ha="center", va="bottom", fontsize=6.2, color=MUTED)
    ax1.legend(loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.3, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95, fontsize=6.0, borderpad=0.25)

    ax2 = fig.add_axes([0.415, 0.20, 0.245, 0.60]); style_axes(ax2, "y")
    cats_b = [r"Rank-4 $C$" + "\nBlock", "Random\nBlock", r"Rank-4 $C$" + "\nRescue"]
    (q_bl, q_bci), (g_bl, g_bci) = [path_bars(m, "E5") for m in models]
    xb = np.arange(len(cats_b))
    ax2.axhline(0, color="#94A3B8", lw=0.9, zorder=2)
    ax2.bar(xb - bw/2, q_bl, bw, color=QWEN, edgecolor="white", lw=0.6, zorder=3)
    ax2.bar(xb + bw/2, g_bl, bw, color=GEMMA, edgecolor="white", lw=0.6, zorder=3)
    ax2.errorbar(xb - bw/2, q_bl, yerr=[[v-lo for v,(lo,hi) in zip(q_bl, q_bci)], [hi-v for v,(lo,hi) in zip(q_bl, q_bci)]], fmt="none", color=INK, elinewidth=0.95, capsize=2.2, zorder=4)
    ax2.errorbar(xb + bw/2, g_bl, yerr=[[v-lo for v,(lo,hi) in zip(g_bl, g_bci)], [hi-v for v,(lo,hi) in zip(g_bl, g_bci)]], fmt="none", color=INK, elinewidth=0.95, capsize=2.2, zorder=4)
    for i in range(len(xb)):
        ax2.text(xb[i] - bw/2 - (0.07 if i==1 else 0), q_bci[i][1] + 2.2, f"{q_bl[i]:.1f}%", ha="center", va="bottom", fontsize=6.4, weight="bold", color=QWEN_DARK)
        ax2.text(xb[i] + bw/2 + (0.07 if i==1 else 0), g_bci[i][1] + 2.2, f"{g_bl[i]:.1f}%", ha="center", va="bottom", fontsize=6.4, weight="bold", color=GEMMA_DARK)
    ax2.set_ylim(-8, 86); ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_xticks(xb); ax2.set_xticklabels(cats_b, fontsize=6.6); ax2.tick_params(axis="y", labelsize=6.9)
    ax2.set_ylabel("% of blur margin shift", fontsize=7.2, labelpad=2)
    ax2.set_title(r"(b) Blur Path Mediation via $C$", fontsize=7.8, weight="bold", color=INK, pad=15)
    ax2.text(0.5, 1.015, r"margin block / rescue ($n=2{,}000$)", transform=ax2.transAxes, ha="center", va="bottom", fontsize=6.2, color=MUTED)

    ax3 = fig.add_axes([0.735, 0.20, 0.248, 0.60]); style_axes(ax3, "y")
    xv = np.array([0, 1, 2])
    ax3.axhline(0, color="#94A3B8", ls=":", lw=1.0, zorder=1)
    ax3.plot(xv, [-0.0656090167247894, -0.8081344232949196, -1.1357739897165446], color=QWEN, ls="--", marker="o", ms=5.0, mfc="white", mec=QWEN, mew=1.3, lw=1.6, label=f"Qwen3-VL ${DEFAULT_PROMPT}$", zorder=4)
    ax3.plot(xv, [-0.21260752621563733, -0.7442331005673622, -0.9601630884027108], color=GEMMA, ls="--", marker="s", ms=4.6, mfc="white", mec=GEMMA, mew=1.3, lw=1.6, label=f"Gemma3 ${DEFAULT_PROMPT}$", zorder=4)
    ax3.plot(xv, [1.516964077949524, 0.8048491005908182, -0.02807918151181366],   color=QWEN, ls="-",  marker="o", ms=5.0, mfc=QWEN, mec="white", mew=0.6, lw=1.8, label=f"Qwen3-VL ${VISIBILITY_PROMPT}$", zorder=5)
    ax3.plot(xv, [2.2741901874542236, 0.7994839417274198, 0.1422197483113414],    color=GEMMA, ls="-", marker="s", ms=4.6, mfc=GEMMA, mec="white", mew=0.6, lw=1.8, label=f"Gemma3 ${VISIBILITY_PROMPT}$", zorder=5)
    ax3.text(0.03, 0.025, f"${DEFAULT_PROMPT}$: $a=-0.97/-0.85$\n$b=0.230/0.203$\n"
             f"${VISIBILITY_PROMPT}$: $+1.36/+1.32\\sigma$\nslope $2.31\\times/2.32\\times$",
             transform=ax3.transAxes, ha="left", va="bottom", fontsize=5.8, color=MUTED, linespacing=1.05,
             bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.2", fc=CARD_BG, ec=BORDER, lw=0.55))
    ax3.set_xlim(-0.18, 2.18); ax3.set_ylim(-3.48, 2.90); ax3.set_yticks([-1, 0, 1, 2])
    ax3.set_xticks(xv); ax3.set_xticklabels(["X\nNo image", "T\nOccluded", "O\nIntact"], fontsize=6.8); ax3.tick_params(axis="y", labelsize=6.9)
    ax3.set_ylabel(r"Mean switch score $E[z]$ ($\sigma$)", fontsize=7.2, labelpad=2)
    ax3.set_title("(c) Prompt & View Summary", fontsize=7.8, weight="bold", color=INK, pad=15)
    ax3.text(0.5, 1.015, r"descriptive; $z=0$ ref. line", transform=ax3.transAxes, ha="center", va="bottom", fontsize=6.2, color=MUTED)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, framealpha=0.95, fontsize=5.9, handlelength=1.5, borderpad=0.25, labelspacing=0.25)
    save_pdf(fig, "fig4_threshold_causal")


def build_fig_app_pareto_wh(app_data):
    W, H = 6.10, 4.62
    fig = plt.figure(figsize=(W, H))
    ax_bg = fig.add_axes([0, 0, 1, 1]); ax_bg.set_xlim(0, W); ax_bg.set_ylim(0, H); ax_bg.axis("off")
    pw = app_data["pareto_wh"]
    series_style = [
        ("s_LR",    dict(color=QWEN,    ls="-",  marker="o", ms=3.5, lw=1.7, label=r"$s_{\mathrm{LR}}$ (probe)")),
        ("s_MD",    dict(color=TEAL,    ls="--", marker="s", ms=3.2, lw=1.45, label=r"$s_{\mathrm{MD}}$ (mean-diff)")),
        ("s_MD_f5", dict(color=CYAN,    ls=":",  marker="P", ms=3.4, lw=1.45, label=r"$s_{\mathrm{MD}}$ (final-5)")),
        ("margin",  dict(color=CRIMSON, ls="-",  marker="D", ms=3.2, lw=1.5, label="Output margin")),
        ("combo",   dict(color=PLUM,    ls="-.", marker="^", ms=3.5, lw=1.45, label="Combo (LR+marg)")),
    ]
    leg_handles = [Line2D([0], [0], **st) for _, st in series_style] + [
        Line2D([0], [0], color=INK, lw=0, marker="*", ms=7.2, mfc=INK, mec=INK, label="Native (0% harm)")
    ]
    ax_bg.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.51, 1.005),
                 ncol=3, frameon=True, facecolor=CARD_BG, edgecolor=BORDER, fontsize=7.2,
                 columnspacing=1.5, handlelength=2.1, borderpad=0.45, labelspacing=0.32)
    panel_specs = [
        ("qwen_o",   [0.09, 0.525, 0.405, 0.315], "Qwen3-VL — O Harm",           "(a) O Semantic Harm (%)",              True,  86.00),
        ("qwen_wc",  [0.545, 0.525, 0.42,  0.315], "Qwen3-VL — Worst-Case Harm",  "(b) Worst-Case Harm = max(O, S) (%)",  False, 86.00),
        ("gemma_o",  [0.09, 0.082, 0.405, 0.315], "Gemma3 — O Harm",            "(a) O Semantic Harm (%)",              True,  87.95),
        ("gemma_wc", [0.545, 0.082, 0.42,  0.315], "Gemma3 — Worst-Case Harm",   "(b) Worst-Case Harm = max(O, S) (%)",  False, 87.95),
    ]
    for pk, rect, title, xlabel, show_y, native_y in panel_specs:
        ax = fig.add_axes(rect); style_axes(ax, "both")
        ax.axvline(5,  color="#94A3B8", ls=":",  lw=0.9, zorder=1)
        ax.axvline(10, color="#64748B", ls="--", lw=0.9, zorder=1)
        for key, st in series_style:
            pts = np.array(pw[pk][key])
            ax.plot(pts[:,0], pts[:,1], color=st["color"], ls=st["ls"], lw=st["lw"],
                    marker=st["marker"], ms=st["ms"], mec="white", mew=0.35, zorder=4 if key == "s_LR" else 3)
        ax.scatter([0.0], [native_y], marker="*", s=70, color=INK, edgecolor="white", lw=0.4, zorder=6, clip_on=False)
        ax.set_xlim(-0.8, 40.5); ax.set_ylim(-1.5, 95)
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 40]); ax.set_yticks([0, 20, 40, 60, 80]); ax.tick_params(labelsize=6.9)
        if show_y: ax.set_ylabel("T MIRAGE (%)", fontsize=7.6, labelpad=3)
        else: ax.set_yticklabels(["", "", "", "", ""])
        ax.set_xlabel(xlabel, fontsize=7.3, labelpad=2.5)
        ax.set_title(title, fontsize=8.0, weight="bold", color=INK, pad=5)
    save_pdf(fig, "app/fig_app_pareto_wh")


def build_fig_app_pareto_cal(app_data):
    W, H = 6.10, 2.75
    fig = plt.figure(figsize=(W, H))
    ax_bg = fig.add_axes([0, 0, 1, 1]); ax_bg.set_xlim(0, W); ax_bg.set_ylim(0, H); ax_bg.axis("off")
    pc = app_data["pareto_cal"]
    series_style = [
        ("vizwiz_sup",    dict(color=INK,     ls="-",  marker="o", ms=4.0, lw=1.85, label="VizWiz probe (sup.)")),
        ("gqa_slr",       dict(color=SLATE,   ls="--", marker="x", ms=4.2, lw=1.35, label=r"GQA $s_{\mathrm{LR}}$ (ZS)")),
        ("prompt_switch", dict(color=PLUM,    ls=":",  marker="^", ms=3.8, lw=1.45, label="Prompt-switch")),
        ("dmd_unlab",     dict(color=CRIMSON, ls="-",  marker="s", ms=3.6, lw=1.55, label=r"$\mathbf{d}_{\mathrm{md}}$ mid (unlab. $q$)")),
        ("dmd_gqa_tau",   dict(color=AMBER,   ls="--", marker="D", ms=3.7, lw=1.50, label=r"$\mathbf{d}_{\mathrm{md}}$ mid (GQA $\tau$)")),
        ("dmd_f5",        dict(color=TEAL,    ls="-.", marker="v", ms=3.8, lw=1.45, label=r"$\mathbf{d}_{\mathrm{md}}$ f5 (unlab. $q$)")),
        ("dmd_oracle",    dict(color=QWEN,    ls=":",  marker=".", ms=5.0, lw=1.45, label=r"$\mathbf{d}_{\mathrm{md}}$ mid (oracle ref)")),
    ]
    leg_handles = [Line2D([0], [0], **st) for _, st in series_style] + [
        Line2D([0], [0], color=INK, lw=0, marker="*", ms=7.2, mfc=INK, mec=INK, label="Native")
    ]
    ax_bg.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.51, 1.01),
                 ncol=4, frameon=True, facecolor=CARD_BG, edgecolor=BORDER, fontsize=6.8,
                 columnspacing=1.1, handlelength=2.0, borderpad=0.4, labelspacing=0.3)
    for pk, rect, title, ylim, yticks, native_y in [
        ("qwen",  [0.095, 0.165, 0.39, 0.60], "Qwen3-VL", (0, 20.5), [0, 5, 10, 15, 20], 16.60),
        ("gemma", [0.575, 0.165, 0.39, 0.60], "Gemma3",  (0, 38.5), [0, 5, 10, 15, 20, 25, 30, 35], 36.00),
    ]:
        ax = fig.add_axes(rect); style_axes(ax, "both")
        for key, st in series_style:
            if key not in pc[pk]: continue
            pts = np.array(pc[pk][key])
            mew = 0.8 if st["marker"] == "x" else 0.35
            mec = st["color"] if st["marker"] == "x" else "white"
            ax.plot(pts[:,0], pts[:,1], color=st["color"], ls=st["ls"], lw=st["lw"],
                    marker=st["marker"], ms=st["ms"], mec=mec, mew=mew, zorder=5 if key == "vizwiz_sup" else 3)
        ax.scatter([0.0], [native_y], marker="*", s=72, color=INK, edgecolor="white", lw=0.4, zorder=6, clip_on=False)
        ax.set_xlim(-0.8, 35.5); ax.set_ylim(*ylim)
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35]); ax.set_yticks(yticks); ax.tick_params(labelsize=7.0)
        ax.set_xlabel("Answerable Semantic Harm (%)", fontsize=7.4, labelpad=3)
        ax.set_ylabel("Unanswerable MIRAGE (%)", fontsize=7.4, labelpad=3)
        ax.set_title(title, fontsize=8.2, weight="bold", color=INK, pad=6)
    save_pdf(fig, "app/fig_app_pareto_cal")
