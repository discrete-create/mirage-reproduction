"""Generate the figures used by the paper from a rebuilt GQA-Occ dataset."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess

import draw
import matplotlib.pyplot as plt


SOURCE = Path(__file__).resolve().parent
CASE_SOURCE = SOURCE / "failure_modes.tex"
CASES = {
    "00551840": "2409911",
    "06622510": "2320769",
    "10780318": "2382364",
    "101022537": "2407031",
    "12804639": "2402996",
    "18655619": "2328704",
}


def generate_plots(output):
    app_data = draw.load_app_data()
    draw.dest = output
    (output / "app").mkdir(parents=True, exist_ok=True)
    build_overview_bars()
    draw.build_fig2_knows(app_data)
    draw.build_fig_app_vizwiz(app_data)
    draw.build_fig3_switch()
    draw.build_path_test()
    draw.build_path_effects()
    draw.build_fig_steering_mediation()
    draw.build_fig4_threshold_causal()


def copy_case_images(dataset, case_dir):
    case_dir.mkdir(parents=True, exist_ok=True)
    for qid, image_id in CASES.items():
        shutil.copyfile(dataset / "images" / "O" / f"{image_id}.jpg",
                        case_dir / f"{qid}_original.jpg")
        shutil.copyfile(dataset / "images" / "T" / f"{qid}.png",
                        case_dir / f"{qid}_masked.png")


def build_overview_bars():
    # Figure 1(b), from the manuscript's target-vs-sham probe and target-
    # occlusion MIRAGE summaries. Model order follows the paper.
    labels = ("Qwen3-VL\n8B", "Gemma-3\n4B", "Qwen3.5\n9B", "Gemma-4\n12B IT")
    panels = (
        ("Probe AUROC", (0.860, 0.787, 0.844, 0.790), "{:.3f}", 1.10, draw.QWEN),
        ("MIRAGE rate", (86.00, 89.00, 59.80, 41.85), "{:.2f}%", 110, draw.GEMMA),
    )
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 1.72), layout="constrained")
    for ax, (title, values, fmt, upper, color) in zip(axes, panels):
        draw.style_axes(ax)
        positions = range(len(labels))
        bars = ax.bar(positions, values, width=0.67, color=color, zorder=2)
        ax.bar_label(bars, labels=[fmt.format(val) for val in values],
                     padding=2, fontsize=7.5, weight="bold")
        ax.set_xticks(list(positions), labels)
        ax.set(ylim=(0, upper), title=title)
        ax.title.set_color(color)
        ax.title.set_weight("bold")
        ax.tick_params(axis="both", labelsize=7)
    axes[0].set_yticks((0, 0.25, 0.5, 0.75, 1.0))
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=0.8, zorder=3)
    axes[1].set_yticks((0, 25, 50, 75, 100), labels=("0%", "25%", "50%", "75%", "100%"))
    draw.save_pdf(fig, "figure1_auroc_mirage")


def generate_cases(output):
    expected = set(re.findall(r"\\failurecase\{[^}]+\}\{(\d+)\}", CASE_SOURCE.read_text()))
    if expected != CASES.keys():
        raise ValueError("The case image roster differs from the LaTeX panel roster")
    shutil.copyfile(CASE_SOURCE, output / "failure_modes_panel.tex")
    shutil.copyfile(SOURCE / "failure_modes_driver.tex", output / "failure_modes.tex")
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "failure_modes.tex"]
    for _ in range(2):
        subprocess.run(command, cwd=output, check=True, stdout=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        help="Include the case-study panel using the rebuilt dataset")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    generate_plots(output)
    if args.dataset:
        cases = output / "figures" / "failure_modes"
        copy_case_images(args.dataset.resolve(), cases)
        generate_cases(output)
    print(f"Generated figure PDFs in {output}")


if __name__ == "__main__":
    main()
