# Regenerating the paper plots

The launcher renders the requested paper plots and the appendix case study.
The Figure 1 bar charts use the four reported AUROCs and MIRAGE rates. The
appendix plots use the paper's plotting arrays and constants. Plotting takes
no model inference or GPU. The qualitative appendix panel uses the rebuilt
GQA-Occ dataset from the separate anonymous dataset release.

Install the plotting dependencies. The case-study panel also requires
pdfLaTeX with the graphicx, geometry, Times, and caption packages.

    python -m pip install -r figures/requirements.txt

If the dataset has not been rebuilt, run the dataset release's builder with
these flags to fetch and verify just the six case-study questions. The full
rebuilt dataset also works.

    python /path/to/dataset-release/build_dataset.py --download --output gqa-occ \
      --question-id 06622510 --question-id 10780318 --question-id 101022537 \
      --question-id 18655619 --question-id 12804639 --question-id 00551840

Run from the code release root. Omit --dataset to generate the statistical plots alone.

    python figures/generate.py --dataset gqa-occ --output rendered-figures

| Paper figure | Generated PDF | Source |
| --- | --- | --- |
| 1(b) | figure1_auroc_mirage.pdf | Standalone Matplotlib version of the two published bar charts in generate.py |
| 3 | fig2_knows.pdf | draw.py and app_plot_data.json |
| 4 | app/fig_app_vizwiz.pdf | draw.py and app_plot_data.json |
| 5 | fig3_switch.pdf | draw.py and shared_plot_data.json |
| 6 | path_test.pdf | draw.py |
| 7 | path_effects.pdf | draw.py and shared_plot_data.json |
| 8 | fig_steering_mediation.pdf | draw.py |
| 9 | fig4_threshold_causal.pdf | draw.py |
| 10 | failure_modes.pdf | The paper's failure_modes.tex and the standalone LaTeX driver |

The statistical routines for the appendix come from the paper. The overview
bar charts were redrawn as standalone plots with the published numbers. The
package contains the plotting code, small arrays needed to draw the plots,
and the LaTeX layout. Case images are loaded from the separate dataset.
