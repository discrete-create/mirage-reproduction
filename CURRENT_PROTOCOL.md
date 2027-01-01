# Revised four-model circuit-score reproduction

## Data roles

| Stage | Questions | Views and prompts |
| --- | ---: | --- |
| Circuit-score direction, center and scale, each model | 8,000 development | T/ORIG and T/AUDIT |
| Frozen residual probe fit, each model | 5,725 development | T vs. O and S, with grouped tuning inside fit |
| Separate calibration | 1,469 development | Disjoint from probe fitting |
| Extended-model prompt fits and R² | 2,000 held out | O/S/T, 6,000 states for each prompt |
| Extended-model natural swaps and local derivatives | 2,000 held out | T and S |

The circuit-score code independently selects T/AUDIT abstentions and T/ORIG
MIRAGE cases to form the difference of means. It projects the difference in
each shared head onto its frozen rank-4 basis and normalizes it. The reference
center and population standard deviation use all 16,000 development
activations. The resulting parameters are frozen for the held-out set.
For extension prompt fits, the ORIG logistic score is held fixed across
prompts and standardized across O/S/T on the 2,000 held-out questions.
The Gemma-4 fit preserves the archived manifest readout used in that experiment.
The Table 1 conditional AUROC separately uses the selected L28 probe.

## Inputs and environments

Use the model directory layout and checkpoint revisions in
[main/checkpoints.json](main/checkpoints.json) and [main/model_dirs.json](main/model_dirs.json).
Materialize the source in the same local workspace as the data and frozen inputs.
In addition to rebuilt images, the revised runs read:

- Model CONFIG.json files, frozen MAttr rankings, rank-4 X bases and native
  semantic labels under each model's results directory.
- The expanded sham REQUESTS.jsonl, frozen ACLResidualProbe configs,
  fitted weight files and residual arrays referenced by those configs.
- For swaps, the frozen expB direction banks, setup records and 300-question
  historical preflight panels. Supply the earlier 2,000-question sigma,
  behavior and scored panels from the companion artifacts or regenerate them
  with experiments/MIRAGE_latex_swaps_2000/swaps.py.
- For historical CPU replays, use the separate input bundle paired with the
  original main or appendix release. The inputs above are not contained in this ZIP.

Use the model and judge environments described in [main/README.md](main/README.md).
Point CUDA_VISIBLE_DEVICES at one available physical GPU per worker. Use the
compatible model interpreter for each capture. For the Gemma-4 swap worker,
set MIRAGE_GEMMA4_SITE to the package directory of the Gemma-4 environment and
include that directory in PYTHONPATH. Output directories are created by the
source installation command. Use the workspace root as the shell directory
for the following commands.

## Primary models

The original primary-model path already uses 8,000 development questions.
Run the archived E1 capture and analysis scripts under MIRAGE_ACL_supp_v25/scripts.
The capture uses four shards for Qwen3-VL and three for Gemma-3:

    python MIRAGE_ACL_supp_v25/scripts/run_e1_capture_shard.py --model qwen3vl --gpu 0 --shard-idx 0 --num-shards 4
    python MIRAGE_ACL_supp_v25/scripts/run_e1_capture_shard.py --model gemma3_4b --gpu 0 --shard-idx 0 --num-shards 3

Repeat for the remaining shard indices with available GPU IDs. Follow with
run_e1_analyze.py after both models' captures are complete.

## Extension models

1. Run experiments/MIRAGE_latex_full8000/capture.py MODEL SHARD for each model
   (qwen35_9b and gemma4_12b) and shard (0 and 1). For example:

       CUDA_VISIBLE_DEVICES=0 python experiments/MIRAGE_latex_full8000/capture.py qwen35_9b 0

2. With all four capture jobs complete, fit and score:

       python experiments/MIRAGE_latex_full8000/fit.py

   This writes the frozen scores, per-view held-out z panels, prompt
   coefficients and R² summaries.

3. For natural swaps, use the existing baseline behavior panels or regenerate
   them with experiments/MIRAGE_latex_swaps_2000/swaps.py by running prepare,
   native --preflight per model, native for both shards per model, sigma,
   behavior for both shards per model, and analyze --gpus with your judge GPU IDs.
   Each GPU stage takes --model and each regular worker takes --shard. Its
   analyze stage uses the local Torchcast Decision checkpoint to score new
   responses. If the archived Gemma-4 numerical preflight drifts with the
   compatible runtime, the recorded workflow uses --allow-gemma-historical-drift
   after checking exact within-run zero perturbation consistency.

4. Run experiments/MIRAGE_latex_full8000/swaps.py prepare, then native --preflight
   for each model and native --shard 0 and 1 for each. This reruns the 2,000
   paired swaps and finite differences with the revised circuit score.
   Finally run:

       python experiments/MIRAGE_latex_full8000/swaps.py analyze

   This reuses the fixed baseline generation and semantic labels from step 3.
   The final swaps summary is SWAPS_2000_SUMMARY.json in the full8000 run directory.
   The accompanying verify.py compares with the earlier historical summaries
   when those optional inputs are present.

## Other updated analyses

The source overlay also contains the complete-test conditional AUROC
(experiments/MIRAGE_v13_table2a_unified), VizWiz five-fold refit
(experiments/MIRAGE_latex_vizwiz_refit), cached geometry controls
(experiments/MIRAGE_latex_table10), black-mask scene and replacement runs,
random rescue, interval regeneration and short-prompt score recovery.
These use the matching intermediate feature, paired output or judge inputs
from their original experiments.

See [expanded experiments](EXPANDED_EXPERIMENTS.md) for the primary-model
full-cohort workers, probe fit entry point and additional pipelines.
