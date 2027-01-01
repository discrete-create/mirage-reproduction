# Matched 2,000-question evaluation

Install the source overlay with `python materialize.py /path/to/workspace`.
The commands below are run from the installed
`experiments/MIRAGE_consistency_20261231` directory. Use the generation and
Torchcast environments specified in the [main guide](main/README.md).
Resolve the frozen configuration's model paths to the corresponding Hugging
Face checkpoints listed in [checkpoints.json](main/checkpoints.json).

## Inputs

The analysis expects the frozen 2,000 held-out question IDs and the expanded
sham manifest in the layout used by the experiment configuration. The sham
manifest provides the source-image ID for each question. Each observation is
paired by question ID. The confidence intervals resample the 1,768 distinct
source images with replacement, using 10,000 draws and seed 0.

The frozen input bundle supplies the development activations and rankings,
original scene mapping and preprocessed inputs, and the original scored
path-intervention outputs. These inputs are external to the code release.
The exact input roots are defined in `data.py`, `frozen.py`, `panel.py`,
`scene_panel.py`, and `paired.py`. Where already available, use
`per_sample_results/core/<model>/<panel>/scored.jsonl` for replay.

## Generate and score

Run each shard once, using separate GPUs where available. The historical
matched panel has two shards per model, and the scene panel has three shards
per primary model. `GPU` is the physical CUDA device index. `PART` starts
at zero. Keep shard files together for scoring.

| Panel | Command | Models |
| --- | --- | --- |
| Matched O/S/T/X and prompt conditions | `python panel.py MODEL GPU PART` | qwen3vl, gemma3_4b, qwen35_9b, gemma4_12b |
| Scene and masking conditions | `python scene_panel.py MODEL GPU PART 3` | qwen3vl, gemma3_4b |
| Paired path-intervention forwards | `python paired.py MODEL GPU PART TOTAL` | qwen3vl, gemma3_4b |
| Matched or scene labels | `python score_panel.py MODEL PANEL GPU_LIST` | Set PANEL to matched or scene. GPU_LIST is comma-separated. |

Score both primary models' matched and scene panels before running
`python sham.py` to apply the sham-specific rubric. That final label pass
uses GPU IDs 0–3 in the archived configuration.

## Recompute the statistics

| Command | Output | Required inputs in addition to the fixed question manifests |
| --- | --- | --- |
| `python frozen.py` | frozen.json | Frozen development activations, fits, and reference inputs |
| `python scene.py` | scene.json | Two primary models' corrected scene labels |
| `python matched.py` | matched.json | Frozen fits and scored matched generations, with the primary scene panels for the manuscript comparison |
| `python paths.py` | paths.json | Frozen scored path interventions and scored replacement rows |
| `python paired_summary.py` | paired_summary.json | Paired path shards and frozen scored path interventions |

Use the [figure guide](figures/README.md) to render the manuscript plots.
