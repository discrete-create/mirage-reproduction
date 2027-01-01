# Expanded experiment coverage

Use [CURRENT_PROTOCOL.md](CURRENT_PROTOCOL.md) for the four-model 8,000-question
development circuit score, the 5,725-question probe fit, and the extension
models' 2,000-question prompt fits and natural swaps. The experiments below
have their own entry points and preserve their recorded cohort definitions.

## Primary-model full held-out runs

The entries below use the Qwen3-VL-8B and Gemma-3-4B implementations under
MIRAGE_ACL_v29_full2000/scripts. Their source population is the 2,000-question
held-out set per model. Stratified and response-filtered analyses keep the
sample counts from their own protocols.

| Run | Entry point | Analysis |
| --- | --- | --- |
| S1 | s1_nonblack_2000.py | Alternative mask fills and occlusion controls. The targeted blur slices use 500 questions per condition. |
| S2a | s2a_steering_2000.py | Upstream residual steering and downstream changes in circuit score and behavior |
| S2b | s2b_interventions_z_2000.py | Circuit score under the matched intervention conditions |
| S3a | s3a_dla_2000.py | Direct logit attribution |
| S3b | s3b_sweeps_2000.py | Live projection and sensitivity sweeps |
| S4 | s4_swaps_2000.py | Natural one-dimensional S-to-T residual swaps |
| S5 | s5_bg_semantic_2000.py | Background semantic controls and target-masked blur |
| S6 | s6_hx_necessity_full.py | H_X necessity across the eligible native abstention cohorts, confirmed by clean replay |
| S7 | s7_path_blocking_2000.py | Block and rescue for upstream steering, natural swap and background blur |
| S8 | s8_style_2000.py | Prompt style placebo controls |

Materialize the overlay and use the inputs and model environments from the main
and appendix guides. Where required, place the frozen circuit/direction banks,
data manifests, matched input images and native records in the relative
locations consumed by each entry point. The source archive does not include
those files. The version-specific scripts retain their archived estimators and
control construction.

Run S1 and S5 with --build-imgs before their GPU stages. The S7 blur path also
reads the S5 image inputs. Prepare the S6 donor banks with --prepare-banks before
its GPU stages. For example, from the materialized workspace:

    python MIRAGE_ACL_v29_full2000/scripts/s4_swaps_2000.py --model qwen3vl --gpu 0 --shard-idx 0 --num-shards 4
    python MIRAGE_ACL_v29_full2000/scripts/s4_swaps_2000.py --analyze

For the example above, schedule all four shard indices for each model before
analyzing. Use --help on each entry point for its judge GPU and stage-specific
options. S7 additionally requires --part p1_upstream, p2_swap, p3_blur, or all.
Keep the matched conditions and shard counts consistent across workers.

## Residual probe training

The source now includes acl_residual_probe.py under
MIRAGE_exp/formal/mattr_gqa_neutral_mainline_20261204 together with its
expanded-sham preprocessing and worker modules. Use the plan, capture and fit
subcommands or the combined run command. Put the appropriate model directory
from main/model_dirs.json on PYTHONPATH so the fitter imports the corresponding
onevision_protocol module. Use a separate output directory for each model.
The fitter consumes the expanded data manifest and archived fit/calibration
split. It uses source-image grouping and keeps the development fit separate
from calibration and the held-out evaluation.

## Additional reproduction code

The archive includes the black-mask scene and background-replacement
experiments, black-mask rescue, updated grouped intervals and VizWiz refits,
and the CPU appendix replay. These entries use the cached inputs for their
corresponding experiments, as described in CURRENT_PROTOCOL.md and the
appendix guide.

The separate MIRAGE_C3_20261218 directory contains the C3 workflow for the
residual readouts, soft intervention, strength scans, natural degradation,
VizWiz transfer, latency and downstream analysis. It uses its own configurations
and frozen inputs. Its outputs should be compared with the C3 summaries.

For C3 VizWiz, include MIRAGE_ACL_main_push_supplements/scripts on PYTHONPATH.
