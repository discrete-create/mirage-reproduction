# MIRAGE v13 appendix, Tables 4–15

This directory recreates the appendix statistics from numerical per-item inputs. It does not require checkpoints, GPUs, generated text, image files, or server access. The underlying model runs are frozen. Fresh generation is a separate stage and may produce small numerical differences. No calibration, thresholds, model heads, or printed benchmarks have been adjusted to improve agreement.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=3 python replay_early.py --output results.json
sha256sum -c INPUT_SHA256SUMS
```

| Table | Scope of this replay |
| --- | --- |
| 4 | Protocol index. No estimated cells. |
| 5 | Prompt specification. See `inputs/prompts.json` and the v13 code release's `PROMPTS.md`. Printed wording and chat-message fields appear separately. |
| 6 | Recomputes all agreement counts and kappa estimates from each rater and the frozen Torchcast and deterministic-rule labels. Includes new seed-0 question bootstrap intervals and the originally reported Torchcast intervals separately. Uses the final corrected labels for rater 1. |
| 7 | Recomputes all central values, the sLR interval, box geometry regression and centrality breakdown. The Q-swap and sham manifests are fixed. The three questions without a valid S feature vector are removed from the geometry analysis. |
| 8 | Recomputes all metrics from original logits, probe scores and selection masks. GQA-B VisCheck and vision-only use the historical non-abstention filter. Other GQA-B columns use MIRAGE. The two denominators are explicitly listed in the result. |
| 9 | Recomputes frozen linear probe, vision-only, and single-layer mean-difference estimates from scores. `table9_selected.py` computes the remaining selected variants from frozen E7 activations when they are available. The original AUROC curve and selected layers are archived separately. |
| 10 | Recomputes intersections from frozen head IDs, no retraining. |
| 11 | Recomputes all rates and random-family minima/maxima from the frozen 2,000-question T outputs and five seeds per random family. |
| 12 | Recomputes clean cohort and full cohort rates, five-seed ranges, paired differences and a paired question interval from frozen outputs. Identifies both denominator types. |
| 13 | Recomputes legacy HX path effects and question bootstrap intervals from frozen per-item margin and abstention results. For each row, random-arm results are averaged per question, then divided by the free effect. |
| 14 | Recomputes shared-head path effects and 10,000-draw source-image bootstrap intervals from the frozen primary and secondary arms. Each run has its own baseline. |
| 15 | Recomputes retained signed changes, comparison arms, and disjoint-split outcomes. Uses the original HX comparison separately for each intervention, including the paired pre-masked blur arm. |

`results.json` holds unrounded estimates. NaN values are disallowed in output. A confidence interval is JSON null if all bootstrap denominators are zero. You can pass `--skip-auc-ci` to speed up inspection while leaving Table 7 point estimates unchanged.

## Provenance and optional regeneration

`export_inputs.py WORKSPACE` produces the compact observations from the original local workspace, with PyTorch, pandas, and pyarrow installed. Its default output is this directory's `inputs/`; use a scratch copy when regenerating. This export retains model keys, public GQA identifiers, experimental arm identifiers, labels and numerical scores. It removes image filenames, prompts used in human rating items, generated answers, and workstation paths. Table 5 is a separately intended record of the public experiment prompts. The parent code release supplies `experiments/MIRAGE_v13_reproduction/code/` and the corresponding frozen dataset tree.

| Tables | Original source under the provided workspace |
| --- | --- |
| 6 | `MIRAGE_ACL_supp_v25/E8_human_annotation/answer_key_hidden.json`; v13 release `human_audit/rater1.csv`, `human_audit/rater2.csv` |
| 7 | `MIRAGE_ACL_supp_v26_W2W3/scripts/analyze_w2_w3.py`, `W2_deconfound/`, `W3_baselines_latency/` |
| 8–9 | `MIRAGE_ACL_supp_v25_P0/scripts/run_p0_analyze_234.py`, its score caches, `MIRAGE_ACL_supp_v25/E7_probe_generalization/`, and `MIRAGE_ACL_supp_v26_W2W3/W3_baselines_latency/` |
| 10 | `MIRAGE_ACL_rebuttal_W123/W1_deconfound_mattr/`, original MAttr top 32 lists |
| 11 | `MIRAGE_ACL_supp_v25/E2_random_head_control/scored_*.jsonl` |
| 12 | `MIRAGE_ACL_v29_full2000/s6_hx_necessity/` |
| 13 | `MIRAGE_ACL_v29_full2000/s7_path_blocking/` |
| 14–15 | v13 release replay arrays and `experiments/p0_background_replacement_mediation/per_sample_results.parquet` |

Original activation and head intervention scripts are used for fresh GPU jobs. Table 7 Q-swap uses `MIRAGE_ACL_supp_v26_W2W3/scripts/run_w2_eval.py`; Table 8 uses that suite's `run_w3_vischeck.py` and `run_w3_vision_probe.py` plus `MIRAGE_ACL_supp_v25_P0/scripts/run_p0_prefill_worker.py`. Table 9 feature capture uses `MIRAGE_ACL_supp_v25/scripts/run_e7_probe_generalization.py --mode capture`. Table 11 uses `MIRAGE_ACL_supp_v25/scripts/run_e2_generate_shard.py`. Table 12 uses `MIRAGE_ACL_v29_full2000/scripts/s6_hx_necessity_full.py` and Table 13 uses `s7_path_blocking_2000.py` in the same directory. See the parent queue for redirected output paths and safe GPU scheduling.

To rebuild the Table 9 selected-variant score bundle from an existing E7 cache, run the command below for both `qwen3vl` and `gemma3_4b`. This uses the original PyTorch L-BFGS function on CPU and the original selected layers. Fresh per-layer selection is a different run.

```bash
python table9_selected.py WORKSPACE --model gemma3_4b
```

## Agreement with the printed v13 tables

Frozen central estimates for the headline contrasts match. The Table 7 same-image Q-swap sLR AUROCs are 0.80335 and 0.72769. Table 8 GQA-B reproduces 0.85957 and 0.78694. Table 11's full-head HX MIRAGE rates are 7/2,000 and 0/2,000. Table 12's clean cohorts contain 273/1,435 Qwen and 201/1,309 Gemma items; all the printed central rates and donor/shared-image counts agree. Tables 13–15 central estimates match, including the signed ratios and smaller Gemma split effect.

A few printed confidence endpoints differ slightly at the paper's rounding precision. For example, the fresh Table 6 VizWiz Torchcast kappa CI is [0.761, 1.000] with the documented seed-0 replay, compared with the original [0.750, 1.000]. The Table 12 Gemma ORIG paired CI is [23.38, 38.81] pp with the seed-0 question bootstrap, compared with the printed [23.4, 38.2] pp. We retain these numerical differences explicitly. The agreement and difference estimates themselves are unchanged.
