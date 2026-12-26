# Coverage by printed table

This index describes the replay inputs and the fresh-run queue. The three section reports record the verified CPU values and any unavailable cells. Local GPU progress is saved independently under `status/`. An archived aggregate is explicitly identified where its per-item source is unavailable.

| Table | CPU replay or evidence | Fresh GPU work |
| --- | --- | --- |
| 4 | Protocol-to-evidence index | Protocol record |
| 5 | Prompt text and role checks | Used as frozen experimental definitions |
| 6 | 300 human audit items and archived decision labels | Human judgments remain fixed |
| 7 | Fixed-image questions, geometry and score arrays | W2 capture plus vision-only and VisCheck scoring |
| 8 | Conditional AUROC and score arrays | Prefill scoring, same-image capture and VizWiz probes |
| 9 | GQA-to-VizWiz direction transfer | Original E7 layerwise capture and analysis |
| 10 | Recompute head overlap from frozen MAttr ranks | Frozen ranking used for causal controls |
| 11 | Original localization control observations | Native, selected and matched-control interventions |
| 12 | Fixed clean cohorts and H_X ablation observations | H_X intervention and local semantic judging |
| 13 | Fixed H_X path observations | Upstream, natural swap and blur runs |
| 14 | Shared C path observations | Fresh v13 main run completed earlier |
| 15 | Shared C path and disjoint-split observations | Fresh shared-head path tests from the main run |
| 16 | Natural 1D swaps, 2,000/300 question protocols | Two primary models completed earlier and two extension models queued |
| 17 | Covariance sweeps and behavior | 2,000-question scans and local semantic judging |
| 18 | Exact dual-margin decomposition | 2,000-question DLA/live runs |
| 19 | Image-grouped regression and direct switch estimates | Frozen fold memberships and per-item scores |
| 20 | T/O/X answer agreement, context and gain | Completed v13 main-rerun inputs and frozen native observations |
| 21 | Per-question background counterfactual results | Two primary models completed in the main rerun |
| 22 | Full 2,000-item native and fill cohorts, 500-item paired blur cohort | 2,000-question image interventions per primary model |
| 23 | Natural and uncertainty prompts. The scored intact nat +12 rows are unavailable for both models. | Shared-head runs already covered by the v13 main rerun |
| 24 | Calibrated GQA prefill summaries | Prefill, visibility and calibration captures |
| 25 | Frozen threshold application and metrics | As above, with original split and threshold policy |
| 26 | VizWiz joint harm and unsupported-answer curves | VizWiz prefill and policy captures |
| 27 | Summarize archived per-item latency | Re-measure exact 200 questions × 3 views at the frozen 10% cutoffs |
| 28 | Four-model replication, frozen ranks, geometry and prior results. See the diagnostic limitations below. | Shared-head, bridge and primary swaps completed earlier, extension swaps queued |

The Table 6 and Table 12 bootstrap intervals use a fixed replay seed. Table 9 uses the original selected layers, with archived variants and scores labeled separately. Table 22 uses the original mixed cohorts and the sham black-mention rates differ from the caption. See the section notes for the numerical differences.

Table 28 includes separate C and HX baselines. The newer models use 300-question swaps and 2,000-question native and intervention results. The cached Gemma-4 L28 and L37 refits yield AUROCs of 0.7682 and 0.7928. The available replay omits the newer-model switch regressions and R² diagnostics. Qwen3.5 first-token confidence uses negative maximum probability and yields 0.384 against 0.616 for the opposite sign. Gemma-4 swap directions yield raw and standardized cosines of 0.00182 and 0.06204 against the printed 0.0006 and 0.035.
