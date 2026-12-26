# Tables 24–28

Run `python replay_late.py` with the CPU requirements at the package root. The script writes JSON to `results/`.

- Tables 24–25 reapply the published calibration rule on 1,469 frozen calibration examples and score the 2,000 held-out examples. Confidence intervals resample source-image clusters.
- Table 26 recomputes the VizWiz harm-aligned curves from the 1,000 paired observations per model. The calibration-excluded direction is derived from the archived residuals. Where an operating point lies beyond the recorded prompt-switch range, check the support fields alongside the numerical estimates.
- Table 27 aggregates the original individual timing observations. Pass `--timing-dir` to aggregate a fresh capture using the same format.
- Table 28 recomputes the shared-head counts, patch rates, transfer and available probe statistics from the original observations. The cached Gemma-4 L28 and L37 probe checks are reported separately. Some bridge/residual diagnostics are separate artifacts from the fresh v13 main run.
