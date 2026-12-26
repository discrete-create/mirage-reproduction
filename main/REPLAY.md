# Frozen observations

All files are NumPy archives readable with `allow_pickle=False`. The base order is the lexicographically sorted set of 2,000 `val` question IDs in the dataset, preserving leading zeros. A file with `ids` uses that explicit order. Model prefixes match `model_dirs.json`.

| File suffix | Source and fields |
| --- | --- |
| E1, E2_ORIG, E2_AUDIT | Shared-head scored runs. Each arm contains a Boolean MIRAGE indicator. E2 uses the historical clean-abstention cohort. |
| native | Native ORIG MIRAGE flags for O, T, S, X. S uses NativeSExpanded. For the two primary models the T/S scores come from the conditional AUROC caches. Probe is sLR, conf is maximum first-token probability and margin is the None logit margin. |
| probe | Qwen3.5 diagnostic subset with 1,000 IDs. Scores use the layer-19 refit probe and the first-token outputs from the diagnostic shards. The keep masks select non-ABSTAIN responses. |
| diagnostic | Gemma-4 refit logits at L28 and L37 from QUESTION_SCORES.csv and the non-ABSTAIN masks. This is a separate check of layer choice. |
| supp | Table 19 has six columns in ORIG O/S/T then AUDIT O/S/T order. The O/T direct scores are from the 2,000-item intervention replay. Tables 24–25 use the calibration and test scores for O/S/T, O/S correctness and T MIRAGE labels. |
| latency_* | Historical Table 27 end-to-end times, views and early-return flags at the 10% budget. |
| swap | Natural T and S baselines and T←S swaps, all in z units. Primary data use the full 2,000-item swap experiment. Newer models use the 300-item batch order from the original decomposition. |
| scene | Full scene intervention scores. Rows index the named arms, columns index questions. The arrays contain z and MIRAGE. |
| E3, E4, E5, E5_clean, E6 with p0 or secondary | Final shared-head path results. Rows index questions and columns index arms. Each run has its own paired baselines A and B. The arrays contain dynamic margin, ABSTAIN and MIRAGE. |

The replay inputs contain the observations needed for the statistics, with generated token sequences and activation tensors removed. The hash manifest covers the replay arrays, audit inputs and replay script. The source manifest covers the materialized worker inputs and code. For reduced historical JSONL files, `derived_from` identifies the parent packaged file by SHA-256.
