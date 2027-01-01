# MIRAGE · ARR v13

**Revised results:** see [the current protocol](../CURRENT_PROTOCOL.md) for the four-model 8,000-question circuit scores and the full 2,000-question extension fits and swaps. The historical replay descriptions below refer to their original artifacts.


This release focuses on the main experiments in Tables 1–3 and Figure 2. Use the separate dataset ZIP for GQA questions, image reconstruction and prompts. Extract the archives into sibling directories named `code` and `dataset`. Run the commands below from `code`.

## Recompute the results on CPU

Use Python 3.12 with NumPy 1.26.4 and SciPy 1.13.1. The appendix script also uses scikit-learn 1.5.1. The inputs in `replay/` are compact per-question arrays. The script recomputes the effects and intervals from those observations. The frozen semantic labels come from the archived Torchcast Decision 4B v1.3 evaluations at revision `004acea2e23056bc79415cfa69b9f3ea4254e6d0`.

```sh
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.1
python reviewer.py verify
python reproduce.py ../dataset/data/questions.jsonl
python human_audit/iaa.py
python replay_appendix.py
```

- Table 1A uses the fixed clean cohorts and five matched controls. Table 1B uses 2,000 held-out items per model. The live baseline in Table 1B can differ from the archived native answers in Table 2A.
- Table 2A uses the original T and X answers and the expanded S evaluations. The primary models use T and S responses labeled MIRAGE. The newer models use responses other than ABSTAIN, including OTHER. The replay covers all four native rates and the AUROCs for Qwen3-VL, Gemma-3 and Qwen3.5. Gemma-4 has a separate check using the cached refit logits for the first 1,000 sorted held-out IDs. The resulting AUROCs are 0.7682 at L28 and 0.7928 at L37. The archived live summary reports 0.7924. Exact live replay requires the original logits. The swap uses L28.
- Table 2B uses 2,000 primary-model pairs and 300 pairs for each newer model. It divides the mean shift by the mean natural gap. The original order of the 300-item batches matters for the bootstrap.
- Table 3A uses the original 2,000 question resamples. For Table 3B and Figure 2, each line reports the free effect followed by block, random block and rescue percentages. E3 is steering, E4 is the sham swap, E5 is historical blur, E5_clean is mean-fill before blur, and E6 is replacement. Table 3B uses E5 and E6. The path ratios use signed effects within each run, including the control run's own baseline.
- Table 1A and the path analyses use 10,000 image-cluster resamples. The main-table resampling seed is 0. The audit script checks agreement between the two human raters on the 300 matched items in Table 6.

The appendix script fits the image-grouped five-fold models for Table 19A, computes the direct O/T regressions for Table 19B, selects thresholds on 1,469 calibration questions for Tables 24–25, and summarizes the timing observations for Table 27. The Table 25 intervals use 2,000 image-cluster resamples with seed 42. The script reports point estimates for Table 19 and the five gated methods for Table 25.

The replay uses the final shared-head runs, the original native labels, probe and prefill scores, and the full-size scene and swap runs. Each array uses sorted held-out IDs unless it has an explicit `ids` field. See [replay inputs](REPLAY.md) for the schema.

## Regenerate interventions

Follow the dataset README to build all 10,000 questions and the four held-out scene views in `dataset/rebuilt`. The two image environments use different JPEG decoders. Use the archived prompt forms for replication. The dataset README explains the distinction between the printed AUDIT wording and the actual message fields. Gemma-3 places the system instruction at the start of the first user turn. Qwen3-VL, Qwen3.5 and Gemma-4 retain a separate system turn. See [prompt specification](PROMPTS.md) for the exact text and roles.

For the primary models and Qwen3.5, use Linux, Python 3.12, a BF16-capable NVIDIA GPU and the following environment. For Gemma-4, use PyTorch 2.11.0 and torchvision 0.26.0 with CUDA 12.9 and `requirements-gemma4.txt` in a separate environment. Install the judge dependencies in a compatible Python 3.12 environment using `snapshot/torchcast_decision_deploy/requirements-runtime.txt`. The official inference package comes with the pinned judge checkpoint.

```sh
conda env create -f environment-main.yml
conda activate mirage-main
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-main.txt
python reviewer.py prepare --dataset ../dataset/rebuilt --judge-python /path/to/judge/bin/python
python check_prompts.py ../dataset
python reviewer.py fetch qwen3vl gemma3_4b judge
```

Use `fetch qwen35_9b gemma4_12b` for the extension. Checkpoint downloads require access to the upstream repositories. The launcher verifies the listed SHA-256 hashes. Use a fresh workspace for a new run. Make sure the two dataset reconstruction steps have produced 10,000 questions and 2,000 scene sets. The default workspace is `work/`. To use a different directory, pass `--work DIR` before every subcommand. Use a free physical GPU ID in place of 0. The default worker batch sizes are for the original hardware. Set the GPU IDs and available memory for your machine.

```sh
I=experiments/intersection_circuit_validation
python reviewer.py exec "$I/scripts/core_runner.py" prepare
python reviewer.py exec "$I/scripts/core_runner.py" run --model qwen3vl --gpu 0 --phase sanity
python reviewer.py exec "$I/scripts/core_runner.py" run --model qwen3vl --gpu 0 --phase p0
python reviewer.py exec "$I/scripts/core_runner.py" run --model qwen3vl --gpu 0 --phase p1
python reviewer.py exec "$I/scripts/core_judge.py" --model qwen3vl --gpus 0
```

Repeat the run and judge commands for `gemma3_4b`. For `qwen35_9b` and `gemma4_12b`, use `--phase extension` in the appropriate model environment. Run `python reviewer.py exec "$I/scripts/core_stats.py"` after scoring. The sanity run checks identity, empty interventions, projection and cached generation on 32 questions. The core runner uses frozen rankings, bases, cohorts and assertion means. Its reference rows retain only the fields used for the comparisons.

For Figure 2 and Table 3B, configure both primary models before the input audit. The audit checks 2,000 pairs and three disjoint-training rankings per model.

```sh
python reviewer.py exec "$I/scripts/paths/runner.py" --model qwen3vl --phase config --batch 48
python reviewer.py exec "$I/scripts/paths/runner.py" --model gemma3_4b --phase config --batch 80
python reviewer.py exec "$I/scripts/paths/audit_inputs.py"
for phase in e0 p0 secondary; do
  python reviewer.py exec --gpu 0 "$I/scripts/paths/runner.py" --model qwen3vl --phase "$phase" --batch 48 || exit 1
  python reviewer.py exec --gpu 0 "$I/scripts/paths/runner.py" --model gemma3_4b --phase "$phase" --batch 80 || exit 1
done
python reviewer.py exec --judge-gpus 0 "$I/scripts/paths/analyze.py" --phase p0
python reviewer.py exec --judge-gpus 0 "$I/scripts/paths/analyze.py" --phase secondary
```

Results are under `work/$I/summary/`. E0 exercises eight questions per path. The full runs require substantial GPU time. Use `reproduce.py` for the archived results in Tables 2 and 3A.

## Optional MAttr refit

The four-replica workers start from the frozen target tokens, training cohort and donor capture plan. Use four available cards in the appropriate model environment.

```sh
python reviewer.py mattr --model qwen3vl --view T --gpus 0,1,2,3
python reviewer.py mattr --model qwen3vl --view X --gpus 0,1,2,3
```

New rankings are written under `results/ReviewerMAttr/`. The intervention runners read the original frozen rankings.

## Scope

The release includes the main intervention pipeline, compact statistics inputs and the human agreement check. It uses precomputed readouts and frozen cohorts. Rebuilding all upstream activations, training every probe, running all appendix controls, VizWiz evaluation and fresh calibration and timing captures require additional inputs and scripts. The main-table replay and the GPU sanity checks cover different parts of the workflow.
