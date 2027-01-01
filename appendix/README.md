# MIRAGE v13 ARR appendix reproduction

**Revised results:** see [the current protocol](../CURRENT_PROTOCOL.md) for the four-model 8,000-question circuit scores and the full 2,000-question extension fits and swaps. The historical replay descriptions below refer to their original artifacts.


The reference is MIRAGE v13 ARR, Appendix Tables 4–28. The CPU replays use study records with fixed question IDs, cohorts, scoring and checkpoints. They do not require an NVIDIA GPU. The GPU queue runs the original inference and intervention workers on held-out data, reuses the frozen ranking or calibration inputs specified by the paper, and writes to a separate output directory.

## CPU replay

Run from the package root with Python 3.12:

```sh
python -m pip install -r requirements-cpu.txt
bash run_cpu.sh
```

The default output directory is `results_cpu/`. Each section also has a separate entrypoint.

## Contents

- `early/`: Tables 4–15, including the protocol and prompt records.
- `middle/`: Tables 16–23.
- `late/`: Tables 24–28.
- `gpu_sources/`: original entrypoints for fresh GPU runs. Absolute paths are replaced by a project-root placeholder. The manifest records source and packaged SHA-256 digests.
- `gpu_jobs*.tsv`: GPU queue definitions. `run_gpu.py` and `prepare_gpu.py` relocate outputs and assign devices. `run_extension_swap.py` runs the two 300-question extension cohorts. `analyze_fresh_bundle.py` joins newly captured W2/W3 outputs.

Read the instructions in each section for the exact replay command, required dependencies and the available evidence for each table. Human annotations are replayed as fixed observations. Latency is compared as a measurement and will vary with hardware and system load.

## GPU runs

The GPU entrypoints require the compatible original research checkout, with GQA/VizWiz data and frozen model-specific tensors in the relative locations expected by those entrypoints. This ZIP includes the source entrypoints and CPU fixtures. The GPU checkpoint files, full datasets, and large historical activation caches are external inputs. Use the separate v13 code and dataset releases for pinned Hugging Face downloads, GQA reconstruction and the base runner.

Point `--project-root` at the parent of the research directories. The workers need the original helper modules and model manifests under `MIRAGE_exp/formal`, `MIRAGE_ACL_main_push_supplements`, `MIRAGE_ACL_rebuttal_W123`, `MIRAGE_ACL_supp_v25`, `MIRAGE_ACL_supp_v25_P0`, `MIRAGE_ACL_supp_v26_W2W3` and the v26–v29 experiment trees. Restore the original paths referenced by the manifests. The Gemma-4 worker also needs its compatible Transformers installation.

The frozen inputs include the GQA request and sham files, VizWiz samples and answers, native scored outputs, E7 calibration shards, P0 direction and prefill caches, head sets, axes and donor banks, background images, the two extension swap bundles, and `MIRAGE_ACL_submission_full2000_20261217/gate_thresholds.csv`. Use the local Torchcast Decision 4B v1.3 deployment at revision `004acea2e23056bc79415cfa69b9f3ea4254e6d0`. The W2/W3 analysis reads the checkout's `MIRAGE_ACL_supp_v25_P0/scripts/run_p0_5b_analyze.py`.

Within a prepared checkout, use its compatible Torchcast virtual environment:

```sh
python run_gpu.py --project-root /path/to/checkout --gpus 0,1,2,3,4,5,6,7
python run_gpu.py --project-root /path/to/checkout --jobs gpu_jobs_followup.tsv --gpus 0,1,2,3,4,5,6,7
python run_gpu.py --project-root /path/to/checkout --jobs gpu_jobs_timing.tsv --gpus 0,4
python analyze_fresh_bundle.py --project-root /path/to/checkout
python run_extension_swap.py --project-root /path/to/checkout --gpus 2,5
```

Use idle physical devices for timing and generation. Each worker writes a log and one JSON status file. A stage with exit code zero is skipped on resume. Generation uses the stored hypotheses, prompt templates, held-out split and judge revision. CPU replay and GPU reruns can differ if fresh predictions or numerical outputs change.
