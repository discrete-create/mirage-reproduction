#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-results_cpu}
mkdir -p "$out"
py=${MIRAGE_PYTHON:-python}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
"$py" early/replay_early.py --output "$out/tables_04_15.json"
"$py" middle/replay.py --output "$out/tables_16_23.json"
"$py" late/replay_late.py --out "$out/tables_24_28"
