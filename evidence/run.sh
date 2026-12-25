#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
if [ "$#" -ne 1 ]; then
    echo "Pass the path to the v2.1 Criteo gzip file." >&2
    exit 1
fi
python source/fit.py "$1"
python source/evaluate.py
python source/tune.py
python source/replay.py
python source/sensitivity.py
python source/rival.py
python source/saturation.py
python source/charts.py
python source/check.py
python source/certificate/verify_disclosure.py --check
