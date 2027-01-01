#!/bin/bash
set -euo pipefail
E=/data/zkie/zkie-step42205-evidence
REPO=/data/zkie/zkie-step42205-auto-precision
PY=/data/zkie/env/venv/bin/python
until test -f "$E/post.complete"; do sleep 20; done
cd "$REPO"
git fetch /data/zkie/zkie-step42205-analysis.bundle HEAD
git checkout --detach FETCH_HEAD
git rev-parse HEAD > "$E/analysis-source.txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0 "$PY" research/step42205-auto-precision-calibration/test_precision.py > "$E/logs/analysis-tests.txt" 2>&1
taskset -c 0 "$PY" research/step42205-auto-precision-calibration/review.py --configs "$E/configs" --aggregate "$E/aggregate" --capacity "$E/capacity" > "$E/logs/review.txt" 2>&1
taskset -c 0 "$PY" research/step42205-auto-precision-calibration/plots.py --results "$E/aggregate" > "$E/logs/plots.txt" 2>&1
taskset -c 0 "$PY" research/step42205-auto-precision-calibration/evidence.py --evidence "$E" > "$E/logs/evidence.txt" 2>&1
date -Is > "$E/analysis.complete"
