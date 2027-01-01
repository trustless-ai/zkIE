#!/bin/bash
set -euo pipefail
cd /data/zkie/zkie-step42206-rotation-capacity
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E=/data/zkie/zkie-step42206-evidence
PY=/data/zkie/env/venv/bin/python
taskset -c 0 "$PY" research/step42206-rotation-capacity/summarize.py --cases "$E/cases" --configs "$E/configs" --fixtures "$E/fixtures" --out "$E/aggregate"
taskset -c 0 "$PY" research/step42206-rotation-capacity/capacity.py --configs "$E/configs" --gelu-table /data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le --out "$E/capacity"
echo complete > "$E/analysis.complete"
