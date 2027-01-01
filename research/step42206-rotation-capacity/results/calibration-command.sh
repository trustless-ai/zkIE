#!/bin/bash
set -euo pipefail
cd /data/zkie/zkie-step42206-rotation-capacity
E=/data/zkie/zkie-step42206-evidence
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set +e
taskset -c 0 /data/zkie/env/venv/bin/python research/step42206-rotation-capacity/calibrate.py --snapshot /data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e --fixtures "$E/fixtures" --tables /data/zkie/zkie-step42202-evidence/fixtures --previous /data/zkie/zkie-step42204-evidence/configs --out "$E/configs"
code=$?
echo "exit=$code"
exit "$code"
