#!/bin/bash
set -euo pipefail
R=/data/zkie/zkie-step42206-rotation-capacity
E=/data/zkie/zkie-step42206-evidence
while ! grep -q '^exit=' "$E/logs/calibrate.log"; do sleep 5; done
grep -q '^exit=0$' "$E/logs/calibrate.log"
cd "$R"
test -s "$E/configs/manifest.json"
git rev-parse HEAD > "$E/execution-source.txt"
cp /data/zkie/zkie-step42206-run.sh "$E/run-commands.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
pids=()
for i in 0 1 2 3; do
 (set +e; taskset -c "$i" /data/zkie/env/venv/bin/python research/step42206-rotation-capacity/run.py --snapshot /data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e --fixtures "$E/fixtures" --tables /data/zkie/zkie-step42202-evidence/fixtures --configs "$E/configs" --previous /data/zkie/zkie-step42204-evidence/cases --out "$E/cases" --shard "$i"; code=$?; echo "exit=$code"; exit "$code") > "$E/logs/worker-$i.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [ "$failed" -ne 0 ]; then echo worker_failed; exit 1; fi
for i in 0 1 2 3; do test -s "$E/cases/worker-$i.json"; done
echo complete > "$E/inference.complete"
