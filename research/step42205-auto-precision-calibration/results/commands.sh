#!/bin/bash
set -euo pipefail
REPO=/data/zkie/zkie-step42205-auto-precision
E=/data/zkie/zkie-step42205-evidence
PY=/data/zkie/env/venv/bin/python
S=/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
F=/data/zkie/zkie-step42203-evidence/fixtures
T=/data/zkie/zkie-step42202-evidence/fixtures
P=/data/zkie/zkie-step42204-evidence
while ! grep -q '^exit=' "$E/logs/calibrate.log"; do sleep 5; done
grep -q '^exit=0$' "$E/logs/calibrate.log"
test -s "$E/configs/manifest.json"
cd "$REPO"
git fetch /data/zkie/zkie-step42205-post.bundle HEAD
git checkout --detach FETCH_HEAD
git rev-parse HEAD > "$E/execution-source.txt"
cp /data/zkie/zkie-step42205-controller.sh "$E/commands.sh"
$PY research/step42205-auto-precision-calibration/test_precision.py > "$E/logs/precision-tests.log" 2>&1
taskset -c 0 $PY research/step42205-auto-precision-calibration/historical.py --fixtures "$F" --tables "$T" --previous "$P" --out "$E/historical.json" > "$E/logs/historical.log" 2>&1
pids=()
for i in 0 1 2 3; do
 (taskset -c "$i" "$PY" research/step42205-auto-precision-calibration/run.py --snapshot "$S" --fixtures "$F" --tables "$T" --configs "$E/configs" --previous "$P/cases" --out "$E/cases" --shard "$i"; echo "exit=$?") > "$E/logs/worker-$i.log" 2>&1 &
 pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if [ "$failed" -ne 0 ]; then echo worker_failed; exit 1; fi
for i in 0 1 2 3; do test -s "$E/cases/worker-$i.json"; done
taskset -c 0 "$PY" research/step42205-auto-precision-calibration/capacity.py --configs "$E/configs" --gelu-table /data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le --out "$E/capacity" > "$E/logs/capacity.log" 2>&1
taskset -c 0 "$PY" research/step42205-auto-precision-calibration/summarize.py --cases "$E/cases" --configs "$E/configs" --previous "$P/cases" --out "$E/aggregate" > "$E/logs/summarize.log" 2>&1
echo complete > "$E/post.complete"
