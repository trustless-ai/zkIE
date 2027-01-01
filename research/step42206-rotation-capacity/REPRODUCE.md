# Reproduce (manager authorization required)

No proof command. Original numerical source1410cd0e9ed13b4712a0577a68e65058e7c3eb78.
Use pinned Python3.11.6 / NumPy2.4.6 / Torch2.9.1cpu / Transformers5.24.1,
OMP/OPENBLAS/MKL threads1 and at most4 independently authorized workers.
Do not overwrite old configurations, fixtures or archives.

```sh
R=/data/zkie/zkie-step42206-rotation-capacity
E=/data/zkie/zkie-step42206-evidence
PY=/data/zkie/env/venv/bin/python
S=/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
T=/data/zkie/zkie-step42202-evidence/fixtures
P=/data/zkie/zkie-step42204-evidence
cd "$R"
$PY research/step42206-rotation-capacity/prepare.py --old /data/zkie/zkie-step42203-evidence/fixtures/cases.json --snapshot "$S" --out "$E/fixtures"
taskset -c 0 $PY research/step42206-rotation-capacity/calibrate.py --snapshot "$S" --fixtures "$E/fixtures" --tables "$T" --previous "$P/configs" --out "$E/configs"
# All modes/configs must finish freezing before any held-out evaluation.
taskset -c 0 $PY research/step42206-rotation-capacity/run.py --snapshot "$S" --fixtures "$E/fixtures" --tables "$T" --configs "$E/configs" --previous "$P/cases" --out "$E/cases" --shard 0
# Authorized CPU1..3 / shards1..3, same immutable manifest; no auto-refitting.
```

After inference use the recorded analysis source (see report):

```sh
$PY research/step42206-rotation-capacity/summarize.py --cases "$E/cases" --configs "$E/configs" --fixtures "$E/fixtures" --out "$E/aggregate"
$PY research/step42206-rotation-capacity/capacity.py --configs "$E/configs" --gelu-table /data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le --out "$E/capacity"
# analysis.complete records successful completion of both commands.
$PY research/step42206-rotation-capacity/review.py --evidence "$E"
$PY research/step42206-rotation-capacity/test_research.py
```

`results/tests.txt` contains historical local research entrypoints and actual
exit codes. No Rust Workspace or proof tests are needed/claimed for this
Research-only change. Actual input IDs, frozen NPZs, logits and raw per-case
records stay internal; public manifests contain their hashes and seeds.
Existing429 nativeFP32 references are exactly checked; all48 new cases execute
nativeFP32. Causal effective-region checks are not compiled inactive-padding
validation. Never interpret a sample maximum as an authenticated range.
