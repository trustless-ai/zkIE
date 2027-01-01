# Reproduction (authorized numeric lease required)

Use the existing pinned Python environment, CPU affinity and one numerical
thread per worker. Do not run these commands on a shared machine without its
manager's lease. No command generates a proof or touches production Rust.

```sh
REPO=/data/zkie/zkie-step42205-auto-precision
EVIDENCE=/data/zkie/zkie-step42205-evidence
PY=/data/zkie/env/venv/bin/python
SNAPSHOT=/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
FIXTURES=/data/zkie/zkie-step42203-evidence/fixtures
TABLES=/data/zkie/zkie-step42202-evidence/fixtures
PREVIOUS=/data/zkie/zkie-step42204-evidence
cd "$REPO"
$PY research/step42205-auto-precision-calibration/test_precision.py
# Fresh output directory only; do not overwrite the archived frozen manifest.
taskset -c 0 $PY research/step42205-auto-precision-calibration/calibrate.py --snapshot "$SNAPSHOT" --fixtures "$FIXTURES" --tables "$TABLES" --previous "$PREVIOUS/configs" --out "$EVIDENCE/configs"
# All four shards use that same completed, immutable manifest. At most4 workers.
taskset -c 0 $PY research/step42205-auto-precision-calibration/run.py --snapshot "$SNAPSHOT" --fixtures "$FIXTURES" --tables "$TABLES" --configs "$EVIDENCE/configs" --previous "$PREVIOUS/cases" --out "$EVIDENCE/cases" --shard 0
# Repeat for shard1/2/3 on CPU1/2/3, respectively.
$PY research/step42205-auto-precision-calibration/historical.py --fixtures "$FIXTURES" --tables "$TABLES" --previous "$PREVIOUS" --out "$EVIDENCE/historical.json"
$PY research/step42205-auto-precision-calibration/capacity.py --configs "$EVIDENCE/configs" --gelu-table /data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le --out "$EVIDENCE/capacity"
$PY research/step42205-auto-precision-calibration/summarize.py --cases "$EVIDENCE/cases" --configs "$EVIDENCE/configs" --previous "$PREVIOUS/cases" --out "$EVIDENCE/aggregate"
```

`calibrate.py` validates all24 original-float fusion parameter sets against the
previous fixed encodings. `historical.py` reruns three representative inputs in
two fixed modes and checks archived final logits exactly. The new run validates
all429 native FP32 logits against the same archived arrays before comparisons.
The two new configurations are evaluated at effective sequence length, including
causal future-zero checks. This is not a compiled bucket/padding proof run.

Keep checkpoint weights, full token IDs, parameter NPZs, logits and selected
hidden traces in the machine evidence store. Public CSVs are aggregate numeric
statistics; their decompressed hashes are in `csv-manifest.json`. Dataset and
weight hashes, source commits, frozen-config hashes and exact command logs must
accompany the final report. Historical archives are read-only inputs.

After all workers have exited and `post.complete` exists, use the separately
recorded analysis commit for review/export (these commands do not infer again):

```sh
$PY research/step42205-auto-precision-calibration/review.py --configs "$EVIDENCE/configs" --aggregate "$EVIDENCE/aggregate" --capacity "$EVIDENCE/capacity"
# Generate figures in a separate plotting environment below, then copy PNGs
# into the internal aggregate directory before finalizing its manifest.
$PY research/step42205-auto-precision-calibration/evidence.py --evidence "$EVIDENCE"
```

The initial floating exponent diagnostic received a finite-extreme boundary
repair after the inference source froze. `ERRORS.md` and
`results/estimator-boundary-check.json` distinguish it from the executed source:
all72 frozen initial estimates match, and candidate selection/encoded parameters
are unchanged. Do not replace the recorded evaluation SHA with a later report
commit. `results/tests-final.txt` records all12 local research test entrypoints.

Plotting uses only the completed public CSVs, not model inference. The shared
numeric environment does not have Matplotlib. On a local machine:

```sh
python3 -m venv /tmp/zkie-step42205-plots
/tmp/zkie-step42205-plots/bin/pip install -r research/step42205-auto-precision-calibration/results/plot-requirements.txt
/tmp/zkie-step42205-plots/bin/python research/step42205-auto-precision-calibration/plots.py --results research/step42205-auto-precision-calibration/results
```

The script accepts the published compressed CSVs. This separate plotting NumPy
version is not the version used for numerical inference. Preserve the original
failed plotting log; it records an ordinary dependency gap and its recovery.
