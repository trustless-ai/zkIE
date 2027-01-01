# Reproduction and evidence boundaries

Research Python entrypoints only; never a production Model or a proof runner.
Obtain the machine manager's exclusive lease before any remote execution.
The original lease admits four single-thread numerical workers, not four
multithreaded BLAS jobs. Each entrypoint freezes Torch/BLAS/OpenMP to one thread.

Frozen numerical execution source: `d51b601d` (full SHA in config/worker manifests).
Base: `727de8f59c93649543149fb1b3ae52a0dadc50cb`. Later changes add reporting,
static analysis, tests and directory documentation; numerical execution pins
must not be relabeled as the final documentation commit.

```sh
PY=/data/zkie/env/venv/bin/python
STAGE=research/step42204-unified-rotation
SNAP=/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
FIX=/data/zkie/zkie-step42203-evidence/fixtures
EVID=/data/zkie/zkie-step42204-evidence
$PY "$STAGE/prepare.py" --snapshot "$SNAP" --fixtures "$FIX" --out "$EVID/configs"
# Run shard 0,1,2,3 concurrently, each pinned to its respective CPU, at most four.
taskset -c 0 "$PY" "$STAGE/run.py" --snapshot "$SNAP" --fixtures "$FIX" \
  --tables /data/zkie/zkie-step42202-evidence/fixtures --configs "$EVID/configs" \
  --previous /data/zkie/zkie-step42203-evidence/cases --out "$EVID/cases" --shard 0
# Only after all four workers exited successfully:
$PY "$STAGE/analyze.py" --cases "$EVID/cases" --fixtures "$FIX" --out "$EVID/aggregate"
$PY "$STAGE/capacity.py" --configs "$EVID/configs" --out "$EVID/aggregate" \
  --gelu-table /data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le
python3 -m unittest discover -s "$STAGE" -p 'test_*.py' -v
```

Each full case rereads its archived FP32 and unrotated-integer logits and requires
exact array equality for the recomputed controls. All transformed weights are
hashed before evaluation, standard H64 is fixed without fitting. The existing
calibration/old/new partition and token IDs are unchanged. The 1024-token cases
are research-only, not a newly supported compiled bucket.

Config NPZs, complete per-case JSON/logits/channel arrays, selected hidden traces
and large original weights stay in the internal evidence directory. Public CSV
summaries and source/input/config hashes permit comparison without uploading
weights. Public per-case metrics are not raw text. `case-manifest.csv` hashes
internal JSON records; `completion.json` hashes aggregate CSVs. Config manifest
hashes every transformed NPZ and the fixed dataset/shard assignments.

Per-case quantiles in range summaries are explicitly labeled maximum-of-case
quantiles, not pooled quantiles. Mean metrics are case weighted; mean RMSE is not
pooled RMSE. Final logits always mean the last effective token over all50257
vocabulary entries. Tied and fused heads are separately reported. Compiled
inactive-padding execution, proof contracts and proof performance are untested.

Historical entrypoints remain usable via thin imports into common. Historical
reports retain their original commits, arrays and conclusions. No production
Rust source is imported or modified. No new cryptographic review or proof run is
part of this numerical experiment.

After aggregation, `summarize.py --results "$EVID/aggregate"` creates compact
review tables. `export.py --aggregate "$EVID/aggregate" --out "$EVID/public"`
exports only CSV aggregates (deterministic gzip) and named metadata JSONs.
`csv-manifest.json` records original and compressed hashes. Decompress with
`gzip -dc results/ranges.csv.gz`; do not interpret gzip bytes as a new data format.
No NPZ/NPY weights, logits or hidden tensors are exported by that command.

Optional measured head cost, after all cases exist (one CPU, no new model run):
```sh
taskset -c 0 "$PY" "$STAGE/head_benchmark.py" --configs "$EVID/configs" \
  --cases "$EVID/cases" --fixtures "$FIX" --out "$EVID/aggregate"
```
Five predefined saved cases × three rotated modes × seven interleaved repeats,
one warmup per mode/case. Every output equals its saved logits exactly. Affine and
vocabulary timings are nested within the tied total, never added twice.
