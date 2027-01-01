# Reproduce the numeric research

No proof command appears in this study. Use the machine's manager to acquire a
fresh exclusive lease before any remote execution; these paths do not confer
permission. Do not change or overwrite previous evidence. All processes use
one Torch/BLAS thread. At most four independent input shards were authorized.

## Pinned resources

- Original GPT-2 snapshot607a30d783dfa663caf39e06633721c8d4cfcd7e at
  `/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- model.safetensors SHA256248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707.
- Python `/data/zkie/env/venv/bin/python`; exact package versions in worker JSON.
- Original nine inputs/hidden/logits: `/data/zkie/zkie-step4218-evidence/census`.
-372 labelled inputs/FP32 and integer hidden/logits:
  `/data/zkie/zkie-step42201-evidence/{fixtures,cases}`.
- GELU table `/data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le`.
- New evidence root `/data/zkie/zkie-step42202-evidence`.

Actual IDs are retained in the frozen input manifests; the372 sequence manifest
is also already published in ../step42201-activation-outliers/results/cases.json.
The new input manifest records all381 names, prior source locations and IDs;
public evidence publishes hashes/labels rather than duplicate large traces.

## Commands (from repository root)

```sh
PY=/data/zkie/env/venv/bin/python
EV=/data/zkie/zkie-step42202-evidence
SNAP=/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
$PY research/step42202-unrotated-residual/prepare.py --out "$EV/fixtures"
$PY -m unittest discover -s research/step42202-unrotated-residual -p 'test_*.py' -v
$PY -m unittest discover -s research/step4218-numeric-census -p 'test_*.py' -v
# Each shard is a separate single-thread process, optionally CPU-affined to0..3.
# Use a new output directory when reproducing; completed cases are not overwritten.
$PY research/step42202-unrotated-residual/run.py \
  --snapshot "$SNAP" --fixtures "$EV/fixtures" --out "$EV/final-cases" \
  --baseline-cache "$EV/cases" \
  --gelu-table /data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le \
  --shard 0 --shards 4
# Repeat shards1,2,3 within the granted resource limit.
$PY research/step42202-unrotated-residual/capacity.py --snapshot "$SNAP" --out "$EV/final-static"
$PY research/step42202-unrotated-residual/analyze.py --evidence "$EV" --out "$EV/results"
$PY research/step42202-unrotated-residual/hidden_analysis.py --evidence "$EV" --out "$EV/results"
```

`--baseline-cache` is optional and used only to preserve successful Q15 work
from the interrupted initial batch. It validates token hash, every original
hidden hash, original Q24 logits and both residual check records before reuse;
no Q14/13/12 result from that batch is accepted. A clean reproduction may omit
that option and compute every Q15 baseline afresh. See ERRORS.md.

Each candidate uses the same first11 block outputs, only after those outputs
have been recomputed/reorder-checked and matched against the archive. Three
additional final blocks plus Final LN/LM head replace four redundant full-prefix
runs. The381 baselines and1143 extra final blocks are not labelled1524 independent
full-model runs. FP32 is the frozen native checkpoint reference, not a new
float approximation. Numerical1024-token cases do not extend production buckets.

The source manifest identifies executed files, full-run commit, subsequent
analysis commit, baseline reuse and worker exits. Raw `.npy` hidden/logit arrays,
full per-case JSON and logs remain internal. Public CSV/gzip files contain
aggregate/per-case scalar measurements, not weights or full tensors. Internal
manifest hashes allow an authorized reviewer to verify the stored evidence.

Published CSV files use LF line endings; internal originals retain Python CSV CRLF. Values are unchanged; internal evidence hashes refer to original files.

Local bucket-label correction only (no checkpoint/dependencies/remote):
```sh
python3 research/step42202-unrotated-residual/test_range_slots.py --write -v
```
This executes the existing capacity.py slot loop with archived static-ln.json; it does not execute the weight-dependent main routine.
