# Research replay

This directory imports the existing `research/common/numeric.py` through the
Step4.2.18 full-model reference. No production operator or proof entry point is
modified. Use an authorized manager lease before accessing internal evidence.

Checkpoint: `openai-community/gpt2`, revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`; model.safetensors SHA256
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
Tokenizer is loaded from that same local snapshot. `run.py` verifies weight and
lookup lengths; worker manifests record exact table/source/input hashes.

Environment: Python in `/data/zkie/env/venv`, NumPy2.4.6, Torch2.9.1cpu,
Transformers5.24.1. Original eager FP32 GPT2Model, eval, no KV cache, each numeric
process uses one Torch/BLAS thread. The manager permits four independent cases
at once, not a change to production parallelism.

```sh
P=/data/zkie/env/venv/bin/python
R=research/step42201-activation-outliers
E=/data/zkie/zkie-step42201-evidence
S=/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
$P $R/test_research.py
$P $R/fixtures.py --snapshot "$S" --out "$E/fixtures"
# Run shard 0..3, at most four single-thread processes under the granted lease.
$P $R/run.py --snapshot "$S" --cases "$E/fixtures/cases.json" \
  --out "$E/cases" --shard 0 --shards 4 \
  --exp-table /data/zkie/zkie-step4215-evidence/round2/exp-q14-q15-clip12.i64le \
  --gelu-table /data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le
$P $R/analyze.py --cases "$E/fixtures/cases.json" --traces "$E/cases" --out "$E/analysis"
$P $R/contribution_stats.py --cases "$E/fixtures/cases.json" --traces "$E/cases" --out "$E/analysis"
$P $R/storage.py --cases "$E/fixtures/cases.json" --traces "$E/cases" --out "$E/analysis"
$P $R/interventions.py --snapshot "$S" --cases "$E/fixtures/cases.json" --traces "$E/cases" --out "$E/analysis"
```

The public case manifest contains actual generated token IDs and category/pair
labels. Raw weights, full hidden states and3072-term arrays stay in internal
storage; aggregate CSVs and content-hash manifests support audit/replay without
adding large raw tensor files to Git. All layer numbers are zero-based; layer2
is the third Block. Hidden state means post-Residual2 and before the next LN.

A completed-case marker may be reused only with identical source/input/table
pins. Do not mix a new numeric implementation with old completion markers.
Causal ablations are native FP32 only; lens edits never propagate downstream.
Neither is a proof, model change, or certified range experiment.

After aggregation, run `counterexamples.py` with the same `--cases` and
`--traces`, and `--out "$E/analysis/counterexamples.json"`; `storage.py` now
includes both base and paired cases. `key_results.py --results "$E/analysis"`
keeps these populations separate. `plots.py` uses Matplotlib3.10.8 installed
only into `$E/plot-deps` via pip `--target`, with that directory on PYTHONPATH;
it never changes the numeric-runner environment. `publish.py --evidence "$E"
--out "$E/published"` emits deterministic gzip aggregate CSVs and hashes, not
raw hidden states or weight arrays. The full124MiB per-case position table is
retained internally and rolled up by category/layer/exact position for Git.
