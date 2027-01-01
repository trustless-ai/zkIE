# Reproduction and evidence boundaries

No production entry point or proof is changed/generated. This research uses the
existing `.18` block integer orchestration and `research/common/numeric.py`;
`run.py` substitutes only the research normalization and fused parameter arrays.
The explicit-inverse `.19` and unrotated `.18` outputs are loaded unchanged.

Executed full inference source: `6e55b738d18459273b5ab0946cb787f1b3f50ae7`.
`results/manifest.json` hashes the six executable source files, checkpoint and
lookup tables. Final report/aggregate scripts may have a later commit without
changing those executed files. Check both, rather than equating a document
commit with a new experiment. Inputs remain pinned in the prior internal archive.

On the authorized machine, repository `/data/zkie/zkie-step4220-rotated-layernorm`,
Python `/data/zkie/env/venv/bin/python`, single-thread Torch/BLAS, CPU affinity0–63:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/data/zkie/env/venv/bin/python
SNAP=/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
OUT=/data/zkie/zkie-step4220-evidence
$PY -m unittest discover -s research/step4220-rotated-layernorm -p 'test_*.py' -v
taskset -c 0-63 $PY research/step4220-rotated-layernorm/run.py \
  --snapshot "$SNAP" \
  --census /data/zkie/zkie-step4218-evidence/census \
  --inverse /data/zkie/zkie-step4219-evidence/numeric/full \
  --exp-table /data/zkie/zkie-step4215-evidence/round2/exp-q14-q15-clip12.i64le \
  --gelu-table /data/zkie/zkie-step42101-evidence/numeric/gelu-correction-q12-q14-c5.i64le \
  --out "$OUT/full"
$PY research/step4220-rotated-layernorm/head_study.py --snapshot "$SNAP" --out "$OUT/head-study.json" --full "$OUT/full"
$PY research/step4220-rotated-layernorm/contract_capacity.py --snapshot "$SNAP" --out "$OUT/contract-capacity.json"
$PY research/step4220-rotated-layernorm/summarize.py --evidence "$OUT" --out "$OUT/aggregate" \
  --census /data/zkie/zkie-step4218-evidence/census \
  --inverse /data/zkie/zkie-step4219-evidence/numeric/full
```

Do not rerun into an existing completed output: `run.py` refuses it. Use a new
output directory for an intentional reproduction under a new manager lease.
The original runner also used `timeout 7200` and a Python wait4/RLIMIT_AS wrapper;
`results/full.json` records actual exit/resource use. The initial shell wrapper
failed before inference because `/usr/bin/time` was unavailable; its logs are
preserved and the replacement used the already available Python resource runner.

Public CSV/JSON contain aggregates and hashes, not raw token IDs, hidden states,
weights or proof data. `results/evidence-manifest.json` gives internal relative
paths, bytes and SHA256. Internal evidence retains per-case tensors/census,
original command wrappers, successful/failed logs and all source pins. Historical
`.18/.19` evidence remains untouched. No new proof, security review, production
port validation or formally certified transformed model is claimed.

The final supplemental capacity pass uses the existing symmetric normalization
tolerance (τ=4+T); it is not a rerun or change of full-model inference. Original
compute-row-sum bounds remain in their initial files for transparent comparison.
