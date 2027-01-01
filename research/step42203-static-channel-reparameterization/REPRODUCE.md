# Reproduction and evidence

Use the existing pinned numeric environment (Python3.11, NumPy2.4.6,
Torch2.9.1 CPU / Transformers5.24.1; worker manifests are authoritative).
Checkpoint607a30d783dfa663caf39e06633721c8d4cfcd7e,
model.safetensors SHA256248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707.
Original shared Q12 WTE and .20.2 direct Q12/Q15 EXP tables; existing Q14 GELU table.
All numeric workers run single-thread; up to four independent processes under
manager lease zkie-step42203-20261230. No proofs or production graph execution.

Internal evidence root `/data/zkie/zkie-step42203-evidence`; isolated checkout
`/data/zkie/zkie-step42203-static-channel`. Preserve prior archives. Commands:

```sh
D=research/step42203-static-channel-reparameterization
PY=/data/zkie/env/venv/bin/python
S=/data/zkie/cache/hf/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
E=/data/zkie/zkie-step42203-evidence
T=/data/zkie/zkie-step42202-evidence/fixtures
$PY $D/prepare.py --old "$T/cases.json" --snapshot "$S" --out "$E/fixtures"
$PY -m unittest discover -s "$D" -p 'test_*.py' -v
# Each mode uses the same24 calibration cases, its own sequential upstream states.
for mode in remove_bias center qk_pow2 qk_real qk_vo; do
  $PY $D/calibrate.py --snapshot "$S" --fixtures "$E/fixtures" --tables "$T" --out "$E/configs" --mode "$mode"
done
# Freeze config hashes before evaluating any held-out input. Shard0..3, no refit.
$PY $D/run.py --snapshot "$S" --fixtures "$E/fixtures" --tables "$T" --configs "$E/configs" --out "$E/cases" --shard 0 --shards 4
$PY $D/static.py --snapshot "$S" --tables "$T" --configs "$E/configs" --out "$E/results"
$PY $D/analyze.py --evidence "$E" --out "$E/results"
```

The runner refuses completed-case overwrite. A clean reproduction uses a new
output directory. New held-out IDs are deterministic seed4220307; exact IDs and
split are published. Old381 input IDs remain unchanged.48 new first IDs are
unique within the new cohort; this is a designed non-IID corpus, not a population
confidence guarantee.24 calibration cases are evaluated but reported separately;
357 old holdouts and48 fresh holdouts never update configuration.72 paired
controls remain identifiable by name and are not independent base cases.

Raw logits, channel statistics, configuration JSON, logs and manifests remain
internal. Public reports contain aggregates and config values, not full weights
or activation tensors. Source/config/fixture hashes identify executed artifacts.
Historical nine and372 native FP32 logits are reused;48 new FP32 runs use the
same checkpoint/eager implementation, evaluated only after configuration freeze.

## Actual completion and retained records

Calibration/inference executed bb46c614e299c5a2efb6f07571fef370191099dd. Static
analysis/common tests used b7f571ff; corrected summary/stage tests used
94c06223aee9b7dac784f8acfe924023ec92fa37. Their unchanged source hashes are recorded.
The original worker0 stopped after a complete new-numbers-07 checkpoint, after
workers1–3 exited normally. Six unfinished cases were reassigned1/1/1/3 using
the same command above with `--shard 0 --shards 1 --only name1,name2,...` and
separate temporary output directories. Completed cases were not repeated; valid
results were moved into the common case tree only after each worker exited0.
Exact commands, plan and any partial next-case files are in internal `rescheduled/`.

Final local analysis commands additionally run `plots.py --results "$E/results"`.
A shared Top-K schema adapter corrected postprocessing only; valid static output
and common tests were reused. No inference rerun was required. `ERRORS.md` and
internal `post-failed-topk/` preserve the original failure. The final stage suite
has nine tests; the unchanged common suite has seven. Initial repeated passes
are not counted as additional tests.

Aggregate bytes are checked by `results/SHA256SUMS`. The public case list fixes
all IDs; historical comparison .npy files, raw logits/channel arrays, checkpoint
and numeric tables are retained on the authorized machine. A reproduction on a
different machine must supply those pinned archives and adapt the documented
paths; this repository does not bundle full raw tensors or weights. Frozen JSON
file hashes include execution metadata; exact centers/scales are also published
in config-channels.csv.gz. New runs can have different timing/source metadata
while retaining identical numerical parameter values.
