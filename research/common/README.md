# Shared offline research utilities

`numeric.py` is the independent integer reference used by the full-model census
and later numeric experiments. Its historical default semantics remain those extracted in
Step 4.2.18: wide arithmetic does not clip or silently wrap, static quantization
is distinct from dynamic rescaling, and production contracts are not extended by
this reference accepting a wide integer.

The historical `step4216-single-block/kernels.py` import remains a compatibility
entry point. Historical reports and recorded hashes refer to their pinned source
commits, not the relocated file. New evidence records the shared source hash.
No production Rust module imports or exports these utilities; raw fixtures,
weights and large traces stay in the authorized evidence store.

`analyze_model_logs.py` reads existing actual-entry logs into aggregate CSVs;
it is the unchanged parser previously in `step42177-layout/analyze.py`.
That historical command forwards here. `run_block.sh` selects the current full
Model/replay integration-test entry; it does not select parameters or grant a lease.

The Softmax research helper infers its output fraction bits from the table's
exact value at zero (a power of two). This supports directly quantized output
precision experiments while preserving the historical Q15 result. It does not
change any production precision or formally extend accepted node contracts.

Shared numeric modules (Research only):
- `gpt2.py`: pinned original checkpoint parameters and FP reference capture.
- `block.py`: wide integer Block composition, configurable research normalizer.
- `rotated.py`, `orthogonal.py`: native768 orthogonal transforms, zero-channel
  normalization, once-quantized head fusion; not production operator contracts.
- `dataset.py`: fixed IDs/splits, checksums and deterministic balanced sharding.
- `metrics.py`, `ranges.py`: error/probability metrics, exact extrema and explicitly
  sample-only quantiles. Max-of-case quantiles are not pooled quantiles.

Historical .18/.19/.20/.20.2 paths retain thin imports where implementation moved.
New experiments import these modules directly, without loading old experiment
scripts through nested importlib calls. Research-only normalizer injection does
not alter the default original-integer path; archived output equality is checked.

`precision.py` supplies research-only power-of-two Port calibration, exact signed
boundary checks, derived attention precisions and sufficient normalization/Linear
bounds. `rotated.real_parameters` is the shared original-float fusion path;
historical fixed-precision wrappers remain. `block` and `numeric.softmax` accept
explicit per-instance fractional bits while preserving their historical defaults.
Calibration code must freeze parameters before evaluating held-out cases; sample
ranges are not production range contracts. Experiment records belong in their
stage directories and are indexed by `research/README.md`.

`observation.py` shares effective-token extrema/violating-coordinate collection;
`capacity.py` computes conservative integer intervals and reports the pinned
Rescale admission predicates separately. They neither certify the proof system
nor alter production numeric contracts. Stage-specific analyses must state all
energy/producer premises and distinguish failed sufficient bounds from actual
arithmetic overflows.
