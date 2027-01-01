# Engineering findings

No numerical run has been discarded or relabelled because a target range fails.
Held-out violations are research outcomes and remain in the complete statistics.

During local boundary review, the initial precision estimate's `log2(M/A)` could
underflow/overflow its intermediate ratio for finite extreme A. It was changed
to `log2(M)-log2(A)` with the same checked power-of-two boundary correction.
Tests cover zero, the smallest positive float, a very large finite float and the
exact signed-boundary neighborhood. All72 frozen estimates are unchanged. This
estimate is descriptive: candidate selection itself exhaustively evaluates
Q24 down toQ12 using actual integer ranges. The frozen configs and numerical
inference were not changed or re-fitted. The full numerical run's exact source
is recorded separately from this local estimator boundary repair and analysis.

## Postprocessing-only plotting dependency

After all429 numerical cases, capacity and aggregation succeeded, the shared
remote Python environment raised `ModuleNotFoundError: No module named
'matplotlib'` at `plots.py:5`. The failure is retained in
`results/logs/plots.txt`; it is not a numerical inference failure.

No shared environment was changed. The unchanged plotting script ran locally in
an isolated Python3.14 environment against the completed CSVs; exact plotting
packages are in `results/plot-requirements.txt`. The PNGs were copied to the
internal evidence directory, then the unchanged evidence finalizer resumed.
No calibration or inference was repeated. The2230-file internal manifest was
independently rehashed with zero mismatches.
