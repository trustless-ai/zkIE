# Preserved engineering failures

Initial10796dc calibration stopped before layer0: old .20.2 fixture rows omit
`length`; calibration raised KeyError('length'). All five initial logs are kept
under internal evidence/initial-failed/. No parameters or model results from
that attempt were accepted. Fixture preparation now derives length from the
unchanged token-ID list. Calibration/test membership and token sequences remain
unchanged; corrected fixture/source hashes are recorded before calibration.

## Postprocessing schema mismatch (no numerical rerun)

After all429 cases/six modes completed and eight stage plus seven common tests
passed, `analyze.py` failed with `KeyError: 'top5'`. Shared metrics expose
`topk_overlap['5'/'10'/'50']`; the summary incorrectly assumed flat keys.
A small schema adapter now emits explicit flat CSV columns, with a test against
the actual shared metrics API. Raw inference outputs/configs are unchanged.
The failed analysis log and partial tables are archived internally; only the
corrected complete analysis is delivered. Successful static analysis/common
tests are reused with identical source hashes.

## Planned unfinished-case redistribution

The original worker0 was deliberately stopped only after its complete
`new-numbers-07` summary was parsed. Other three original workers had exited0.
Six unfinished independent cases were then assigned1/1/1/3 using the identical
frozen `run.py --only` entrypoint. All rescheduled workers exited0; completed
cases were not repeated. Any partial next-case files and the expected original
controller exit are retained internally. No numerical assertion was suppressed;
all429 final summaries and configuration hashes must pass final audit.
