# Step4.2.20.3 — Static channel-wise reparameterization

Completed numerical research: **none of the tested candidates closes the full
Q/K signed29, V signed28 and static capacity contracts.** K-bias removal and
aligned K centering preserve every checked Block hidden output and final integer
logit exactly on all429 cases. QK scaling changes integer results and still
leaves range failures. VO halves selected V channels successfully on calibration,
but leaves21 historical-held-out and11 fresh-held-out violating layer/channels.
No candidate is adopted into production.

## Scope and frozen data

Original unrotated GPT-2 124M, original shared Q12 WTE, all12 Blocks and final
LN/LM Head. First11 Blocks use probabilityQ15, Block11 usesQ12; attention
projection is rescaled before the Q12 residual add. Scheme A Floor, tables and
existing wide arithmetic remain unchanged. Signed25/Sqrt58 is a research
candidate, not an enabled production LN configuration. No proofs, runtime
Scaling nodes, production changes, rotation or sparse decomposition.

| Split | Cases | Tokens | Unique first Token IDs |
|---|---:|---:|---:|
| Calibration |24|3666|24|
| Historical, unused in this fit |357|38786|258|
| Newly generated held-out |48|13896|48|

The381 old cases retain the nine historical,300 base and72 paired-control cases,
including repeat12423. They were previously studied and are not claimed novel
IID samples.24 fixed stratified cases calibrate; all others are evaluation-only.
The48 new cases use seed4220307, six groups and lengths13/16/60/64/127/500/512/1024.
Their first IDs are unique and disjoint from every old first ID. All429 token
sequences are distinct. Text cohorts deliberately combine a fresh first token
with generated prose/code/number/multilingual templates; random and repeated
cohorts are separately labelled. This is a designed corpus, not a population
confidence guarantee. See [dataset counts](results/dataset-summary.csv),
[first-ID frequencies](results/first-token-frequency.csv) and [exact IDs](results/cases.json).

Each candidate is calibrated sequentially on its own preceding integer states.
All12 configurations are frozen before any held-out inference. Final replay
reproduces every calibration Q/K/V minimum and maximum exactly; all429 case
configuration hashes match the frozen files. No test-driven refit occurred.

## Static transforms and actual changes

| Mode | Centered K channels | QK factors !=1 | VO factors !=1 |
|---|---:|---:|---:|
| remove_bias | all encoded K biases removed |0|0|
| center |103|0|0|
| qk_pow2 |103|9|0|
| qk_real |103|35|0|
| qk_vo |103|9|54|

Counts are layer/channels among12×768, not tokens. Centers occur in zero-based
Blocks3/4/5/6/7:42/55/4/1/1 channels. QK power factors change2/7 channels in
Blocks3/4; general factors change4/31. VO changes1/4/49 channels in Blocks9/10/11.
`qk_vo` uses power-of-two QK plus V half/WO double, not general-real QK+VO.
All other factors are1 and centers0. Full values and frozen-file hashes are in
[config-channels.csv.gz](results/config-channels.csv.gz).

Original FP32 parameters are transformed in float64 and quantized once to Q12.
K centers lie on the existing4096-Q24-unit bias lattice. The inspected QKV
constructor aligns Q12 bias by a checked4096 multiplier and derives its static
range from the actual aligned values. Center encoding asserts exact equality
with old integer bias minus the aligned offset. RNE at half ties is not generally
invariant under odd integer translation; that caveat is tested, not assumed away.

QKV weight/bias maximum signed widths are15/15 for baseline,15/17 after centering.
WO grows from signed17 to18 with VO (maximum actual integer72760 versus36380).
Power QK and real QK have exact scaled QKV integer arrays in only10/12 layers;
VO has7/12 exact QKV-weight,8/12 bias and9/12 WO inverse-scaled arrays.
These counts include unchanged layers; they are encoding checks, not model-constructor acceptance. See [encoding](results/encoding.json).

## Exact identities and non-equivalence

[ANALYSIS.md](ANALYSIS.md) derives the bias lattice, Score shift, deterministic
C translation, asymmetric signed limits and conditional capacity.
For K-only, Score shifts by the same exact integer `Q*c` for every valid key.
The current `max + offset*step` C search translates by that same integer, leaving
valid Delta, rescale grid, EXP indexes and probability unchanged. The inference
choice is deterministic; no new proof-level uniqueness of C is asserted.

Both K-only modes have **zero changed hidden elements across all12 Blocks and
zero changed final logits on all429 cases**. Five representative cases also
check all12 layers' full probability arrays, valid deltas and C translation:
historical-code-16/code-512/prose-500, new-prose-00, new-repeated-07. Each K-only
mode checks112,551,120 valid probability entries. Future probabilities remain0.
Fixed masked Score sentinels do not translate; all saved active-row sentinel
diagnostics still map to the zero endpoint. Inactive bucket rows are not run.

Inverse QK and VO preserve real algebra before quantization, not the old integer
model. Changed Block hidden elements are334,948,471 (power QK),339,301,746
(real QK),335,943,176 (QK+VO), counted over the full corpus/layers. Every block
continues to pass both exact residual-order comparisons in the wide reference.

## Observed range results

Each cell below is **Q/K/V violating layer-channel counts**, with signed29/29/28
limits. A layer/channel is counted once per split if any input violates it.

| Mode | Calibration24 | Old held-out357 | Fresh held-out48 |
|---|---|---|---|
| baseline | 1/103/54 | 1/188/73 | 2/182/60 |
| remove_bias | 1/105/54 | 1/187/73 | 2/179/60 |
| center | 1/35/54 | 1/174/73 | 2/169/60 |
| qk_pow2 | 6/26/54 | 8/167/73 | 8/162/60 |
| qk_real | 9/9/54 | 14/167/73 | 16/160/60 |
| qk_vo | 6/26/0 | 8/167/21 | 8/162/11 |

All held-out candidates still need up to signed30 Q, signed31 K and signed29 V.
The VO calibration success is therefore not a general contract. Nine pairs in
Block4, Head11, channels2/9/23/28/35/39/46/50/54 are continuously infeasible under
the observed Q range even allowing a free K center. Exact rational interval
checks are in [calibration-feasibility.csv](results/calibration-feasibility.csv).
This concerns each candidate's fixed observed upstream trajectory, not every
possible model reparameterization or a global impossibility theorem.

![Observed range failures](results/contracts.png)

All recorded residual inputs/shared/output tensors fit signed25. Baseline/K-only
extrema are[-1,398,516,12,582,557] Q12; scaled candidates remain signed25.
All30,888 per-Block numerical audits pass the observed Score±2^62, C bounds,
normalization tolerance and valid-Delta-nonpositive checks. No recorded tensor
extremum exceeds the Goldilocks centered interval. These facts do not establish
static closure or cover every unrecorded internal partial sum.

[Channel ranges](results/channel-ranges.csv.gz) provide min/max/maxabs, widths
and the maximum of per-case P99/P99.9/P99.99, **not pooled quantiles**.
[Stage ranges](results/stage-ranges.csv) include LN, Score/C/Delta/grid,
Projection and both residuals. `beyond_center` counts failing case-stage checks,
not individual elements. [Per-case contracts](results/numeric-contracts.csv.gz)
and [mask diagnostics](results/c-mask-diagnostics.csv) preserve the checks.

## Logits and probability accuracy

Last-effective-token vocabulary metrics use the same original FP32 reference.
Tables show case-weighted means of per-case metrics; centered RMSE removes the
per-case common logit offset. Top10 is intersection fraction. Full raw RMSE,
signed mean, maxima, P99/P99.9 and Top5/10/50 are retained per case.

Fresh48 versus FP32:

| Mode | Raw MAE | Centered RMSE | Probability TV | Top1 matches | Top10 overlap |
|---|---|---|---|---|---|
| baseline | 0.67545555 | 0.024075584 | 0.0028165586 | 48/48 | 0.99583333 |
| remove_bias | 0.67545555 | 0.024075584 | 0.0028165586 | 48/48 | 0.99583333 |
| center | 0.67545555 | 0.024075584 | 0.0028165586 | 48/48 | 0.99583333 |
| qk_pow2 | 0.68438274 | 0.024201841 | 0.0027691304 | 48/48 | 0.99583333 |
| qk_real | 0.65818628 | 0.024074245 | 0.0028433482 | 48/48 | 0.99583333 |
| qk_vo | 0.68804827 | 0.024208603 | 0.0027861607 | 48/48 | 0.99583333 |

Historical357 versus FP32:

| Mode | Raw MAE | Centered RMSE | Probability TV | Top1 matches | Top10 overlap |
|---|---|---|---|---|---|
| baseline | 0.73649901 | 0.023084876 | 0.0045333991 | 350/357 | 0.98879552 |
| remove_bias | 0.73649901 | 0.023084876 | 0.0045333991 | 350/357 | 0.98879552 |
| center | 0.73649901 | 0.023084876 | 0.0045333991 | 350/357 | 0.98879552 |
| qk_pow2 | 0.73113301 | 0.023063764 | 0.0045011907 | 351/357 | 0.98879552 |
| qk_real | 0.74125063 | 0.023027184 | 0.0045456271 | 350/357 | 0.98907563 |
| qk_vo | 0.73411071 | 0.023040003 | 0.004567742 | 349/357 | 0.98907563 |

Fresh48 versus the original integer baseline:

| Mode | Raw MAE | Centered RMSE | Probability TV | Top1 matches | Top10 overlap |
|---|---|---|---|---|---|
| baseline | 0 | 0 | 0 | 48/48 | 1 |
| remove_bias | 0 | 0 | 0 | 48/48 | 1 |
| center | 0 | 0 | 0 | 48/48 | 1 |
| qk_pow2 | 0.043990612 | 0.0017889805 | 0.00028935744 | 48/48 | 1 |
| qk_real | 0.058628373 | 0.0019343714 | 0.00026347583 | 48/48 | 1 |
| qk_vo | 0.03941032 | 0.0017241661 | 0.00026323287 | 48/48 | 1 |

Against the original integer baseline, historical-held-out Top1 matches are
356/357 power QK,355/357 real QK and356/357 QK+VO. Fresh Top1 happens to match
48/48 for each; this is not integer equivalence or a guarantee on other inputs.
Real scaling's fresh raw MAE improvement does not uniformly improve probability
TV, while VO's range improvement does not uniformly improve FP32 accuracy.
Calibration metrics remain separate in [metric-summary.csv](results/metric-summary.csv);
all individual cases are in [case-metrics.csv](results/case-metrics.csv).

![Precision comparison](results/precision.png)

## Static capacity remains unclosed

The analysis reuses the independently derived conditional LN energy bound and
actual transformed quantized weight columns, never sample extrema. It assumes
an enforced signed25 LN input; the current production input_bits<=24 restriction
is unchanged. Unchanged LN2/MLP arithmetic and its prior capacity analysis remain
in [Step4.2.20.2](../step42202-unrotated-residual/ANALYSIS.md).

At T512, the sufficient intervals certify all channels of **0/12 layers** for
each Q/K/V target in every candidate, and certify Natural Score2^62 in0/12.
They certify attention Projection's centered-field bound in only1/12 layers;
none passes the current rescale quotient_bits+shift<=61 guard. This means this
sufficient analysis fails to close, not that every such actual input overflows.
The complete16/64/512/1024 tables are in [static-capacity.csv](results/static-capacity.csv).
1024 is numerical research, not a production bucket extension.

For a single projection term, a conservative bound is
`max|V|*(2^F + ceil(2*2^F/2^14)+T)*max|WO|`. Its maximum over T512 layers is
538,903,639,340,541,468 in both baseline and VO, below the centered limit
9,223,372,034,707,292,160. Absolute column sums plus bias are much larger;
this per-term check does not establish safe accumulation.

| Block11/T512 conditional bound | Baseline | QK+VO |
|---|---:|---:|
| Q48 Projection absolute column sum + bias |12,057,039,004,023,776,327|12,057,016,623,229,872,793|
| Single-term conservative bound |253,976,355,864,660,220|472,624,422,279,428,760|
| Residual1 Q12 absolute bound |192,230,226|192,229,900|
| Required quotient bits / shift |29/36|29/36|
| Combined width |65|65|

Both column bounds exceed the centered field interval. Halving selected V does
not halve Projection capacity because corresponding WO rows double. The
Residual1 sufficient bound does not imply signed25; final Residual2/LN consumer
closure is not established either. Across T512 layers the current conversion
guard needs combined widths64–67, above61. No guard, precision, integer rule or
constraint was relaxed, and no constructor/proof acceptance is claimed.

## Tests, provenance and reproducibility

- All429×6 full12-layer numerical paths completed:30,888 Blocks. All381 original
  baseline final hidden/logit arrays match the archived .20.2 Q12-last-layer path.
- Nine stage tests plus seven unchanged common wide-reference tests pass.
  Coverage includes signed boundaries, half ties, bias encoding, real inverse
  algebra versus integer non-equivalence, causal zeros and the metrics schema.
- Calibration/inference source:
  `bb46c614e299c5a2efb6f07571fef370191099dd`.
- Static analysis/common tests:
  `b7f571ff` (full SHA and unchanged-source check in source manifest).
- Final analysis/stage tests:
  `94c06223aee9b7dac784f8acfe924023ec92fa37`.
- Initial fixture `length` omission and later Top-K summary-key mismatch were
  repaired with raw failure logs retained. The latter required only re-analysis,
  not new inference. See [ERRORS.md](ERRORS.md).
- Four single-thread numerical workers maximum. After three original shards
  exited0, the remaining shard stopped at a complete sample checkpoint; only
  six unfinished cases were redistributed. All resumed workers exited0.
  Source/config/input remained frozen and completed outputs were not repeated.
- Maximum recorded per-worker RSS8,750,416KiB; this is not aggregate machine HWM
  or a controlled performance benchmark. No proof-cost measurement was made.
- [Commands/pins](REPRODUCE.md), [source manifest](results/source-manifest.json),
  [raw-evidence hashes](results/evidence-manifest.json),
  [aggregate checksums](results/SHA256SUMS), [coverage](results/coverage.json).
  Raw tensors/config JSON/logs remain at `/data/zkie/zkie-step42203-evidence`.
  Only aggregates, input IDs, configuration values and reproducibility material
  are committed, not full weights or hidden tensors.

The actual numerical entrypoint reuses research/common and the .20.2 wide Block
composition. The Rust Model, Workspace tests, new proofs and compiled inactive
Padding graph were not run; no production acceptance or binding audit is implied.
Online hidden comparisons retain counts/max differences rather than every full
candidate hidden tensor. Raw logits and per-case channel statistics remain
available internally. K-only checks do not extend to unchanged masked deltas or
new proof-level C uniqueness.

## Directory review and recommendation

Opening and submission checks follow v1.6 Gist revision
`ceb8faa8eecbc0fbde793c76d349c18a414be54a`, workspace.md and directory-tree.txt.
All code is isolated in this research directory and imports existing numeric
kernels. Production files/interfaces/configs/protocols are unchanged. Directory,
workspace and Research index are synchronized; no architecture norm changed,
so the Gist was not edited. Prior reports/evidence are preserved.

K-only is a useful exact-integer relocation experiment, but does not solve the
full Q/K target. General QK improves calibration K counts while increasing Q
failures and does not remove held-out failures. VO improves observed V ranges
but fails held-out and does not resolve Projection capacity. **Do not enable any
candidate as a completed full-model contract.** Keep the present production
configuration and these research records for Jimmy Review; no next stage or
new mathematical scheme is started. Resource closure is recorded in [CLOSURE.md](CLOSURE.md).
