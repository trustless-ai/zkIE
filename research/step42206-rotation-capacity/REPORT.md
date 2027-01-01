# Step 4.2.20.6 — Rotation Ablation & Static Capacity Analysis

Research complete; no production adoption or proof claim. Base
`a3ff958439a18b6c3e403103798939e5084d77ab`, same Draft PR58.

## Findings and recommendation

All three frozen candidates satisfy the **observed** Q/K signed29, V signed28
and residual signed22 targets on477 inputs. There are zero violating elements
or channels in calibration, historical holdouts or new long holdouts. Previous
R1's five observed failures no longer occur after calibration gains long inputs.
This does not establish a universal range or a complete static capacity contract.

If only observed target widths and minimum rotation complexity matter, R1 is
already sufficient and simplest. For preserving higher Q/K precision, R1+R2 is
the preferred *research* candidate:28 Q24 Ports versus R1's21. R3 does not add
Q24 Ports, has mixed quality effects, and is not necessary for sample range
compliance. However its lower final V precision improves one existing Rescale
admission case, so R3 cannot honestly be declared wholly useless or dominated.
No candidate satisfies all static producer-to-consumer obligations; none is ready
for formal deployment. Keep R3 as a comparison, not a new production default.

The narrow Floor-direction refinement and head-norm bounds do not close QKV,
Score or recursive residual contracts. Existing61-bit admission is stronger than
some Core integer-interval checks, but most attention layers also fail those
other checks under the conservative static producer bound. Removing61 alone
would not solve the problem. No check is changed or bypassed.

## Fixed experiment and data split

477 inputs = original429 unchanged +24 new calibration +24 new long holdouts.
Calibration48 = original24 + six genres × lengths512/1024 ×two seeds.
Historical holdouts remain357+48=405; new long holdouts24 are evaluated only
after freezing all three configurations. Genres: prose, code, numbers,
multilingual, random tokens, repeated tokens. New language/code stimuli are
synthetic tokenizer inputs, not a representative natural-corpus claim.

93,212 effective input tokens;1,431 complete12-layer integer inferences and
17,172 Blocks. All477 nativeFP32 references are computed; original429 match
archived logits exactly. Old fixed-integer controls are reused only for those429.
All model inference uses the same pinned original GPT-2 weights, R1 residual
basis and physically shared rotated WTE final head. Each full result includes
Embedding, all12 Blocks and final normalization/LM Head.

[Dataset manifest](results/dataset-manifest.json) records every ID/name, seed,
length, source, split and token hash. Exact tokens and raw arrays remain internal.
Original429 records are byte-value preserved. No full sequence duplicates or
new cross-partition complete-shorter-prefix matches (minimum8 tokens) were found.
Templates are shared across synthetic genres, and historical holdouts were used
in prior research; these limitations preclude claiming semantic or distributional
independence merely from hash inequality.

Sequential calibration uses upstream integer outputs from previously selected
layers. All modes retain15/16 empirical margin, Q24 cap, descending Q24..Q12
selection, and original-float fused weights encoded once at each candidate's
precision. No post-test fallback, clipping, saturation, wrapping or refitting.
Bias aligns directly to actual accumulation precision. No runtime Rescale is
added. Probability staysQ15 in blocks0..10/Q12 in block11; RMS output, residual,
embedding and shared WTE remainQ12. Existing static-table rounding and dynamic
rounding rules stay unchanged. [Mathematics](MATHEMATICS.md).

Frozen config manifest SHA256:
`4140d4cd155a1c613efcbc81f4479bd6d90b9cd166e213762b3ce606c0e84bf0`.
Dataset SHA256:
`aafc13730d9ed221fdc09db01a5f9cd9ad51a9989ad4792d7a798043c517c2a7`.

## Per-layer frozen output precision

Weights use fW=fOut−12; bias uses fOut. Exact weight/bias extrema, signed widths,
array hashes and actual output widths are in [port evaluation](results/port-evaluation.csv.gz)
and [encoded parameters](results/encoded-parameters.csv.gz). All heads/channels
within one Q/K/V Port share its fraction.

| Block | R1 Q/K/V | R1R2 Q/K/V | R1R2R3 Q/K/V |
|---|---|---|---|
| 0 | 24/24/24 | 24/24/24 | 24/24/24 |
| 1 | 24/24/24 | 24/24/24 | 24/24/24 |
| 2 | 24/24/24 | 24/23/24 | 24/23/24 |
| 3 | 24/23/24 | 24/23/24 | 24/23/24 |
| 4 | 23/22/24 | 23/22/24 | 23/22/24 |
| 5 | 23/23/24 | 24/24/24 | 24/24/24 |
| 6 | 24/23/24 | 24/23/24 | 24/23/24 |
| 7 | 23/23/24 | 24/24/24 | 24/24/24 |
| 8 | 24/23/24 | 24/24/24 | 24/24/24 |
| 9 | 23/23/23 | 24/24/23 | 24/24/23 |
| 10 | 24/23/23 | 24/24/23 | 24/24/23 |
| 11 | 24/24/23 | 24/24/23 | 24/24/22 |

Q24 Port counts:21 /28 /28. Final V isQ23/Q23/Q22; final attention projection
isQ47/Q47/Q46, and its residual conversion shift35/35/34. Raw Score fraction is
fQ+fK+3, Context fP+fV, projection fP+fV+12; no Q24/Q51/Q39 implicit assumption.

![Frozen precisions](results/port-precisions.png)

## Quality against native FP32

Each row below is an equal-case mean over the final effective token's50,257
logits, not pooled token weighting. Top1 is agreement with native FP32; Top10
is mean set overlap. Centered RMSE directly removes each case's common logit
shift. Raw MAE is not interchangeable with ranking/probability fidelity.

| Cohort | Mode | Cases | MAE | Centered RMSE | Probability TV | Top1 | Top10 |
|---|---|---:|---:|---:|---:|---:|---:|
| all | r1 | 477 | 0.77146116 | 0.03509560 | 0.00687793 | 470/477 | 0.982180 |
| all | r1r2 | 477 | 0.76853383 | 0.03429225 | 0.00664577 | 469/477 | 0.983019 |
| all | r1r2r3 | 477 | 0.71515290 | 0.03462219 | 0.00641849 | 466/477 | 0.981761 |
| calibration | r1 | 48 | 0.96862086 | 0.04063900 | 0.00560751 | 48/48 | 0.975000 |
| calibration | r1r2 | 48 | 1.11660222 | 0.04222852 | 0.00515287 | 48/48 | 0.977083 |
| calibration | r1r2r3 | 48 | 0.88523038 | 0.04006500 | 0.00501339 | 48/48 | 0.970833 |
| historical_holdout | r1 | 405 | 0.75719615 | 0.03436643 | 0.00720984 | 398/405 | 0.982963 |
| historical_holdout | r1r2 | 405 | 0.72422674 | 0.03320084 | 0.00700084 | 397/405 | 0.983951 |
| historical_holdout | r1r2r3 | 405 | 0.68561285 | 0.03390123 | 0.00674305 | 394/405 | 0.982963 |
| long_holdout | r1 | 24 | 0.61786388 | 0.03631357 | 0.00381766 | 24/24 | 0.983333 |
| long_holdout | r1r2 | 24 | 0.82007917 | 0.03683724 | 0.00363978 | 24/24 | 0.979167 |
| long_holdout | r1r2r3 | 24 | 0.87348634 | 0.03590290 | 0.00375188 | 24/24 | 0.983333 |

R1R2 versus R1 improves all477-case centered RMSE/TV and retains7 moreQ24
Ports, but Top1 drops470→469. R3 versus R1R2 improves all-case rawMAE/TV but
centered RMSE and Top1 worsen (469→466). New-long Top1 is24/24 for all; R3's
new-long rawMAE/TV are worse than R1R2 while centered RMSE is slightly better.
These mixed outcomes do not establish a universally best rotation. System-level
ablation also changes recalibrated precision and integer propagation, so the
last-layer one-bit benefit is not attributed solely to R3's real-valued transform.

![Independent-set quality](results/ablation-quality.png)

All per-case signed means, maxima, RMSE and fixed-control differences:
[metrics](results/case-metrics.csv.gz). Full per-layer hidden/LN/attention errors:
[layer errors](results/layer-errors.csv.gz). Calibration is reported separately;
its quality must not be presented as held-out accuracy.

## Observed widths and capacity status

| Tensor | R1 max signed bits | R1R2 | R1R2R3 |
|---|---:|---:|---:|
| input | 21 | 21 | 21 |
| shared | 21 | 21 | 21 |
| output | 21 | 21 | 21 |
| q | 29 | 29 | 29 |
| k | 29 | 29 | 29 |
| v | 28 | 28 | 28 |
| score | 60 | 59 | 59 |
| attention_projection | 56 | 56 | 56 |
| fc | 31 | 31 | 31 |
| gelu | 21 | 21 | 21 |
| projection | 34 | 34 | 34 |
| final_tied_affine | 19 | 19 | 19 |

Both LN square-sum observations need at most49 signed bits; normalization
numerators at most28. All recorded observed arithmetic expressions are centered-
field representable. Minimum observed B is35. All17,172 effective-region Score,
C, nonpositive Delta, sentinel-zero, causal-zero and row-tolerance audits pass.
This is numeric checking, not a proof/compiled-padding or security audit.

[tensor ranges](results/tensor-ranges.csv.gz) gives each mode/cohort/layer/stage;
[channel ranges](results/channel-ranges.csv.gz) gives head/channel extrema and
violation counts; [violations](results/violations.csv.gz) is an explicitly empty
coordinate table. Quantiles are max-of-case quantiles, not pooled quantiles.

### Static sufficient conditions

Bounds use all encoded WTE/WPE entries, normalization energy plus directional
Floor error, encoded column/head norms, nonnegative probability row-sum budgets,
and signed Linear intervals. They do not substitute a sample maximum. Four
hypothetical bucket sizes16/64/512/1024 are evaluated in arithmetic tables;
1024 is research only. They are not four production proof runs.

| Failed sufficient condition | R1 | R1R2 | R1R2R3 | Denominator |
|---|---:|---:|---:|---:|
| Score natural ±2^62 | 48 | 48 | 48 | 48 layer/bucket rows |
| Score centered bound | 40 | 48 | 48 | 48 layer/bucket rows |
| Attention projection centered | 0 | 0 | 0 | 48 layer/bucket rows |
| MLP projection centered | 0 | 0 | 0 | 48 layer/bucket rows |
| Residual producer signed22 | 48 | 48 | 48 | 48 layer/bucket rows |
| Propagated LN radicand centered | 64 | 64 | 64 | 96 LN/layer/bucket rows |
| Propagated B positive | 88 | 88 | 88 | 96 LN/layer/bucket rows |
| LN producer signed22 | 92 | 92 | 92 | 96 LN/layer/bucket rows |

The signed22 *assumption* is itself sufficient for the zero-channel RMS radicand
and positive-B arithmetic, but propagated producer bounds do not establish it
through all12 layers. At bucket1024 these residual output sufficient intervals
need27 bits at Block0 and30 by Block11, versus observed21. This is a conservative
bound gap, not a constructed attainable overflow or a license to clamp inputs.
Directional Floor refinement reduces per-column absolute bounds only about
0.007–0.012%; it does not establish the QKV targets. The failed static channel
counts (out of9,216 per Q/K/V) are separately listed in review-summary.json.

### The61-bit issue, separated from other capacity checks

Current Graph configuration explicitly requires quotient_bits+shift<=61.
Core separately limits range width to62 and checks reconstructed/source endpoints
and differences against the centered interval. A numerical example and exact
source references are in MATHEMATICS.md and REFERENCES.md; all current checks
remain intact. For full reconstructed width62 the current centered difference
predicate can pass, while width63 already exceeds the full-interval predicate.
Thus61 includes implementation headroom; it is not simply the Goldilocks bit
width. This observation does not authorize deleting or weakening admission.

At bucket1024 the statically derived attention total widths by Block are:
R1/R1R2:62,63,63,63,63,63,64,64,64,63,64,62;
R1R2R3:62,63,63,63,63,63,64,64,64,63,64,61.

| Attention admission failures | R1 | R1R2 | R1R2R3 | Rows |
|---|---:|---:|---:|---:|
| guard61 | 48 | 48 | 44 | 48 |
| core_range_width | 40 | 40 | 40 | 48 |
| centered_endpoints | 16 | 16 | 16 | 48 |
| centered_difference | 40 | 40 | 40 | 48 |
| linked_source | 16 | 16 | 16 | 48 |

MLP conversion passes all listed sufficient admission conditions. For actual
observed source extrema every Rescale guard passes (maximum derived total56),
but those extrema are not certified replacement ranges. Full interval tables
include offset, quotient/remainder, reconstructed extrema and linked differences:
[static Rescale](results/rescale.csv.gz), [observed Rescale](results/observed-rescale.csv.gz).

The8/48 attention rows at width62 (4/48 for R1R2R3 plus its4 current passes) show
where a future exact admission evaluation could matter. The other40/48 still
fail Core width/difference checks with these conservative intervals. Narrower
independently justified producer bounds or a separately frozen static-precision
choice would be needed; no test-conditioned precision repair is performed here.
Static Softmax/QKV producer prerequisites and the zero-channel RMS production
relation remain unresolved. Production Softmax still fixes its old Score
fraction; the research-derived scales are not accepted production configuration.

## Execution, tests and evidence

- Calibration/full-inference source: `1410cd0e9ed13b4712a0577a68e65058e7c3eb78`.
- Capacity/aggregation source: `6c7a2e7e5b82f0d6aca029ae93ed55a41ed553d3`.
- Dataset/parameter review: `1b5915582a91f32337ce67aba602add32b10dd53`.
- Finished-table checks/evidence source: `3c8ec8f5cc050929822dd7e66024047a031399f3`.
-93 local research unit/boundary tests passed across13 historical/current entrypoints;
  seven current tests also passed remotely (not double-counted). No Rust Workspace,
  production Model or proof runs are claimed. Source/table assertions cover248,832
  channel and540 principal-tensor interval checks. Historical Observer AST is
  identical after extraction to common; numeric kernels were not changed.
- Python3.11.6, NumPy2.4.6, Torch2.9.1cpu, Transformers5.24.1 on the numeric machine.
  Four independent one-thread workers onCPU0–3; counts122/118/119/118, all exit0.
  HWM KiB8,840,748 /8,796,856 /8,856,204 /8,755,180. Largest8.45GiB is per-worker,
  not simultaneous total memory. Local plotting uses a separate environment.
- Checkpoint607a30d783dfa663caf39e06633721c8d4cfcd7e; model.safetensors SHA256
  `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
- Frozen files, literal commands, source distinctions and all data hashes are in
  [reproduction](REPRODUCE.md), [manifest](results/frozen-manifest.json),
  [tests](results/tests.txt), [evidence summary](results/evidence-summary.json).
- Internal archive `/data/zkie/zkie-step42206-evidence`: 5,344 files / 5,858,422,815 bytes; all rehashed, zero mismatches. Manifest SHA256 `537d29b330decc317bd34440a709063792480e22c954ee39907fac9eb865cae7`. Public15 compressed CSVs total11,101,116 bytes; compressed and decompressed hashes verified. Raw weights, token arrays, logits and large traces remain internal.

### Resource incident and release

The initial300-minute lease expired04:11:56; inference completed04:49:04,
37m08s late. The controller lacked a deadline checkpoint. This failure is
explicitly recorded, not retroactively authorized. On reconnection no new task
compute began before manager review/renewal. Manager confirmed no unrelated task
interference and recorded the overrun/release. A separate120-minute one-worker
lease covered remaining analysis; manager confirmed **RELEASED** at
2027-01-01T08:58:48+08:00, no task processes, remote checkout clean. Future long
runs need an enforced next-unit deadline check and timely renewal. See
[resource records](results/resource-grant.json), [release](results/resource-release.json),
and [errors](ERRORS.md). No further remote work is retained for local PR delivery.

## Directory review and limits

Only Research and directory inventory changed. Shared observation/capacity helpers
live in research/common; stage-specific orchestration, analysis and results stay
here. .20.5 imports the identical shared Observer; no chained historical imports.
Gist v1.6 ceb8faa8/workspace/directory rules were checked before work and delivery;
no norm change, so no Gist edit. Production Rust, Node interfaces, defaults,
protocols, model identity, rounding and DAG are untouched. No additional runtime
conversion, formal multi-layer adaptation, proof-cost measurement or security
review was performed. Existing human binding Review remains separate.

No sample overflow is established; no full static guarantee is established either.
Both facts must remain visible. Keep Draft PR58 unmerged for Jimmy Review;
no subsequent stage is started.
