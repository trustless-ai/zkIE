# Step 4.2.20.5 — Automatic Precision Calibration

Numerical research completed; **not ready for production adoption**. Combined
R1R2R3 calibration meets the observed Q/K/V targets across429 cases; R1 retains5
held-out violations. Both candidates lack static capacity closure and incur
quality tradeoffs. No proof or production change was made.

## Scope and frozen inputs

Base `5a2785815b4d363658d0f16e377dc87c7078869f`. Calibration executed
`95e76a7198de1793acb841871c00c4e19d497148`; the complete numerical evaluation
executed `4d471bda7b30c242cb1c44550fcaf8f78ccf1ab3`. Later analysis/report commits
are separate. [Source pins](results/source-pins.json), [reproduction commands](REPRODUCE.md),
[mathematical conditions](MATHEMATICS.md), and [reference provenance](REFERENCES.md)
record the exact scope.

The same429 unique sequences /56,348 effective tokens and original GPT-2 124M
checkpoint are reused. Splits remain24 calibration (3,666 tokens),357 historical
held-outs (38,786),48 fresh held-outs (13,896). Distinct first-token counts are
24/258/48; paired controls remain paired, not independent replications. No
held-out input influenced parameter selection in this calibration. “Fresh” names
the inherited .20.3 split; these48 cases were already evaluated in .20.4, not newly
sampled or previously unseen in the project. `pair-01-repeat` retains the
repeat12423 counterexample. Lengths8–1024 include16/64/512/1024 and partial lengths;
1024 is numerical research only. [Dataset summary](results/dataset-summary.json)
records every length/group count.

Checkpoint snapshot `607a30d783dfa663caf39e06633721c8d4cfcd7e`; weight SHA256
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
Dataset SHA256 `e159a446968b0a71646e5112f26ff248ce890bd5e7bafc7c40c642cf583aadd1`.
Frozen config manifest SHA256
`431c308b9dbca1598170c2c4a4a0f0699580eb09b757131cd1e84001e8617624`.
The full72 Port choices and encoded-parameter hashes were frozen before evaluation;
[config.json](results/config.json) includes rejected candidates and selection rules.
Its timing fields are measurements, not semantic configuration; the semantic-only
configuration is exported separately.

## Selection and propagation

Each mode calibrates sequentially through12 Blocks, consuming the already selected
upstream integer outputs for all24 calibration cases. Initial exponent uses the
requested real maximum formula. Actual selection tests f=24 down to12, encoding
original fused float weights once at f−12 and bias directly at f. It chooses the
highest candidate satisfying the asymmetric signed29/29/28 target and the declared
15/16 positive-full-scale margin. The margin is an empirical policy, not a
statistical confidence bound. Zero observed range starts at24; non-finite inputs
or no supported safe candidate are rejected. There is no extra target-width clipping or test-set
refitting. An extreme-float diagnostic fix leaves all72 frozen estimates and the
actual candidate-selection function unchanged; see [ERRORS.md](ERRORS.md).

RMS normalization remainsQ12 with the existing Floor semantics. Score fraction is
fQ+fK+3; EXP input staysQ14; P staysQ15 for Blocks0–10 andQ12 for Block11.
Context fraction is fP+fV, attention projection adds W_O Q12, and its existing
conversion restoresQ12 before residual addition. No runtime Scaling/Rotation or
additional Rescale is introduced. Three QKV slices use the existing integer
Linear operation with independently encoded parameters. MLP, embeddings,
normalization, lookup table values and the shared WTE head remain as in .20.4.

Directly encoding QKV bias at the actual accumulator fraction differs from the
archived fixed path's Q12 bias shifted intoQ24. Thus a Port remainingQ24 can still
change its integers. Attention output bias is also encoded once at its actual
fraction. Quality changes cannot all be attributed to weight precision alone.
The candidate is not claimed integer-equivalent to the fixed baseline.

## Frozen precision and observed total widths

All Block indices are zero-based. Tuples are Q/K/V. Fractional precision and total signed width are different quantities. Bias fraction equals the corresponding output fraction. Encoded weight extrema/widths and every Port range are in [port-evaluation.csv.gz](results/port-evaluation.csv.gz).

| Block | R1 output f | R1 weight f | R1 observed signed | R1R2R3 output f | R1R2R3 weight f | R1R2R3 observed signed |
|---|---|---|---|---|---|---|
| 0 | 24/24/24 | 12/12/12 | 29/29/28 | 24/24/24 | 12/12/12 | 29/29/27 |
| 1 | 24/24/24 | 12/12/12 | 29/29/28 | 24/24/24 | 12/12/12 | 28/29/27 |
| 2 | 24/24/24 | 12/12/12 | 29/29/28 | 24/23/24 | 12/11/12 | 29/29/28 |
| 3 | 24/23/24 | 12/11/12 | 29/29/28 | 24/23/24 | 12/11/12 | 29/29/27 |
| 4 | 23/22/24 | 11/10/12 | 29/29/28 | 23/22/24 | 11/10/12 | 29/29/28 |
| 5 | 24/23/24 | 12/11/12 | 30/29/28 | 24/24/24 | 12/12/12 | 29/29/28 |
| 6 | 24/23/24 | 12/11/12 | 29/29/28 | 24/23/24 | 12/11/12 | 29/29/28 |
| 7 | 24/23/24 | 12/11/12 | 29/29/28 | 24/24/24 | 12/12/12 | 29/29/28 |
| 8 | 24/23/24 | 12/11/12 | 29/29/28 | 24/24/24 | 12/12/12 | 29/29/28 |
| 9 | 24/23/23 | 12/11/11 | 29/28/28 | 24/24/23 | 12/12/11 | 29/29/28 |
| 10 | 24/24/23 | 12/12/11 | 29/30/28 | 24/24/23 | 12/12/11 | 29/29/28 |
| 11 | 24/24/23 | 12/12/11 | 29/29/28 | 24/24/22 | 12/12/10 | 29/29/28 |

R1 uses25 Q24,10 Q23 and1 Q22 Ports; combined rotation uses28/6/2. Maximum calibration magnitudes are0.91633555/0.84731603 of their un-margined positive full scale. No held-out refit occurred. Score fractions are48/50/51; last attention projection isQ47 (R1) orQ46 (combined), rather than fixedQ48. Earlier projections areQ50/Q51.

![Frozen output precision](results/port-precision.png)

## Complete measured quality

All429 cases completed in both modes:858 full integer inferences /10,296 Blocks. All429 newly computed native FP32 last-token logits exactly matched the archived FP32 reference. Fixed integer comparisons reuse the matching .20.4 archives; they are not mislabelled as fresh429-case reruns. Six historical reruns are separately recorded. Both residual reordering identities passed at all10,296 Block executions, for every element.

Metrics use the last effective token and all50,257 vocabulary logits. Means are equal-weight per case; centered RMSE centers each case separately. TV is vocabulary probability total variation; Top1/Top10 are agreement with the stated reference, not task accuracy. Range quantiles are maximum-of-case quantiles, not pooled token quantiles. Full per-case and per-layer data are in [case-metrics](results/case-metrics.csv.gz), [layer-errors](results/layer-errors.csv.gz), [tensor-ranges](results/tensor-ranges.csv.gz) and [channel-ranges](results/channel-ranges.csv.gz).

### Versus native FP32, all429

| Mode | MAE | Signed mean | Centered RMSE | Probability TV | Top1 | Top10 | Max error |
|---|---|---|---|---|---|---|---|
| Unrotated fixed | 0.72603796 | 0.23798242 | 0.02329400 | 0.00436423 | 422/429 | 0.98974359 | 23.83157575 |
| R1 fixed | 0.66969847 | 0.20562644 | 0.03207620 | 0.00674115 | 423/429 | 0.98368298 | 17.63872439 |
| R1 auto | 0.75005562 | 0.33715426 | 0.03405155 | 0.00707775 | 420/429 | 0.98251748 | 18.37257797 |
| R1R2R3 fixed | 0.64818933 | 0.09217918 | 0.03182892 | 0.00639001 | 419/429 | 0.98321678 | 19.54281098 |
| R1R2R3 auto | 0.68423092 | 0.05513787 | 0.03403867 | 0.00675455 | 418/429 | 0.98181818 | 22.08537990 |

Both auto candidates worsen mean raw/centered/TV metrics versus their corresponding fixed controls; the study does not claim an accuracy improvement. Combined auto reduces the observed width violations but loses one Top1 match on the48-case fresh split. The changed direct bias encoding is part of this candidate, so no isolated causal attribution to weight precision is made.

![Quality comparison](results/precision-quality.png)

### Held-out splits versus FP32

| Mode | MAE | Signed mean | Centered RMSE | Probability TV | Top1 | Top10 | Max error |
|---|---|---|---|---|---|---|---|
| old_holdout / R1 fixed | 0.66383802 | 0.17460920 | 0.03126514 | 0.00688806 | 351/357 | 0.98403361 | 17.63872439 |
| old_holdout / R1 auto | 0.73158753 | 0.30105438 | 0.03312987 | 0.00723118 | 348/357 | 0.98291317 | 18.37257797 |
| old_holdout / R1R2R3 fixed | 0.66400676 | 0.06386967 | 0.03135914 | 0.00649544 | 347/357 | 0.98375350 | 19.54281098 |
| old_holdout / R1R2R3 auto | 0.69037003 | 0.02918810 | 0.03361869 | 0.00692081 | 347/357 | 0.98235294 | 22.08537990 |
| new_holdout / R1 fixed | 0.67999817 | 0.31428704 | 0.03605071 | 0.00537451 | 48/48 | 0.98541667 | 7.80902559 |
| new_holdout / R1 auto | 0.82094135 | 0.45484846 | 0.03809073 | 0.00559982 | 48/48 | 0.98541667 | 6.65568757 |
| new_holdout / R1R2R3 fixed | 0.56323434 | 0.17337012 | 0.03395908 | 0.00527396 | 48/48 | 0.98750000 | 5.52087247 |
| new_holdout / R1R2R3 auto | 0.65023126 | 0.11836610 | 0.03600256 | 0.00542089 | 47/48 | 0.98750000 | 6.09305114 |

### Candidate versus integer controls, all429

| Mode | MAE | Signed mean | Centered RMSE | Probability TV | Top1 | Top10 | Max error |
|---|---|---|---|---|---|---|---|
| r1 vs fixed | 0.30239718 | 0.13152782 | 0.01563897 | 0.00280517 | 426/429 | 0.99440559 | 4.17663336 |
| r1 vs unrotated | 0.47489859 | 0.09917184 | 0.03349621 | 0.00688944 | 417/429 | 0.98391608 | 15.73254281 |
| r1r2r3 vs fixed | 0.22815325 | -0.03704131 | 0.01505852 | 0.00287507 | 428/429 | 0.99254079 | 3.85949939 |
| r1r2r3 vs unrotated | 0.40669278 | -0.18284456 | 0.03280269 | 0.00642989 | 417/429 | 0.98391608 | 10.50349498 |

R1 differs from its fixed control in21,560,250/21,560,253 final-logit integer coordinates; combined differs in21,560,251. Near-universal nonzero integer differences do not mean all errors are large; the measured magnitudes and ranking changes above must be read separately.

## Range failures and numerical audits

| Mode | Residual Q12 max signed bits | Q/K/V max signed bits | Old held-out failures | Fresh held-out failures |
|---|---|---|---|---|
| R1 | 21 | 30/30/28 | K:2 elements in1 case | Q:1, K:2 elements in1 case |
| R1R2R3 | 21 | 29/29/28 | 0 | 0 |

All calibration Port targets pass. Combined has zero target-width violations in all357 old and48 fresh held-outs; this is finite-sample evidence only. R1 is rejected as meeting the requested Q/K target over this dataset. Both retain zero signed22 residual violations. No target-range clipping, saturation or wrapping was applied.

| Case | Split | Block | Port | Head | Token | Channel | Integer |
|---|---|---|---|---|---|---|---|
| new-random-07 | new_holdout | 5 | q | 4 | 679 | 45 | -268904293 |
| new-random-07 | new_holdout | 10 | k | 9 | 1013 | 3 | -275119354 |
| new-random-07 | new_holdout | 10 | k | 9 | 1018 | 3 | -284810933 |
| random-049 | old_holdout | 10 | k | 9 | 997 | 3 | -293658895 |
| random-049 | old_holdout | 10 | k | 9 | 1023 | 3 | -275957678 |

These are all5 failures, not a truncated sample. Both affected cases have1024 tokens; all offending positions exceed499, whereas calibration lengths stop at500. That association does not establish a causal explanation or justify refitting on these cases. Full counts and locations are retained in [violations.csv.gz](results/violations.csv.gz).

All10,296 collected Block audits pass the observed natural Score bound, C bound, nonpositive valid Delta, masked-sentinel zero index, causal future zeros and probability row tolerance. Minimum observed reciprocal B is35. These are sample numerical checks, not a production proof or universal contract. Score requires at most60/59 signed bits, attention projection56, MLP projection34, and the final tied affine19; fractions differ by Block and must not be ignored when comparing real ranges.

## Conditional static capacity and remaining gaps

The independent normalization-energy bound uses frozen encoded weights, not sample extrema. [producer-static](results/producer-static.csv.gz) covers12 Blocks ×T16/T64/T512/T1024 per mode. Each failed count below is out of48 layer/bucket rows, not48 independent model configurations. Failure of a sufficient bound does not itself construct an overflowing input.

| Sufficient condition not established | R1 failed rows | R1R2R3 failed rows |
|---|---|---|
| ln1_center_sufficient | 40 | 40 |
| ln1_B_positive_sufficient | 44 | 44 |
| q_signed29_sufficient | 48 | 48 |
| k_signed29_sufficient | 48 | 48 |
| v_signed28_sufficient | 48 | 48 |
| score_natural_sufficient | 48 | 48 |
| score_center_sufficient | 48 | 48 |
| projection_center_sufficient | 0 | 0 |
| rescale_61_guard | 48 | 44 |
| ln2_center_sufficient | 44 | 44 |
| ln2_B_positive_sufficient | 44 | 44 |
| mlp_center_sufficient | 0 | 0 |
| output_signed22_sufficient | 48 | 48 |

Thus neither candidate has complete producer-to-consumer capacity closure. The Q/K/V and Score sufficient bounds do not establish the target contracts. Propagated residual bounds do not establish signed22 or all subsequent radicand/positive-B conditions. The legacy quotient_bits+shift<=61 guard still fails48 rows for R1 and44 for combined. Attention and MLP projection centered-accumulation sufficient checks themselves pass all48 rows in each candidate, conditional on their stated upstream relations. No production guard was removed or enlarged.

The unchanged signed22 normalization and tied-head conditional bounds are reused only after function/parameter checks: [reused-static-check](results/reused-static-check.json). A signed22 input gives S+epsilon<=3,373,301,674,145,617 and a26-bit root. The tied-head Q24 logit bound is135,164,347,506. This does not supply the missing upstream residual contract. [MATHEMATICS.md](MATHEMATICS.md) distinguishes all assumptions and sample observations.

## Cost implications — estimates only

No new runtime Rescale is added. Q/K/V total target widths remain29/29/28; native elements and int64 static-array sizes are unchanged. Lower fractional precision alone is not a storage/PCS saving. With natural integer Score bound2^62, Softmax remainder width s decreases while Tail-low width62−s increases: total62 bits and the selected16-bit chunk count3+2 remain unchanged. The remainder-only positive difference is not a net saving.

| T | R1 Softmax joint bit slots saved | R1 attention-rescale bit slots saved | Combined Softmax joint bit slots saved | Combined attention-rescale bit slots saved |
|---|---|---|---|---|
| 16 | 0 | 36864 | 0 | 49152 |
| 64 | 0 | 147456 | 0 | 196608 |
| 512 | 0 | 1179648 | 0 | 1572864 |
| 1024 | 0 | 2359296 | 0 | 3145728 |

These are conditional binary-layout arithmetic totals across12 Blocks, not measured witnesses, PCS elements, memory, proof bytes or proof time. Chunk padding, endpoint bits and other auxiliaries must be priced by any future implementation.1024 remains a numerical-only case. Full accounting: [joint-slot-estimates.csv.gz](results/joint-slot-estimates.csv.gz).

## Recommendation and unfinished production questions

Keep R1R2R3 auto as the better **range-calibration research candidate** of these two: it meets the requested observed Port widths on all429 cases. Do not adopt it as a production configuration: static closure is incomplete and quality is worse than its fixed control on several metrics. R1 auto does not meet the dataset target because of the preserved5 counterexamples. No second calibration or configuration selection used held-out outcomes.

Future decisions need a separately specified input/range contract and a calibration-coverage/quality policy, plus resolution of the listed static and existing-guard conditions. Production support for independently precise Q/K/V Ports, formal bucket padding and any proof-cost benefit remain unimplemented/unverified here. The current study does not alter production defaults or recommend bypassing any guard.

## Reuse, compatibility and test scope

The shared `rotated.real_parameters` owns original-float fusion; .20.4 retains a
thin fixed-precision wrapper. `common/precision.py` owns generic research
calibration/range helpers; `common/block.py` and `numeric.softmax` derive
attention precisions from instances. No chain of historical importlib loaders
was added. No production Rust file, default, model identity, protocol or DAG was
changed. Architecture/workspace/development rules and physical directory mapping
were checked; the directory inventory and Research index are updated. No new
architecture rule required a Gist edit.

All24 fixed fused parameter sets exactly matched prior archived encodings.
Six full historical controls (16,500,1024 tokens ×R1/R1R2R3) reproduced every one
of50,257 final integer logits. All12 local research test entrypoints passed,
86 tests total; [test transcript](results/tests-final.txt). Tests include zero and
finite-extreme estimator inputs, asymmetric signed endpoints, frozen single
quantization, unsupported-range rejection, derived precision, signed half ties
and adjacent values, scaled Softmax equality, distinct Port bias alignment,
configuration mismatch rejection, and sufficient-bound checks.

This stage tests the actual Research calibration/inference entrypoints, not the
production Rust Model. No Rust Workspace/proof regression was run because no
production change or proof is in scope. Effective-length causal future zeros are
checked; compiled inactive rows/heads and bucket padding are **not** exercised by
this numerical runner. Sample success never certifies a static contract.

## Shared WTE and future publication

The same rotatedQ12 WTE array serves embedding and the tied head. The necessary
final dense affine from the prior shared-head design remains runtime work; it is
not hidden or treated as a free fusion. Head array hashes equal the .20.4 archive.
The intended future workflow is original float parameters → static fusion/rotation
→ calibration using only the designated24 calibration inputs → derived Port precision and
capacity checks → frozen semantic config/encoded-weight hashes → future model
publication. This study stops before publication or commitment.

## Execution, evidence and resource closure

Four one-thread numeric workers used CPUs0–3 under manager authorization; no PCS
or proof workload ran. Python3.11.6, NumPy2.4.6, Torch2.9.1+cpu and
Transformers5.24.1 match the archived numerical environment. Worker counts were
110/106/107/106, all exited0. Per-worker HWM KiB:
8,094,804 /8,145,828 /8,042,644 /8,043,828. Maximum7.77GiB is one worker's HWM,
not a simultaneous aggregate peak or production-model memory measurement.
Postanalysis source is `c4c7d27d197505831191e7d318fbf321bd301ee9`.

The shared environment lacked Matplotlib after successful inference/aggregation.
Plots were generated from completed CSVs in a separate local environment; no
inference rerun or shared-environment change occurred. The original failure and
recovery are in [ERRORS.md](ERRORS.md). Numerical and plotting package versions
are deliberately separate.

Internal evidence: `/data/zkie/zkie-step42205-evidence`; source checkout:
`/data/zkie/zkie-step42205-auto-precision`. The frozen evidence manifest covers2230
files /3,571,146,906 bytes; its SHA256 is
`3f988c7ee4b6fce16b7236082891227ec74f515640b4defeb0f60353d27cb144`.
All2230 files rehashed successfully. [Evidence summary](results/evidence-summary.json)
and [manifest verification](results/manifest-verification.json) retain the exact
pins/counts. Published14 compressed aggregate CSVs total6,150,766 bytes; their
compressed and decompressed hashes and byte lengths are in
[csv-manifest.json](results/csv-manifest.json). Raw parameters, full logits and
selected hidden tensors remain internal. Prior evidence was preserved.

No production contract, proof format, safety parameter or published model was
changed. No new proof, formal multi-layer implementation, compiled-bucket padding
verification or measured proof-cost benchmark was attempted. Existing human
Review items remain separate. This research does not authorize production adoption.

Manager confirmed **RELEASED** for `zkie-step42205-20261231` at
2026-12-31T21:48:26+08:00, with no task compute process remaining and remote
checkout clean. [Release record](results/resource-release.json). Final local
report/commit work does not retain or use the test machine. PR58 remains Draft,
unmerged, for Jimmy Review.
