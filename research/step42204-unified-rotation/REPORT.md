# Step 4.2.20.4 — Unified Orthogonal Rotation

Research completed; **not ready for production adaptation**. Standard rotations reduce all observed residual streams to signed21 Q12, but do not meet Q/K signed29 or V signed28. Static producer-to-consumer capacity closure remains incomplete. No production code, proof, model configuration or protocol was changed. No random-sign search or held-out refitting was performed.

## Source, data and execution

Base `727de8f59c93649543149fb1b3ae52a0dadc50cb`; frozen numerical source `d51b601d9113de90a2ea6f807f6743960531b3cd`; final aggregation/capacity/tests/head timing source `53070bfcdedc820debfb8423cf1f7606d8e75325`. This report/result commit is later and must not be substituted for either execution pin.

All 429 fixed unique sequences / 56,348 effective tokens were evaluated in four modes: 1,716 full integer inferences / 20,592 Blocks. Splits remain calibration24, old_holdout357, new_holdout48 (respectively3,666/38,786/13,896 tokens and24/258/48 distinct first IDs). The48 fresh first IDs are disjoint from prior inputs. Paired controls remain paired, not independent replications. Lengths include16/64/512/1024 and partial lengths;1024 is research only. The repeat12423 counterexample is `pair-01-repeat`, length64, old_holdout, retained in case metrics.

Checkpoint snapshot `607a30d783dfa663caf39e06633721c8d4cfcd7e`, weights SHA256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. Dataset SHA256 `e159a446968b0a71646e5112f26ff248ce890bd5e7bafc7c40c642cf583aadd1`; frozen config manifest `a48a7089c266f80f1d962fae4ffac32d69e3cb80c25786e0bfad5961f06f609b`. Table/config pins are in results/table-config-pins.json. All429 recomputed native FP32 and unrotated integer last-token logits exactly equal archived controls. Earlier R1 results using all-layer P Q15 were not reused as this last-layer P Q12 baseline.

Four independent one-thread numeric workers used CPUs0–3 under the manager lease (no PCS/proofs). Python3.11.6, NumPy2.4.6, Torch2.9.1+cpu, Transformers5.24.1. Each worker exited0; postprocessing completed. Per-worker HWM KiB:9,792,496 /9,746,080 /9,761,592 /9,803,720. Maximum9.35GiB is one worker, not simultaneous aggregate RSS or production model memory. Complete internal evidence: `/data/zkie/zkie-step42204-evidence`; isolated source: `/data/zkie/zkie-step42204-unified-rotation`. No raw weights/full traces are published.

## Mathematical and integer scope

[ANALYSIS.md](ANALYSIS.md) gives formulas and independent sufficient bounds. R1=Q3⊗H256 has first column normalized ones; u=xR1 and zeroing only u0 implements real centering. Denominator is768, not767. Residual retains u0. LN affine/inverse, R2 QK and R3 VO are composed with original FP32 parameters in float64 before one quantization. R2/R3 are head-local standard normalized H64; no head mixing. Attention/MLP outputs and biases return to R1. There are no25 runtime inverse rotations in candidate Block inference; analysis-only coordinate comparisons are not inference operations.

All residuals Q12; QKV Q24; probabilities Q15 for Blocks0–10 and Q12 for Block11; attention output Q51/Q48 rescaled before residual addition. Existing table values, half-offset conversion and normalization Floor remain explicit. Scheme A zero-channel candidate uses E=128849,T=464943848,d=isqrt(S+E)+1,B=floor(T/d),L=floor(zB/4096). This real reparameterization is **not** exact integer equivalence to old mean-floor/affine LayerNorm. Wide arithmetic and checked quantization reject overflow; no clipping/saturation/wrap is used.

Five fixed cases × three rotated modes passed float64 full-chain equivalence checks: max hidden3.815614491e-12, fused logits9.094947018e-13, shared logits3.979039320e-13 (rtol1e-10,atol1e-8). This is a toleranced numerical check, not a formal FP error bound; it covers15 checks, not all429 transformed float paths.

## Measured output quality

Last effective-token50257-vocabulary logits. Metrics are case-weighted; centered RMSE removes each case's common logit offset, not raw error. TV is vocabulary probability total variation. Top10 is intersection fraction. Max is the maximum coordinate error across cases. Full split/per-case/row statistics are in compressed CSVs; range quantiles are maximum-of-case quantiles, not pooled token quantiles.

### Shared WTE head versus native FP32, all429

| Mode | MAE | Signed mean | Centered RMSE | Probability TV | Top1 | Top10 overlap | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| unrotated | 0.72603796 | 0.23798242 | 0.02329400 | 0.00436423 | 422/429 | 0.98974359 | 23.83157575 |
| r1 | 0.66969847 | 0.20562644 | 0.03207620 | 0.00674115 | 423/429 | 0.98368298 | 17.63872439 |
| r1r2 | 0.65055225 | 0.21815082 | 0.03167393 | 0.00671389 | 423/429 | 0.98368298 | 17.23523569 |
| r1r2r3 | 0.64818933 | 0.09217918 | 0.03182892 | 0.00639001 | 419/429 | 0.98321678 | 19.54281098 |

Raw MAE decreases for the combined rotation, while centered error/TV and Top1 do not uniformly improve. These are distinct metrics; do not advertise overall accuracy improvement from MAE alone.

### Same candidates versus unrotated integer, all429

| Mode | MAE | Signed mean | Centered RMSE | Probability TV | Top1 | Top10 overlap | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| unrotated | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 429/429 | 1.00000000 | 0.00000000 |
| r1 | 0.49143118 | -0.03235598 | 0.03211108 | 0.00656554 | 420/429 | 0.98414918 | 16.78726560 |
| r1r2 | 0.45549379 | -0.01983160 | 0.03166109 | 0.00649646 | 420/429 | 0.98391608 | 16.80656236 |
| r1r2r3 | 0.39808789 | -0.14580324 | 0.03106700 | 0.00619151 | 418/429 | 0.98368298 | 10.40603864 |

### Fresh48 held-out inputs versus FP32

| Mode | MAE | Signed mean | Centered RMSE | Probability TV | Top1 | Top10 overlap | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| unrotated | 0.67545555 | 0.41541036 | 0.02407558 | 0.00281656 | 48/48 | 0.99583333 | 3.47118819 |
| r1 | 0.67999817 | 0.31428704 | 0.03605071 | 0.00537451 | 48/48 | 0.98541667 | 7.80902559 |
| r1r2 | 0.67307578 | 0.29736491 | 0.03535821 | 0.00526912 | 48/48 | 0.98541667 | 6.78832632 |
| r1r2r3 | 0.56323434 | 0.17337012 | 0.03395908 | 0.00527396 | 48/48 | 0.98750000 | 5.52087247 |

### Separately fused final head versus FP32, all429

| Mode | MAE | Signed mean | Centered RMSE | Probability TV | Top1 | Top10 overlap | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| unrotated | 0.72603796 | 0.23798242 | 0.02329400 | 0.00436423 | 422/429 | 0.98974359 | 23.83157575 |
| r1 | 0.66748775 | 0.20238334 | 0.02589709 | 0.00521312 | 424/429 | 0.98648019 | 17.61788738 |
| r1r2 | 0.64827287 | 0.21491658 | 0.02543600 | 0.00514604 | 423/429 | 0.98694639 | 17.21375155 |
| r1r2r3 | 0.64623813 | 0.08892893 | 0.02594037 | 0.00504330 | 423/429 | 0.98741259 | 19.54880756 |

### Direct fused-versus-shared head differences, all429

| Mode | MAE | Signed mean | Centered RMSE | Probability TV | Top1 | Top10 overlap | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| unrotated | 0.00000000 | 0.00000000 | 0.00000000 | 0.00000000 | 429/429 | 1.00000000 | 0.00000000 |
| r1 | 0.01468534 | 0.00324310 | 0.01760874 | 0.00390587 | 424/429 | 0.98438228 | 0.13691872 |
| r1r2 | 0.01468304 | 0.00323424 | 0.01760957 | 0.00390569 | 425/429 | 0.98461538 | 0.13715100 |
| r1r2r3 | 0.01468839 | 0.00325025 | 0.01761217 | 0.00390763 | 419/429 | 0.98601399 | 0.13650966 |

This direct comparison avoids subtracting MAEs computed against different references. The heads are real-equivalent but quantized arrays/rounding differ.

## Observed ranges and remaining failures

| Mode | Residual signed width | Q/K/V signed widths | Q/K/V violating cases | Distinct violating layer/head/channel identities |
|---|---:|---|---|---|
| unrotated |25|30/31/29|4/425/429|3/195/81|
| R1 |21|30/31/29|4/425/429|3/193/82|
| R1+R2 |21|30/31/29|9/426/429|2/152/82|
| R1+R2+R3 |21|30/31/30|9/427/429|2/151/58|

Targets are Q/K signed29, V signed28. Combined Q violations occur in Block4, K in2/3/4/6, V in9/10/11 (zero-based); full channel distributions are in channels.csv.gz. Standard orthogonal H preserves L2, not maximum magnitude: R3 actually increases V's observed required width. Maximum Q/K/V absolute integers for combined mode are292887220/779282503/310363090. Maximum residual magnitude is757732 versus12582557 unrotated. R1/R1+R2 maximum is759165.

Observed Score needs at most61 signed bits (maxabs about9.88e17), attention projection57 bits rotated versus61 unrotated, MLP projection34 versus39. All modes pass collected sample Score-bound/C-interval/nonpositive-Delta/zero-index masked-sentinel/future-mask/normalization-tolerance checks. Minimum observed B is35. Passing sample Score checks does not imply valid Q/K contracts. Causal active-region checks do not cover compiled inactive padded rows or padded heads.

## Static capacity (separate from observations)

Actual encoded weights and independent normalization energy bounds drive qkv-static.csv.gz and producer-static.csv.gz. For signed21/22/23/24/25 zero-channel inputs, S+E upper bounds are843325418633041 /3373301674145617 /13493206696195921 /53972826784397137 /215891307137202001, with root bits25/26/27/28/29 and radicand bits50/52/54/56/58. These conditional bounds, adjacent squares and positive B are centered-field safe. The input bounds must themselves follow from authenticated producers; sample signed21 is not that implication.

For each rotated mode,48 layer/bucket rows (12×16/64/512/1024) show these failed **sufficient** checks: Q/K/V target bounds48 each; natural Score bound48; attention projection centered sum4; existing rescale quotient_bits+shift guard48; LN1/LN2 next radicand40/44; positive-B producer implication44/44; next signed21/22 producer bounds48 each. MLP centered-sum sufficient failures0. These failures mean the conservative argument does not close; they are not all constructed overflowing inputs. Q/K/V sample violations above are actual counterexamples to their target widths. Existing wide Delta representation is not replaced by a single-field assertion; diagnostic beyond-center values are not automatically invalid wide representations.

No production `input_bits`, sqrt configuration, QKV range or quotient guard was changed. Capacity closure therefore remains an explicit blocker for formal adoption. Original unrotated static limitations remain those recorded in .20.2/.20.3, not silently re-certified here.

## Physical WTE sharing and measured cost

Shared Er=quantize(WTE R1) is the same physical Q12 array for embedding/head. Final L requires dense A=R1^T diag(gamma) R1 and beta R1 before Er^T; omitting it is incorrect. This necessary final affine is runtime work, not a hidden zero-cost fusion. Shared weight bytes308,779,008; extra affine/bias4,724,736. A separate fused head adds309,181,064 bytes; shared option saves304,456,328 encoded static bytes. Both heads reside in this experiment, so this is not a measured RSS saving.

105 single-thread saved-state timing samples (5cases×3modes×7 repeats,15 warmups) reproduce saved outputs exactly. Median fused head103.048332ms; shared total104.184204ms, including affine1.230741ms and vocab102.974086ms. Nested times are not added twice. This is a last-token numeric microbenchmark, not full-model or proof performance. Extra589824 affine products are about1.53% of38597376 vocab products. Conditional static head affine numerator1084101929, Q12 affine270457, Q24 logits135164347506 are centered-safe under the stated normalizer energy premise.

A shared head saves substantial static storage but adds quantization error and runtime work; fused head improves centered/TV metrics here but loses physical weight sharing. Neither resolves QKV/producer capacity failures. Future binary Range slot savings are only theoretical:21/22/25-bit16-bit Chunk layouts all still use two chunks (top5/6/9bits). Do not equate binary slot savings to actual PCS savings. No proof/witness-cost experiment was run.

## Validation, organization and limits

Final77 research tests pass (7+8+22+8+13+9+10), including historical entrypoints, mean-axis/head algebra, signed ties/wide arithmetic, invalid quantization/config rejection, export hashes, static energy and shared-head identity. See results/tests-remote.log. Initial75 local tests are retained separately, not counted again. Research entrypoints prepare.py/run.py/analyze.py/capacity.py and saved-state head_benchmark.py were actually executed; commands and pins are in [REPRODUCE.md](REPRODUCE.md).

Common loading/quantization/numeric Block composition, orthogonal transforms, metrics, frozen datasets and ranges now live in research/common; historical wrappers retain callable entrypoints and source-pinned conclusions. No production Rust changed. Stage descriptions formerly in workspace.md are preserved in ARCHIVE-NOTES.md and indexed from research/README.md; formal docs retain directory responsibilities. Physical directory list is updated. Gist v1.6 revision ceb8faa8eecbc0fbde793c76d349c18a414be54a was checked; no normative change or Gist edit was necessary.

Not tested: proofs/production Model entrypoint, Rust Workspace/Release, compiled inactive Padding, formal multi-layer adaptation, proof cost or security review. Full integer controls match archived logits; intermediate candidate comparisons use this run's recomputed unrotated states rather than claiming every historical hidden array was independently archived/replayed. Standard H only; no random-H candidate. Evidence and unresolved contracts are preserved for Jimmy Review; PR remains Draft and unmerged.

[Closure and lease record](CLOSURE.md). [Public checksum manifest](results/SHA256SUMS). Raw tensors/weights stay internal; public files are aggregate statistics and provenance only.
