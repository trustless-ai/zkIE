# Mixed-precision Softmax and bounded Exp lookup

Numerical Step 3 research only. The GPT-2 FP32 model is unchanged. Captured scores, native Softmax probabilities, and V originate from the same original CPU eager forward. C, all fixed-point operations and the attention comparison are offline reconstructions; the native fused Exp and C are not captured. No cryptographic proof, complete Model acceptance, deployment decision or native FP32 bit equality is claimed.

## Data and selection

The calibration is the existing 75-case calibration split; the previously held-out 75-case split remains a separately generated validation set, but its earlier study has already been examined. A genuinely new random-token validation capture uses seed 192837465 with two sequences each at 512 and 1024, same model snapshot and weights, both layers and all 12 heads. Whole-token sequences across the three used splits are pairwise disjoint. These are four random sequences, not natural-language coverage or evidence for other models, inference kernels, sequence lengths or inputs. Each length 512/1024 covers 6,303,744/25,190,400 causal-valid values across both layers and two sequences; mask positions remain separate. Raw tensors and per-file hashes are retained outside Git.

Before new validation was examined, 27 jointly evaluated configurations were fixed in PLAN.md: both uniform baselines, seven EXP input grids with remaining stages at 27, and 18 additional combinations. The chosen three minimize reduced table size subject to aggregate calibration absolute-error sum at most 2x, 10x, or 100x the all-27 baseline and no lookup upper or reference mismatch failures. These are relative research selection thresholds, not application error budgets. Selection is frozen in results/frozen-selection.json; all candidates remain in the summaries. The selected tuples below are ordered (X,C,EXP input,EXP output,final output).

## Independent validation

The probability reference is the original FP32 Hint. Match compares the output against that Hint separately rounded at the same final scale; rates across distinct output scales are not directly comparable. Row errors use all causal-valid terms; attention is offline float64 `(candidate - native) @ same_forward_V`, not a native matmul or full-model error. Each table entry is evaluated on the quantized grid; no normalization is added. Per-head quantile values, worst locations, matched counts, means and maxima for all 27 configurations by length/layer are retained; head P99.99 maxima are not global pooled quantiles. See the CSV manifests for complete case/head records.

| Validation | config | max across layers: mean probability error | max absolute probability error | max row L1 | max row-sum deviation | max Attention×V absolute delta |
|---|---|---:|---:|---:|---:|---:|
| prior up to 256 | `24-24-24-24-24` | 1.49e-08 | 2.98e-07 | 4.18e-06 | 1.07e-06 | 2.4e-06 |
| prior up to 256 | `27-27-27-27-27` | 2.12e-09 | 2.61e-07 | 7.01e-07 | 1.42e-07 | 4.86e-07 |
| prior up to 256 | `27-27-20-27-27` | 4.03e-09 | 7e-07 | 1.08e-06 | 5.51e-07 | 1.22e-06 |
| prior up to 256 | `27-27-18-27-27` | 1.22e-08 | 2.09e-06 | 2.46e-06 | 1.96e-06 | 4.83e-06 |
| prior up to 256 | `27-27-14-27-27` | 1.83e-07 | 3.06e-05 | 3.09e-05 | 3.05e-05 | 7.51e-05 |
| 512 | `24-24-24-24-24` | 1.42e-08 | 2.38e-07 | 8.3e-06 | 2.15e-06 | 3.02e-06 |
| 512 | `27-27-27-27-27` | 1.85e-09 | 2.46e-07 | 1.19e-06 | 1.94e-07 | 4.33e-07 |
| 512 | `27-27-20-27-27` | 2.35e-09 | 6.48e-07 | 1.53e-06 | 6.03e-07 | 8.27e-07 |
| 512 | `27-27-18-27-27` | 4.76e-09 | 2.04e-06 | 2.87e-06 | 1.97e-06 | 3.13e-06 |
| 512 | `27-27-14-27-27` | 5.98e-08 | 3.05e-05 | 3.12e-05 | 3.05e-05 | 4.54e-05 |
| 1024 | `24-24-24-24-24` | 1.38e-08 | 2.98e-07 | 1.61e-05 | 3.87e-06 | 6.57e-06 |
| 1024 | `27-27-27-27-27` | 1.77e-09 | 2.46e-07 | 2.1e-06 | 4.54e-07 | 6.08e-07 |
| 1024 | `27-27-20-27-27` | 2e-09 | 6.63e-07 | 2.56e-06 | 6.85e-07 | 1.56e-06 |
| 1024 | `27-27-18-27-27` | 3.14e-09 | 2.04e-06 | 3.84e-06 | 2.12e-06 | 3.78e-06 |
| 1024 | `27-27-14-27-27` | 3.05e-08 | 3.05e-05 | 3.23e-05 | 3.06e-05 | 5.85e-05 |

For the 18-bit candidate, the X=27-bit input lossless coverage on the earlier validation set is 99.511%/99.365% for layers 0/1; at length 512 it is 99.227%/99.280%, and at 1024 it is 98.914%/98.989%. Quantized-output match rates at 512 are 81.244%/76.796%, and at 1024 are 89.797%/87.032%. Exact coverage and matches for every configuration, layer and length are in the summaries. High/ balanced/low-cost research candidates are 20/18/14 EXP-input bits respectively with all other stages 27 bits. The high candidate is much smaller than all-27 but its worst error can be larger; the low-cost candidate has materially larger long-tail errors. 18 bits is an efficiency candidate, not an approved accuracy target. The two new length-1024 samples put its maximum row L1 at 3.84e-6 and 3.82e-6 for layers 0 and 1. Consult the full distributions and choose only after an application specifies error limits. [Mean-error curve](results/mean.svg), [row-L1 curve](results/row_l1_max.svg), [table-cost curve](results/table-cost.svg).

## Exact cutoff and rescaling

Let the independently rounded score and common parameter be Xq and Cq. Let z=Xq-Cq, k=RNE(2^a z), and t=k/2^a. With Exp output fraction bits b, the real Exp rounds to integer zero exactly when t <= -(b+1) ln(2), including the half-even zero tie. A rational lower/upper enclosure for ln(2) uses 2*sum_{j=0}^{n-1} 1/((2j+1)3^(2j+1)) and bounds the remaining positive tail by 2/((2n+1)3^(2n+1)) * 9/8. Both rational endpoints give the same floor, so k0=floor(-2^a (b+1)ln(2)) is certified without using the displayed decimal approximation. The zero branch accepts k<=k0 and returns integer zero. At the raw z midpoint (k0+1/2)/2^a, inclusion holds exactly when k0 is even; otherwise the tie maps to k0+1. In particular, the grid cutoff must not be confused with a cutoff applied directly to unrounded z.

For ideal C=logsumexp(Xq), C>=max(Xq). With C rounded to c bits, z<=2^(-c-1). A conservative inclusive grid upper bound is floor(2^(a-c-1)+1/2); nearest-even can make this bound loose. This requires the stated C relation and RNE; it is not an independently enforced circuit relation. We explicitly reject k above this upper bound. The finite materialized table covers k0+1 through upper, and the zero branch covers k<=k0. A future field relation must range-constrain signed k on the zero branch, enforce the C and rescaling conditions, bind the lookup, and reject all other cases. No unbounded table-outside fallback is used in the implementation under test; the untruncated Exp evaluation is a separate comparison reference only.

For ideal real arithmetic, RNE produces |Xq-X|<=2^(-bx-1), |Cq-C(Xq)|<=2^(-bc-1), and |t-z|<=2^(-a-1). Since logsumexp is 1-Lipschitz in the infinity norm, relative to X-C(X), |t-(X-C(X))| <= 2^(-bx) + 2^(-bc-1) + 2^(-a-1). Exp-output and final-output RNE add at most half their respective grid steps; propagation through Exp also requires a bound on its derivative over the interval. These are conditional analytic bounds, not the measured combined error or a native-kernel bound; the C/log/Exp calculations here are float64 and may themselves round. Measured individual stage residual maxima on new long samples are recorded in results/rescale-long.json, and the joint outputs above directly measure the combined effect.

For all 35 bit/grid pairs in table-results.json the rational floor, neighboring zero/nonzero grid points, upper endpoint and out-of-range upper neighbor were checked. Exact rational midpoint tie checks, negative lower neighbors, and all three previously recorded outliers were checked for all three selected candidates; each old outlier used the zero branch and agreed with the untruncated reference. The selected 14/18/20-bit tables were physically materialized and then independently used to recalculate every valid held-out output. Against separately run full-grid numerical reference, 5,400 previous-heldout and 288 long-data case/head/config records agree in every recorded field, with zero reference mismatches and zero upper failures. This is elementwise equality for these samples, not a proof for all inputs. Both table generation and reference use NumPy float64 Exp; correctness of every table entry as a correctly-rounded real Exp has not been certified.

## Cost and resource scope

All timings are single-thread CPU, with 8-byte integer entries, NumPy array construction and indexing respectively; file write, model capture, table commitment, proof and verification are excluded. The test host is x86_64 Intel Xeon 6982P-C. One million random in-table queries per table were measured. Results are microbenchmarks, not prover benchmarks.

| EXP input bits | entries | bytes | build seconds | 1M lookup seconds |
|---:|---:|---:|---:|---:|
| 12 | 79496 | 635968 | 0.0015 | 0.0031 |
| 14 | 317983 | 2543864 | 0.0046 | 0.0046 |
| 16 | 1271931 | 10175448 | 0.0111 | 0.0041 |
| 18 | 5087723 | 40701784 | 0.0422 | 0.0056 |
| 20 | 20350890 | 162807120 | 0.1894 | 0.0111 |

For EXP output 27 and each common input scale, the mathematically reduced domain has approximately 19.41*2^a entries versus approximately 59*2^a for the former [-58,1] uniform domain: about 67.1% fewer. The old interval is a historical experimental comparator, not a universal bound. All-24/27 and other larger domains are counts/8-byte-size estimates only; no table commitment or cryptographic lookup cost was measured.

## Goldilocks and limitations

The Goldilocks prime is 2^64-2^32+1, with centered signed magnitude limit (p-1)/2. The largest long-sample observations at 512/1024 are respectively |X|=46.53/59.69, |Cq|=33.74/59.70, |z|=75.74/103.12 and |V|=5.111/5.091; these are observations, not enforced bounds. X/C need signed-range checks and exact integer rescaling before subtraction; the relation must enforce the cutoff comparison and row length. Example conditional engineering bounds: if |Xq| and |Cq| <= 128, scales <=30 bits, signed subtraction fits in 2*128*2^30 < (p-1)/2; inputs, all rescaling intermediates, rounding remainders and sign must still be constrained. If additionally V is separately bound to a signed 24-fraction-bit encoding with |V|<=8, each encoded V has magnitude <=2^27, and nonnegative output weights with enforced integer sum S <= 2^28 imply |sum_i Y_i V_i| <= S*2^27 <=2^55, within the centered field range. The sample comparison instead uses the original FP32 V in float64: that hypothetical V quantization and its error are not implemented. Without the nonnegativity, row-sum, V-binding and signed-range constraints the bound cannot be assumed. Deriving/validating those constraints and real Exp table rounding remains future work.

## Reproduce

Run on an authorized test host with isolated paths and a coordinator grant; use the pinned GPT-2 snapshot from the previous study and the prior preserved captures. `capture_long.py` checks the model and weight hashes and writes an independent output directory. Commands below use environment variables for task-owned directories, and every `--out` directory must not exist.

```sh
python -B capture_long.py --snapshot "$SNAPSHOT" --output "$LONG_CAPTURE" --repeats 2
python -B study.py --root "$CAL_CAPTURE" --split calibration --out "$CAL_RESULTS"
python -B summarize.py "$CAL_RESULTS" freeze
python -B checks.py "$TABLES"
python -B study.py --root "$VALID_CAPTURE" --split validation --out "$VALID_RESULTS"
python -B study.py --root "$LONG_CAPTURE" --split validation --out "$LONG_RESULTS"
python -B study.py --root "$VALID_CAPTURE" --split validation --out "$REAL_VALID" --chosen "$CAL_RESULTS/frozen-selection.json" --tables "$TABLES"
python -B study.py --root "$LONG_CAPTURE" --split validation --out "$REAL_LONG" --chosen "$CAL_RESULTS/frozen-selection.json" --tables "$TABLES"
python -B edge_cases.py "$VALID_CAPTURE" "$TABLES" "$CAL_RESULTS/frozen-selection.json" "$EDGE_RESULTS"
python -B verify.py "$REAL_VALID" "$REAL_LONG" "$LONG_RESULTS" "$CAL_RESULTS" "$VALID_RESULTS" "$LONG_CAPTURE" "$CAL_CAPTURE" "$VALID_CAPTURE"
python -B rescale.py "$LONG_CAPTURE" "$RESCALE_RESULTS"
python -B summarize.py "$VALID_RESULTS"
python -B summarize.py "$LONG_RESULTS"
```

The `results/*.sha256` files list each preserved long capture, physical table and full result directory by relative name. Check with `sha256sum -c` from the matching directory. Existing calibration and validation manifests have SHA-256 `2df76afb10177ba5afcd4e7ed82d2cbd6824057f3979d71b8a4faad417922b1c` and `3cbafded9791b2b1f4aa7a1b37601565c6c37cf172f2723456cde854b6a849cd` respectively; their prior per-file manifests remain available. Dataset locations are supplied separately to the coordinator.

Status: numerical checkpoint for review. No Step 4 work, native inference changes or cryptographic implementation was made.
