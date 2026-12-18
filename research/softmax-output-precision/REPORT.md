# Softmax output precision and downstream error

This is a Step 3 numerical study, not a proof or complete Model acceptance. The original GPT-2 FP32 model and native inference were not modified. Scores X, native Softmax probability P and V are retained from the same original CPU eager forward. C and the Exp internals are reconstructed offline in float64, not captured from the native fused kernel. `P` remains the original reference, and the same-forward native FP32 V is promoted to float64 without quantization for the controlled `(candidate-P) @ V` calculation. This is not a measurement of native FP32 matmul rounding or end-to-end model quality.

## Coverage and experiment

We reuse the four long sequences already studied previously: two independently seeded random-token cases at each of 512 and 1024. For each we use layers 0/1, all 12 heads, all causal-valid elements, and separate boolean masks. These same sequences have already been examined in the preceding study, so this is a targeted repeated-data analysis, not a fresh independent validation or representative natural-language corpus. At lengths 512 and 1024 there are respectively 6,303,744 and 25,190,400 valid probabilities over both sequences and layers. The retained native capture manifest and individual files are hash-pinned in `results/native-input.sha256`.

X and C have 27 fractional bits; EXP input is 18 or 20 bits. EXP output and final output each independently take all 12 values 12,14,16,18,20,21,22,23,24,25,26,27. The explicit grid therefore contains **288**, not 242, distinct joint configurations. Each 27/27 baseline is included. For each case/layer/head/config, the script computes Xq, C=offline logsumexp(Xq), Cq, RNE grid z, EXP-output RNE and final RNE. The direct comparison rounds the same float64 grid Exp once at the final scale; the two-stage path rounds first at EXP-output scale then final scale. Comparing each against the unmodified FP32 probability separates native-reference error from the isolated rescaling comparison. `double_count` in the data means *any* difference between those two paths: when EXP-output bits are lower than final bits this includes the loss from the coarser first representation. For genuine higher-to-lower double-rounding examples, filter `exp_bits > hint_bits`.

No valid term is discarded. A native-zero term is counted independently from masked positions; EXP-output zero, newly zero EXP output, final-output zero and newly zero final output are distinct counts. Lost mass is the sum of the original native probabilities for newly zeroed valid entries. The stored per-head summaries include absolute error histogram, max and mean components, native-scale output match, zero counts/mass, row L1 and row-sum maximum/mean components, Attention×V maximum/mean components, EXP-vs-grid-FP64 and final rescaling residuals, direct-vs-two-stage differences and worst element coordinates. For histogram bin 0 count is exact zero; remaining bins cover floor(log2(abs_error)) from -52 to 1, with underflow and overflow clamped to the first and last bins. `summary.csv` is per length/layer/head/config aggregated over the two cases; `summary.json.gz` also retains histograms and worst examples; the full per-case/head/config records stay outside Git with SHA-256 manifests. The prior all-24 and all-27 comparisons remain in the previous study report.

## Results and conditional choices

The following 1024-token results aggregate both layers and all heads. Mean probability error is weighted over valid terms; other error columns are maxima over all relevant elements/rows. Lost mass is the cumulative original probability mass divided by the number of evaluated head-rows, not the fraction of entries. Outputs are EXP-output/final-Hint bits, and target-scale match rounds the native FP32 Hint directly to that target. There were no original native probability zeros in these valid positions; masked terms are excluded.

| EXP input | EXP / Hint | mean / max probability error | max row L1 | max row-sum deviation | max same-V delta | target-scale match | newly-zero valid fraction | lost native mass / row |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|18|20 / 20|2.00e-7 / 2.44e-6|2.64e-4|7.63e-5|1.43e-4|99.813%|21.268%|5.75e-6|
|18|22 / 22|5.15e-8 / 2.15e-6|6.42e-5|1.67e-5|2.67e-5|99.347%|17.815%|9.69e-7|
|18|24 / 24|1.38e-8 / 2.03e-6|1.72e-5|5.30e-6|6.65e-6|97.713%|15.510%|1.76e-7|
|18|27 / 27|3.08e-9 / 2.04e-6|3.84e-6|2.12e-6|3.78e-6|88.414%|13.199%|1.42e-8|
|20|24 / 24|1.31e-8 / 6.56e-7|1.61e-5|4.11e-6|6.58e-6|99.327%|15.510%|1.76e-7|
|20|27 / 27|1.92e-9 / 6.63e-7|2.56e-6|6.85e-7|1.56e-6|95.745%|13.199%|1.42e-8|

At input 18 / EXP 24 / Hint 20, two-stage and direct-target rounding differ in 646,801 of 25,190,400 valid 1024-sample elements. With EXP fixed at 27 and Hint at 24 they differ in 1,355,979 elements. These are observed comparison counts, not proof-acceptable witness freedom. In the complete four-case sweep, configurations with EXP precision greater than final precision exhibit 196,224,219 such comparisons across the overlapping configurations; this is not a count of distinct data elements. When the first scale is coarser, the direct-target difference additionally measures that coarser first representation.

The 20-to-24 synchronous sweep roughly halves mean probability error for each extra bit on this data. At input 18 the 1024 maximum row L1 drops from 2.64e-4 at 20/20 to 1.72e-5 at 24/24, while maximum probability error stays around 2e-6: here the input-grid/native-reference discrepancy limits that maximum. Input 20 reduces the observed maximum near 24/24 to 6.56e-7, but at a larger LUT. Raising output beyond 24 continues to reduce mean and row-L1 errors, so 24 is not a proved mathematical turning point. Match rate falls with increasing target precision even as real error falls; it must not select the minimum precision.

Conditional numerical candidates, pending an application budget and actual proof constraints, are 18/24/24 (smaller table, observed max row L1 1.72e-5), 18/22/22 (observed 6.42e-5), and 18/20/20 (observed 2.64e-4), with X/C=27. A stricter elementwise maximum may motivate input 20 and 24/24, or preserving 27/27 if the larger table is acceptable. These are sample-based tradeoffs, not production configurations, a certified global minimum, or a uniquely valid witness. Plots: [mean error](results/mean-error.svg), [row L1](results/row-l1.svg), [lost mass](results/lost-mass.svg), and [joint 20–24 matrix](results/joint-heatmap.svg). All 512 results and every asymmetric point are in the complete summaries.

## Table domains, rescaling and measured cost

Let `k=RNE(2^a (Xq-Cq))` and the EXP output use b bits. Since EXP is positive, the RNE integer output is zero on the grid exactly when `k <= floor(-2^a*(b+1)*ln(2))`, including the exact half-to-even zero tie. The floor is computed with rational lower/upper bounds on ln(2) and required to agree; decimal approximations are never used to decide the branch. This threshold applies to the grid point, not directly to the pre-grid real z. Under the conditional relation C>=max(Xq) before 27-bit RNE, `k <= floor(2^(a-28)+1/2)`, equal to zero for a=18 or 20. The numerical implementation checks `k>upper` and records/fails; `k<=cutoff` takes the explicit zero branch, and only the bounded interior is numerically evaluated. The separate full-grid float64 Exp reference is used solely for comparison, never as a table-outside fallback. The proof would still have to constrain the signed lower range and establish/bind C, k, rounding and table contents.

All 24 input/output-scale pairs pass floor, adjacent cutoff, upper-neighbor and RNE tests. Every evaluated valid term agrees with the separate non-truncated numerical grid reference at the same EXP scale; zero upper-domain failures were recorded. This does not certify NumPy Exp as correctly rounded real Exp, certify native FP32 kernel error, or establish these relations in a field proof. Six representative tables were actually built, and their files, random samples and SHA-256 were checked. `results/table-results.json` contains every mathematical table size, theoretical bit-packed bytes (b+1 bits per output to encode 1), uint32/uint64 array size, 8-byte field-column size and power-of-two field padding estimate; these are representation estimates, not measured proof costs.

| input bits | EXP bits | entries | actual uint32 array bytes | build seconds | 1M random lookup seconds |
|---:|---:|---:|---:|---:|---:|
|18|20|3,815,792|15,263,168|0.041|0.0103|
|18|22|4,179,201|16,716,804|0.045|0.0095|
|18|24|4,542,610|18,170,440|0.051|0.0100|
|20|20|15,263,168|61,052,672|0.175|0.0135|
|20|22|16,716,803|66,867,212|0.200|0.0133|
|20|24|18,170,438|72,681,752|0.199|0.0134|

Timing is single-thread NumPy on x86_64 Xeon 6982P-C; builds include filling and flushing a memory-mapped `.npy` array but exclude hashing, capture, commitments and proof. Lookup is one million random warm mmap reads; two separate sweep jobs ran concurrently, so these are illustrative microbenchmarks, not uncontended or proof benchmarks. The file header is additional to the array bytes. For input 18 at EXP 24, bit-packed payload is estimated at 14,195,657 bytes, whereas one 8-byte field column is 36,340,880 bytes and padding that single column to the next power of two gives 67,108,864 bytes. A real protocol may require further columns, commitments or padding; no such proof expansion was measured.

## Goldilocks, interval freedom and unresolved conditions

Goldilocks has prime `p=2^64-2^32+1`. A signed integer interpreted without wrap must remain in `[-(p-1)/2,(p-1)/2]`, with its encoding and range actually constrained. The earlier retained samples observed at most |X|≈59.69, |Cq|≈59.70, |z|≈103.12 and |V|≈5.11; observations do not enforce bounds. For example, if a future relation enforces |Xq|,|Cq|<=128 at scale 2^27, the subtraction magnitude is <=2^35. EXP grid rescaling, quotient/remainder and each later rounding must also be range-checked; EXP integer output is between 0 and 2^b under a verified nonpositive grid and table.

If a separately bound V encoding has 24 fraction bits and |V|<=8, an individual V integer is bounded by 2^27. Without an enforced row-sum bound, the crude 1024-term product bound is 2^(b+27+10), which exceeds the centered field range for b=27. If final output integers at h fraction bits are nonnegative and have an enforced sum at most 2^(h+1), the absolute accumulator is instead at most 2^(h+28), at most 2^55 for h<=27, and each partial sum is bounded by the same absolute-sum argument. This is conditional: V encoding/binding, its quantization error, the nonnegativity and row-sum constraints, integer scaling and no-wrap conditions are not implemented by this study. The reported same-V experiment did not quantize V.

No certified per-element bound relates this native Softmax kernel to the offline reconstructed Exp, so no sample maximum is promoted to a proof bound and no admissible-integer count or uniqueness rate is claimed. Conditionally, with fixed C, independent integer ranges [L_i,U_i] and an independently enforced integer sum in [Smin,Smax], coordinate i must lie in the intersection of [L_i,U_i] and [Smin-sum_{j!=i}U_j, Smax-sum_{j!=i}L_j]. For independent contiguous integer boxes and only that sum constraint, the projection is exact; additional coupling can make it only an outer projection. Variable C or other coupled relations do not permit treating these per-coordinate intersections as the full joint feasible set. Establishing certified native-kernel bounds, C binding, table rounding and complete coupled relations remains open.

## Reproduction

Run only on the designated test host with a coordinator grant. Use the preceding study native long capture and old long numerical results as inputs; all OUT paths below must be newly created. The capture is unchanged and is not regenerated here. Use the same pinned environment described in the previous study. Four sweep commands can run concurrently only within the approved resource budget; each uses one BLAS thread.

```sh
for name in random_0_512 random_1_512 random_0_1024 random_1_1024; do
  python -B sweep.py --capture "$CAPTURE" --case "$name" --out "$OUT/$name"
done
python -B tables.py "$OUT/tables"
python -B verify.py "$PRIOR_LONG_RESULTS" "$OUT/tables" "$OUT/random_0_512" "$OUT/random_1_512" "$OUT/random_0_1024" "$OUT/random_1_1024"
python -B summarize.py --out "$OUT/summary" "$OUT/random_0_512" "$OUT/random_1_512" "$OUT/random_0_1024" "$OUT/random_1_1024"
python -B render.py "$OUT/summary" "$OUT/figures"
```

The verification run checked 27,648 unique case/layer/head/config records, all causal-valid counts and histogram denominators; 192 27/27 baseline records matched the preceding study, six materialized table hashes and 10,002 deterministic sample positions each matched the numerical reference, and no upper or cutoff-reference failures occurred. RNE tie and double-rounding counterexamples passed; one complete 512-token sweep replay reproduced the original records byte for byte. Full per-case and table artifacts are retained outside Git; `results/*.sha256` gives relative-file manifests. No private task links or model weights are included here.
