# Softmax adjacent-grid feasibility: ideal bounds and native observations

This is Phase I numerical and mathematical research, not a production proof or complete Model acceptance. The native FP32 model and its same-forward X/P/V Hint are unchanged. No EXP lookup, common-parameter quantization, correction or compensation is used here. With input fraction bits t and output bits b, A denotes original native P rounded once by RNE at b, B denotes ideal Softmax of RNE(X,t) rounded at b, and C denotes ideal Softmax of original X rounded at b. The numerical B/C implementation uses stable NumPy longdouble arithmetic: it is a higher-precision reconstruction, not a directed-rounding certificate or a native internal capture. Every valid entry is retained; mask is fixed, bound separately, and excluded from integer inputs. Non-finite valid inputs and an all-masked row are outside the defined domain and must be rejected; a one-element valid row is exactly 1.

## Ideal real upper limit

Let input rounding error satisfy `||x-xq||∞ <= ε = 2^(-t-1)`. For a fixed nonempty finite valid row and coordinate i, the log-odds of its Softmax probability can change by at most `2ε`: each competing logit difference changes by at most `2ε`, and log-sum-exp is monotone. Since the maximum change in a logistic value under a log-odds shift of magnitude `2ε` is `tanh(ε/2)`, we obtain the strict uniform bound

`|softmax_i(x) - softmax_i(xq)| <= tanh(ε/2) < ε/2 = 2^(-t-2)`.

The one-valid-item case has zero error. The same conclusion follows from integrating the Jacobian row absolute sum `2p_i(1-p_i) <= 1/2`; strictness at the endpoint needs more than writing a non-strict Lipschitz bound. RNE values separated by strictly less than one output grid spacing `h=2^-b` cannot differ by two integers. Therefore **b<=t+2 is sufficient, including b=t+2**, for ideal real Softmax and finite valid logits. Equality cannot be replaced by `<=h`: rounding `0.5h` and `1.5h` with half-even gives 0 and 2h, respectively. This handles both signs and tie parity; an arbitrary, nonempty fixed mask must be identical and bound on both sides.

The bound is optimal over the unrestricted finite input domain. For any t>=0, choose two logits `(x,-x)` with `x=7*2^(-t-4)`; both RNE to zero at t, and the quantized-input Softmax coordinate is exactly 1/2. At b=t+3, `sigmoid(2x)-1/2 = tanh(x)/2 >= x/2-x^3/6 > (3/2)*2^(-b)`. Thus its b-bit RNE differs from the center by at least two integers. The rational inequalities and input rounding are checked for t=0,4,8,16,27; the inequality and construction extend to all t>=0. Any finer output grid likewise has a counterexample. Restricted input domains could admit other results, but no such restriction has been assumed. For t=27 the ideal universal upper endpoint is **b=29**.

An original FP32 native Hint does not inherit this result. If an independently certified uniform native error `η >= |P_native-softmax(X)|` exists, then `|P_native-softmax(Xq)| <= η+tanh(ε/2)`; a strict bound below h is a sufficient adjacent-rounding condition. No such native-kernel certificate is available here. Measured residuals are observations, not η.

## Three paths and held-out evidence

We reused four prior random-token cases: two each at 512 and 1024. A new capture uses seed 778899331 and one new case at each length; whole token sequences are disjoint from the previous four. All run GPT-2 124M original pinned weights and CPU eager FP32, layers 0/1, all 12 heads, causal-valid entries only. This is six random sequences, not a representative corpus. The scan was fixed before new capture: t=27 and b=12..32. It records 3,024 case/layer/head/bit rows; per-head counts of same, +1, -1, outside ±1, maximum jump and whole-row pass are in `results/heads.csv`, with split/layer/length aggregates in `results/aggregate.json`. Original inputs and output/V captures are retained separately with manifests. Failure examples for A−B, B−C and A−C retain original input, quantized input, native probability, reconstructed values and integer outputs; each case/head/bit/kind stores up to the first 16, with exact counts in the records. The retained full capture allows all failures to be reconstructed.

| Dataset / length | b | valid terms | A−B outside ±1 | maximum A−B jump | B−C outside ±1 | A−C outside ±1 | complete rows passing A−B |
|---|---:|---:|---:|---:|---:|---:|---:|
| new / 512 | 22 | 3,151,872 | 0 | 1 | 0 | 0 | 12,288 / 12,288 |
| new / 512 | 23 | 3,151,872 | 76 | 2 | 0 | 76 | 12,212 / 12,288 |
| new / 512 | 24 | 3,151,872 | 514 | 4 | 0 | 514 | 11,774 / 12,288 |
| new / 512 | 29 | 3,151,872 | 25,467 | 124 | 0 | 25,470 | 3,923 / 12,288 |
| new / 1024 | 22 | 12,595,200 | 0 | 1 | 0 | 0 | 24,576 / 24,576 |
| new / 1024 | 23 | 12,595,200 | 151 | 3 | 0 | 151 | 24,425 / 24,576 |
| new / 1024 | 24 | 12,595,200 | 1,075 | 4 | 0 | 1,075 | 23,501 / 24,576 |
| new / 1024 | 29 | 12,595,200 | 42,810 | 136 | 0 | 42,815 | 9,105 / 24,576 |
| new / 1024 | 32 | 12,595,200 | 731,392 | 1,091 | 47 | 731,359 | 166 / 24,576 |

For these held-out cases every b=12..22 has zero observed A−B outside ±1; b=23 already has failures. Previous cases also show no failures at b<=22 and failures at b=23. At b=29 the measured ideal B−C has no violations, consistent with, but not constituting, the mathematical proof above. The A−C column isolates native versus original-input reconstructed output on the same output grid; it does not certify a cause inside the fused kernel. At b=32, the ideal input-quantization path also shows B−C violations. Separately, without output quantization, the new 1024 case has maximum observed |native P − C| 2.5394e-7 and maximum |B − C| 9.3133e-10; these are longdouble diagnostics, not native-kernel certificates. Full per-head decomposition is in `results/diagnostics.csv`. [Row-pass curve](results/row-pass.svg); signed counts and all layer/head values are retained in the data. The new 1024 case contains 12,595,200 valid positions across layers and 24,576 head-rows.

Near-half values were identified with a conservative longdouble proximity heuristic; one flagged old-case point at b=32 was recomputed independently at 70 and 110 decimal digits. Both gave the original rounded integer and the point is retained in `results/precision-upgrade.jsonl`. This precision agreement is not a directed interval certificate, and the proximity heuristic is not a proved error bound for every element; any other undetected near-boundary case remains a numerical limitation. All six case records replayed byte-for-byte; independent exact-rational tests cover half ties, negative ties, the b=t+3 construction, and exhaustive row-feasibility enumeration on small boxes. Separate tests cover one-item and extreme finite values, masked sentinels, fully masked rows and nonfinite valid inputs.

## Output lower bounds and an illustrative intersection

Assume the three-point relation holds for integers and that a certified native bound η exists. With h=2^-b, one accepted value may be at most one grid step from B. Center RNE contributes at most h/2, and allowed prover freedom adds h; conservatively, per-entry real deviation from native P is at most

`δ(b) = η + tanh(2^(-t-2)) + 3h/2 < η + 2^(-t-2) + 3h/2`.

This is a bound for an allowed witness, not the observed honest error. Honest native A itself differs from native P by at most h/2. If the valid row length is at most N and `|V_ij|<=Vmax` is enforced and V is bound, sufficient bounds are item `δ`, row L1 `Nδ`, row-sum deviation `Nδ` (relative to a normalized ideal/reference row, with its own native normalization error included if needed), and downstream absolute delta `N Vmax δ`. These are deliberately conservative; exact row sum and V variation can improve them. If a budget E is larger than the non-grid contribution, solving `1.5*2^-b <= E - non_grid` gives a sufficient lower b. If its denominator is nonpositive, this particular bound certifies no b; that is not a proof that no b can meet the actual budget.

Research comparison only: with N=1024, Vmax=8, item budget 1e-5, row L1 and row-sum budgets 1e-3, and downstream budget 1e-3, the conservative ideal η=0 conditions give b>=24. Intersecting the ideal universal upper limit gives `[24,29]`. With a looser downstream budget 5e-3 the ideal sufficient interval becomes `[22,29]`, and b=22 also has no observed native failures on the new 1024 case; this is a conditional, sample-screened candidate rather than a native guarantee. With the original 1e-3 downstream budget and hypothetical η=3e-7, the conservative bound certifies no bit in 12..32; if the downstream budget is loosened to 5e-3, it gives `[23,29]` on the ideal-compatibility side, none of which has zero observed native failures on that case. The hypothetical 3e-7 is larger than this sample maximum but is **not** a certified native bound. For the 1e-5 downstream budget, even η=0 leaves no candidate under this coarse sufficient bound. Empty intersections are conclusions about the stated sufficient method and sample, not proofs that all relations or budgets are impossible. No verified native-wide window or deployable precision is claimed. Full assumptions and lists are in `results/budgets.json`.

## Allowed prover freedom, row sum and field interpretation

For a fixed and bound center integer vector `c_i=B_i`, field relation `D(D-1)(D+1)=0` has exactly the three roots 0,1,-1 in Goldilocks. To interpret those as adjacent signed integers, bind all original input, mask, b, the same B and the downstream output, range-constrain `0<=Y_i,c_i<=2^b`, and connect the modular difference to the signed integer. Here b<=32, so these bounded differences cannot alias ±1 modulo p. The polynomial alone does not prove the ideal Softmax, correct rounding, row sum, or that any external Hint is the same committed value. Proof, binding and cost are unimplemented and unmeasured.

For an exact normalized sum `sum(Y)=2^b`, write `k=2^b-sum(c)`, P as the number of coordinates that may increment, M that may decrement, and N the count having either option. The row is feasible exactly when `-M<=k<=P`. Its exact maximum integer L1 displacement from center is the largest integer `q<=min(N,2P-k,2M+k)` with `q≡k mod 2`; real displacement is `q*2^-b`. This accounts for shared increment/decrement capacity and nonnegativity. It has been exhaustively checked for all small rows of length <=5 at scale 4. With no row-sum constraint the trivial maximum is N steps. For the 1024 new sample at b=22 the maximum across rows under exact sum is `0.000244140625` from the center; it is an allowed-witness bound, not the honest error.

For a bound V and a row with exact sum, the same-V downstream perturbation is strictly bracketed between zero and `q*2^-b*max_i |V_i|`. A constructive nonzero lower bound, whenever k=0 and two distinct permitted increment/decrement indices exist, is `2^-b * max |V_i-V_j|` over such pairs; the corresponding +1/−1 row is a legal alternative. For general k a specific capacity-respecting choice of |k| same-sign steps supplies another lower witness. The reported upper is a norm bound, not an optimized exact Attention×V extremum, and may be loose. For a new 1024-token row at b=22, the retained analytical +1/−1 witness changes one Attention coordinate by 1.73485e-6 while its row sum remains exact; the row-specific norm upper bound is 0.00115038. See `results/witness.json`. This brackets the worst permitted perturbation for that row; it is not a recomputed or modified native Hint. These formulas constrain a hypothetical bound output, not the native original Hint.

A center rounded coordinatewise is not necessarily exactly normalized, and neither is the honest rounded Hint. In the new 1024 case at b=22, only 1,882 of 24,576 centers and 1,889 honest A rows sum exactly to 1; all 24,576 centers nevertheless admit some adjacent exact-sum vector under the stated box relation. Since A−B passes every row at this b, imposing exact row sum would reject 22,687 honest A rows in this sample. A tolerance instead of exact sum changes the feasible set and its worst error; it must be explicitly specified and bound.

With Goldilocks p=2^64−2^32+1, b<=32 and N<=1024, a bounded output row sum is at most 2^42, below the centered signed limit. If additionally V is encoded with 24 fractional bits, |V|<=8 is enforced, and exact nonnegative output sum is 2^b, the absolute integer product accumulator is at most 2^(b+27)<=2^59; scale conversion, signed V binding and quantization error still need separate constraints. Actual same-V experiments use unmodified FP32 V promoted to float64; the hypothetical encoding is not implemented. Observed maximum |V| was 5.1109 on prior cases and 5.1194 on the new cases, not a universal bound. No lookup, polynomial proof, commitment, or proof/verification cost was measured.

## Reproduction and retained artifacts

Run on the designated test host under its coordinator grant. Use the pinned model snapshot and the existing prior capture; the new capture uses offline original GPT-2 inference and records model and tensor hashes. Each sweep is one thread; use only the allotted concurrency. All output paths must be new.

```sh
python -B capture.py --snapshot "$SNAPSHOT" --output "$HOLDOUT" --repeats 1
python -B test_math.py
python -B diagnose.py "$DIAGNOSTICS" "$PRIOR" "$HOLDOUT"
# For each of four prior and two held-out cases:
python -B sweep.py --capture "$CAPTURE" --case "$CASE" --split "$SPLIT" --out "$RUN"
python -B summarize.py --out "$SUMMARY" "$RUN1" "$RUN2" "$RUN3" "$RUN4" "$RUN5" "$RUN6"
python -B budgets.py "$SUMMARY/aggregate.json" "$BUDGETS"
python -B upgrade.py --capture "$PRIOR" --run "$NEAR_RUN" --out "$UPGRADED"
python -B plot.py "$SUMMARY/aggregate.json" "$PLOTS"
python -B witness_bound.py "$HOLDOUT" "$WITNESS"
```

The original six captures and full case records/failure lists remain on the test host; `results/*.sha256` files provide relative per-directory hashes. The model snapshot revision and hashes are recorded in each capture manifest. Numerical agreement is not a native error certificate, a cryptographic proof, or a measurement of proof cost.
