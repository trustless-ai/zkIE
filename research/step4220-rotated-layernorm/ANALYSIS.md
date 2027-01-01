# Step 4.2.20: rotated normalization and arithmetic conditions

This document derives the offline numerical experiment. It does not change a
production operator, port contract, proof format, or verification rule. Numerical
results belong in REPORT.md; none of the bounds below is inferred from samples.

## One native 768-coordinate basis

Vectors are rows. Write `R = Q3 ⊗ H256`, where H256 is the normalized Sylvester
matrix (entries ±1/16). The columns of Q3 are `(1,1,1)/√3`, `(1,0,-1)/√2`,
`(1,-2,1)/√6`. Flatten the 3-by-256 coordinates in block-major order. Then
`R[(a,i),(b,j)] = Q3[a,b] H256[i,j]`. Consequently `RᵀR=RRᵀ=I`, and column
zero is exactly `1/√768`. The implementation's einsum uses this convention,
not its transpose. There is no padding to 1024, cropping, or dimension loss.

For `u=xR`, `u₀=√768 μ`, with `μ=sum(x)/768`. Let P be diagonal with P₀₀=0
and every other diagonal entry one. Then `z=uP=(x−μ1)R` and
`sum(z²)=sum((x−μ)²)`. Therefore

`L = z / sqrt(sum(z²)/768 + ε)`

equals the original non-affine normalized vector rotated by R. The divisor is
768, **not 767**. The full u remains on the residual branch; only the normalized
branch discards coordinate zero. Its constant component still contributes to
residual range and storage. Ordinary RMSNorm of full u, or ordinary LayerNorm
of u, computes a different function.

## Static fusion in real arithmetic

For original affine LayerNorm followed by a row-oriented linear map W,b:

`LN(x) W+b = L W' + b'`,
`W' = Rᵀ diag(γ) W`, `b' = β W+b`.

Apply this separately to each LN1→QKV, LN2→MLP c_fc, and final LN→head.
WTE/WPE become ER/PR; attention and MLP residual-producing weights and biases
become WoR/boR and WpR/bpR. Other attention coordinates need not rotate.
Every residual addition uses the same basis. These identities hold over real
arithmetic and are established algebraically; floating tests check implementation
conventions and numerical error, not the theorem itself.

Fusion starts from the pinned original floating parameters and encodes the
completed matrix/bias once. Rotating previously quantized weights is a different
control (.19.2), not the same quantization order. Q12 normalized input times
Q12 fused weight produces Q24; a Q12 fused bias is aligned exactly by 2¹².
QKV and c_fc use that aligned Q12 bias convention. The final fused vocabulary
head explicitly encodes its fused bias directly at Q24, its natural output
precision. That difference is part of the reported candidate configuration,
not an unreported common bias policy. Static nearest-even encoding and dynamic
half-offset/Floor operations remain distinct policies.

## Scheme A-derived integer candidate

For encoded Q12 u, copy the normalization branch and set coordinate zero to zero.
Using exact integers:

```
S = sum(z_i*z_i)                         # Q24, i=1..767
e = 128849                              # RNE(768*1e-5*2^24)
d = max(isqrt(S+e)+1, 64)
B = 464943848 // d                       # floor(sqrt(768)*2^24)/d
L_i = floor(z_i*B / 4096)                # signed Floor, Q12
```

This reuses Scheme A's square sum, root-plus-one, reciprocal multiplier, and
normalization rounding. It removes the integer mean and separate affine stages.
It is **not** equivalent to old integer LayerNorm: integer basis encoding,
omission of floor-mean error, static fusion, and removal of intermediate affine
rounding all change numerical semantics. A real identity does not commute with
these quantizers.

The epsilon integer differs from the exact scaled value 128849.01888 by −0.01888.
The effective real epsilon is `128849/(768*2^24)`, which must be distinguished
from floating 1e−5. Even at S=0, d=359 and B=1,295,108, while all L are exactly
zero. Thus Q12 describes B's fractional scale, not a 12-bit total range: its
nonnegative encoding needs 21 bits. Near-zero inputs keep the same epsilon and
root rule; they are not normalized by a division by zero or an arbitrary guard.
The max-with-64 branch is inactive for this exact epsilon, but other epsilon
configurations cannot inherit that fact without checking their own lower bound.

`d > sqrt(S+e)` implies `|z_i| B < 464943848` for nonzero coordinates. After
signed Floor, `|L_i| ≤ ceil(464943848/4096) = 113512`; negative values require
the ceiling, not the positive floor bound. This follows from the defined integer
computation, independent of sampled rows. Floors introduce at most one Q12 unit
per normalization coordinate; additional root/multiplier approximation is
separate and is not covered by that rounding statement alone.

## Arithmetic capacity: conditional, not a new contract

For a signed-b-bit u input, the conservative branch bound is
`S ≤ 767*2^(2b−2)`. The resulting S+e bit lengths are:

| Input b | 16 | 19 | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Required unsigned radicand bits | 40 | 46 | 48 | 50 | 52 | 54 | 56 | 58 |

These are conservative arithmetic widths, not settings silently applied to
production. In particular, a sampled signed21 stream does not establish either
the old LN1 Sqrt40 or LN2 Sqrt48 contract for arbitrary signed21 input. An
implementation of isqrt also needs capacity for its adjacent square and all
intermediate operations. Python wide integers retain out-of-range reference
values; conversion to a bounded host type must be checked explicitly.

For a bounded integer linear input `|L_j|≤M_j` and the **actual encoded** frozen
weight Wint, each output obeys
`|Y_k| ≤ sum_j M_j*abs(Wint[j,k]) + abs(bias_aligned[k])`.
This bounds every partial sum too when the same absolute-sum bound is used.
The generic normalization bound above can be used for M; tighter claims need
additional independently established premises. Use the resulting distinct Q/K/V
bounds in `|Score_hij|≤sum_d B_Q,hd*B_K,hd`; do not copy the old signed29 contract
after changing fused weights. Q51 is the interpretation of the scaled attention
score, not permission for a 51-bit integer value or unrestricted accumulation.

The same normalization computation gives a tighter alternative for many dense
weights. Before Floor, `v=z*B/4096` satisfies
`||v||₂ < 464943848/4096` whenever z is nonzero (the zero case is immediate).
The Floor error is in `(−1,0]` on each of the 767 active coordinates and exactly
zero at coordinate zero. Thus
`||L||₂ < 464943848/4096 + sqrt(767) < 113540`.
The last integer bound deliberately uses `ceil(sqrt(767))=28` and
`ceil(464943848/4096)=113512`; it does not use measured normalized values.
For each actual encoded weight column, Cauchy–Schwarz therefore also gives

`|Y_k| ≤ 113540*ceil_sqrt(sum_j Wint[j,k]^2) + abs(bias_aligned[k])`.

Here `ceil_sqrt` is evaluated exactly over integers. Use the smaller of this
bound and the coordinatewise absolute-sum bound, retaining the aligned bias in
both. The L2 bound applies to the single normalized vector feeding this fused
Linear; it is not a generic bound on arbitrary signed18 input. It also bounds
partial dot sums because every subset's weight L2 norm is no larger than the
full column norm. For a composed shared-head affine and vocabulary projection,
derive a separate intermediate bound and rounding term, or analyze the actual
composed encoded matrices; do not silently reuse the final fused-head bound.

Compute distinct output-channel bounds for Q, K and V. For each head, a Score
bound is `sum_d B_Q,h,d * B_K,h,d`, with the actual Q/K channel pairing; replacing
it by 64 times unrelated global maxima is safe but can be much looser. For
Context, retain the separate V-dimension bound and the nonnegative probability
row-sum constraint rather than multiplying by token count a second time.
These are sufficient arithmetic-capacity tests. If a bound exceeds a target
interval, it means that this particular derivation does not certify the
configuration; it does not prove that some attainable input overflows or that
the configuration is impossible. A tighter valid premise or analysis would be
needed, and sample extrema alone are not such a premise.

For nonnegative Softmax probability integers with row sum at most S_P,
`|Context_d|≤B_V,d*S_P`. Apply the encoded attention output weights to this
bound, then its aligned bias, to obtain the projection bound. Q15 probabilities
and Q24 V give Q39 Context; Q12 projection weights give Q51. For a Q12 residual
bound B_u, the original order requires `2^39*B_u+B_projection`, and the added
rounding offset where applicable, to fit its host and centered-field intervals.
For Goldilocks p=2^64−2^32+1 the centered endpoint is `(p−1)/2=2^63−2^31`.
Even the signed25 negative endpoint alone becomes −2^63 after alignment, outside
that interval. Smaller sampled coordinates do not remove this static issue.

An orthogonal R preserves L2, not a coordinate box. Given only |x_j|≤M,
`|(xR)_k|≤M sum_j|R_jk|≤16√3 M`. Thus observed signed21–22 rotation cannot
justify a universal smaller range. Length 16/64/512/1024 does not alter these
per-token statements; attention row bounds and model-wide composition remain
separate. This report analyzes arithmetic conditions, not cryptographic security.

## Final head: fused versus physically shared WTE

Let E have shape [50257,768], A=Rᵀdiag(γ_f)R, c=β_f R, and E'=ER. The exact
head alternatives are:

1. Fused: `logits = L (Rᵀdiag(γ_f)Eᵀ) + β_f Eᵀ`.
2. Shared table: `h = L A+c`; `logits = h E'ᵀ`.

Both are real-equivalent. A is generally dense and not diagonal. Setting h=L,
omitting c, or using a separately fused head while declaring it physically equal
to E' is incorrect. The shared variant can use exactly the same encoded E'
array for embedding reads and head transpose reads; it additionally encodes A,c
and rounds their output back to Q12 before the Q24 head. That extra quantization
means it is not integer-equivalent to the fully fused head, even when sourced
from identical original FP32 parameters. Record both numerical results.

The fused head contains 38,597,376 values plus 50,257 biases; if an additional
embedding table is retained, those are additional physical data. A contains
589,824 values plus 768 biases, about 1.53% of the head matrix element count.
At int64 storage the matrices are 308,779,008 and 4,718,592 bytes respectively,
before allocator/metadata costs. A dense shared-head adaptation adds one 768²
matrix-vector multiply for the last token and a Q24→Q12 conversion; the full
vocabulary product costs 768*50257 multiply-accumulates. Processing all tokens
would scale both costs and is not the final-token-only experiment. A structured
Rᵀ/diag(γ)/R implementation reduces arithmetic but reintroduces a final runtime
inverse transform; it is not the no-runtime-inverse candidate tested here.

Exact encoded-table sharing is a prerequisite for future static-data reuse, not
a demonstration of commitment sharing or its proof cost. Those production
changes and their validation are outside this numerical task. The research
report distinguishes actual inference timings/storage from these operation
counts and does not estimate a new proof benchmark.

## Residual ordering and error reporting

For integer skip X, projection P, a=2^s and h=a/2:
`floor((aX+P+h)/a)=X+floor((P+h)/a)`, including negative ties. This translation
identity is exact over integers, conditional on the implementation avoiding
overflow, wrap, saturation, and extra intermediate quantization. It applies to
half-offset Floor; no production order is changed here.

Compare hidden states in one basis (inverse-transform research outputs for
original-basis error, or rotate the FP reference). Report raw logits MAE/RMSE,
signed mean, and directly centered RMSE separately. A constant logit offset
leaves vocabulary Softmax unchanged in exact arithmetic but remains a real raw
parity error. Measure probability differences and ranking; do not infer them
from raw MAE alone. Tiny negative `RMSE²−mean²` from cancellation is avoided by
computing the centered difference directly. Floating checks use scale-aware
tolerances and report observed residuals; they are not interval-certified
roundoff bounds for the complete network.

## Computation bounds versus inherited normalization contracts

The deterministic research Softmax search chooses a row sum no larger than
32768. That suffices for a **computation-specific** Context bound, but cannot
be substituted for the existing symmetric normalization tolerance when planning
future certified contracts. Existing `Config::recommended_tolerance_for_precision`
gives τ=4+T for Q14/Q15, and normalization permits |sum(P)−32768|≤τ.
Thus the contract-based Context bound uses 32768+τ. The supplemental
`contract-capacity.json` keeps both calculations distinct at T16/64/512 and the
numeric-only T1024 extrapolation. None authenticates this new rotated model;
all remain sufficient arithmetic conditions conditional on the stated ranges
and relations. Failed bounds require further design, not a claim of overflow
in the observed sample or a demonstrated impossibility.
