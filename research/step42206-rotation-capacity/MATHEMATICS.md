# Integer capacity analysis, source pin and assumptions

Production source pin: `a3ff958439a18b6c3e403103798939e5084d77ab`.
This is ordinary numerical correctness/capacity analysis. No cryptographic
mechanism, hardness, attack or proof-binding analysis is performed. Production
checks stay unchanged. Research RMS normalization is not a deployed Rust OpNode.

## What is assumed, computed, and not established

The reference sets coordinate0 to zero on the normalization branch, retaining
it in the residual. For z in Q12, E=128849, T=isqrt(768*2^48), it computes
S=sum(z_i²), d=isqrt(S+E)+1, B=floor(T/d), L_i=floor(z_i*B/4096).
Since isqrt(E)+1=359>64, the existing lower clamp does not affect this reference.
The epsilon is nearest-even encoding of768*10^-5*2^24, not unscaled epsilon.
Its nonnegative energy and positive d are mathematical facts of this algorithm.
B may be zero unless d<=T is separately established. The exact integer reference
uses Python-wide fallback, so its capacity is not a claim about a field program.

For the future signed22 Q12 input premise, |z_i|<=2^21 and z0=0 imply
S<=767*2^42. S+E fits the centered Goldilocks interval and a52-bit unsigned
radicand; d<=T, so B>=1. This is conditional on the input range. Recursive static
residual-producer bounds are separately propagated; failed producer-to-consumer
inclusion cannot be repaired by assuming the consumer range circularly.
The present formal Scheme A checks input_bits<=24 and configured sqrt_bits in
`models/gpt2-124m-block/src/config/precision.rs:61-99`; it still models ordinary
mean/Affine LayerNorm. This research zero-channel RMS/fused-weight path has not
been implemented or verified there.

## Directional Floor error and encoded weights

B*d<=T and d>sqrt(S) imply ||zB||2<T, including B=0. Let y=zB/4096,
L=floor(y), e=y-L in[0,1), e0=0. For each once-quantized column w and bias b:

    b - radius - sum(max(w_i,0)) <= Lw+b
      <= b + radius + sum(max(-w_i,0)), i=1..767,
    radius = ceil(T*sqrt(sum(w_i²))/4096).

Integer ceiling square roots prevent floating underestimation. The previous
symmetric L1 rounding allowance is retained in the port table for comparison;
the directional bound is a sufficient improvement, not a sample maximum.
Individual columns and the head matrix norm give two sufficient Score bounds.
With Lnorm=ceil(T/4096)+ceil(sqrt(767)) and
||W||2<=min(||W||F,sqrt(||W||1||W||infinity)), each head satisfies
||Q||2<=Lnorm*norm(WQ)+||bQ||2 and similarly K/V. Different token rows are distinct
vectors; no same-row quadratic identity is assumed. The smaller of the norm
product and sum of per-channel absolute products is used for Score.
Q/K target signed29 would itself imply |Score|<=64*2^28*2^28=2^62, but only if
those target ranges are enforced. Calibration does not establish that premise.

P>=0 and the retained row-sum interval give sum P<=2^fP+ceil(2*2^fP/2^14)+Tbucket.
Context bounds use this interval, not each sample's row sum. Projection applies
signed encoded weight intervals; a separate head-L2/WO-column bound is intersected.
MLP uses the same normalization bound and the frozen GELU correction-table range.
Residual bounds propagate vector intervals from all encoded WTE/WPE entries.
No bound is reinitialized from observed test extrema at a later layer.
Each row records sufficient conditions, not an assertion the extremal choices
are jointly attainable. Failure of a loose interval bound is not evidence of an
actual model arithmetic overflow. Actual observed expression extrema are separate.

## Existing Rescale admission, not a change to it

See pinned source:
- `crates/zkie-graph/src/node/op_node/rescale/configured.rs:21-41`: symmetric
  quotient interval from an authenticated absolute source bound.
- `configured.rs:63-111`: shift1..59, quotient_bits+shift<=61 and Core conversion.
- `configured.rs:112-134`: separately checks linked source/difference intervals.
- `crates/zkie-core/src/protocols/division/constant_floor/mod.rs:17-30`: offset
  derivation and checked i128 Euclidean requantization.
- same file`:47-83`: numerator implication and centered integer interval checks.
- `crates/zkie-core/src/protocols/range/mod.rs:8-18`: widths1..62 and centered range.

Write a=2^s, h=a/2 (or0 for Floor), Y in[q0,q1], R in[0,a-1]. The reconstructed
integer source interval is Plo=a*q0-h, Phi=a*q1+a-1-h. For a source interval
[Nlo,Nhi], the implemented arithmetic admission checks include reconstructed
endpoints, and [Nlo-Phi,Nhi-Plo] inside[-CENTER,CENTER], where
CENTER=(2^64-2^32)/2. Both source and quotient intervals must have their original
independent obligations; this report does not change those obligations.
For equal source/reconstructed intervals the difference span is2^(b+s)-1.
The61 guard is stricter than the Core's62-bit range width and explicit endpoint/
difference checks. E.g. source[-2^60,2^60], shift39 yields the Graph-derived
signed23 quotient and total62. The61 guard rejects it; the listed Core integer
interval predicates pass. A unit test records this arithmetic example only.
It does not call an alternate verifier or authorize bypassing the Graph check.
For total63, that full interval span already exceeds CENTER and Core's width62
limit. Thus61 is not the field modulus's bit count, but it also cannot simply be
removed without preserving all remaining checks and producer premises.

For each frozen layer we report the exact current Graph-derived quotient interval,
half offset, remainder interval, reconstructed endpoints, source-plus-offset,
linked-difference admission, total bits and61 result. Source-plus-offset centered
admission is reported separately: it is not silently added to or substituted for
the current predicates. Python-wide reference arithmetic and i128 host capacity
are distinct from signed field capacity. A narrower authenticated interval or
future more exact configuration admission is a possible engineering direction;
no narrower sample range is treated as authenticated and no production check is
modified. Statically lowering selected precision would require a separately
frozen calibration experiment, not a test-set repair in this run.

## Status and comparison boundaries

All modes share the48 calibration cases, rule15/16, Q24 cap, floor normalization,
P15 in blocks0..10/P12 in block11 and original-float one-time encoding. R2/R3
ablation recalibrates the whole model sequentially, so it measures system-level
rotation+precision outcomes, not an isolated fixed-precision causal effect.
Independent long cases remain untouched until all configurations are hashed.
The historical405 cases have been observed in earlier research; new long24 are
new to calibration/evaluation but share synthetic genre templates. None of this
is a formal distribution-free range guarantee. No compiled padding or proof run.
