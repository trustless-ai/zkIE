# Precision and integer-capacity rules

This is numerical research, not an implemented production contract. A calibration
maximum is not an authenticated bound. Held-out failures remain failures; no
target-width clipping, saturation, wrapping, test-set refitting or lower-precision fallback is
performed after freezing.

## Selection and rounding

For target signed width B, let M=2^(B-1)-1. The observed real range from the
current upstream **integer** normalization output and original fused float
parameters initializes f=floor(log2(M/A)), capped24. A=0 selects24; non-finite
ranges are rejected. Floating log2 is checked against the actual boundary.
The actual decision evaluates candidate f=24,...,12 in descending order, each
with W_f=RNE(W*2^(f-12)), b_f=RNE(b*2^f), from original floats. It chooses the
highest candidate whose exact integer accumulations fit the asymmetric signed
interval [-2^(B-1),2^(B-1)-1] and the predeclared symmetric empirical margin
floor(15*M/16). There is no supported fallback belowQ12 in this experiment.
The1/16 margin is a declared empirical guard, not a distribution-free guarantee.

Every layer consumes the24 calibration cases propagated through all previously
selected layers. R1 and R1R2R3 calibrate independently. The36 Port settings per
mode and all encoded parameters are hashed before any held-out inference.
The24 calibration cases,357 old held-outs and48 new held-outs retain their prior
partition. Selecting different precision changes integer inference; equality
with the fixed-Q24 integer model is neither required nor claimed.

Weights retain nearest-even static encoding. Dynamic conversions retain the
existing half-offset signed Floor; normalization retains Scheme A Floor.
Bias is encoded once at its actual accumulation precision, including attention
output bias. The archived fixed QKV path encoded bias atQ12 then shifted it into
Q24; this candidate directly encodes original fused bias at each selected output
fraction. Thus even a Port remainingQ24 can differ from the fixed integer control
because its bias encoding has more fractional precision. End-to-end differences
must not all be attributed to reduced weight precision. This differs from re-rounding or truncating a pre-encodedQ51 bias.
No new runtime conversion is inserted: the existing conversions simply derive
shifts from their instance precisions. Three Q/K/V matrix slices are the same
linear/EinSum operation with separate encoded static parameters.

## Propagation

Normalization isQ12. For each output f, weight precision is f-12 and bias is f.
Raw QK accumulation has fraction fQ+fK; interpreting the score divided by8 uses
fraction fQ+fK+3 without changing its integer. The EXP input grid staysQ14 and
its conversion shift is s=fQ+fK+3-14. Probability isQ15 except the last BlockQ12.
Context fraction is fP+fV; W_O staysQ12, so projection fraction is fP+fV+12.
Its existing residual conversion shift is fP+fV. Embedding/residual/shared WTE
and MLP precision are unchanged. Signed floor division is used throughout.

Softmax computes the same Q14 grid search at the derived shift. Its C is the
row maximum plus an integer grid displacement times2^s, not a rescaled oldC.
The search terminates by16 grid-real-units: the frozen EXP[-12,0] table is zero
at the lower endpoint. Thus, conditional on |Score|<=2^62, a conservative C upper
bound is2^62+16*2^fScore. Valid Delta is nonpositive. Mask sentinel remains-2^62;
its index is separately measured because an active-data empirical range alone
does not establish a universal sentinel rule. Probability row tolerance and
causal-zero checks retain the existing formula. Production Softmax capacity
would have to accept the derived fraction/shift and its complete integer bounds.

## Separate sufficient bounds

Let z be the rotated Q12 input with channel0 zero, E=128849, T=isqrt(768*2^48),
d=isqrt(sum(z²)+E)+1 and B=floor(T/d). Since d>sqrt(sum(z²)), ||zB||_2<T,
including the zero-B case. L=floor(zB/4096) componentwise and L0=0. Therefore,
for each encoded weight column w and aligned bias b,

    |Lw+b| <= ceil(T*sqrt(sum(w[1:]²))/4096) + sum(abs(w[1:])) + abs(b).

The implementation uses integer square roots rounded upward, never sample
extrema or a floating underestimate. The extra L1 term covers signed Floor
residues. This gives sufficient Q/K/V and MLP bounds from frozen encoded weights.
It does not prove the incoming Q12 residual fits its target width. Producer
bounds for all12 Blocks are propagated separately, starting from the maximum
absolute encoded WTE and WPE columns, summing attention and MLP residual bounds.
Failed sufficient conditions are not automatically constructed overflows.

Static quantization error at a fixed normalization input is separately bounded
by sum|L_real|*2^(-fW-1)+2^(-fBias-1). From the norm inequality,
sum|L_real| <= sqrt(767)*(sqrt(768)+sqrt(767)/4096). This is a sufficient rounding
bound for each fixed Linear input, not the accumulated full-model error.
Empirical end-to-end comparisons include altered upstream values and cannot be
obtained by subtracting unrelated aggregate MAEs.

For each head, Score is bounded by sum_d BQ_d*BK_d. Nonnegative probabilities and
the retained row-sum tolerance bound Context by BV_d*Psum. Attention projection
uses sum_d BContext_d*abs(WO_dk)+abs(bO_k); each term and accumulation are checked
against the Goldilocks centered interval. Residual conversion includes its half
shift, and the legacy quotient_bits+shift<=61 condition is reported, not bypassed.
MLP uses the normalization column bound, exact frozen GELU correction-table
maximum and encoded c_proj weights. Square sums/epsilon/root capacity and
positive reciprocal sufficient conditions are reported at LN1/LN2.

No formal proof costs are measured. The bit-slot table is only layout arithmetic
for existing conversion remainders; the target Q/K/V range widths remain29/29/28.
Chunk padding, lookup/multiplicity, other witnesses and future implementation
choices prevent interpreting this table as actual PCS or proof savings.

## Why fewer remainder bits do not establish a net proof saving

With the retained natural integer Score contract B=2^62 and conversion a=2^s,
the existing Tail split uses B/a=2^(62-s). Reducing s therefore increases Tail
low width by the same amount: s+(62-s)=62. In the measured selected shifts34..37,
16-bit decomposition still needs3 remainder chunks plus2 Tail-low chunks. The
joint estimate explicitly includes both sides. It is not valid to claim the
positive remainder-only slot difference as net Softmax savings. Changing the
Score contract to a narrower authenticated bound would be separate future work.
Attention's existing residual conversion has fewer remainder bits in some late
Blocks, but any total proof saving still depends on other range and lookup
requirements; no proof or PCS timing is performed here.

The selected Q/K/V fractional bits do not change their target total widths
29/29/28 or native Tensor element counts. Static encoded matrices retain the same
shapes and int64 storage in this reference. A lower fractional precision alone
therefore does not imply fewer field elements, a smaller PCS domain, or a measured
memory reduction. Actual weight signed widths are reported separately. Any future
range implementation must price its actual constrained total width, chunk layout,
shared tables and auxiliary tensors, not the Q label alone.

The normalization and tied-head functions/encoded head parameters are unchanged.
The .20.4 [normalization table](../step42204-unified-rotation/results/normalization-static.csv.gz)
and [shared-head bound](../step42204-unified-rotation/results/shared-head-static.json)
therefore remain conditional controls (hash/function checks are recorded). A
signed22 Q12 zero-channel input gives S+E<=3,373,301,674,145,617, a26-bit root,
positive B and centered-field-safe adjacent squares. This does not establish the
upstream residual's signed22 contract. The unchanged tied-head bound is
1,084,101,929 for the affine numerator,270,457 for its Q12 output and
135,164,347,506 for Q24 logits, conditional on the normalization energy relation.
