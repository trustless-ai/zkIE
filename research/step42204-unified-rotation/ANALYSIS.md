# Mathematical scope and conditional capacity

All vectors are rows. R1=Q3⊗H256 has first column 1/sqrt(768), R1^T R1=I.
No coordinate padding/truncation is used. For u=xR1, z=u with z0=0 equals
(x-mean(x))R1. Its real normalization is z/sqrt(||z||²/768+epsilon).
Residual retains u0; only the normalization branch zeros it. Per-head H64 is
symmetric/orthogonal, cannot mix heads, and has entries ±1/8.

LN(x)W+b becomes L[R1^T diag(gamma)W]+beta W+b. Right-multiply the Q/K
column blocks by H64; their score product is unchanged over reals. Likewise
V rotates by H64, Context rotates by the same matrix, and WO becomes
blockdiag(H64)^T WO R1. MLP c_fc absorbs the normalization affine/inverse;
c_proj and its bias right-multiply R1. Quantization occurs only after composing
these transforms in float64 from original FP32 arrays. Floating checks with
real weights are toleranced algorithm comparisons, not exact integer parity.

## Fixed integer research semantics

All residuals Q12, QKV Q24, probabilities Q15 in Blocks0–10 and Q12 in Block11;
context Q39/Q36, projection Q51/Q48. Projection bias is encoded once at that
actual natural precision (a rotated floating bias is not necessarily divisible
by8 in Q51). There is no new run-time rotation/scale in Block inference.
The two residuals use nearest-half-offset conversion before Q12 addition;
integer translation equivalence holds for every signed Python integer.
Static arrays/table values use existing nearest-even quantization. Normalize
and final shared affine conversions retain Floor. No clamp or integer wrap.

Scheme A normalization reuses E=round(768*1e-5*2^24)=128849 and
T=floor(sqrt(768*2^48))=464943848. On z0=0, S=sum z_i², d=isqrt(S+E)+1,
B=floor(T/max(d,64)), L_i=floor(z_i B/4096). Since isqrt(E)+1=359, the
minimum denominator exceeds64. This is the previous no-inverse research
integer candidate, NOT integer-equivalent to old mean-floor + Gamma/Beta LN.
E rounding is at most0.5 Q24 units in the row sum; epsilon remains nonzero.
B<=1295108 (21 unsigned bits); zero/near-zero inputs have a defined denominator.
For nonzero z, d>sqrt(S), so ||zB||_2<T independently of any L bound.
Consequently each numerator is strictly between -T and T, and
||L||_2 <= T/4096+sqrt(767). This derivation is non-circular.

For signed b-bit residuals, |z_i|<=2^(b-1), S<=767*2^(2b-2).
The integer mean sum/mean remainder are absent. Raw squared terms, row sum,
S+E, d² and (d+1)² must still have sufficient host/field capacity. Each
numerator z_i B is bounded by T by the relation above, not by a sample maximum.
Bit23/24/25 and target21/22 are analyzed separately. No unsupported production
LN configuration is enabled by this research.

## Encoded static bounds

For each actual encoded column w and aligned bias b, with L0=0,
|L dot w+b| <= ceil(T*sqrt(sum_{i>0}w_i²)/4096) + sum_{i>0}|w_i|+|b|.
The integer implementation uses isqrt and integer ceilings conservatively.
The extra l1 term covers each Floor error (<1). Q/K/V column bounds are not
inferred from observations. Score absolute sum per head is <=sum_d Q_d K_d;
Q/K target signed29 is asymmetric, conservatively sufficient if bound<2^28.
The normalizer energy proof does not imply every target holds after arbitrary
fused static weights. Orthogonality preserves L2, not maxabs.

Conditioned on P>=0 and its retained row tolerance, sumP <= 2^F+ceil(2*2^F/2^14)+bucket.
Then Context_d <= V_d*sumP; attention projection_k <=sum_d Context_d|WO_dk|+|bias_k|.
These bounds include quantized fused WO and bias, and are compared to the
Goldilocks centered limit. Single-product and sum bounds are separate. Exact
Python arithmetic computes bounds and reference data; exceeding a sufficient
bound is recorded rather than clipped. Numeric execution with Python integers
is NOT proof of an available finite-field implementation.

Score observed/sufficient bound and C-search margin are separate. The current
search adds at most12*2^51 from the active-row maximum before reaching the zero
endpoint; bound B+2^55 is conservative. The full formal Score/Softmax system is
unchanged and not re-proved here. Failed sufficient upstream bounds are not
replaced by sample maxima. Mask future entries are zero; compiled inactive
Padding rows are outside this full-length research runner.

MLP c_fc uses the same normalization energy bound. The correction-table GELU
range is conservatively bounded using its actual maximum correction magnitude
and the largest signed grid bound; c_proj uses exact absolute weighted sums.
Rescale guard quotient_bits+shift<=61 is reported, not removed. Propagated
Residual1/2 intervals use producer bounds, not a silently enforced21/22-bit
clamp; whether the next LN input bound is implied is explicitly checked.

## Final WTE sharing

Er=WTE R1 is one Q12 physical array for embedding and shared LM head.
Final L must first undergo A=R1^T diag(gamma_f)R1 and c=beta_f R1:
logits=(L A+c) Er^T. Omitting A/c is not equivalent. The shared path adds one
768×768 constant affine on the last effective token, a Q24→Q12 Floor and bias,
then the existing vocabulary dot. This is required runtime work, although not
an extra Rotation/Scaling node inside the 12 Blocks. Its rounded physical result
can differ from a separately fused final weight/bias. Both heads are measured.
A fused head needs an additional 50257×768 Q12 matrix and50257 Q24 bias;
it cannot be claimed physically tied merely because derived from WTE.

Standard H is frozen without calibration fitting; all 429 existing splits and
input IDs remain unchanged. No optional signed/random Hadamard is selected on
held-out results. Real identities, floating tolerance, sample extrema, integer
error and sufficient static bounds remain separate conclusions.

## Future implementation accounting (not a proof benchmark)

A conditional binary representation of normalization inputs at b instead of25
bits saves (24*L+1)*768*(25-b) bit-field slots across24 full-token normalizations
and the last-token final normalization. This is only layout arithmetic. It is
not a measured Range/PCS saving, and requires independently justified contracts;
changing an input width does not automatically remove every downstream range.
Zero-channel normalization removes (24*L+1) mean witness scalars from this
candidate's mathematical organization, not a measured production commitment.
R2/R3 add no run-time head transform; they can change encoded weight norms,
required ranges and quantization errors. Their field cost is not inferred from
number of matrices fused. Final shared WTE adds589824 last-token affine products
versus38597376 vocabulary products (about1.53% in raw product count), plus its
rounding/bias and eventual proof obligations. Actual time need not follow this
ratio. No proof performance or security conclusion is drawn from these counts.

For a positive encoded B, additionally require isqrt(S+E)+1<=T. This holds
under the stated signed21–25 zero-channel input bounds, but is not silently
assumed when propagating a larger producer bound. The wide reference permits
B=0 outside this interval so a numeric census can continue; that does not satisfy
a production positive-scale contract. Actual minimum B and the conditional
static positivity checks are reported separately.

For a16-bit chunk representation, widths21,22,25 all use two chunks. Their
highest chunk has5,6,9 bits respectively, so the corresponding raw chunk-query
slot count does NOT shrink merely by changing25 to21/22. Table/multiplicity,
reconstruction, sign/endpoint reuse and higher-level storage are excluded from
this simple accounting. Binary bit-slot savings must not be advertised as the
actual current Chunk Range witness or PCS reduction.

`beyond_center` counts in raw range tables compare an integer with the centered
field interval only. Deliberately wide diagnostic values (including the old
promoted residual control and Delta) are not automatically invalid: an actual
implementation may use its existing wide representation. This study neither
removes those mechanisms nor treats every descriptive exceedance as a failure.
