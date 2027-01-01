# Exact arithmetic, conditional capacity and unresolved contracts

This is numerical research, not a proof implementation or a security review.
All bounds below concern ordinary integers before reduction modulo a field.
A derived bound is usable only when its stated upstream premises are enforced.
A sample maximum is never substituted for such a premise.

## Residual order

For integers X,A, d=2^s>0 and h=d/2, write A+h=dq+r with0<=r<d.
Then dX+A+h=d(X+q)+r, so floor((dX+A+h)/d)=X+q exactly.
This includes negative X/A, all ties and both adjacent integers. Half-offset
Floor maps[-1.5,-.5,.5,1.5] to[-1,0,1,2]; it is not RNE or truncation.
The identity is independent of width, provided the host operations are exact.
Python wide arithmetic handles the old promoted intermediate even when it
exceeds int64. It does not authorize putting that intermediate into one field
cell. The reordered path avoids materializing dX but still needs an independently
safe Projection A and a valid A→Q12 conversion. The final Q12 add must also fit.

The runner checks both orders at every block/residual, and compares all12 block
outputs with the frozen original integer model. Q15 in block11 is the exact
control. Changing only block11 probability precision is a separate quantization
experiment; its changes are not attributed to residual reordering.

## Scheme A signed25 / Sqrt58, row-local and non-circular

Let N=768, x_i in[l,u]=[-2^24,2^24-1], m=floor(sum x/N), d_i=x_i-m,
S=sum d_i², e=128849, t=464943848. All values are integer encodings.

- Mean lies in[l,u]; sum lies[-12,884,901,888,12,884,901,120]. Mean remainder
  is0..767. |d_i|<=33,554,431. Its individual square is at most
 1,125,899,839,733,761; even the deliberately loose sum of768 such bounds is
 864,691,076,915,528,448, safely below the Goldilocks centered limit
 9,223,372,034,707,292,160. Thus the ordinary integer sum/variance reasoning is
  available **before** invoking the tighter bound or normalization.
- Let mu=sum x/N and rho=mu-floor(mu),0<=rho<1. Exactly
  S=sum(x_i-mu)²+N*rho². Popoviciu's interval variance bound gives
  S<=ceil(N*(u-l)²/4)+N=216,172,769,228,882,880.
  This conservative bound plus epsilon is216,172,769,229,011,729<2^58.
  No assumption about the normalized output was used.
- q=S+e; r=isqrt(q); l=max(r+1,64). Since isqrt(e)+1=359, the max64 branch is
  redundant for these constants. r<=464,943,834; the full unsigned58-bit sqrt
  contract has r<2^29. Adjacent squares and the two differences fit in58/30 bits.
  The actual radicand lower bound ensures l>0. B=floor(t/l), so
  0<=B<=1,295,108. For this particular signed25 bound l<=t-13, hence B>=1;
  the existing wider B encoding alone does not imply that fact.
- Because l>sqrt(S) and |d_i|<=sqrt(S), |d_i B|<t (S=0 gives zero).
  Integer Normalize numerator therefore lies[-464,943,847,464,943,847];
  z=floor(d_i B/4096) lies[-113,512,113,511]. Floor remainder is0..4095.
  Numerator signed30 and quotient signed18 suffice under these established
  relations. Their rescale equality/difference bounds are well within the field.
- For authenticated per-channel gamma g and beta b, the exact affine interval is
  [floor(min(zlo*g,zhi*g)/4096)+b,
   floor(max(zlo*g,zhi*g)/4096)+b]. `static-ln-affine.csv` applies actual Q12
  weights. The numerator bound is113,512*|g|, not the input25-bit Cartesian
  product. Gamma/beta precision and Floor are unchanged; epsilon is the same
  encoded128849/(768*2^24), not a newly approximated epsilon.

This establishes a **conditional local arithmetic capacity**, not that every
preceding producer fits signed25. Rows are independent, so these bounds hold
for T16/64/512/1024;1024 is research only. Number of rows changes storage, not
per-row integer magnitude. No production padded graph is instantiated here.

### Existing implementation and possible future configuration work

`models/gpt2-124m-block/src/config/precision.rs::validate_layer_norm` explicitly
rejects input_bits25 (`2..=24`). Its variance formula already uses the same
non-circular interval variance bound. Core `division/integer_sqrt.rs::ranges`
accepts even58 (limit60). The existing `floor_config` conservatively uses encoded
B and gamma bounds, yielding numerator/quotient widths44/32 for input16,
47/35 for19,53/41 for25. Those are not the tight Normalize bounds above.
`output_limit` already calls Graph `normalized_affine_bound`; the internal Floor
configuration does not yet distinguish Normalize from Affine's actual static
weights. Nothing in this research changes that code or claims it accepted25.

If the existing authenticated |gamma|<=65536 premise holds, a **single shared**
Floor configuration for both Normalize and Affine can conditionally use signed34
numerator and signed22 quotient: max affine numerator113512×65536=7,439,122,432
and quotient magnitude at most1,816,192. Normalize's smaller signed30/18 fits
inside it. This avoids requiring separate per-stage Floor implementations.
At T512, replacing two signed41 quotients by22 would remove14,942,208 logical
bit-plane slots before chunk encoding/reuse; this is an arithmetic storage
estimate, not a measured proof optimization. Actual gamma/beta bounds and the
independently verified mean/scale prerequisites must be carried into any future
configuration change. Beta is added after the Affine Floor and needs its own
output interval; it is not silently included in the quotient.

Core `floor_division.rs::ranges(29)` also accepts the scale divisor width: its
44-bit numerator/product and24-bit quotient cover t, l*B and B; remainder/slack
use29 bits. The coarse D*B Cartesian product stays below2^53. The square-root
relation differences and partial row sums stay below the centered limit.

The ordinary mean contract in Core `constant_divisor.rs` would derive signed35
sum/signed25 mean and bounded remainder. Generic interval propagation in
`model/graph/layer_norm.rs` remains conservative. A future implementation must
carry the authenticated input/mean/scale premises to any tighter ranges rather
than deleting their checks. Existing `range`/division/graph guards still apply.

`range-slot-estimate.csv` lists logical bit-plane slots only, separately for
row-domain sqrt/mean and element-domain input/Normalize/Affine. It is **not**
a PCS/witness memory benchmark: actual Chunk Range, reuse, virtual input,
minimum backend domains and Stacking can change physical cost substantially.
The current T16 fallback still uses a feature-domain row relation (T×256);
the CSV reflects that layout rather than assuming native T rows. These separate
protocol/port budgets are not additive: shared input/mean ranges may overlap and
be reused. No estimate here is a measured proof saving.

## Attention, conversion and full-block closure

For signed29 Q/K, |Score|<=64*2^28*2^28=2^62 is the retained independent
contract. Actual LN-affine→QKV weight interval propagation is also computed;
it is generally much looser and does not automatically imply signed29/28.
Those Q/K/V ranges cannot be assumed solely from observed inference.

A stronger, separately labelled conditional energy bound avoids multiplying
independent maximum LN outputs. From B²S<t², for each linear column w define
v_i=(x_i-A)B. Then ||v||2<t, and after both LN Floors,
Y_j = sum(v_i*gamma_i*w_ij)/2^24 + sum(beta_i*w_ij)+bias_j + error,
where |error| <= sum|gamma_i*w_ij|/4096 + sum|w_ij|.
Cauchy–Schwarz bounds the first term by
`t*sqrt(sum((gamma_i*w_ij)^2))/2^24`. The script takes upward integer
square-root/ceil bounds; no floating underestimated bound is used. This is a
consequence of the independently bounded Scheme A relations, not a sample
estimate or a new production constraint. `ln_energy` is reported alongside
interval and retained-V-contract bounds, not silently substituted into a proof.

Given enforced V bounds b_j, nonnegative P and an enforced normalization upper
bound sumP<=2^f+tau, |Context_j|<=b_j*(2^f+tau). With authenticated W,bias,
|Projection_k|<=sum_j b_j*(2^f+tau)*|W_jk|+|bias_k|. All partial-product and
partial-sum absolute bounds are below this same sum-of-absolutes bound.
The table uses the existing sufficient tau=ceil(2*2^f/2^14)+T, not the tighter
inference-only observation sumP<=2^f. Both retained signed28 V bounds and
independently propagated actual-weight LN/QKV intervals are shown. A failed
conservative bound is an unestablished contract, not proof of impossibility.

Block11 f15/14/13/12 yields Projection Q51/50/49/48 and shifts39/38/37/36.
For a symmetric signed25 conversion quotient, the existing configured Rescale
`quotient_bits+shift<=61` guard permits only25+36=61. At higher f, that
specific configuration is rejected. This guard result is separate from whether
actual/static Projection bounds fit that quotient or the centered field.
`rescale_check` mirrors both this guard and linked-source difference capacity;
it does not call or alter a proof. A smaller quotient can work at higher
precision only if independently established. Lower f reduces raw magnitude,
not the dequantized worst-case bound, and cannot by itself certify Residual25.

For a valid signed25 skip, blindly combining independent symmetric bounds
`2^24+|rounded Projection|` does not fit signed25. Correlation-aware tighter
producer bounds or a different explicit consumer contract would be needed.
Under the retained signed28 V contract, block11/T512 Q12's current conservative
weight bound requires a signed26 quotient:26+36=62. This is rejected by the
Graph wrapper's61-bit sum limit, although the aligned Core interval-difference
bound2^62-1 is below the centered field limit and Core Range accepts width62.
That suggests a **future guarded configuration-extension candidate**, not a
change made or tested in production here. It still does not establish V's
premise across all12 blocks or close the signed25 residual producer contract.
Forcing a signed25 quotient solely because the samples fit would be invalid.

The same issue applies to the second residual. `static-projection.csv` records
this failure rather than silently clamping, wrapping or accepting an empirical
bound. The original LM head uses exactly the same quantized Q12 WTE array as
embedding, and final Floor Scheme A + Q12 WTE yields raw Q24 logits.

## Precision experiment semantics

Only the final block changes P output precision; EXP input stays Q14 and range
[-12,0]. Tables are directly RNE-generated at each output scale, checked at
50 and80 decimal digits over all entries; Q15 matches the archived table
exactly. The shared research C search selects the smallest offset whose row
sum is at most that table's unity value. It retains all original causal zeros.
The last-layer original FP32 bias encoded Q51 is exactly divisible by2^(15-f)
for all candidates (asserted), avoiding a hidden bias-rounding difference.
Final block stages after P are recomputed; blocks0–10 are exactly reused only
after the full reordered Q15 pass matches the archive. Unchanged original
integer computation is a baseline, not an assertion of identical native FP32.

Historical rotated integer comparisons cover nine old inputs only. No rotated
372-case model is invented, and no new rotation, mixed channel widths or sparse
representation is introduced. All empirical statements retain their sampling
limits and are not formal full-model bounds.

### Table rounding check

Python's [Decimal.exp specification](https://docs.python.org/3/library/decimal.html#decimal.Decimal.exp)
provides correctly rounded half-even results. At50 digits, each initial/step exp
and multiplication has relative error below10^-49 here (normal positive numbers,
no under/overflow). At most196608 recurrence steps give relative error below
5×10^-44, including the rounded step's repeated use; after scaling by at most
32768, absolute error is below10^-35. The measured minimum distance to an integer
half-point across786436 entries is5.8513567651×10^-8, safely separated from that
conservative arithmetic bound. An independent80-digit generation agrees at every
integer entry. Endpoint x=0 is assigned exactly. This is a finite-table numerical
rounding justification, not a claim that a commitment proves transcendental exp.


### First-token invariance under the final probability precision change

For causal token0 there is exactly one valid attention entry. The smallest-offset
C search chooses C=X00, and the table value at zero is exactly2^f. Therefore
P00/2^f=1 at every candidate precision, Context=V0*2^f and the Projection integer
is the Q15 version divided exactly by2^(15-f), including the asserted exactly
representable bias. The following half-offset conversion to Q12 is consequently
identical. LN2 and the MLP are row-local, so the complete final-block token0
hidden row remains identical across all four candidates. This explains why
reducing the precision of the large negative token0 Projection need not itself
introduce a numerical error at that position. Later rows have multiple valid
probabilities and can change. The postprocessor checks this invariant for all381
saved final-block rows; last-effective-token logits remain a separate comparison.


### Statistical representation

Recorded min/max and signed widths are exact Python integers. Quantiles inspect
all elements but use float64 conversion/interpolation for reporting, so very
large Q51 integer quantiles are rounded display values. They are not used in
capacity derivations. Aggregated maxima of per-case quantiles are explicitly
labelled and are not pooled population quantiles. Logit metrics compare the same
last effective position and fixed native FP32 vocabulary vector.
