# Static channel transforms: conditional algebra and integer limits

This is numerical research, not a production range relaxation or protocol study.
All statements below distinguish exact encoding identities from real identities,
rounded candidate behavior, and sufficient static intervals.

## K bias lattice and integer translation

QKV computes `L_Q12 W_Q12 + b_Q12 * 4096`, producing Q24. Therefore an offset c
can be represented by the existing bias contract exactly iff c is divisible by
4096. The midpoint calibration uses integer nearest-even rounding of
`(Kmin+Kmax)/8192` to a bias integer and multiplies by4096. The at-most2048-Q24-unit
midpoint alignment discrepancy is reported through actual post-transform ranges;
no precision change is hidden. Removing the existing K bias is exactly on this
lattice. Centers apply only to channels outside signed29 on calibration inputs.

The Score integer is the Q24 dot product; interpreting it as Q51 accounts for
head-dimension64's square-root8. With a static c per head,
`S'_ij=S_ij-sum_d Q_id c_d`. There is no rounded division in this identity.
The same integer offset applies to every effective key in a row. The existing
research C search is `max(S_i)+a*o`, with a=2^37 and o the first nonnegative grid
step satisfying the normalization test. Max translates exactly, all deltas and
all tested search predicates are identical, so the chosen o is identical and
C' is C minus that exact row offset. Delta, half-offset rescale, clipped index,
EXP output and probabilities are then identical. No assumption that arbitrary
quantized Softmax is real-translation-invariant is needed.

Future/padding positions are excluded and remain probability zero. The fixed
masked Score sentinel is **not** translated along with effective scores; masked
intermediate deltas need not match. C range legality, sentinel tail legality and
Score capacity are separate obligations. Translation may violate a bounded C
contract despite identical probabilities. The numerical full model evaluates
active lengths, not a production padded graph. Explicit boundary tests and
recorded masked-sentinel checks do not constitute production proof validation.

## Q/K inverse scales

Real Q'=QD and K'=(K-c)D^-1 preserve the centered dot product. For absolute
sample maxima a,b, a*b<=M^2 is the symmetric continuous feasibility condition,
M=2^28. The actual signed29 interval is [-M,M-1]; exact positive/negative extrema
must be checked separately, as must rounding. Sample feasibility is not a
static certificate. Only needed channels are changed; others keep d=1.

Power-of-two candidates choose the nearest log2 balance, then quantize original
FP32 weights and transformed biases once to Q12. Odd weight integers divided
by2 generally fail exact representation. Real scales also change quantization.
Consequently these modes are compared numerically, never claimed identical to
the baseline. Every layer is calibrated using that mode's own preceding integer
states, from the same24 calibration cases. All12 layer configs are frozen before
held-out evaluation. Failed held-out bounds are recorded; no further fit occurs.

## V / output weight inverse scales

Only calibration V channels violating signed28 get e=1/2, with matching V bias
and output-weight row multiplied by2. Real `P VE E^-1 W = PVW`; Q12 quantization
can destroy integer equality. The same original float weights are transformed
before one quantization; no double-quantized parameter is used as the candidate.
A halved observed V does not halve the final projection bound: the corresponding
weight row doubles. Static sums of absolute products can remain unchanged or
increase. A single halving can still be insufficient; no recursive tuning on
held-out cases is performed.

## Capacity and unchanged limitations

Residual half-offset rescale commutes with adding an integer Q12 skip, including
negative ties. The reused wide reference checks both orders on every block.
Signed25/Sqrt58 LN remains conditional on the input contract and is not enabled
in production (input_bits<=24 remains). The old quotient_bits+shift<=61 guard is
not altered. First11 probability outputs remain Q15 and final output Q12.

Static analysis uses the prior independently derived LN energy bound and actual
transformed quantized weights, not calibration extrema. It checks Q/K/V, Score,
C candidate/sentinel, Context and projection separately. A sufficient interval
failure is not an impossibility theorem. Conversely, a successful sample cannot
supply a missing authenticated input contract. No runtime scaling node, witness,
PCS or proof-cost measurement is introduced.

## Padded/fixed sentinel distinction

For B=2^62, the old fixed masked Score is -B. On an effective row its masked
Delta is -B-C, not a translation-invariant value. Its converted grid must map
to the zero tail for reuse of the former masked-table representation. The
postprocessor computes this condition from every recorded C minimum using the
same integer half-offset rule, alongside C in[-B,B+2^55]. Numerical future
probabilities are independently zero by the active causal loop; a successful
masked-tail diagnostic is not a compiled padding test. Completely inactive
rows are not evaluated by this numeric runner and remain unverified here.

Calibration feasibility diagnostics contain continuous floating balancing
scales. The independent report recomputes a*b<=M^2 using exact Python integers,
and labels all general-real scaled endpoints as floating diagnostics. Actual
integer encoded Q/K ranges are always measured after quantization. Static
capacity tables do not rely on these floating feasibility flags.

RNE bias tie caveat: RNE(x-n)=RNE(x)-n does not hold for every odd integer n at
exact half ties. The K-only encoder asserts exact equality of the resulting
Q12 bias with the intended old integer bias minus c/4096. An unsupported tie
would stop the experiment, not silently claim translation equivalence. All
actual calibrated centers must pass this assertion. A dedicated synthetic test
records this distinction. General QK candidates explicitly permit quantization
changes and are measured separately.

For exact asymmetric signed limits, the calibration report also computes rational
D bounds: lower=max(0,-Kmin/M when negative,Kmax/(M-1) when positive),
upper=min(M/(-Qmin) when negative,(M-1)/Qmax when positive).
A positive continuous scale exists only when lower<=upper (with the appropriate
zero-only exceptions). These are exact rational diagnostics before quantization,
not replacement output contracts. They explain when even a real inverse scale
cannot fit a pair's measured span; encoded integer results remain separately
checked. Fraction arithmetic avoids near-boundary float comparisons in reporting.

The report also checks the stronger center-free interval diagnostic: a K span
of width w needs d>=w/(2M-1), even if its center could be freely chosen. Compare
that rational lower bound with the Q-derived upper bound. This concerns fixed
observed upstream activations for that candidate, not every possible upstream
reparameterization or all model inputs. It is not a global impossibility claim.

## Existing bias representation inspected

`models/gpt2-124m-block/src/model/qkv.rs::new_with_output_fraction` accepts
Q12 bias integers, aligns them with a checked multiplication by
`2^(output_fraction_bits-12)`, and derives the static Linear bias Range from the
actual aligned values. The inspected natural Q24 path therefore requires the
4096 lattice used here; there is no newly introduced fractional precision.
`linear::new` / static-column bounds still require capacity checks. The research
encoding table reports actual QKV bias and weight widths after each transform;
representability is not a claim that a complete transformed Model constructor
or all consumer ranges pass. Production remains untouched.

The VO table separately compares `Round(2*W_float*4096)` with
`2*Round(W_float*4096)`. These need not agree. Halving V and doubling a float WO
row before quantization preserves a real identity, not necessarily the old
integer arrays; exactness flags and changed-entry counts distinguish this.

The active-row production C search was also inspected in
`causal_softmax/compute.rs::compute_with_length`: it uses `max + offset*step`
and the first offset with row sum<=target, as the reference does. Production
uses the clip magnitude12 as its search upper endpoint; the historical numeric
reference uses16. At offset12 every valid score is<=max, so every lookup is the
zero endpoint. Monotonicity therefore gives the same first feasible offset in
both searches. The conservative2^55 C margin used in the report remains the
existing contract, not a claim that the full16 search endpoint is necessary.
`numeric-contracts.csv.gz` checks saved per-row-sum extrema against the existing
recommended tolerance ceil(2*2^Fout/2^14)+bucket, plus observed Score/C bounds and
valid-delta nonpositivity. It is a numerical audit, not a proof-path execution.
