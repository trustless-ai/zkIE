# Step4.2.20.2 — Unrotated GPT-2 and residual precision

**Completed numerical research; no production adaptation or proof was performed.**
All381 cases completed. Residual reordering is exact, and observed Q12 residuals
fit signed25. This does **not** establish a closed full-model signed25 contract:
existing Q/K/V contracts already fail on some samples, and conservative static
producer bounds do not imply signed25 consumers. A last-layer Q12 probability
candidate improves arithmetic headroom but does not resolve those dependencies.

## Scope and distinction

The study separates three questions: exact residual arithmetic, observed model
accuracy/ranges, and static producer-to-consumer capacity. Exact reordering does
not imply that a signed25 production contract is established. A lower output
precision's result is not described as identical to the old integer model.

The381 fixed cases comprise the nine .18 historical cases,300 unique generated
bases and72 paired controls from .20.1. The latter include repeat12423; neither
repeated prefixes nor historical replays are counted as independent natural
samples. Model/weight/tokenizer/input pins are unchanged. The reference evaluates
active lengths8–1024;1024 is research, not a production bucket extension.

The first11 blocks retain Q15 probabilities. Block11 candidates use Q15/14/13/12,
with Q24 V, Q12 weights and natural Q51/50/49/48 projection. Each table is directly
quantized from exp; no Q15-table downscaling. Scheme A retains mean/sqrt/reciprocal
and Normalize/Affine Floor, epsilon128849, target464943848. Width25/Sqrt58 is an
analyzed candidate, not a new production instance. Final LN and original shared
WTE produce last-effective-token Q24 logits.

## Sources and evidence

- Accepted base484059349acecb8492cd64471b1fdcb86f747be6.
- Initial Q15 baseline runner6a389925; its low-precision caller error and excluded
  candidate outputs are preserved in [ERRORS.md](ERRORS.md).
- Corrected inference runnerf5540f2b. Valid Q15 work is reused only after hashes,
  original logits and residual check records are checked. All lower-precision
  candidates are recomputed with explicit table/precision agreement.
- Subsequent analysis has a separate pinned commit/source manifest. Final delivery
  adds aggregate data/documentation, not an unrecorded inference change.
- Internal evidence `/data/zkie/zkie-step42202-evidence`; large weights/hidden/logit
  arrays are not published in Git. See [reproduction](REPRODUCE.md).

## Mathematical findings

[ANALYSIS.md](ANALYSIS.md) gives the integer derivation and exact bounds.
Residual translation is exact for all integers, including negative ties. It
avoids the Q12 skip's promotion to Q51, but Projection and conversion still need
safe independent bounds.

Conditional on an enforced signed25 input, Scheme A's radicand bound is
216,172,769,229,011,729<2^58. Even the loose unsigned square accumulation is below
the centered field limit, so this argument does not rely on circular output
assumptions. |Normalize numerator|<=464,943,847 and z in[-113512,113511].
The existing production model explicitly rejects input_bits25; no guard was
changed. Sqrt58 and a sufficiently bounded mean/scale are mathematically
compatible with the inspected generic integer arithmetic, not production-tested
as a new configuration.

For a signed25 conversion quotient, shifts39/38/37/36 require combined widths
64/63/62/61. Only the last passes the current61-bit Graph guard. Static weight
bounds may require a larger quotient than observed samples; those two facts are
reported separately. Conditional LN energy bounds and actual quantized static
weights are analyzed alongside simple intervals and retained V contracts.

## Test scope and exclusions

New research tests cover signed/tie/boundary translation, wide arithmetic,
floor-mean variance, normalization, static guard arithmetic, precision/table
mismatch, all shared original/reordered block intermediates on a synthetic case,
and the LN energy bound. Existing independent wide-reference tests are reused.
No Rust production code was changed, so no Workspace proof regression or model
proof was run. This is not a security/binding audit.

Actual saved old hidden states and Q24 logits are compared at every layer/case;
old full intermediate tensors were not retained for all381 cases. All new
intermediate ranges are recorded, both residual orders are checked elementwise,
and a synthetic old/new reference composition test checks every saved stage.
Historical per-layer FP32 error aggregates are reused; the372 new-corpus native
hidden arrays allow direct per-layer comparisons. Lower-precision final-hidden
FP32 errors for the nine historical cases cannot be reconstructed from their old
stage-error aggregates alone; their full-vocabulary FP32 logit comparisons are
complete. No unavailable measurement will be labelled as verified.

## Completed measurements

The corrected four-worker run and postprocessing exited0. There are42,452 active
tokens,4,572 original-precision blocks and1,143 additional final-block variants.
391,237,632 archived hidden elements match the reordered Q15 path exactly;
978,094,080 residual equation elements pass. All381 original last-token logits
match exactly. All four precisions also have identical token0 final hidden
states: a one-entry causal row has probability exactly one. These are numerical
checks, not production proof claims.43 valid Q15 case results were reused with
recorded source/hash validation; invalid initial low-precision candidates were
excluded (ERRORS.md).

Case-weighted last-token full-vocabulary metrics against the same native FP32
reference follow. Paired controls remain separate from the300 base inputs.
RMSE is centered per case before averaging; raw MAE retains common logit shifts.

|Population|P bits|MAE|Centered RMSE|Probability TV|Top1 matches|Top10 overlap|
|---|---:|---:|---:|---:|---:|---:|
|base300|12|0.79455810|0.02451746|0.00451457|294/300|0.989667|
|base300|13|0.79111143|0.02431206|0.00450974|294/300|0.990000|
|base300|14|0.78156643|0.02424928|0.00451028|294/300|0.990333|
|base300|15|0.78846972|0.02435574|0.00449941|294/300|0.990333|
|historical9|12|0.21729074|0.02348175|0.00281086|9/9|0.966667|
|historical9|13|0.38304056|0.02370926|0.00287541|9/9|0.966667|
|historical9|14|0.36413009|0.02364159|0.00287091|9/9|0.966667|
|historical9|15|0.37539377|0.02367236|0.00286743|9/9|0.966667|
|paired72|12|0.53785242|0.01765175|0.00496376|71/72|0.988889|
|paired72|13|0.53528435|0.01756592|0.00480634|71/72|0.990278|
|paired72|14|0.53667443|0.01755107|0.00480884|71/72|0.990278|
|paired72|15|0.53638386|0.01758501|0.00496242|71/72|0.990278|

All candidates preserve original-integer Top1 on381/381 cases; this does not imply
identical logits or probabilities. Full per-case RMSE, signed mean, maximum,
Top5/10/50 and changes are in [case-metrics.csv](results/case-metrics.csv).
The nine historical rotated comparisons are in
[historical-rotated-comparison.csv](results/historical-rotated-comparison.csv);
no372-case rotated result is invented. On300 bases, Q14 has slightly lower raw
MAE than Q15; Q12 has somewhat larger raw MAE and centered error. The historical9
favor Q12 raw MAE, illustrating that no universal accuracy winner is established.

## Observed limits versus static contracts

All sampled input/shared/output Q12 states fit signed25; the largest is12,582,557.
All sampled LN radicands fit58 bits. The full exact extrema and outlier counts
are in range-extrema.csv and the382,524-row compressed stage table. In contrast,
retained signed29 K fails in blocks3–8 and10, Q fails in block4, and signed28 V
fails in blocks9–11. Block4 K reaches656,529,147; final-block V reaches229,427,606.
These wide-reference values were retained, not clipped. Thus simply widening LN
and changing the final probability precision cannot make existing full-model
contracts valid. repeat12423 is included without filtering.

For block11/T512, assuming the **retained signed28 V contract**, projection bounds
for Q15/14/13/12 are respectively12,102,019,236,625,383,424;
6,144,032,081,593,761,792;3,165,038,504,077,950,976;
1,675,723,399,818,641,408. Q15 exceeds the centered Goldilocks interval; lower
precisions improve it. But this V assumption is violated by actual full-model
samples and cannot be used as a full-model certificate. The independent LN
energy/weight alternative is wider; see static-projection.csv. Even the retained
V bound requires a26-bit conversion quotient, making Q12's26+36=62 exceed the
current61-bit Graph guard. A hypothetical signed25 quotient would pass25+36=61,
but its static producer implication has not been established. Other blocks also
need review; sample guard diagnostics are not static guarantees.

Embedding using all quantized WTE/WPE entries has interval[-19996,17451], signed16.
The conditional final-LN/shared-WTE Q24 head interval is
[-99467409160,99045030244], safely centered. This does not prove the preceding
residual input contract. The same physical Q12 WTE array/hash is used for both
embedding and head (static-embedding-head.json).

Conditional Scheme A signed25/Sqrt58 is a reasonable **future configuration
candidate**, not accepted production support. Under independently bounded gamma,
the common Normalize/Affine Floor widths may be tightened (ANALYSIS.md).
range-slot-estimate.csv separates row and element logical bit slots; these are
not physical commitments, measured costs or additive savings. No proof-cost
benchmark was run.

## Recommendation and remaining work

Retain the exact residual reorder as a research-supported arithmetic identity.
Keep original Q15 as the accuracy reference; Q12 final attention is a useful
capacity candidate, not a drop-in certified solution. Unrotated shared-WTE
numerical inference works with wide integers on this corpus. A formal full-model
signed25 implementation is **not yet justified**: producer closure, expanded
Q/K/V contracts, associated Score/Softmax capacity, and rescale guard support
remain future decisions. Failure of these sufficient interval bounds does not
prove mathematical impossibility. No clamp, sparse layout, mixed channel widths,
rotation or production modification was introduced.

## Validation and delivery evidence

Ten stage tests and seven existing independent numeric tests passed (logs in
results/). Coverage includes signed ties, boundary/overflow arithmetic, original
and reordered intermediate equality, precision/table mismatch rejection and
conditional bounds. Table generation checked50- and80-digit Decimal results for
786,436 entries, with exact archived Q15 agreement. Four final worker wall times
were1854.14/1584.73/1748.92/1608.69 seconds, not proof timings.

The executed inference source is f5540f2b; final analysis source is
5ad549e36d7db95789cf53638058238eb67bce75. source-manifest.json records full hashes,
versions and worker provenance; evidence-manifest.json indexes internal original
logs/data, including retained failed attempts. Final delivery changes only
aggregates/docs. Large tensors and weights stay on the authorized machine.

Directory review: Research and shared research numeric code only; production
Core/Graph/Engine/Models unchanged. New files follow the research directory;
workspace.md/directory-tree.txt and research indexes are updated. v1.6 Gist
ceb8faa8eecbc0fbde793c76d349c18a414be54a remains unchanged because no architecture
norm changed. No Rust Workspace/proof run, production padding execution, or
formal1024 bucket support is claimed. Full reproduction commands and exclusions
are in REPRODUCE.md and ANALYSIS.md. Machine closure is recorded separately.

## Local statistics correction after c7e22df

The range-slot estimator mistakenly serialized `bucket=b` (input bit width).
It now uses `bucket=bucket`. Regenerated from the actual estimator loop using
local archived static-ln.json; no model inference, proof or remote resources.
All12 rows retain exactly the same numeric cost fields;11 bucket labels change
(the T16/input16 label was already correct). Each bucket has three rows for
input16/Sqrt40, input19/Sqrt48 and input25/Sqrt58.

|Bucket|Rows|signed25 input+mean slots|signed25 sqrt slots|conditional common Floor slots|
|---|---:|---:|---:|---:|
|T16|3|307600|839680|835584|
|T64|3|1230400|13120|3342336|
|T512|3|9843200|104960|26738688|
|T1024|3|19686400|209920|53477376|

T16 retains the existing T×256 row fallback; other listed buckets use T rows.
These remain theoretical logical bit slots, not measured proof costs. The
14,942,208-slot conditional T512 difference and all previous numerical research
conclusions are unchanged. Three new local regression tests pass; the earlier
17-test record is historical and was not rerun. See test_range_slots.py and
results/tests-range-slots.log. Existing evidence manifests remain historical;
the corrected CSV is reproducible from this fix's source and archived bounds.
