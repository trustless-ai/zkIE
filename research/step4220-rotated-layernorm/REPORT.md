# Step 4.2.20 — No-inverse rotated LayerNorm numeric research

**Research completed; no production adoption or proof generated.** All nine
frozen real inputs / 108 Transformer Blocks completed. The real-arithmetic
identity and float64 implementation checks support removing all 25 runtime
inverse normalization transforms. The new integer model is deliberately a
separate candidate, not integer-equivalent to .18 or .19.2.

Observed residual Hidden States fit signed21, but this does **not** establish a
safe uniform production contract. Fused Q/K ranges, Score capacity and some
Q51 residual bounds remain unresolved for all allowed inputs. Raw logit parity
is mixed: prose500 worsens despite unchanged Top1. Keep the existing production
model and prior research conclusions unchanged pending Jimmy's design decision.

## Scope, source and actual execution

- Base: `b826cdb9e366107e0d7f33922f214a0df16ff1b0`, same new branch
  `step4220-rotated-layernorm`, user-created Draft PR58.
- Full inference executable source: `6e55b738d18459273b5ab0946cb787f1b3f50ae7`.
  [manifest](results/manifest.json) hashes all six executed Python sources.
  Later commits add static postprocessing, aggregates and documentation; they
  do not rerun or change that full inference source.
- GPT-2 snapshot `607a30d783dfa663caf39e06633721c8d4cfcd7e`, exact original
  FP32 weight SHA256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
  Same .18/.19 inputs, EXP/GELU tables and archived FP32 logits. Every new native
  FP32 replay exactly matched its frozen logits before comparison.
- Lengths13,16,60,64,500(two cases),512,997,1024; 1024 is numerical research,
  not a new production bucket. Only active tokens are evaluated: no padded
  production graph, proof, security audit or formal multilayer adapter is claimed.
- Exclusive manager lease `zkie-step4220-20261230`, cpuset0–63, Torch/BLAS1thread,
  no concurrent numerical experiment. Python3 environment uses numpy2.4.6,
  torch2.9.1cpu, transformers5.24.1. Head timings are later isolated samples.
- Full research command exit0, wall 551.869s, CPU 99.63% of one core, peak RSS 13,227,788KiB (12.615GiB). This includes float controls, integer inference and census—not Prover performance.
- 22 research unit/boundary tests passed, 0 failed/skipped. Exact integer
  arithmetic, native shape, signed Floor, zero/near-zero normalization,
  residual translation including ties, real fusion, shared WTE, metrics and
  conditional capacity helpers are covered. No Rust production source changed;
  no Workspace proof regression or proof generation was run for this task.
- The first shell wrapper failed before inference (`/usr/bin/time` missing).
  Its evidence is preserved; the existing Python wait4/RLIMIT_AS wrapper was
  used successfully. No completed full inference was repeated.

[Reproduction](REPRODUCE.md), [algebra/capacity derivation](ANALYSIS.md),
[reference provenance](REFERENCES.md), [execution source record](results/source.json)
and [internal evidence hashes](results/evidence-manifest.json) distinguish actual
measurements from conditional analysis. Raw tensors/weights/token IDs stay on
the authorized machine; public files contain aggregates and hashes only.

## Basis, normalization and static fusion

Rows use R=Q3⊗H256 in native768 dimensions, with column0=1/√768. For u=xR,
u0=√768 mean(x). Only the normalization branch sets coordinate0 to zero;
the residual retains the full u. Dividing z by sqrt(sum(z²)/768+epsilon)
is exactly original non-affine LN rotated by R. No padding/cropping, divisor767,
or ordinary RMSNorm of the full u is substituted.

The candidate reuses Scheme A primitives with exact integers:
`S=sum(z_i²)`, `e=128849`, `d=max(isqrt(S+e)+1,64)`,
`B=464943848//d`, `L_i=floor(z_i*B/4096)`.
Epsilon's effective value is `128849/(768*2^24)`; the encoded correction differs
from the ideal scaled value by −0.01888. B is Q12 but may need21 unsigned bits
at zero input (B=1,295,108); Q12 is not its total bit width. Zero normalization
returns zero; epsilon prevents zero division. The wide reference preserves
out-of-range values without wrapping; extreme inputs can quantize B to zero,
so positivity/nondegeneracy must be separately bounded for a future contract.
No sampled B was zero (all observed B≥36).

Original float parameters are fused first, then encoded once:
`W'=Rᵀdiag(gamma)W`, `b'=beta W+b` for LN1→QKV and LN2→FC;
WTE/WPE and output-producing weights/bias rotate into the same residual basis.
Final head is `Rᵀdiag(gamma_f)Eᵀ`, with bias `beta_f Eᵀ`.
Block fused biases use Q12, attention output bias Q51, final fused head bias
Q24; each policy is explicit. Static encoding uses nearest-even, while existing
dynamic half-offset/Floor operations remain as defined. Eliminating mean and
affine integer rounding changes integer outputs and cannot be called an exact
integer rewrite.

Float64 full-model checks against the native model loaded from the same FP32
weights passed all layers/cases at atol1e−8, rtol1e−10. Maximum hidden residual
was7.081e−12, fused logits9.095e−13, shared-head logits3.979e−13. Native float64
versus native FP32 logits differed by at most1.321e−4. These are implementation
measurements, not interval-certified network roundoff bounds. The real identity
is established algebraically separately. Full rows: [float-equivalence.csv](results/float-equivalence.csv).

## Final-token logits and probabilities

All four modes compare to the **same** 50,257-vocabulary native FP32 logits.
MAE/RMSE/Signed Mean/Max/P99/P99.9 and stable vocabulary Softmax MAE/Max/L1/TV/KL
are in [logits.csv](results/logits.csv). Centered RMSE is computed directly from
`error−mean(error)`, not by subtracting nearly equal squared scalars. TV is
half the probability L1 distance. No inference about raw parity is made from Top1.

| Case | .18 original MAE | .19 inverse MAE | .20 fused MAE | .20 shared-WTE MAE | Fused centered RMSE | Shared centered RMSE |
|---|---:|---:|---:|---:|---:|---:|
| code-16 | 0.286054 | 0.394151 | 0.040385 | 0.046945 | 0.020420 | 0.027171 |
| code-512 | 0.791177 | 0.708225 | 0.669805 | 0.670991 | 0.028046 | 0.039180 |
| multilingual-60 | 0.014768 | 0.014017 | 0.253030 | 0.257649 | 0.021622 | 0.026102 |
| multilingual-997 | 0.272237 | 0.172816 | 0.399825 | 0.395479 | 0.021437 | 0.034106 |
| numbers-1024 | 0.835249 | 0.861147 | 0.695572 | 0.689227 | 0.021526 | 0.033970 |
| numbers-64 | 0.148414 | 0.273839 | 0.488506 | 0.485385 | 0.024408 | 0.037610 |
| prior-random-500 | 0.648899 | 0.650230 | 0.815896 | 0.820508 | 0.022300 | 0.026202 |
| prose-13 | 0.324682 | 0.298797 | 0.108755 | 0.098995 | 0.017111 | 0.021348 |
| prose-500 | 0.057065 | 0.635952 | 1.034612 | 1.033597 | 0.046711 | 0.054345 |

| Case | .18 TV | .19 TV | Fused TV | Shared-WTE TV | Fused signed mean | Fused raw RMSE |
|---|---:|---:|---:|---:|---:|---:|
| code-16 | 0.0053800 | 0.0050018 | 0.0065058 | 0.0102837 | 0.039879 | 0.044803 |
| code-512 | 0.0003908 | 0.0003588 | 0.0002548 | 0.0004771 | 0.669805 | 0.670392 |
| multilingual-60 | 0.0078393 | 0.0082630 | 0.0074564 | 0.0103800 | 0.253030 | 0.253952 |
| multilingual-997 | 0.0000334 | 0.0000444 | 0.0001171 | 0.0001591 | 0.399825 | 0.400399 |
| numbers-1024 | 0.0000990 | 0.0001104 | 0.0000972 | 0.0000553 | 0.695572 | 0.695905 |
| numbers-64 | 0.0000407 | 0.0000359 | 0.0000191 | 0.0000217 | 0.488506 | 0.489116 |
| prior-random-500 | 0.0073192 | 0.0072974 | 0.0095364 | 0.0110234 | 0.815896 | 0.816201 |
| prose-13 | 0.0040683 | 0.0041479 | 0.0073555 | 0.0127975 | -0.108755 | 0.110093 |
| prose-500 | 0.0006363 | 0.0002258 | 0.0003268 | 0.0003281 | 1.034612 | 1.035666 |

Top1 agrees with FP32 in9/9 for all four modes. Mean Top5/10/50 overlap is
97.78/97.78/99.56% for fused20 and97.78/96.67/99.56% for tied20; .18/.19 are
97.78/96.67/100%. Nine fixed inputs do not establish general accuracy.

The historical prose500 .18→.19 raw MAE .057065→.635952 is largely a common
shift (signed mean .056216→.635952), while centered RMSE rises .028926→.036526.
The new fused path has MAE1.034612/centered RMSE.046711: this is a genuine
regression in raw parity, despite a small probability TV. numbers64 centered
RMSE improves to.024408 from.032220, although its raw MAE rises. Softmax's
invariance to a common offset explains why these metrics differ; it does not
excuse the raw error or guarantee probability accuracy. Full historical frozen
comparisons are retained in [historical-logits.csv](results/historical-logits.csv).

## Layer ranges and same-basis error

All residual/input/output samples fit signed21 Q12; signed22 provides one
additional **sample** bit, not an authenticated global guarantee. Compared to
.18 original max12,297,073/signed25, the new maximum absolute residual output
is736,723/signed21 (the .19 rotated-storage maximum was737,020). No extra
layer-boundary rescale or clamp was used. The following aggregates cover all
nine cases; [ranges.csv](results/ranges.csv) contains min/max, absP99/P99.9/P99.99,
shape, fraction bits, minimum signed width and sample+2-bit suggestions for
all6,669 recorded stage rows. [historical-ranges.csv](results/historical-ranges.csv)
keeps old stage bases explicit; different-basis coordinates are not subtracted.

| Layer | LN1 input min/max | LN2 input min/max | Block output min/max | Output signed bits |
|---|---:|---:|---:|---:|
| 0 | -5,035 / 4,667 | -27,826 / 26,568 | -52,915 / 52,120 | 17 |
| 1 | -52,915 / 52,120 | -56,489 / 58,943 | -132,933 / 134,977 | 19 |
| 2 | -132,933 / 134,977 | -133,298 / 135,263 | -616,377 / 616,429 | 21 |
| 3 | -616,377 / 616,429 | -615,749 / 615,436 | -657,151 / 656,833 | 21 |
| 4 | -657,151 / 656,833 | -656,262 / 656,244 | -688,843 / 688,344 | 21 |
| 5 | -688,843 / 688,344 | -688,692 / 687,404 | -707,443 / 705,920 | 21 |
| 6 | -707,443 / 705,920 | -708,015 / 705,795 | -718,788 / 716,047 | 21 |
| 7 | -718,788 / 716,047 | -719,451 / 717,640 | -726,567 / 724,018 | 21 |
| 8 | -726,567 / 724,018 | -728,325 / 726,145 | -732,222 / 729,481 | 21 |
| 9 | -732,222 / 729,481 | -733,665 / 731,971 | -733,829 / 732,061 | 21 |
| 10 | -733,829 / 732,061 | -736,482 / 733,883 | -736,723 / 730,082 | 21 |
| 11 | -736,723 / 730,082 | -303,036 / 288,282 | -383,688 / 383,195 | 20 |

LN1 normalized values are[−20,993,20,033], LN2[−20,789,19,711], both observed
signed16; Final normalized[−17,866,18,115]. The fused following Linear absorbs
Gamma/Beta: there is no separate new affine LN output to miscompare with old LN.
Hidden/LN errors use the rotated native FP32 reference; pre-affine normalized
errors use rotated non-affine native LN. Per-layer data are in
[layers.csv](results/layers.csv). Maximum hidden coordinate error19.0517 and
maximum LN2 normalized error1.24759 are real accumulated numeric differences,
not float-equivalence failure. They are not averaged away by the logit summary.

Attention probability comparisons use all valid causal elements, every head and
layer. Maximum probability error.267425, maximum row L1 .543192; row-sum
shortfall is at most8/32768=.000244141. These worst cases are not vocabulary
Softmax metrics and are reported separately. No aggregate claim of unchanged
attention probabilities is made.

## Capacity findings and unresolved formal adaptation

All actual recorded integers fit int64 and the centered Goldilocks interval;
that empirical fact alone is insufficient. The reference uses Python integer
fallback for wide arithmetic and never clips to make a test pass.

- Q/K/V sample widths are29/31/29. In particular K reaches−564,636,055,
  outside the current signed29 contract; preserving a signed21 residual stream
  does not preserve all old contracts. Observed Score abs≤718,304,665,960,600,706;
  Q51 residual abs≤404,885,523,418,172,234. No production range was changed.
- From the defined zero-RMS calculation, |L_i|≤113512 and ||L||₂<113540
  integer units, independent of observed extrema. Actual encoded weights give
  per-channel bounds using the minimum of L1-box and Cauchy–Schwarz bounds.
  These are conditional arithmetic guarantees, not already authenticated
  rotated-model relations.
- A signed21 input needs up to50 unsigned radicand bits, signed22→52,
  signed23→54, signed24→56, signed25→58. Observed radicands need48 unsigned
  bits, but neither that observation nor the old LN1 Sqrt40/LN2 Sqrt48 settings
  supplies a universal signed21/22 contract. Adjacent root arithmetic also needs
  its derived capacity. B's allowed total width must cover zero/near-zero rows.
- Even the tightened static per-head Q/K dot-product bound exceeds the centered
  field limit in every layer. This sufficient analysis does not prove that
  overflow is attainable; it means it does not certify the old single-field
  Score contract. Further joint bounds, precision/design changes or a wide
  arithmetic strategy would need a separate decision. None is implemented here.
- Under deterministic row sum≤32768, Q51 attention projection sufficient bounds
  fail in layers10/11; signed21 aligned residual also fails there, signed22 in
  layers9/10/11. Production-style symmetric normalization tolerance must use
  32768+τ instead; see the supplemental contract table, not only the deterministic
  computation table. Generic signed25 Q12→Q51 alignment itself reaches2^63,
  above the centered limit. Thus observed signed21 is not yet a complete
  layer-to-layer producer/consumer guarantee.
- MLP/FC/final-head conservative bounds stay well below the centered limit in
  this encoded-array analysis. Residual integer translation
  `floor((2^s X+P+2^(s−1))/2^s)=X+floor((P+2^(s−1))/2^s)` is exact conditional
  on no overflow/saturation/extra rounding. Boundary tests cover negative ties.
  Reordering could avoid a wide temporary but was **not** applied to production
  or substituted for the main candidate's existing ordering.

[static-capacity.json](results/static-capacity.json) preserves the initial box
bounds; [head-study.json](results/head-study.json) tightens them with the norm
bound. [contract-capacity.json](results/contract-capacity.json) separately applies
τ=4+T from the existing Q14/Q15 normalization configuration at16/64/512 and
numeric-only1024. Failed sufficient bounds are neither sample overflows nor
impossibility proofs. No sample maximum has been promoted into a constraint.

## Final head and physical WTE sharing

Fused head uses L(Rᵀdiagγ Eᵀ)+βEᵀ. The shared alternative uses
`h=floor(L A/4096)+c`, `A=RᵀdiagγR` encodedQ12, `c=βR` encodedQ12, then
`h E'ᵀ` with **the very same ndarray** E'=quantize(WTE R) used by embedding.
Both are real-equivalent; the second introduces a dense affine operation and
extra integer rounding. Its table is not equal to the fused head:38,586,226 of
38,597,376 encoded entries differ. Logical tying alone cannot share those arrays.

| Beyond common rotated embedding | Fully fused head | Physically shared WTE |
|---|---:|---:|
| Extra int64 static bytes |309,181,064|4,724,736|
| Last-token multiply-accumulates |38,597,376|39,187,200|
| Extra dynamic conversion |none|768 Q24→Q12 Floor values|
| Warm research head median,27 samples |0.101358s|0.102248s|

The shared option saves304,456,328 extra static bytes (98.47%) in this int64
representation; common embedding308,779,008B and position table are excluded
from both extra counts. Timing excludes common normalization/static preparation,
uses three alternating samples per case, and exactly rechecks both saved logits.
The ~0.9ms difference is not a production benchmark or proof-cost prediction.
Actual array hashes, quantization max errors and conditional head bounds are in
[head-storage](results/head-storage.json) and [head-study](results/head-study.json).

Shared WTE has larger centered logit RMSE in every one of these nine cases and
usually larger vocabulary TV, though not uniformly; e.g. numbers1024 TV improves.
**Recommendation:** retain the fully fused path as the simpler numerical-quality
research reference. Retain shared WTE as a measured storage candidate when the
~290MiB saving is worth its extra affine/rounding and observed error. Neither is
ready for production adoption: range contracts and accuracy acceptance require
Jimmy's decision. A future proof would need to bind the dense A/c and its
conversion while genuinely reusing the encoded E' data; no commitment/Opening
saving or proof performance was measured in this numerical task.

## Architecture, preservation and delivery limits

All implementation is under `research/step4220-rotated-layernorm`, reusing
`research/common/numeric.py`, the .18 integer Block and .19 native rotation.
No duplicate production operator, Node API, compiler bucket, default, identity,
transcript, proof format or Cargo change. Directory inventory and research index
are updated. v1.6 pinned Gist `ceb8faa8` was checked at start and before delivery;
no new production norm is adopted, so no historical Gist text is rewritten.

The paper's138/378/447 positional-signal discussion is background, not evidence
that its checkpoint or every mechanism matches this pin. See [PAPER](PAPER.md).
The DeepProve reference pin, differing rotation/normalization choices and license
provenance remain explicit; no implementation was copied or added as dependency.

Not verified: new-scheme proofs/production Node integration, full-model accepted
port contracts, population accuracy beyond nine inputs, interval-certified FP
roundoff, future commitment sharing, or security/binding review. Existing human
binding Review remains separate. Historical .18/.19 outputs and conclusions are
preserved; no unsupported integer-equivalence or global signed21 claim is made.

Final branch/head checks and manager RELEASED confirmation are recorded in
CLOSURE.md. Raw internal evidence is retained; only aggregated data are pushed.
