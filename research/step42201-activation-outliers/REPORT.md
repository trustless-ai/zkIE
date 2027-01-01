# Step 4.2.20.1 — Activation Outlier Investigation

**Completed numeric research; no production adoption or proof generation.** Same
Draft PR58, base `ea9e0856093fdac2116d59186f53555d60f18b09`. Original unrotated
GPT-2 124M, unchanged .18 wide integer reference and checkpoint. The main result
is a stable extreme first-position pattern in the300 base cases, **but a paired
repeated-token counterexample disproves a token0-only narrow-range rule**.
Fixed-channel mixed widths remain a research possibility, not certified ranges.

## Coverage, provenance and checks

- 300 unique base sequences, six categories of50;72 separately labelled paired
  controls;372 complete FP32/integer runs,4,464 Blocks,38,766 valid token positions.
  The base population has33,390 positions and307,722,240 hidden scalar observations
  per numeric mode. All12 layers/all positions/all768 channels are retained.
- 231 distinct first Token IDs among the300 bases. Category distinct-first counts:
  prose32, code32, numbers28, multilingual50, random50, repeated50. These counts
  overlap across categories. Multilingual first tokens are explicit numeric
  prefixes; generated templates are not an IID natural-language corpus.
- Lengths8/13/16/31/60/64/96/128/256/500/512/997/1024; exact generated IDs, labels and
  seed4220101 are in [cases.json](results/cases.json). No old case is counted as
  a new base. Pair roles and limitations are in [METHOD.md](METHOD.md).
- 8 new research tests and7 existing wide-reference tests passed. A separate
  historical code-16 replay matches .18 **all12 integer hidden states, integer
  logits and FP32 logits exactly**. All372 integer projection reconstructions
  passed; FP32 reconstruction errors satisfied the stated accumulation bound.
- 36 paired causal-prefix comparisons passed exact integer equality. FP32 was
  also exactly equal (maximum difference0), not merely within the predeclared
  diagnostic tolerance. Replacing only later tokens, repeating the first token,
  and extending the64-token prefix never changed token0 in these checks.
- 12 fixed representative cases,288 native FP32 downstream intervention runs,
 576 final-position comparisons, and576 lens-only readouts completed. Editing
  a later position left final token0 exactly unchanged in every such control.
- Primary numeric source: `2a08e91affaefdbf0be80307a42e81b35bcb95eb`; final analysis source:
  `a10fee122d621730d348976fbfb51f8dcc40b6a6`. Later delivery commits contain only
  results/docs/inventory. [Source manifest](results/source-manifest.json) and
  worker manifests provide full hashes. No Rust production source changed.

Checkpoint revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`; weight SHA256
`248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`.
Python/NumPy/Torch/Transformers versions and EXP/GELU hashes are in worker JSONs.
Four independent single-thread numeric workers ran under manager lease
`zkie-step42201-20261230` (192GiB RAM/80GiB disk allowance). No production
parallelism was changed. See [reproduction](REPRODUCE.md) and
[ordinary engineering fixes](ERRORS.md). Raw evidence remains at
`/data/zkie/zkie-step42201-evidence`; large hidden arrays/weights are not in Git.

## Distribution and a meaningful counterexample

All coordinates below are **zero-based**. Hidden means post-Residual2, before
the next normalization. FP32 numbers are real units; Q12 integer statistics
are explicitly dequantized only for comparison.

| Mode,300 bases | Largest absolute hidden | Case / Block / position / channel | Q12 encoding width |
|---|---:|---|---:|
| Native FP32 |3078.073975|numbers-009 /10 /0 /447|25|
| Integer Q12 |12,512,148 raw =3054.723633|code-005 /10 /0 /447|25|

These maxima occur in different cases, not the same coordinate comparison.
There were no observed host-int64 or Goldilocks-centered range overflows at
recorded stages. Some Q51 residual intermediates require64 signed bits.
Existing narrow production-contract checks recorded11,595,685 violations,
counting overlapping stage/instance checks rather than unique scalars. The wide
reference deliberately continues; this is **not** acceptance of the full model
under existing production contracts or a static capacity guarantee.

| FP32 threshold,300 bases | Scalar exceedances | Share in138/378/447 | Share at token0 |
|---|---:|---:|---:|
|abs>8|14,884,763|3.06%|0.13%|
|abs>32|775,055|18.71%|1.34%|
|abs>128|174,159|12.59%|3.62%|
|abs>512|5,700|100%|100%|

Q12 likewise has5,700 exceedances above512, all in the specified channels and
position0 in the base population. At128, other channels dominate:496,430,373,
36,481 and others have substantial counts. Thus extreme sparsity is threshold
specific, not a claim that all outliers lie in three channels.

The72 paired controls expose the limitation: `pair-01-repeat` repeats token
**12423 (`'arest'`)64 times**. It has612 non-first-position exceedances above512
in **each** numeric mode. The largest is Block2/position34/channel447:
FP32 **1680.913330**, integer **1676.757080**. Later positions need signed24 Q12,
not the signed22 seen outside token0 in the300 bases. See
[counterexamples](results/counterexamples.json). A position-only width reduction
based on the base corpus would be invalid even on these additional samples.

For the12 first-token swaps, Block2/token0/channel447 remains large but changes
by−37.08 to+25.64 real units. The unchanged-suffix controls therefore show that
ID does affect magnitude; they do not make the phenomenon token-identity-only.
Moving the original first token to position31 gives mean21.40 there, versus
mean2478.74 at the original first position. Position and causal prefix both
change in that swap, so it is not a pure isolated positional intervention.

![All-channel threshold counts](results/channel-outliers.png)

Detailed tables: compressed CSVs for [channels](results/channel-ranges.csv.gz),
[per-case ranges](results/sample-ranges.csv.gz),
[category/position aggregates](results/position-group-aggregates.csv.gz),
[paired positions](results/paired-position-channels.csv.gz),
[causal checks](results/causal-controls.csv.gz), and
[all integer stages](results/stage-integer-ranges.csv.gz).
The full124MiB per-case position table and every raw hidden array are hashed in
[the internal evidence manifest](results/internal-evidence-manifest.json).

## Why Block2/channel447 jumps

For each case, all3072 activation/weight/product terms and bias are retained in
`cases/<case>/layer2-contributions.npz`. Integer reconstruction uses exact
Python summation of Q14×Q12 products plus Q12 bias×2^14. MLP's subsequent Q26→Q12
uses half-offset Floor. Native FP32 dot accounting uses float64 products of the
recorded FP32 operands, with a gamma_n accumulation bound against native output;
it is not represented as bitwise-identical FP32 reduction.

Across300 bases, the Block2 token0 projection is2313.745–2347.939, mean2331.051.
The mean incoming hidden447 is142.630; attention adds4.116; MLP adds2331.051,
yielding2477.798. This jump is chiefly MLP, not attention.

|Top-k absolute terms|Mean fraction of sum abs,FP32|Integer|
|---|---:|---:|
|1|39.4791%|39.4804%|
|5|88.1093%|88.1202%|
|10|90.6122%|90.6208%|
|50|93.0158%|93.0202%|

The same top-five indices occur in all300 bases:666,1825,3034,2714,183. Their
mean FP32 activations are62.712,58.745,18.942,9.804,6.604; corresponding weights
are15.0681,14.5504,12.7155,4.01934,4.38721. Term666 is both the largest absolute
activation and largest absolute weight in the examined row/column. The other
four are also near the extreme tails. This is joint activation/weight
concentration, not thousands of equally sized contributions.

Mean cancellation `1−abs(net)/sumabs` is2.677% FP32 /2.680% integer. Most dominant
terms are positive; cancellation is modest. The full table also reports signed
shares against net, which may exceed100% when cancellation exists. Bias is
separate. Example prose-000: net2329.636226, sumabs2393.957209, bias1.567660;
top1 is40.588% of net but39.497% of sumabs. No denominator is interchanged.

After Block2, mean MLP447 increments decrease from174.042 at Block3 to1.336 at
Block10. Mean hidden447 peaks3022.188 at Block10. The final drop to371.046 at
Block11 is mostly **attention −2570.446**, with MLP−80.696; it is not all a final
MLP effect. Channel138 grows mostly in Block1 MLP(+476.332), then falls in
Block11 via attention−655.483 and MLP−117.585. Channel378 is negative and much
smaller (about−73 around Block2), so the three channels are not interchangeable.

![Token0 trajectory](results/token0-trajectories.png)
![Contribution concentration](results/contribution-concentration.png)

See [contribution shares](results/contributions.csv.gz),
[top50 terms and activation/weight percentile ranks](results/top-contribution-terms.csv.gz),
and [attention/MLP/residual increments](results/increments.csv.gz).

## WTE, lens and actual downstream effect

Physical WTE columns are tied to the original LM Head; the table lists actual
single-token tokenizer decodes, including replacement characters for incomplete
byte tokens. They are not semantic labels for a channel.

|Channel|Most negative token / weight|Most positive token / weight|
|---|---|---|
|138|5571 `' acknow'` /−0.960031|262 `' the'` /0.868846|
|378|28819 `'utterstock'` /−0.536063|38839 `'Express'` /0.597311|
|447|47490 `'���'` /−1.005121|262 `' the'` /0.524534|

[Full top10/side plus ordinary controls](results/wte-extremes.csv.gz).

The next table is **actual downstream native FP32**: zero a post-Block2 token0
coordinate, run Blocks3–11 again, compare final **last-token** logits. Means
across12 preselected cases; no integer ablation or proof claim.

|Channel|Raw MAE|Centered RMSE|Probability TV|Last-token Top1 changes|
|---|---:|---:|---:|---:|
|138|3.42711|0.16749|0.04571|0/12|
|378|2.24176|0.06477|0.01005|0/12|
|447|0.38750|0.03387|0.00859|0/12|
|0 control|0.01759|0.00132|0.00025|0/12|
|100 control|0.01355|0.00129|0.00031|0/12|
|500 control|0.00893|0.00091|0.00024|0/12|

Raw and centered differences diverge because common logit shifts can be large.
Unchanged Top1 does not mean unchanged probabilities or harmless removal.
Zeroing **last-token**447 instead changes Top1 in numbers-005 (`09`→`27`);
mean centered RMSE0.06079 and TV0.01366. Zeroing token0/447 also changes token0's
own final prediction in2/12 cases, despite last-token Top1 staying unchanged.

Lens-only results differ sharply by stage: zeroing token0/447 after Block2 gives
mean MAE0.5770, centered RMSE0.3875, TV0.2013; after Block11 these are110.9929,
3.2149,0.7530, with6/12 lens Top1 changes. Lens readouts apply Final LN+WTE to
frozen states and **do not** propagate downstream. They must not be substituted
for the causal table. Zero and0.5 scaling, token0/last positions, ordinary
controls, Top-K/probability/logit metrics and decoded predictions are all in
[interventions.csv.gz](results/interventions.csv.gz).

## Representation tradeoffs, not a production proposal

|Saved-state strategy|Max observed width,base / paired|Observation and risk|
|---|---|---|
|Original uniform Q12|25 /25|No arithmetic change; old narrow contracts are inadequate for these full-model samples.|
|Three special channels wide|others22,special25 /same|Best simple candidate to study; no transform, but uniform tensor assumptions and independently justified per-channel bounds remain.|
|Only token0 wide|later22 /later24|Base-only proposal falsified by repeated12423; cannot assume all later positions are narrow.|
|Local orthogonal Q3 on3 channels|25 /25|Worst width unchanged; only1.38% optimistic sample-specific packed-bit saving. Not compelling from these data.|
|Full768D R=Q3⊗H256|21 /21|Saved-state width improves, but transform/weight/LN/residual/tied-head changes and .20 quantization errors remain; no new full-model rotated run here.|

Base-only sample-specific bit packing estimates are20.48% lower for mixed
channels,19.19% for mixed position and15.56% for global rotation relative to
per-case uniform widths. These are **optimistic storage simulations**, not PCS,
Range, memory-allocation or Prover benchmarks. A single observed global22/25
mixed-channel layout uses16,905 rather than19,200 bits/token, only11.95% below
uniform25; even this sample-derived layout is not a mathematical guarantee.
Paired controls require24-bit later positions, invalidating the more optimistic
position estimate. Rounded global/local transforms have max inverse residuals
about1.703/0.842 Q12 integer units in the bases; they are not integer identities.

A local transform retains dimensions but must adapt the mean direction and all
consumer weights consistently; it is not a free channel relabeling. Full R has
the prior .20 normalization/affine/tied-weight considerations. Fixed mixed-width
representation avoids runtime rotation but still needs actual authenticated
range contracts and implementation/cost review. No range proof is removed and
no formal cost saving is claimed. Prefer further bounds work on channel-specific
ranges over a token0-only rule; do not adopt either from sample maxima.

## Delivery boundaries and evidence

- All requested numeric categories, paired controls,3072-term reconstruction,
  WTE decoding, lens/causal distinction and offline representation comparisons
  completed.15 tests plus actual numeric-entry replay and causal checks passed.
- Causal interventions cover12 short representative cases, not all372 or long
  contexts, and only FP32. Distribution sampling is generated/template-based,
  not a population study; no claim of universal token/channel semantics.
- No production Model/OpNode/configuration/protocol/identity/default changed.
  No proof, Rust Workspace regression, formal multi-layer range certification,
  security audit or new binding Review was performed or implied.
- Research imports existing common numeric kernels; no production operator copy.
  Directory inventory and research index updated. v1.6/local architecture rules
  checked before work and delivery; no architecture norm change or Gist edit.
- Prior .18/.19/.20 reports/evidence remain intact. Final aggregate manifests
  retain source/input/table pins and raw internal filenames/checksums. See
  `results/source-manifest.json`, `worker-*.json`, test logs, historical comparison,
  key-results and internal-evidence-manifest. Git stores aggregate compressed
  data and plots, not raw full hidden/weight tensors.
- Resource release and pushed HEAD are recorded in CLOSURE.md after final sync.
  PR58 remains Draft and unmerged; waiting for Jimmy Review.
