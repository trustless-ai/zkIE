# Research index

Research records preserve their own revisions, assumptions, measurements and
reproduction instructions; their numbers are not current acceptance results.
The reduced `models/gpt2-block` and `models/poc-arithmetic` are regression
models, while `models/gpt2-124m-block` is the real-input implementation.

| Area | Records and status |
| --- | --- |
| Step 4.2.17.2 | `step42172-logup-global`: native LogUp GKR, global static/request witness collection, cap/component studies and four-case Model acceptance; performance/memory tradeoffs remain subject to Review. |
| Early Softmax, EXP, interval and calibration | `softmax-*`, `interval-*`, `gpt2-*`: historical numerical studies. |
| Step 4.1 and framework engineering | `step41-*`, `step411-*` through `step414-*`: archived POCs and refactoring evidence. |
| Real LN1, QKV and attention score | `step421-*`, `step422-*`, `step423-*`: historical real-model milestones and reports. |
| Causal Softmax and tensor shape | `step424-*`: retained proof and architecture experiments. |
| Attention value, projection and residual | `step425-*`, `step426-*`, `step427-*`: retained model and precision studies. |
| LayerNorm 2 | `step428-ln2`, `step4281-ln-opt`, `step4282-layernorm-e`: A/B/D/E comparisons and recorded limitations; A is the selected production path. See `step428-final/ARCHIVE.md` and `step428-final/REPORT.md`. |
| GELU activation | step4210-gelu: configured gelu_new after c_fc; selected Q12 grid/Q14 output, no mlp.c_proj. |
| First MLP projection | step429-mlp-fc: real Q24 c_fc integration; no GELU. |
| Workspace structure | `step4283-structure`: current organization and compatibility evidence. |

Existing directories, links and reproduction scripts remain in place. For a
historical result, use the specific source revision and fixtures cited by its
report.

- [Step 4.2.10.1: symmetric GELU](step42101-gelu-symmetry/REPORT.md):
  exact baseline integer equality, reused quotient sign bit, bounded clipping;
  old signed-table experiment retained in step4210-gelu.

- [Step 4.2.11: MLP output projection](step4211-mlp-output/REPORT.md):
  native Q26 c_proj, generic Linear reuse and GELU virtual output reduction.
  No second residual addition.

- [Step 4.2.12: complete Q12 Block](step4212-second-residual/REPORT.md):
  shared RNE input, second residual, archived floor comparison and internal
  saved-proof replay checklist. No multilayer execution.

- [Step 4.2.13: unified lightweight rescale](step4213-unified-rescale/REPORT.md):
  frozen half-offset/Floor Core relation, shared-bit and virtual adapters,
  final selected-model evidence, fixed-input rounding attribution, explicit
  numerical tradeoffs and preserved RNE/Floor archives.

- [Step 4.2.14: single Block finalization](step4214-block-finalization/REPORT.md):
  per-instance mixed rounding, flat ownership, range/PCS accounting and strict
  I/O contract versus sampled values. Prior three-strategy evidence is retained.

- [Step 4.2.15 round one](step4215-round1/REPORT.md): authenticated range reuse, static LN branch, square openings and explicit legacy isolation; exact mixed-policy output preserved. Round-two comparisons are a separate decision-gated stage.

- [Step 4.2.16](step4216-single-block/REPORT.md): separately recorded T512
  functional range adaptation, independent two-bucket baselines, static-range
  reuse and native-row LayerNorm; conservative chunk-lookup experiments retained,
  with explicit implementation limits and saved-proof reproduction.

## Fixed WHIR configuration comparison

[Step 4.2.16 WHIR parameters](step4216-whir-parameters/REPORT.md): retained32/10 baseline, measured90/17 and recorded128/20 backend rejection. Same real L60/T64 model; no change to operator mathematics or default configuration.


- [Step 4.2.16: Score and Softmax range composition](step4216-score-softmax-range/REPORT.md):
  retained Score contract; joint clipped rescale, real T64/T512 acceptance,
  exact output compatibility and versioned proof format.

- [Step 4.2.17 PCS Engine candidate](step4217-pcs-engine/REPORT.md): native stacking/multipoint opening, four real cases, compatibility and memory/performance tradeoffs; draft for review.

- [Step4.2.17.1 PCS request aggregation](step42171-global-pcs/REPORT.md): versioned evaluation receipts, configurable stacking, old immediate-opening attribution and four-case comparison. Candidate for review; global legacy logical-ID migration and cross-call commitment readiness remain partial. Prior Step4.2.17 and PR55 evidence are retained.

- [Step 4.2.17.3 stacking capacity](step42173-stacking-capacity/REPORT.md): actual90/17 backend limit, progressive trace components and cap26 full Model/replay acceptance; default policy unchanged, larger rejected domains preserved.

- [Step 4.2.17.4 fixed capacity/PoW and native grinding](step42174-capacity-pow/REPORT.md): serial baseline preserved, feature-isolated native PCS grinding, four explicit capacity/PoW experiments, full Model/replay evidence and measured tradeoffs; defaults unchanged.

- [Step 4.2.17.11 proof metadata](step421711-metadata/REPORT.md): corrected nested Graph byte classification, v39 manifest/View transport, exact canonical round trip, one L500/T512 full Model and independent replay; human binding Review remains separate.

- [Step 4.2.18 full-model numeric census](step4218-numeric-census/REPORT.md): real 12-layer GPT-2, embedding/tied head, nine length/type cases, exact Block0 reference check, observed versus static ranges; research only, no multilayer proof.

- [Step 4.2.19 plan](step4219-architecture-numeric/PLAN.md): production architecture
  cleanup and separate full-model numeric research; independent acceptance and commits.
- [Shared offline utilities](common/README.md) and [current test entry-point map](step4219-architecture-numeric/REPRODUCE.md).

- [Step 4.2.19.2 full-model numeric rotation research](step4219-numeric/REPORT.md): native 768-dimensional rotation, complete numeric control and residual ordering; no production adoption.

- [Step 4.2.20 rotated normalization](step4220-rotated-layernorm/REPORT.md):
  nine fixed full-model numerical cases, zero-channel RMS/static fusion without
  runtime inverse LN, fused versus physically shared WTE, observed/static ranges;
  Research only, no production adoption or new proof.

- [Step 4.2.20.1 activation outliers](step42201-activation-outliers/REPORT.md): original GPT-2, 300 unique generated bases plus 72 paired controls, complete 12-layer FP32/integer traces, exact projection contributions and explicitly separated lens/causal interventions. Paired repetition disproves a token0-only width rule; no production change.

- [Step4.2.20.2 unrotated residual precision](step42202-unrotated-residual/PLAN.md):
  research-only signed25/Sqrt58 capacity, exact Q12 residual reordering and final
  block probability precision comparisons; original shared Q12 WTE preserved.

- [Step4.2.20.3 static channel reparameterization](step42203-static-channel-reparameterization/REPORT.md): unrotated Q12 numerical calibration/held-out study; K bias centering, inverse QK and VO static parameter transforms. No production adoption or proofs.

- [Step4.2.20.4 unified orthogonal rotation](step42204-unified-rotation/REPORT.md):
  fixed R1 residual basis plus head-local R2 QK / R3 VO; four-mode full-model
  numeric comparison, shared WTE and separate static-capacity analysis. Research
  only; no production contract or proof changes.
- [Relocated research directory notes](step42204-unified-rotation/ARCHIVE-NOTES.md):
  preserves former workspace stage descriptions; current organization is in
  [common/README.md](common/README.md). Prior reports/source pins remain unchanged.

- [Step4.2.20.5 automatic precision calibration](step42205-auto-precision-calibration/REPORT.md):
  sequential24-case power-of-two Q/K/V calibration, frozen429-case R1 and R1R2R3
  numerical comparisons, shared WTE and separate sufficient capacity bounds.
  R1 retains5 held-out violations; combined rotation meets observed widths but
  static closure and quality tradeoffs remain. Research only; no production
  adoption or generated proofs.

## Step 4.2.20.6 — Rotation ablation / static numeric capacity

[Report](step42206-rotation-capacity/REPORT.md):48 calibration +405 historical
+24 new long holdouts,477 cases ×3 frozen modes. All observed QKV/residual targets
pass; R1/R1R2/R1R2R3 retain21/28/28 Q24 Ports. Static capacity remains unclosed;
R3 improves one last-layer61-bit admission case but quality trades off.93 research
tests, no production changes/proofs. Lease overrun37m08s recorded; manager later
confirmed RELEASED. [Reproduce](step42206-rotation-capacity/REPRODUCE.md).
