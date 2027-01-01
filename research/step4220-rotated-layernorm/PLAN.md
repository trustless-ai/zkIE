# Step 4.2.20 — Rotated LayerNorm numeric research

Base `b826cdb9e366107e0d7f33922f214a0df16ff1b0`; branch `step4220-rotated-layernorm`.
Research only: no production operator/configuration/protocol changes, no proofs,
no formal multi-layer integration. Jimmy creates the new Draft PR; retain branch.

1. Check v1.6 Gist `ceb8faa8`, workspace/development rules and directory inventory.
   Reuse research/common and .18/.19 fixtures; obtain a fresh manager lease before
   remote computation. Preserve all historical evidence and conclusions.
2. Verify native768 Q3⊗H256 orientation and zero-channel centering (denominator768).
   Derive real equivalence and specified Scheme A integer RMS normalization,
   epsilon/B/rounding/zero cases and explicit capacity conditions. Keep sample
   observations separate from static contracts.
3. Fuse original float gamma/beta and following weights before a single Q12
   quantization. Rotate embeddings and residual producers consistently. First
   compare floating full-model paths, then evaluate no-inverse integer controls
   across the same nine real inputs and twelve layers. No runtime inverse LN.
4. Compare .18 original integer, .19 inverse control and new candidates against
   the same FP32 pins: common-basis layer errors/ranges, raw and centered logits,
   probability errors, Top1/TopK, signed widths and arithmetic capacity. Preserve
   wide reference values and explicitly report unsupported static contracts.
5. Compare fused final head against a physically shared rotated WTE with the
   necessary final affine basis transform. Record array equality, storage,
   extra arithmetic/quantization and conditional future proof costs; no new proof.
6. Run research unit/boundary tests and actual research entry points; publish only
   aggregate measurements, source pins, hashes and reproduction instructions.
   Update directory inventory, report measured results/limitations/recommendation,
   push native Git as Jimmy, update the user-created Draft PR, release manager
   lease and confirm clean status. Do not merge or start another stage.

Local analysis and independent research tasks may proceed concurrently; measured
candidate comparisons use recorded, fair single-thread settings. No existing
production or historical research output is overwritten. Engineering/numeric
checks do not replace the separate pending human binding Review.

## Completed numerical work

All six work items have research evidence in REPORT.md: nine fixed cases/108
Blocks, both final-head candidates, 22 unit/boundary tests, actual array/storage
and head timings, observed ranges plus conditional static bounds. Formal
production range adaptation and proofs remain explicitly outside this phase.
Full inference source is6e55b738; final postprocessing/tests518070ff. Native push,
PR description and manager release are tracked in CLOSURE.md.
