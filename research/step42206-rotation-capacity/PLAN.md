# Step 4.2.20.6 — Rotation ablation and numeric capacity

Base a3ff958439a18b6c3e403103798939e5084d77ab, Draft PR58. Research only.
No production Rust, constraints, default configuration, proof generation or merge.
Read v1.6 Gist ceb8faa8, workspace.md and directory-tree.txt before work.

1. Keep the original429 cases and partitions unchanged. Before inference, add24
   calibration and24 independent cases: six genres × lengths512/1024 ×2 seeds.
   Seeds, exact IDs, provenance and checksums freeze before any evaluation.
   Generated language/code/numeric/multilingual texts are synthetic representative
   stimuli, not a natural-corpus representativeness claim. Reject identical token
   sequences across the entire dataset; preserve historical partitions.
2. Calibrate R1 / R1R2 / R1R2R3 sequentially on48 cases only. Reuse common numeric
   kernels and highest-Q12..24 selection, signed29/29/28 and15/16 empirical margin.
   Freeze all108 Port settings and original-float once-quantized parameters before
   evaluating original405 holdouts and24 new long holdouts. Evaluate calibration
   separately; never refit after observing heldouts.
3. Run full12-layer integer inference, nativeFP32 for new cases (reuse exact old
   references), shared WTE final head, all modes under identical resource settings.
   Record extrema, every violating coordinate, per-channel counts, derived scales,
   row/causal audits, and logits/probability metrics. No compiled-padding/proof claim.
4. Read pinned Rust arithmetic capacity checks; distinguish existing constraints,
   sufficient mathematical integer bounds, observed extrema and actual arithmetic
   capacity counterexamples. No security/hardness research, constraint removal or
   production change. Analyze normalization energy, encoded weight norms and
   probability row sums; no circular use of unestablished input ranges.
5. Local/common/historical research tests; aggregate results, limitations, frozen
   source/config hashes and commands. Update research index/directory inventory,
   native Git push same branch, update PR description preserving history and Draft.
   Release manager lease and confirm RELEASED before completion.

Lease zkie-step42206-20261231: granted2026-12-31T23:11:56+08:00,
300minutes renewable, exclusive CPUs0–63, max4 single-thread workers CPU0–3,
192GiB RAM/100GiB disk. No unrelated processes or historical evidence modified.
