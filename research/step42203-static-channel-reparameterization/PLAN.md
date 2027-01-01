# Step4.2.20.3 plan

Research-only original GPT2, base3a67740; no production/proof changes.
Use original Q12 WTE, reordered Q12 residuals, first11 Q15/final Q12 attention.

1. Freeze24 calibration cases (four per generated stratum) from prior300 bases;
   label all other historical/paired cases separately. Generate48 new held-out
   cases with an independent seed and token-sequence disjointness checks.
2. Sequential layer calibration on each candidate's own propagated calibration
   states. Freeze all12 configurations before any held-out evaluation. No refit.
3. Compare baseline, K-bias removal, aligned K centering, centered QK power-of-two,
   centered QK real balance, and power-of-two QK plus VO half/double.
4. Reuse wide reference kernels, original float parameter transformation then
   one quantization; record exact representability and observed contract failures.
5. Test integer translation, bias lattice, masked shift/Softmax invariance,
   scaling quantization and boundaries. Full429-case numeric evaluation and
   static interval analysis; no proof costs claimed.
6. Publish aggregated configs/results, errors and reproduction instructions;
   raw tensors stay internal. Push same Draft PR58; manager RELEASED.

Completed:429 cases/six modes,30,888 Blocks; nine stage and seven common tests
passed. K-only integer equality holds on the corpus, but Q/K/V and full static
capacity closure remain unresolved. No candidate adopted. See REPORT.md and
CLOSURE.md; machine lease RELEASED, no next-stage work.
