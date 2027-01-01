# Step 4.2.20.2 — Unrotated residual research

Base 484059349acecb8492cd64471b1fdcb86f747be6; same Draft PR58.
Research only: no production/proof/config changes, no generated proofs.

1. Establish exact signed half-offset residual translation, independently derive
   signed25 Scheme A/Sqrt58 bounds and identify current configuration limitations.
2. Reuse frozen original GPT-2 weights, nine historical and372 labelled inputs,
   native FP32/logits and integer hidden references. Recompute twelve integer
   blocks with the reordered Q12 residual and compare every saved block output.
3. Keep blocks0–10 identical; replay block11 for probability Q15/14/13/12 using
   directly generated Q14-input tables. Reuse the verified common prefix. Preserve
   original Q12 WTE for embedding and last-token LM head. Never clip/wrap.
4. Record stage ranges, error/TV/rank comparisons, exact reorder counters, source
   pins, conditional static bounds and unproved producer-to-consumer contracts.
   Existing rotated comparisons cover only their nine historical inputs.
5. Run research unit/reference tests, publish aggregates/reproduction/report,
   update directory inventory, push same branch; manager confirms RELEASED.

Manager lease: zkie-step42202-20261230, GRANT 2026-12-30T12:35:15+08:00,
180min renewable, CPU0–63,192GiB RAM/80GiB disk; up to4 independent single-thread
numeric workers. Old evidence stays immutable. No proof/security audit claimed.

Completed:381 cases, four final precision variants,17 research tests, static capacity analysis and aggregate report. Production adaptation remains out of scope.
