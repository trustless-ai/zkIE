# Step4.2.20.5 — Automatic precision calibration

Research only, base5a278581. Keep production Rust/defaults/protocols unchanged;
no proofs. PR58 stays Draft. Reuse429 frozen cases and24-only calibration split.

1. Read pinned DeepProve observer/scaling source as design reference; independently
   implement power-of-two precision selection in research/common.
2. Share original-float static rotation fusion. Propagate per-Tensor Q/K/V
   precision through Score/Softmax/Context/Projection. Preserve historical defaults.
3. For each of R1 and R1+R2+R3, calibrate sequential Blocks using upstream selected
   integer results, then freeze complete36-Port config/weights/hash before held-out.
   Cap output fractional bits24, use signed29/29/28 targets and a fixed predeclared
   1/16 full-scale headroom. Exhaustively verify candidate encodings on calibration
   activations; this empirical margin is not a universal bound.
4. Evaluate429 cases; compare archived fixed modes, FP32 and unrotated integer.
   Report all held-out failures without re-fitting. Derive separate sufficient
   static bounds and capacity gaps; no sample bound is a production contract.
5. Local/historical regression, actual research entrypoints, aggregates/source pins,
   report and directory inventory; native push same branch, update PR, release lease.

Manager GRANT zkie-step42205-20261231 at2026-12-31T20:01:17+08:00:
300min renewable, exclusive CPU0–63,192GiB RAM,100GiB disk, at most4 single-thread
numeric workers. Preserve old evidence; new checkout/evidence only.

Completed: frozen calibration,429 cases ×2, archived controls,86 local tests,
separate capacity/quality/cost tables and evidence verification. See REPORT.md
for the5 R1 failures, combined sample success, quality tradeoffs and unresolved
static conditions. Manager RELEASED at2026-12-31T21:48:26+08:00.
