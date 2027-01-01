# Step4.2.20.4 — Unified Orthogonal Rotation

Base727de8f59c93649543149fb1b3ae52a0dadc50cb, same Draft PR58.
Research only: no Rust/production/protocol/default/DAG changes, no proofs.

1. Extract reused numeric composition, loading, metrics and rotation into
   research/common; retain historical compatibility entrypoints and source pins.
2. Freeze standard R1=Q3⊗H256, per-head R2/R3=H64 before all429 inputs.
   Validate native dimensions, floating algebra and signed wide integer edges.
3. Run R1/R1+R2/R1+R2+R3 on all429 archived split cases, compare original
   integer and pinned FP32. Shared rotated WTE head includes its necessary
   final dense affine; also measure fused-head alternative without hiding cost.
4. Record ranges and quantiles, exact encoded weights, actual failure locations,
   conditional static capacity, accuracy and limitations; no sample-bound claims.
5. Local/common/historical tests, checksums, directory audit; publish aggregate
   data/report on same branch; manager RELEASED, Draft/no merge.

Lease zkie-step42204-20261230: granted2026-12-30 21:40:32 Taipei,
300min renewable untilDec31 02:40; exclusiveCPU0–63,192GiB,100GiB,
max4 single-thread numeric workers. Prior evidence protected.
