//! zkie-ops: op-level proof primitives.
pub mod compose;
pub mod layer_norm_centered;
pub mod layernorm_chain;
pub mod par;
pub mod projection;
pub mod proof_size;
pub mod rms_norm;
pub mod rope;
pub mod gather;
pub mod scatter;
pub mod softmax_scaled;
pub mod topk;
mod argmax_v2_sumcheck;
mod argmax_v2_selected;
mod argmax_v2_private_selected;
mod argmax_v2_range_relation;
mod argmax_v2_fractional_layer;
mod argmax_v2_fractional_chain;
mod argmax_v2_batched_chain;
#[cfg(any(test, feature = "private-argmax-benchmark"))]
#[doc(hidden)]
pub mod argmax_v2_combined_testonly;
