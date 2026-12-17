//! GPT-2 generate / prove / verify on top of `zkie_models_gpt2` and the
//! committed shard-DAG path in `zkie_ops::compose` (the same calls
//! `models/gpt2/examples/bench_committed.rs` makes).

use std::path::Path;

use zkie_core::common::field::XorShift64;
use zkie_core::pcs::whir::Whir;
use zkie_models_gpt2::build_gpt2_with_tokens;
use zkie_ops::compose::{
    commit_model_weights, forward_shard, prove_committed_shard_dag,
    verify_committed_shard_dag_bytes, verify_sequence_shift, Op, Store,
};

/// Fixed-point shift and shard size used by the GPT-2 benches.
const SHIFT: u32 = 16;
const OPS_PER_SHARD: usize = 176;
/// Padding token for positions not generated yet. Causal attention means the
/// position being predicted never sees it.
const PAD: u32 = 0;

/// The graph over `tokens` and the ids of its token and argmax tensors.
pub struct Graph {
    pub store: Store,
    pub ops: Vec<Op>,
    tokens_t: usize,
    argmax_t: usize,
}

impl Graph {
    pub fn build(weights: &str, tokens: &[u32]) -> Self {
        let mut store = Store::new();
        let mut ops = Vec::new();
        let (_, _, tokens_t, argmax_t) =
            build_gpt2_with_tokens(&mut store, &mut ops, weights, tokens, tokens.len(), SHIFT);
        Self {
            store,
            ops,
            tokens_t,
            argmax_t,
        }
    }

    /// Run the fixed-point forward pass and return the argmax at each position.
    pub fn forward(mut self) -> Vec<u32> {
        let all = 0..self.ops.len();
        forward_shard(&mut self.store, &self.ops, all);
        std::mem::take(&mut self.store.idx[self.argmax_t])
    }
}

/// `tokens` padded with [`PAD`] up to `length`.
fn padded(tokens: &[u32], length: usize) -> Vec<u32> {
    let mut out = tokens.to_vec();
    out.resize(length, PAD);
    out
}

/// Greedy generation with the same fixed-point forward the proof covers, so
/// the proven argmax reproduces every generated token. Calls `on_token` as each
/// one is chosen.
pub fn generate(
    weights: &str,
    prompt: &[u32],
    length: usize,
    mut on_token: impl FnMut(u32),
) -> Vec<u32> {
    assert!(
        !prompt.is_empty(),
        "generation needs at least one prompt token"
    );
    let mut tokens = prompt.to_vec();
    while tokens.len() < length {
        let argmax = Graph::build(weights, &padded(&tokens, length)).forward();
        let next = argmax[tokens.len() - 1];
        on_token(next);
        tokens.push(next);
    }
    tokens
}

pub struct Proven {
    pub graph: Graph,
    pub proof: Vec<u8>,
}

/// Commit the weights, prove the forward over `tokens` and serialize the proof.
/// `scratch` holds the weight commitment cache and is removed afterwards.
pub fn prove(weights: &str, tokens: &[u32], scratch: &Path) -> std::io::Result<Proven> {
    let mut graph = Graph::build(weights, tokens);
    let cache = scratch.to_string_lossy();
    let cached = commit_model_weights(&graph.store, &graph.ops, &cache);
    let proof = prove_committed_shard_dag(
        &mut graph.store,
        &graph.ops,
        OPS_PER_SHARD,
        &whir(),
        &cached,
        &mut XorShift64::new(0xBEEF),
        graph.tokens_t,
        graph.argmax_t,
    );
    let proof = bincode::serialize(&proof).map_err(std::io::Error::other)?;
    // Best effort: a failed cleanup must not throw away a finished proof.
    let _ = std::fs::remove_dir_all(scratch);
    Ok(Proven { graph, proof })
}

/// Check the proof against the graph's public tables, then check that the
/// proven argmax continues `prompt` token by token.
pub fn verify(graph: &Graph, proof: &[u8], prompt: &[u32]) -> bool {
    let ok = verify_committed_shard_dag_bytes(
        proof,
        &graph.store.owned_slices(),
        &graph.ops,
        OPS_PER_SHARD,
        &whir(),
    );
    let idx = &graph.store.idx;
    ok && verify_sequence_shift(&idx[graph.tokens_t], &idx[graph.argmax_t], prompt)
}

/// The parameters `bench_committed` passes: low-security testing WHIR, sized
/// for boundary tensors of at most 512 x 1024 = 2^19.
fn whir() -> Whir {
    Whir::new_testing(19)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_fills_to_length_without_touching_the_prompt() {
        assert_eq!(padded(&[5, 6], 4), vec![5, 6, PAD, PAD]);
        assert_eq!(padded(&[5, 6, 7, 8], 4), vec![5, 6, 7, 8]);
    }
}
