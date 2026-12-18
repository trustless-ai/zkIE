//! Four wall-clock boundaries using the common Model contract. This runner
//! measures the supplied implementation; it does not certify its soundness.
use crate::{execution::Event, timing::{ExecutionTimings, TimingError}, Model};
use std::time::{Duration, Instant};

/// Explicit operator-supplied label; it is not inferred from a commitment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommitmentMode { Fresh, Reused }

#[derive(Debug)]
pub struct BenchmarkResult<O> {
    pub commitment_mode: CommitmentMode,
    pub commitment: Duration,
    pub standalone_inference: Duration,
    pub prove_total_including_inference: Duration,
    pub inference_inside_prove: Duration,
    /// Prove call wall time less its measured native inference interval.
    /// Includes orchestration and instrumentation overhead.
    pub proving_excluding_inference: Duration,
    pub verification: Duration,
    pub standalone_output: O,
    pub proved_output: O,
}

#[derive(Debug, PartialEq, Eq)]
pub enum BenchmarkError<E> { Model(E), Timing(TimingError), InferenceExceedsProve }

/// The expected statement belongs to the verifier. Successful return means
/// only that this Model implementation accepted it; its security is external
/// to this timing harness. Standalone and prove-internal inference are separate
/// invocations and may produce different outputs for stochastic models.
pub fn run<M: Model>(
    model: &M, input: &M::Input, expected_statement: &M::Statement,
    commitment_mode: CommitmentMode,
) -> Result<BenchmarkResult<M::Output>, BenchmarkError<M::Error>> {
    let start = Instant::now();
    let commitments = model.commit().map_err(BenchmarkError::Model)?;
    let commitment = start.elapsed();
    let start = Instant::now();
    let standalone_output = model.inference(input).map_err(BenchmarkError::Model)?;
    let standalone_inference = start.elapsed();
    let mut events: Vec<Event> = Vec::new();
    let start = Instant::now();
    let (proved_output, proof) = model.prove_observed(input, &commitments, Some(&mut |event| events.push(event)))
        .map_err(BenchmarkError::Model)?;
    let prove_total_including_inference = start.elapsed();
    let timings = ExecutionTimings::from_events(&events).map_err(BenchmarkError::Timing)?;
    let proving_excluding_inference = prove_total_including_inference.checked_sub(timings.inference)
        .ok_or(BenchmarkError::InferenceExceedsProve)?;
    let start = Instant::now();
    model.verify(expected_statement, &commitments, &proof).map_err(BenchmarkError::Model)?;
    let verification = start.elapsed();
    Ok(BenchmarkResult { commitment_mode, commitment, standalone_inference,
        prove_total_including_inference, inference_inside_prove: timings.inference,
        proving_excluding_inference, verification, standalone_output, proved_output })
}
