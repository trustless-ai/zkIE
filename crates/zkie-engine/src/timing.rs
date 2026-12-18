//! Extraction of non-overlapping timings from a successful execution.
//! This is not yet the complete four-metric Model benchmark.
use crate::execution::{Event, Phase};
use std::time::Duration;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExecutionTimings {
    pub graph_validation: Duration,
    pub inference: Duration,
    pub hint_preparation: Duration,
    pub prover_callback: Duration,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimingError { IncompleteOrOutOfOrder, FailedPhase, Overflow }

impl ExecutionTimings {
    /// Exactly one complete, successful sequence is required. This keeps
    /// partial and failed executions from being reported as valid timings.
    pub fn from_events(events: &[Event]) -> Result<Self, TimingError> {
        let phases = [Phase::GraphValidation, Phase::NativeInference, Phase::HintPreparation, Phase::Proving];
        if events.len() != phases.len() * 2 { return Err(TimingError::IncompleteOrOutOfOrder); }
        let mut durations = [Duration::ZERO; 4];
        for (i, phase) in phases.into_iter().enumerate() {
            if events[i * 2] != Event::Started(phase) { return Err(TimingError::IncompleteOrOutOfOrder); }
            match events[i * 2 + 1] {
                Event::Finished { phase: actual, elapsed, success } if actual == phase => {
                    if !success { return Err(TimingError::FailedPhase); }
                    durations[i] = elapsed;
                }
                _ => return Err(TimingError::IncompleteOrOutOfOrder),
            }
        }
        Ok(Self { graph_validation: durations[0], inference: durations[1], hint_preparation: durations[2], prover_callback: durations[3] })
    }

    /// This measured subset of proving excludes native inference and graph
    /// validation. Static commitment and verification are measured separately.
    /// It is not a complete benchmark if the caller performs extra proving work
    /// outside the hint preparation and prover callback phases.
    pub fn measured_proving(&self) -> Result<Duration, TimingError> {
        self.hint_preparation.checked_add(self.prover_callback).ok_or(TimingError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn events() -> Vec<Event> {
        [Phase::GraphValidation, Phase::NativeInference, Phase::HintPreparation, Phase::Proving]
            .into_iter().enumerate().flat_map(|(i, phase)| [Event::Started(phase), Event::Finished { phase, elapsed: Duration::from_millis((i + 1) as u64), success: true }]).collect()
    }
    #[test]
    fn separates_inference_from_measured_proving_and_rejects_incomplete_runs() {
        let complete = events();
        let timing = ExecutionTimings::from_events(&complete).unwrap();
        assert_eq!(timing.inference, Duration::from_millis(2));
        assert_eq!(timing.measured_proving(), Ok(Duration::from_millis(7)));
        assert_eq!(timing.graph_validation, Duration::from_millis(1));
        assert_eq!(ExecutionTimings::from_events(&complete[..6]), Err(TimingError::IncompleteOrOutOfOrder));
        let mut bad = complete.clone(); bad.swap(0, 2);
        assert_eq!(ExecutionTimings::from_events(&bad), Err(TimingError::IncompleteOrOutOfOrder));
        let mut failed = complete; failed[7] = Event::Finished { phase: Phase::Proving, elapsed: Duration::ZERO, success: false };
        assert_eq!(ExecutionTimings::from_events(&failed), Err(TimingError::FailedPhase));
    }
}
