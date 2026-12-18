//! Scheduling helper for one native inference and its resulting hints.
//! This module does not validate a model's computation or prove soundness.
use crate::witness::{GraphWitness, InsertError};
use zkie_graph::{Graph, GraphError, NodeId};

/// Native output and graph-boundary data from the same inference invocation.
pub struct NativeExecution<O, V> {
    pub output: O,
    pub hints: Vec<(NodeId, V)>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ExecutionError<I, P, V> {
    Graph(GraphError),
    Inference(I),
    Hint(InsertError<V>),
    Prove(P),
}

/// Coarse execution phases only; events contain no inputs, hints or proofs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase { GraphValidation, NativeInference, HintPreparation, Proving }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Event {
    Started(Phase),
    Finished { phase: Phase, elapsed: std::time::Duration, success: bool },
}

fn observed<T, E>(observer: &mut Option<&mut dyn FnMut(Event)>, phase: Phase,
                  run: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    match observer {
        None => run(),
        Some(sink) => {
            sink(Event::Started(phase));
            let started = std::time::Instant::now();
            let result = run();
            sink(Event::Finished { phase, elapsed: started.elapsed(), success: result.is_ok() });
            result
        }
    }
}

/// Structurally validate first, invoke native inference exactly once, then
/// pass its output and hints to the supplied proving implementation. This
/// helper does not authenticate hints or constrain what the prover proves.
pub fn prove_from_native_execution<I, O, V, P, IE, PE>(
    graph: &Graph,
    input: &I,
    inference: impl FnOnce(&I) -> Result<NativeExecution<O, V>, IE>,
    prove: impl FnOnce(&O, &mut GraphWitness<'_, V>) -> Result<P, PE>,
) -> Result<(O, P), ExecutionError<IE, PE, V>> {
    prove_from_native_execution_observed(graph, input, inference, prove, None)
}

/// Like `prove_from_native_execution`, with an optional caller-owned event sink.
/// Observer code is trusted instrumentation and must not affect execution or
/// panic. Timings are coarse; Proving includes all work in the prover callback
/// and must not be treated as a full benchmark breakdown.
pub fn prove_from_native_execution_observed<I, O, V, P, IE, PE>(
    graph: &Graph,
    input: &I,
    inference: impl FnOnce(&I) -> Result<NativeExecution<O, V>, IE>,
    prove: impl FnOnce(&O, &mut GraphWitness<'_, V>) -> Result<P, PE>,
    mut observer: Option<&mut dyn FnMut(Event)>,
) -> Result<(O, P), ExecutionError<IE, PE, V>> {
    let mut witness = observed(&mut observer, Phase::GraphValidation, || GraphWitness::new(graph))
        .map_err(ExecutionError::Graph)?;
    let native = observed(&mut observer, Phase::NativeInference, || inference(input))
        .map_err(ExecutionError::Inference)?;
    observed(&mut observer, Phase::HintPreparation, || {
        for (node, value) in native.hints {
            witness.insert_hint(node, value)?;
        }
        Ok::<(), InsertError<V>>(())
    }).map_err(ExecutionError::Hint)?;
    let proof = observed(&mut observer, Phase::Proving, || prove(&native.output, &mut witness))
        .map_err(ExecutionError::Prove)?;
    Ok((native.output, proof))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::witness::{NodeAccessError, Origin};
    use std::cell::Cell;
    use zkie_graph::NodeKind;

    #[test]
    fn inference_once_and_hints_feed_prover_without_recompute() {
        let mut graph = Graph::default();
        let boundary = graph.add_node(NodeKind::Data);
        let internal = graph.add_node(NodeKind::Data);
        let calls = Cell::new(0);
        let result = prove_from_native_execution(
            &graph, &3,
            |input| -> Result<_, ()> { calls.set(calls.get()+1); Ok(NativeExecution { output: input+2, hints: vec![(boundary, input*2)] }) },
            |output, witness| -> Result<_, ()> {
                let (hint, origin) = witness.get_or_try_compute(boundary, || -> Result<i32, ()> { panic!("hint must be reused") }).unwrap();
                assert_eq!((*hint, origin), (6, Origin::Hint));
                let (computed, origin) = witness.get_or_try_compute(internal, || -> Result<i32, ()> { Ok(7) }).unwrap();
                assert_eq!((*computed, origin), (7, Origin::Computed));
                Ok(*output + *computed)
            },
        );
        assert_eq!(result, Ok((5, 12)));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn bad_hint_or_inference_stops_before_prover() {
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data);
        let op = graph.add_node(NodeKind::Op);
        let prover_calls = Cell::new(0);
        let duplicate = prove_from_native_execution(
            &graph, &(),
            |_| -> Result<_, ()> { Ok(NativeExecution { output: (), hints: vec![(data, 1), (data, 2)] }) },
            |_, _| -> Result<(), ()> { prover_calls.set(prover_calls.get()+1); Ok(()) },
        );
        assert_eq!(duplicate, Err(ExecutionError::Hint(InsertError::Duplicate(2))));
        let invalid = prove_from_native_execution(
            &graph, &(),
            |_| -> Result<_, ()> { Ok(NativeExecution { output: (), hints: vec![(op, 7)] }) },
            |_, _| -> Result<(), ()> { prover_calls.set(prover_calls.get()+1); Ok(()) },
        );
        assert_eq!(invalid, Err(ExecutionError::Hint(InsertError::Node(NodeAccessError::NotDataNode, 7))));
        let failed = prove_from_native_execution(
            &graph, &(),
            |_| -> Result<NativeExecution<(), i32>, _> { Err("inference") },
            |_, _| -> Result<(), ()> { prover_calls.set(prover_calls.get()+1); Ok(()) },
        );
        assert_eq!(failed, Err(ExecutionError::Inference("inference")));
        assert_eq!(prover_calls.get(), 0);
    }

    #[test]
    fn prover_failure_is_not_reported_as_a_proof() {
        let graph = Graph::default();
        let result = prove_from_native_execution(
            &graph, &(),
            |_| -> Result<NativeExecution<(), ()>, ()> { Ok(NativeExecution { output: (), hints: vec![] }) },
            |_, _| -> Result<(), _> { Err("prove") },
        );
        assert_eq!(result, Err(ExecutionError::Prove("prove")));
    }

    // Public deterministic fixture for Model/trace/verification wiring only;
    // the returned vector is not a cryptographic proof or private witness.
    struct PublicModel { graph: Graph, boundary: NodeId, calls: Cell<usize> }
    impl PublicModel {
        fn native(&self, input: &[i64]) -> NativeExecution<Vec<i64>, Vec<i64>> {
            self.calls.set(self.calls.get() + 1);
            NativeExecution { output: input.iter().map(|v| v + 2).collect(), hints: vec![(self.boundary, input.to_vec())] }
        }
    }
    impl crate::Model for PublicModel {
        type Input = Vec<i64>;
        type Statement = (Vec<i64>, Vec<i64>);
        type Output = Vec<i64>;
        type Commitments = ();
        type Proof = Vec<i64>;
        type Error = &'static str;

        fn commit(&self) -> Result<(), Self::Error> { Ok(()) }
        fn inference(&self, input: &Self::Input) -> Result<Self::Output, Self::Error> { Ok(self.native(input).output) }
        fn prove_observed(&self, input: &Self::Input, _: &(), observer: Option<&mut dyn FnMut(Event)>) -> Result<(Self::Output, Self::Proof), Self::Error> {
            prove_from_native_execution_observed(&self.graph, input,
                |input| -> Result<_, ()> { Ok(self.native(input)) },
                |_, witness| -> Result<_, ()> {
                    Ok(witness.get(self.boundary).map_err(|_| ())?.ok_or(())?.0.clone())
                }, observer,
            ).map_err(|_| "execution")
        }
        fn verify(&self, statement: &Self::Statement, _: &(), proof: &Self::Proof) -> Result<(), Self::Error> {
            if proof != &statement.0 { return Err("input"); }
            let expected: Vec<_> = statement.0.iter().map(|v| v + 2).collect();
            if expected != statement.1 { return Err("output"); }
            Ok(())
        }
    }

    #[test]
    fn model_interface_reuses_one_multi_item_trace_and_verifies_public_statement() {
        use crate::Model;
        let mut graph = Graph::default();
        let boundary = graph.add_node(NodeKind::Data);
        let model = PublicModel { graph, boundary, calls: Cell::new(0) };
        let input = vec![1, 4, 7];
        let commitments = model.commit().unwrap();
        let (output, proof) = model.prove(&input, &commitments).unwrap();
        assert_eq!(model.calls.get(), 1);
        assert_eq!(output, vec![3, 6, 9]);
        assert_eq!(model.verify(&(input.clone(), output.clone()), &commitments, &proof), Ok(()));
        assert_eq!(model.verify(&(vec![1, 4, 8], output.clone()), &commitments, &proof), Err("input"));
        assert_eq!(model.verify(&(input, vec![3, 6, 10]), &commitments, &proof), Err("output"));
        assert_eq!(model.calls.get(), 1);
    }


    #[test]
    fn observer_reports_phases_without_changing_results() {
        let graph = Graph::default();
        let mut events = Vec::new();
        let logged = prove_from_native_execution_observed(
            &graph, &3, |x| -> Result<_, ()> { Ok(NativeExecution { output: x + 1, hints: Vec::<(NodeId, ())>::new() }) },
            |output, _| -> Result<_, ()> { Ok(output * 2) }, Some(&mut |event| events.push(event)),
        );
        let plain = prove_from_native_execution(
            &graph, &3, |x| -> Result<_, ()> { Ok(NativeExecution { output: x + 1, hints: Vec::<(NodeId, ())>::new() }) },
            |output, _| -> Result<_, ()> { Ok(output * 2) },
        );
        assert_eq!(logged, plain);
        let timings = crate::timing::ExecutionTimings::from_events(&events).unwrap();
        assert_eq!(timings.measured_proving(), timings.hint_preparation.checked_add(timings.prover_callback).ok_or(crate::timing::TimingError::Overflow));
        assert_eq!(events.len(), 8);
        for (pair, phase) in events.chunks_exact(2).zip([Phase::GraphValidation, Phase::NativeInference, Phase::HintPreparation, Phase::Proving]) {
            assert_eq!(pair[0], Event::Started(phase));
            assert!(matches!(pair[1], Event::Finished { phase: actual, success: true, .. } if actual == phase));
        }
    }

    #[test]
    fn observer_reports_failure_and_does_not_report_later_phases() {
        let graph = Graph::default();
        let mut events = Vec::new();
        let result = prove_from_native_execution_observed(
            &graph, &(), |_| -> Result<NativeExecution<(), ()>, _> { Err("inference") },
            |_, _| -> Result<(), ()> { panic!("must not prove") }, Some(&mut |event| events.push(event)),
        );
        assert_eq!(result, Err(ExecutionError::Inference("inference")));
        assert_eq!(events.len(), 4);
        assert_eq!(events[2], Event::Started(Phase::NativeInference));
        assert!(matches!(events[3], Event::Finished { phase: Phase::NativeInference, success: false, .. }));
    }


    #[test]
    fn benchmark_runs_model_and_requires_successful_independent_verification() {
        use crate::benchmark::{self, BenchmarkError, CommitmentMode};
        let mut graph = Graph::default();
        let boundary = graph.add_node(NodeKind::Data);
        let model = PublicModel { graph, boundary, calls: Cell::new(0) };
        let input = vec![1, 4, 7];
        let statement = (input.clone(), vec![3, 6, 9]);
        let result = benchmark::run(&model, &input, &statement, CommitmentMode::Fresh).unwrap();
        assert_eq!(model.calls.get(), 2); // one standalone, one inside prove
        assert_eq!(result.standalone_output, statement.1);
        assert_eq!(result.proved_output, statement.1);
        assert_eq!(result.commitment_mode, CommitmentMode::Fresh);
        assert_eq!(result.proving_excluding_inference + result.inference_inside_prove,
                   result.prove_total_including_inference);
        let bad = (input.clone(), vec![3, 6, 10]);
        assert!(matches!(benchmark::run(&model, &input, &bad, CommitmentMode::Reused), Err(BenchmarkError::Model("output"))));
    }

    #[test]
    fn benchmark_rejects_missing_phase_events_before_verification() {
        use crate::{Model, benchmark::{self, BenchmarkError, CommitmentMode}, timing::TimingError};
        struct SilentModel { verified: Cell<bool> }
        impl Model for SilentModel {
            type Input = (); type Statement = (); type Output = (); type Commitments = (); type Proof = (); type Error = ();
            fn commit(&self) -> Result<(), ()> { Ok(()) }
            fn inference(&self, _: &()) -> Result<(), ()> { Ok(()) }
            fn prove_observed(&self, _: &(), _: &(), _: Option<&mut dyn FnMut(Event)>) -> Result<((), ()), ()> { Ok(((), ())) }
            fn verify(&self, _: &(), _: &(), _: &()) -> Result<(), ()> { self.verified.set(true); Ok(()) }
        }
        let model = SilentModel { verified: Cell::new(false) };
        assert!(matches!(benchmark::run(&model, &(), &(), CommitmentMode::Fresh), Err(BenchmarkError::Timing(TimingError::IncompleteOrOutOfOrder))));
        assert!(!model.verified.get());
    }


    #[test]
    fn model_proof_and_output_match_with_observation_enabled() {
        use crate::Model;
        let mut graph = Graph::default();
        let boundary = graph.add_node(NodeKind::Data);
        let model = PublicModel { graph, boundary, calls: Cell::new(0) };
        let input = vec![2, 5];
        let plain = model.prove(&input, &()).unwrap();
        let mut events = Vec::new();
        let observed = model.prove_observed(&input, &(), Some(&mut |event| events.push(event))).unwrap();
        assert_eq!(observed, plain);
        assert_eq!(model.calls.get(), 2);
        assert!(crate::timing::ExecutionTimings::from_events(&events).is_ok());
        assert_eq!(model.verify(&(input, observed.0.clone()), &(), &observed.1), Ok(()));
    }

}
