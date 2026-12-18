//! Shared model contract. No model or proof verifier is implemented here.

/// The implementation defines its statement, inference trace, proof and errors.
/// Proving must reuse the trace of the same native inference execution.
pub trait Model {
    type Input;
    type Statement;
    type Output;
    type Commitments;
    type Proof;
    type Error;

    fn commit(&self) -> Result<Self::Commitments, Self::Error>;
    fn inference(&self, input: &Self::Input) -> Result<Self::Output, Self::Error>;
    /// Implementations use the same proving path with or without observation.
    /// The observer is trusted instrumentation and must not affect execution.
    fn prove_observed(&self, input: &Self::Input, commitments: &Self::Commitments,
        observer: Option<&mut dyn FnMut(execution::Event)>)
        -> Result<(Self::Output, Self::Proof), Self::Error>;
    fn prove(&self, input: &Self::Input, commitments: &Self::Commitments)
        -> Result<(Self::Output, Self::Proof), Self::Error> {
        self.prove_observed(input, commitments, None)
    }
    fn verify(&self, statement: &Self::Statement, commitments: &Self::Commitments,
        proof: &Self::Proof) -> Result<(), Self::Error>;
}


pub mod verifier;
pub mod witness;
pub mod execution;
pub mod timing;
pub mod benchmark;

/// Restricted sequential execution over a caller-configured graph.
pub mod serial;
