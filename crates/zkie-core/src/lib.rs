//! Cryptographic component boundaries and reusable protocol components.

/// A replaceable source of protocol challenges. Implementations must bind
/// messages before deriving each challenge according to their protocol.
pub trait Transcript {
    type Challenge;
    fn append(&mut self, label: &[u8], message: &[u8]);
    fn challenge(&mut self, label: &[u8]) -> Self::Challenge;
}

/// A replaceable polynomial commitment verifier. A successful opening is only
/// a data-binding check, not proof that a model relation holds.
pub trait OpeningVerifier {
    type Commitment;
    type Point;
    type Value;
    type Opening;
    type Error;
    /// Verifier-owned context bound and advanced by the outer protocol.
    type Context;
    fn verify_opening(&self, commitment: &Self::Commitment, point: &Self::Point,
        value: &Self::Value, opening: &Self::Opening, context: &mut Self::Context) -> Result<(), Self::Error>;
}

pub mod multilinear;

pub mod sumcheck;

pub mod product_sumcheck;

pub mod mul_reduction;

/// Polynomial commitment backends.
pub mod pcs;

/// Opening prover paired with an OpeningVerifier. The caller must bind the
/// commitment and statement before deriving the opening point.
pub trait OpeningProver: OpeningVerifier {
    type ProverData;
    fn prove_opening(&self, data: Self::ProverData, point: &Self::Point, context: &mut Self::Context)
        -> Result<(Self::Opening, Self::Value), Self::Error>;
}
