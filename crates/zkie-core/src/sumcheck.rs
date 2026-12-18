//! Degree-one sumcheck for a multilinear table. This is a reduction, not a
//! complete proof: the verifier must authenticate its terminal evaluation.
//! The caller must bind the expected statement and commitment to the same
//! transcript before invoking this module and discard a context on failure.
use crate::Transcript;

/// Arithmetic and injective canonical element encoding for the selected field.
/// Implementations must use a field and an unambiguous, stable encoding.
pub trait Field {
    type Element: Clone + PartialEq;
    fn zero() -> Self::Element;
    fn add(a: &Self::Element, b: &Self::Element) -> Self::Element;
    fn sub(a: &Self::Element, b: &Self::Element) -> Self::Element;
    fn mul(a: &Self::Element, b: &Self::Element) -> Self::Element;
    fn encode(value: &Self::Element) -> Vec<u8>;
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Round<E> { pub at_zero: E, pub at_one: E }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof<E> { pub rounds: Vec<Round<E>> }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Terminal<E> { pub point: Vec<E>, pub value: E }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { InvalidShape, DimensionTooLarge, WrongRounds, RoundMismatch(usize) }

fn start<F: Field, T: Transcript<Challenge=F::Element>>(n: usize, sum: &F::Element, t: &mut T) -> Result<(), Error> {
    let n = u64::try_from(n).map_err(|_| Error::DimensionTooLarge)?;
    t.append(b"zkie-linear-sumcheck-v1", b"");
    t.append(b"variables", &n.to_le_bytes());
    t.append(b"claimed-sum", &F::encode(sum));
    Ok(())
}
fn absorb<F: Field, T: Transcript<Challenge=F::Element>>(round: &Round<F::Element>, t: &mut T) -> F::Element {
    t.append(b"round-at-zero", &F::encode(&round.at_zero));
    t.append(b"round-at-one", &F::encode(&round.at_one));
    t.challenge(b"linear-sumcheck-challenge")
}
/// Table index bit 0 corresponds to the first challenge. The caller must bind
/// the commitment before this call and open that exact table at the terminal.
pub fn prove<F: Field, T: Transcript<Challenge=F::Element>>(table: &[F::Element], t: &mut T)
    -> Result<(F::Element, Proof<F::Element>, Terminal<F::Element>), Error> {
    if !table.len().is_power_of_two() { return Err(Error::InvalidShape); }
    let n = table.len().trailing_zeros() as usize;
    let sum = table.iter().fold(F::zero(), |acc, x| F::add(&acc, x));
    start::<F,T>(n, &sum, t)?;
    let mut layer = table.to_vec();
    let mut rounds = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    while layer.len() > 1 {
        let mut round = Round { at_zero: F::zero(), at_one: F::zero() };
        for pair in layer.chunks_exact(2) {
            round.at_zero = F::add(&round.at_zero, &pair[0]);
            round.at_one = F::add(&round.at_one, &pair[1]);
        }
        let r = absorb::<F,T>(&round, t);
        for i in 0..layer.len()/2 {
            layer[i] = F::add(&layer[2*i], &F::mul(&r, &F::sub(&layer[2*i+1], &layer[2*i])));
        }
        layer.truncate(layer.len()/2); rounds.push(round); point.push(r);
    }
    Ok((sum, Proof { rounds }, Terminal { point, value: layer.remove(0) }))
}
/// `variables` and `expected_sum` are verifier-owned. Success yields a claim
/// that MUST still be checked against the expected committed polynomial.
pub fn verify<F: Field, T: Transcript<Challenge=F::Element>>(variables: usize, expected_sum: &F::Element,
    proof: &Proof<F::Element>, t: &mut T) -> Result<Terminal<F::Element>, Error> {
    let bits = u32::try_from(variables).map_err(|_| Error::DimensionTooLarge)?;
    1_usize.checked_shl(bits).ok_or(Error::DimensionTooLarge)?;
    if proof.rounds.len() != variables { return Err(Error::WrongRounds); }
    start::<F,T>(variables, expected_sum, t)?;
    let mut value = expected_sum.clone(); let mut point = Vec::with_capacity(variables);
    for (i, round) in proof.rounds.iter().enumerate() {
        if F::add(&round.at_zero, &round.at_one) != value { return Err(Error::RoundMismatch(i)); }
        let r = absorb::<F,T>(round, t);
        value = F::add(&round.at_zero, &F::mul(&r, &F::sub(&round.at_one, &round.at_zero)));
        point.push(r);
    }
    Ok(Terminal { point, value })
}
