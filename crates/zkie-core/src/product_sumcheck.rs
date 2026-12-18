//! Sumcheck for the sum of the product of two multilinear extensions.
//! This only reduces the relation: both terminal values must be authenticated
//! against the verifier's expected commitments using the same transcript.
use crate::{sumcheck::Field, Transcript};

/// A field of characteristic other than two; inverse_two must equal 1/2.
pub trait ProductField: Field { fn inverse_two() -> Self::Element; }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Round<E> { pub zero: E, pub one: E, pub two: E }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof<E> { pub rounds: Vec<Round<E>> }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Terminal<E> { pub point: Vec<E>, pub product: E }
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProverTerminal<E> { pub claim: Terminal<E>, pub left: E, pub right: E }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error { InvalidShape, DimensionTooLarge, WrongRounds, RoundMismatch(usize) }

fn start<F: ProductField, T: Transcript<Challenge=F::Element>>(n: usize, sum: &F::Element, t: &mut T) -> Result<(), Error> {
    let n = u64::try_from(n).map_err(|_| Error::DimensionTooLarge)?;
    t.append(b"zkie-product-sumcheck-v1", b"");
    t.append(b"variables", &n.to_le_bytes());
    t.append(b"claimed-sum", &F::encode(sum));
    Ok(())
}
fn absorb<F: ProductField, T: Transcript<Challenge=F::Element>>(m: &Round<F::Element>, t: &mut T) -> F::Element {
    t.append(b"round-at-zero", &F::encode(&m.zero));
    t.append(b"round-at-one", &F::encode(&m.one));
    t.append(b"round-at-two", &F::encode(&m.two));
    t.challenge(b"product-sumcheck-challenge")
}
fn interpolate<F: ProductField>(m: &Round<F::Element>, r: &F::Element) -> F::Element {
    let two_g1 = F::add(&m.one, &m.one);
    let second = F::add(&F::sub(&m.two, &two_g1), &m.zero);
    // r(r-1) = r²-r; no separate field-one requirement.
    let r2_minus_r = F::sub(&F::mul(r, r), r);
    F::add(&F::add(&m.zero, &F::mul(&F::sub(&m.one, &m.zero), r)),
           &F::mul(&F::mul(&second, &F::inverse_two()), &r2_minus_r))
}
/// Before calling, bind both commitments and the application statement in the
/// same transcript. Tables have identical power-of-two length and LSB order.
pub fn prove<F: ProductField, T: Transcript<Challenge=F::Element>>(left: &[F::Element], right: &[F::Element], t: &mut T)
    -> Result<(F::Element, Proof<F::Element>, ProverTerminal<F::Element>), Error> {
    if left.len() != right.len() || !left.len().is_power_of_two() { return Err(Error::InvalidShape); }
    let n = left.len().trailing_zeros() as usize;
    let sum = left.iter().zip(right).fold(F::zero(), |a,(x,y)| F::add(&a, &F::mul(x,y)));
    start::<F,T>(n, &sum, t)?;
    let mut a = left.to_vec(); let mut b = right.to_vec();
    let mut rounds = Vec::with_capacity(n); let mut point = Vec::with_capacity(n);
    while a.len() > 1 {
        let mut m = Round { zero: F::zero(), one: F::zero(), two: F::zero() };
        for (x,y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
            m.zero = F::add(&m.zero, &F::mul(&x[0], &y[0]));
            m.one = F::add(&m.one, &F::mul(&x[1], &y[1]));
            let x2 = F::sub(&F::add(&x[1], &x[1]), &x[0]);
            let y2 = F::sub(&F::add(&y[1], &y[1]), &y[0]);
            m.two = F::add(&m.two, &F::mul(&x2, &y2));
        }
        let r = absorb::<F,T>(&m, t);
        for i in 0..a.len()/2 {
            a[i] = F::add(&a[2*i], &F::mul(&r, &F::sub(&a[2*i+1], &a[2*i])));
            b[i] = F::add(&b[2*i], &F::mul(&r, &F::sub(&b[2*i+1], &b[2*i])));
        }
        a.truncate(a.len()/2); b.truncate(b.len()/2); rounds.push(m); point.push(r);
    }
    let left = a.remove(0); let right = b.remove(0);
    Ok((sum, Proof { rounds }, ProverTerminal { claim: Terminal { point, product: F::mul(&left, &right) }, left, right }))
}
/// The returned claim is not proof acceptance. Open both verifier-expected
/// commitments at point and require their product to equal product.
pub fn verify<F: ProductField, T: Transcript<Challenge=F::Element>>(variables: usize, expected_sum: &F::Element,
    proof: &Proof<F::Element>, t: &mut T) -> Result<Terminal<F::Element>, Error> {
    let bits = u32::try_from(variables).map_err(|_| Error::DimensionTooLarge)?;
    1_usize.checked_shl(bits).ok_or(Error::DimensionTooLarge)?;
    if proof.rounds.len() != variables { return Err(Error::WrongRounds); }
    start::<F,T>(variables, expected_sum, t)?;
    let mut value = expected_sum.clone(); let mut point = Vec::with_capacity(variables);
    for (i,m) in proof.rounds.iter().enumerate() {
        if F::add(&m.zero, &m.one) != value { return Err(Error::RoundMismatch(i)); }
        let r = absorb::<F,T>(m, t); value = interpolate::<F>(m, &r); point.push(r);
    }
    Ok(Terminal { point, product: value })
}
