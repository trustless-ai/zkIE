//! Sequential Fiat–Shamir sumcheck for a product of two multilinear tables.
//! The caller must bind the public statement and commitments before invoking it
//! and authenticate both returned terminal evaluations before accepting.
use zkie_core::common::field::{Goldilocks, PrimeCharacteristicRing};
use zkie_core::common::transcript::Transcript;

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct ProductProof {
    rounds: Vec<[Goldilocks; 3]>,
}

pub(crate) fn prove(
    left: &[Goldilocks], right: &[Goldilocks], transcript: &mut Transcript,
) -> Option<(ProductProof, Vec<Goldilocks>, Goldilocks, Goldilocks)> {
    if left.len() != right.len() || !left.len().is_power_of_two() { return None; }
    prove_owned(left.to_vec(), right.to_vec(), transcript)
}

// Reuse caller-owned buffers; the rounds and transcript are identical to prove.
pub(crate) fn prove_owned(
    mut a: Vec<Goldilocks>, mut b: Vec<Goldilocks>, transcript: &mut Transcript,
) -> Option<(ProductProof, Vec<Goldilocks>, Goldilocks, Goldilocks)> {
    if a.len() != b.len() || !a.len().is_power_of_two() { return None; }
    let mut rounds = Vec::new();
    let mut point = Vec::new();
    while a.len() > 1 {
        let mut values = [Goldilocks::ZERO; 3];
        for (aa, bb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
            let da = aa[1] - aa[0];
            let db = bb[1] - bb[0];
            values[0] += aa[0] * bb[0];
            values[1] += aa[1] * bb[1];
            values[2] += (aa[1] + da) * (bb[1] + db);
        }
        transcript.absorb_fields(&values);
        let r = transcript.field();
        point.push(r);
        rounds.push(values);
        for i in 0..a.len()/2 {
            a[i] = a[2*i] + r * (a[2*i+1] - a[2*i]);
            b[i] = b[2*i] + r * (b[2*i+1] - b[2*i]);
        }
        a.truncate(a.len()/2);
        b.truncate(b.len()/2);
    }
    Some((ProductProof { rounds }, point, a[0], b[0]))
}

/// Replays each round and returns the terminal product to authenticate.
pub(crate) fn verify(
    proof: &ProductProof, arity: usize, claimed: Goldilocks, transcript: &mut Transcript,
) -> Option<(Vec<Goldilocks>, Goldilocks)> {
    if proof.rounds.len() != arity { return None; }
    let mut current = claimed;
    let mut point = Vec::with_capacity(arity);
    let inv_two = Goldilocks::from_u64((zkie_core::common::field::P + 1) / 2);
    for values in &proof.rounds {
        if values[0] + values[1] != current { return None; }
        transcript.absorb_fields(values);
        let r = transcript.field();
        point.push(r);
        let c2 = (values[2] - values[1] - values[1] + values[0]) * inv_two;
        let c1 = values[1] - values[0] - c2;
        current = values[0] + r * (c1 + r * c2);
    }
    Some((point, current))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::common::mle;

    #[test]
    fn owned_and_slice_rounds_points_and_terminals_match() {
        for n in [1, 4, 32, 128] {
            let a: Vec<_> = (0..n).map(|i| Goldilocks::from_u64((i * 17 + 3) as u64)).collect();
            let b: Vec<_> = (0..n).map(|i| Goldilocks::from_u64((i * i + 11) as u64)).collect();
            let mut slice_transcript = Transcript::new(b"argmax-v2-ownership-parity");
            let mut owned_transcript = Transcript::new(b"argmax-v2-ownership-parity");
            slice_transcript.absorb_u64(n as u64);
            owned_transcript.absorb_u64(n as u64);
            let (slice_proof, slice_point, slice_a, slice_b) = prove(&a, &b, &mut slice_transcript).unwrap();
            let (owned_proof, owned_point, owned_a, owned_b) = prove_owned(a.clone(), b.clone(), &mut owned_transcript).unwrap();
            assert_eq!(slice_proof.rounds, owned_proof.rounds);
            assert_eq!(slice_point, owned_point);
            assert_eq!((slice_a, slice_b), (owned_a, owned_b));
            assert_eq!((owned_a, owned_b), (mle::eval(&a, &owned_point), mle::eval(&b, &owned_point)));
            assert_eq!(slice_transcript.field(), owned_transcript.field());
        }
        let mut t = Transcript::new(b"invalid");
        assert!(prove_owned(vec![], vec![], &mut t).is_none());
        assert!(prove_owned(vec![Goldilocks::ZERO; 2], vec![Goldilocks::ZERO; 4], &mut t).is_none());
    }

    #[test]
    fn sequential_roundtrip_and_statement_binding() {
        let a: Vec<_> = [1, 2, 3, 4].into_iter().map(Goldilocks::from_u64).collect();
        let b: Vec<_> = [5, 6, 7, 8].into_iter().map(Goldilocks::from_u64).collect();
        let claimed = a.iter().zip(&b).fold(Goldilocks::ZERO, |s, (&x, &y)| s + x*y);
        let mut pt = Transcript::new(b"argmax-v2-test");
        pt.absorb_u64(4);
        let (proof, point, av, bv) = prove(&a, &b, &mut pt).unwrap();
        let mut vt = Transcript::new(b"argmax-v2-test");
        vt.absorb_u64(4);
        let (vp, terminal) = verify(&proof, 2, claimed, &mut vt).unwrap();
        assert_eq!(point, vp);
        assert_eq!((av, bv), (mle::eval(&a, &vp), mle::eval(&b, &vp)));
        assert_eq!(terminal, av*bv);
        let mut wrong = Transcript::new(b"argmax-v2-test");
        wrong.absorb_u64(5);
        let result = verify(&proof, 2, claimed, &mut wrong);
        assert!(result.map_or(true, |(p, t)| t != mle::eval(&a, &p)*mle::eval(&b, &p)));
        let mut malformed = Transcript::new(b"argmax-v2-test");
        assert!(verify(&proof, 3, claimed, &mut malformed).is_none());
    }
}
