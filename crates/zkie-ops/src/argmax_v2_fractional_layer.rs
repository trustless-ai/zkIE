//! Private sequential-FS fractional-layer prototype. Terminal evaluations must
//! be authenticated by the caller; this module is not a range verifier.
use zkie_core::common::field::{Field, Goldilocks, PrimeCharacteristicRing};
use zkie_core::common::transcript::Transcript;

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct LayerProof { rounds: Vec<[Goldilocks; 4]> }

// Same polynomial as logup_gkr::build_terms: eq * (next_num - low_num *
// high_den - high_num * low_den + c * (next_den - low_den * high_den)).
fn relation(v: &[Goldilocks; 7], c: Goldilocks) -> Goldilocks {
    v[0] * (v[1] - v[3]*v[6] - v[4]*v[5] + c*(v[2] - v[5]*v[6]))
}

fn interpolate(v: &[Goldilocks; 4], x: Goldilocks) -> Goldilocks {
    let mut out = Goldilocks::ZERO;
    for k in 0..4 {
        let mut term = v[k];
        for j in 0..4 {
            if j != k {
                let kj = Goldilocks::from_u64(k as u64) - Goldilocks::from_u64(j as u64);
                term *= (x - Goldilocks::from_u64(j as u64)) * kj.inverse();
            }
        }
        out += term;
    }
    out
}

pub(crate) fn prove(
    inputs: [&[Goldilocks]; 7], c: Goldilocks, ts: &mut Transcript,
) -> Option<(LayerProof, Vec<Goldilocks>, [Goldilocks; 7])> {
    let n = inputs[0].len();
    if !n.is_power_of_two() || inputs.iter().any(|v| v.len() != n) { return None; }
    let mut buffers: Vec<Vec<Goldilocks>> = inputs.iter().map(|v| v.to_vec()).collect();
    let mut rounds = Vec::new();
    let mut point = Vec::new();
    while buffers[0].len() > 1 {
        let mut evaluations = [Goldilocks::ZERO; 4];
        for i in 0..buffers[0].len()/2 {
            for k in 0..4 {
                let kf = Goldilocks::from_u64(k as u64);
                let mut v = [Goldilocks::ZERO; 7];
                for j in 0..7 {
                    let a = buffers[j][2*i];
                    v[j] = a + kf * (buffers[j][2*i+1] - a);
                }
                evaluations[k] += relation(&v, c);
            }
        }
        ts.absorb_fields(&evaluations);
        let r = ts.field();
        point.push(r); rounds.push(evaluations);
        for buf in &mut buffers {
            for i in 0..buf.len()/2 { buf[i] = buf[2*i] + r*(buf[2*i+1] - buf[2*i]); }
            buf.truncate(buf.len()/2);
        }
    }
    let mut terminal = [Goldilocks::ZERO; 7];
    for i in 0..7 { terminal[i] = buffers[i][0]; }
    Some((LayerProof { rounds }, point, terminal))
}

/// Caller supplies independently authenticated terminal evaluations.
pub(crate) fn verify(
    proof: &LayerProof, arity: usize, c: Goldilocks, terminal: &[Goldilocks; 7], ts: &mut Transcript,
) -> Option<Vec<Goldilocks>> {
    if proof.rounds.len() != arity { return None; }
    let mut current = Goldilocks::ZERO;
    let mut point = Vec::with_capacity(arity);
    for message in &proof.rounds {
        if message[0] + message[1] != current { return None; }
        ts.absorb_fields(message);
        let r = ts.field(); point.push(r);
        current = interpolate(message, r);
    }
    if current != relation(terminal, c) { return None; }
    Some(point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::common::mle;

    #[test]
    fn fractional_layer_degree_three_sequential_roundtrip() {
        let n = 8;
        let eq = mle::eq_evals(&[2, 3, 5].map(Goldilocks::from_u64));
        let lo: Vec<_> = (1..=n).map(|i| Goldilocks::from_u64(i as u64)).collect();
        let hi: Vec<_> = (11..11+n).map(|i| Goldilocks::from_u64(i as u64)).collect();
        let dl: Vec<_> = (21..21+n).map(|i| Goldilocks::from_u64(i as u64)).collect();
        let dh: Vec<_> = (31..31+n).map(|i| Goldilocks::from_u64(i as u64)).collect();
        let nn: Vec<_> = (0..n).map(|i| lo[i]*dh[i] + hi[i]*dl[i]).collect();
        let nd: Vec<_> = (0..n).map(|i| dl[i]*dh[i]).collect();
        let tables: [&[Goldilocks]; 7] = [&eq, &nn, &nd, &lo, &hi, &dl, &dh];
        let c = Goldilocks::from_u64(9);
        let mut prover = Transcript::new(b"fractional-layer-test"); prover.absorb_u64(7);
        let (mut proof, point, terminal) = prove(tables, c, &mut prover).unwrap();
        for i in 0..7 { assert_eq!(terminal[i], mle::eval(tables[i], &point)); }
        let mut verifier = Transcript::new(b"fractional-layer-test"); verifier.absorb_u64(7);
        assert_eq!(verify(&proof, 3, c, &terminal, &mut verifier), Some(point));
        proof.rounds[0][2] += Goldilocks::ONE;
        let mut verifier = Transcript::new(b"fractional-layer-test"); verifier.absorb_u64(7);
        assert!(verify(&proof, 3, c, &terminal, &mut verifier).is_none());
    }
}
