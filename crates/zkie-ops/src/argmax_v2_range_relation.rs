//! Private algebraic relation subclaim; does not establish limb ranges.
use zkie_core::common::field::{Goldilocks, PrimeCharacteristicRing};
use zkie_core::common::transcript::Transcript;
use zkie_core::pcs::whir::{Commitment, Proof, ProverData, Whir};

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct RelationProof { openings: Vec<Proof> }

fn challenge(roots: &[Commitment], rows: usize, cols: usize, context: &[u8]) -> Option<Vec<Goldilocks>> {
    if roots.len() != 5 || !rows.is_power_of_two() || !cols.is_power_of_two() { return None; }
    let total = rows.checked_mul(cols)?;
    let arity = total.trailing_zeros() as usize;
    let mut t = Transcript::new(b"zkie-argmax-v2-range-relation-v1");
    t.absorb_u64(context.len() as u64); t.absorb(context);
    t.absorb_u64(rows as u64); t.absorb_u64(cols as u64);
    for root in roots { t.absorb(&bincode::serialize(root).ok()?); }
    Some(t.field_vec(arity))
}

pub(super) fn prove(whir: &Whir, row_whir: &Whir, roots: &[Commitment], data: Vec<ProverData>, rows: usize, cols: usize, context: &[u8]) -> Option<RelationProof> {
    if data.len() != 5 { return None; }
    let arity = whir.num_variables();
    if rows.checked_mul(cols)?.trailing_zeros() as usize != arity || row_whir.num_variables() < rows.trailing_zeros() as usize { return None; }
    let point = challenge(roots, rows, cols, context)?;
    let mut row_point = point[cols.trailing_zeros() as usize..].to_vec();
    row_point.resize(row_whir.num_variables(), Goldilocks::ZERO);
    let protocol = whir.opening_protocol(arity, 1);
    let mut iter = data.into_iter();
    let mut openings = vec![row_whir.open(iter.next()?, &row_whir.opening_protocol(row_whir.num_variables(), 1), &row_point).0];
    openings.extend(iter.map(|d| whir.open(d, &protocol, &point).0));
    Some(RelationProof { openings })
}

/// Roots are a padded row-max vector, logits, then low/middle/high 16-bit limbs.
/// Acceptance here only proves a field equality; range lookups are mandatory
/// and must authenticate these exact limb commitments separately.
pub(super) fn verify(whir: &Whir, row_whir: &Whir, roots: &[Commitment], proof: &RelationProof, rows: usize, cols: usize, context: &[u8]) -> bool {
    if proof.openings.len() != 5 { return false; }
    let arity = whir.num_variables();
    if rows.checked_mul(cols).map(|x| x.trailing_zeros() as usize) != Some(arity) || row_whir.num_variables() < rows.trailing_zeros() as usize { return false; }
    let Some(point) = challenge(roots, rows, cols, context) else { return false };
    let mut row_point = point[cols.trailing_zeros() as usize..].to_vec();
    row_point.resize(row_whir.num_variables(), Goldilocks::ZERO);
    let protocol = whir.opening_protocol(arity, 1);
    let Some(first) = row_whir.verify(&roots[0], &proof.openings[0], &row_whir.opening_protocol(row_whir.num_variables(), 1), &row_point).ok() else { return false };
    let values: Option<Vec<_>> = roots[1..].iter().zip(&proof.openings[1..])
        .map(|(root, opening)| whir.verify(root, opening, &protocol, &point).ok()).collect();
    let Some(v) = values else { return false };
    first - v[0] == v[1] + Goldilocks::from_u64(1 << 16) * v[2] + Goldilocks::from_u64(1u64 << 32) * v[3]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn different_rows_use_suffix_and_reject_wrong_context() {
        let w = Whir::new_testing(5);
        let mut maxima = vec![Goldilocks::ZERO; 32];
        for (i, &v) in [10, 20, 30, 40].iter().enumerate() { maxima[i] = Goldilocks::from_u64(v); }
        let logits: Vec<_> = (0..32).map(|i| Goldilocks::from_u64(([10,20,30,40][i/8] - i%8) as u64)).collect();
        let low: Vec<_> = (0..32).map(|i| Goldilocks::from_u64((i%8) as u64)).collect();
        let zero=vec![Goldilocks::ZERO;32];
        let mut roots=Vec::new(); let mut data=Vec::new();
        for v in [&maxima,&logits,&low,&zero,&zero] { let (r,d,_)=w.commit(v); roots.push(r); data.push(d); }
        let proof=prove(&w,&w,&roots,data,4,8,b"context").unwrap();
        assert!(verify(&w,&w,&roots,&proof,4,8,b"context"));
        assert!(!verify(&w,&w,&roots,&proof,4,8,b"wrong"));
        assert!(!verify(&w,&w,&roots,&proof,8,4,b"context"));
    }
    #[test]
    fn single_openings_authenticate_difference_relation() {
        let whir = Whir::new_testing(5);
        let logits: Vec<_> = (0..32).map(Goldilocks::from_u64).collect();
        let max = vec![Goldilocks::from_u64(31); 32];
        let low: Vec<_> = (0..32).map(|i| Goldilocks::from_u64(31-i)).collect();
        let zero = vec![Goldilocks::ZERO; 32];
        let tables = [&max, &logits, &low, &zero, &zero];
        let mut roots = Vec::new(); let mut data = Vec::new();
        for table in tables { let (r, d, _) = whir.commit(table); roots.push(r); data.push(d); }
        let proof = prove(&whir, &whir, &roots, data, 4, 8, b"test").unwrap();
        assert!(verify(&whir, &whir, &roots, &proof, 4, 8, b"test"));
        let (bad, _, _) = whir.commit(&vec![Goldilocks::ONE; 32]);
        roots[2] = bad;
        assert!(!verify(&whir, &whir, &roots, &proof, 4, 8, b"test"));
    }
}
