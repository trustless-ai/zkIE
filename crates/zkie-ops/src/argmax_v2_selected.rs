//! Private selected-logit subclaim. This is not an Argmax or model verifier.
use crate::argmax_v2_sumcheck::{self, ProductProof};
use zkie_core::common::field::{Goldilocks, PrimeCharacteristicRing};
use zkie_core::common::transcript::Transcript;
use zkie_core::pcs::whir::{Commitment, OpeningProtocol, Proof, ProverData, Whir};

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct SelectedProof { reduction: ProductProof, opening: Proof }

fn setup(root: &Commitment, rows: usize, cols: usize, ids: &[u32], selected: &[Goldilocks], context: &[u8]) -> Option<(Transcript, Vec<Goldilocks>, Goldilocks)> {
    let total = rows.checked_mul(cols)?;
    if !rows.is_power_of_two() || !cols.is_power_of_two() || !total.is_power_of_two()
        || ids.len() != rows || selected.len() != rows || ids.iter().any(|&x| x as usize >= cols) { return None; }
    let mut t = Transcript::new(b"zkie-argmax-v2-selected-subclaim-v1");
    t.absorb_u64(context.len() as u64); t.absorb(context);
    t.absorb(&bincode::serialize(root).ok()?);
    t.absorb_u64(rows as u64); t.absorb_u64(cols as u64);
    for &id in ids { t.absorb_u64(id as u64); }
    t.absorb_fields(selected);
    let rho = t.field();
    let mut powers = Vec::with_capacity(rows);
    let mut power = Goldilocks::ONE;
    let mut claim = Goldilocks::ZERO;
    for &value in selected { powers.push(power); claim += power * value; power *= rho; }
    Some((t, powers, claim))
}

pub(super) fn prove(root: &Commitment, data: ProverData, protocol: &OpeningProtocol, whir: &Whir, logits: &[Goldilocks], rows: usize, cols: usize, ids: &[u32], selected: &[Goldilocks], context: &[u8]) -> Option<SelectedProof> {
    let (mut t, powers, _) = setup(root, rows, cols, ids, selected, context)?;
    if logits.len() != rows.checked_mul(cols)? || whir.num_variables() != logits.len().trailing_zeros() as usize { return None; }
    let mut selector = vec![Goldilocks::ZERO; logits.len()];
    for row in 0..rows { selector[row * cols + ids[row] as usize] = powers[row]; }
    let (reduction, point, _, _) = argmax_v2_sumcheck::prove(logits, &selector, &mut t)?;
    let (opening, _) = whir.open(data, protocol, &point);
    Some(SelectedProof { reduction, opening })
}

pub(super) fn verify(proof: &SelectedProof, root: &Commitment, whir: &Whir, rows: usize, cols: usize, ids: &[u32], selected: &[Goldilocks], context: &[u8]) -> bool {
    let Some((mut t, powers, claim)) = setup(root, rows, cols, ids, selected, context) else { return false };
    let Some(total) = rows.checked_mul(cols) else { return false };
    let arity = total.trailing_zeros() as usize;
    if whir.num_variables() != arity { return false; }
    let Some((point, terminal)) = argmax_v2_sumcheck::verify(&proof.reduction, arity, claim, &mut t) else { return false };
    let mut selector_eval = Goldilocks::ZERO;
    for row in 0..rows {
        let index = row * cols + ids[row] as usize;
        let mut term = powers[row];
        for (bit, &r) in point.iter().enumerate() { term *= if (index >> bit) & 1 == 1 { r } else { Goldilocks::ONE - r }; }
        selector_eval += term;
    }
    let protocol = whir.opening_protocol(arity, 1);
    match whir.verify(root, &proof.opening, &protocol, &point) {
        Ok(logit_eval) => terminal == logit_eval * selector_eval,
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trusted_root_selected_value_roundtrip() {
        let logits: Vec<_> = (0..32).map(Goldilocks::from_u64).collect();
        let ids = [0, 6, 3, 4];
        let selected = [0, 14, 19, 28].map(Goldilocks::from_u64);
        let whir = Whir::new_testing(5);
        let (root, data, protocol) = whir.commit(&logits);
        let proof = prove(&root, data, &protocol, &whir, &logits, 4, 8, &ids, &selected, b"test").unwrap();
        assert!(verify(&proof, &root, &whir, 4, 8, &ids, &selected, b"test"));
        let bad_ids = [0, 5, 3, 4];
        assert!(!verify(&proof, &root, &whir, 4, 8, &bad_ids, &selected, b"test"));
        let bad_values = [0, 15, 19, 28].map(Goldilocks::from_u64);
        assert!(!verify(&proof, &root, &whir, 4, 8, &ids, &bad_values, b"test"));
        let other_logits = vec![Goldilocks::ONE; 32];
        let (other_root, _, _) = whir.commit(&other_logits);
        assert!(!verify(&proof, &other_root, &whir, 4, 8, &ids, &selected, b"test"));
        assert!(!verify(&proof, &root, &whir, 4, 8, &[0, 6, 3, 8], &selected, b"test"));
        assert!(!verify(&proof, &root, &whir, 4, 8, &ids, &selected, b"wrong"));
    }
}
