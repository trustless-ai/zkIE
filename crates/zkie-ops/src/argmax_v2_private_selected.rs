//! Private equality subclaim only; it does not prove row maxima or graph input.
use crate::argmax_v2_sumcheck::{self, ProductProof};
use zkie_core::common::field::{Goldilocks, PrimeCharacteristicRing};
use zkie_core::common::transcript::Transcript;
use zkie_core::pcs::whir::{Commitment, Proof, ProverData, Whir};

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct SelectedEquality { reduction: ProductProof, logits_open: Proof, rows_open: Proof }

fn setup(logits_root: &Commitment, rows_root: &Commitment, rows: usize, cols: usize, ids: &[u32], context: &[u8]) -> Option<(Transcript, Vec<Goldilocks>)> {
    rows.checked_mul(cols)?;
    if !rows.is_power_of_two() || !cols.is_power_of_two() || ids.len()!=rows || ids.iter().any(|&i| i as usize>=cols) { return None; }
    let mut t=Transcript::new(b"zkie-argmax-v2-private-selected-v1");
    t.absorb_u64(context.len() as u64); t.absorb(context);
    t.absorb_u64(rows as u64); t.absorb_u64(cols as u64);
    t.absorb(&bincode::serialize(logits_root).ok()?); t.absorb(&bincode::serialize(rows_root).ok()?);
    for &i in ids { t.absorb_u64(i as u64); }
    let rho=t.field(); let mut powers=Vec::with_capacity(rows); let mut p=Goldilocks::ONE;
    for _ in 0..rows { powers.push(p); p*=rho; }
    Some((t,powers))
}

pub(super) fn prove(logits_root: &Commitment, rows_root: &Commitment, logits_data: ProverData, rows_data: ProverData, matrix_whir: &Whir, row_whir: &Whir, logits: &[Goldilocks], maxima: &[Goldilocks], rows: usize, cols: usize, ids: &[u32], context: &[u8]) -> Option<SelectedEquality> {
    let (mut t,powers)=setup(logits_root,rows_root,rows,cols,ids,context)?;
    let total=rows.checked_mul(cols)?;
    if logits.len()!=total || maxima.len()!=rows || matrix_whir.num_variables()!=total.trailing_zeros() as usize || row_whir.num_variables()<rows.trailing_zeros() as usize { return None; }
    let mut selector=vec![Goldilocks::ZERO;total];
    for row in 0..rows { selector[row*cols+ids[row] as usize]=powers[row]; }
    let diff: Vec<_>=(0..total).map(|i| logits[i]-maxima[i/cols]).collect();
    let (reduction,point,_,_)=argmax_v2_sumcheck::prove_owned(diff,selector,&mut t)?;
    let mut row_point=point[cols.trailing_zeros() as usize..].to_vec(); row_point.resize(row_whir.num_variables(),Goldilocks::ZERO);
    let (logits_open,_)=matrix_whir.open(logits_data,&matrix_whir.opening_protocol(matrix_whir.num_variables(),1),&point);
    let (rows_open,_)=row_whir.open(rows_data,&row_whir.opening_protocol(row_whir.num_variables(),1),&row_point);
    Some(SelectedEquality { reduction, logits_open, rows_open })
}

pub(super) fn verify(proof: &SelectedEquality, logits_root: &Commitment, rows_root: &Commitment, matrix_whir: &Whir, row_whir: &Whir, rows: usize, cols: usize, ids: &[u32], context: &[u8]) -> bool {
    let Some((mut t,powers))=setup(logits_root,rows_root,rows,cols,ids,context) else {return false};
    let Some(total)=rows.checked_mul(cols) else {return false}; let arity=total.trailing_zeros() as usize;
    if matrix_whir.num_variables()!=arity || row_whir.num_variables()<rows.trailing_zeros() as usize {return false;}
    let Some((point,terminal))=argmax_v2_sumcheck::verify(&proof.reduction,arity,Goldilocks::ZERO,&mut t) else {return false};
    let mut selector=Goldilocks::ZERO;
    for row in 0..rows { let index=row*cols+ids[row] as usize; let mut term=powers[row];
        for (bit,&r) in point.iter().enumerate() {term*=if (index>>bit)&1==1 {r} else {Goldilocks::ONE-r};} selector+=term; }
    let mut rp=point[cols.trailing_zeros() as usize..].to_vec(); rp.resize(row_whir.num_variables(),Goldilocks::ZERO);
    let Ok(x)=matrix_whir.verify(logits_root,&proof.logits_open,&matrix_whir.opening_protocol(arity,1),&point) else {return false};
    let Ok(y)=row_whir.verify(rows_root,&proof.rows_open,&row_whir.opening_protocol(row_whir.num_variables(),1),&rp) else {return false};
    terminal==(x-y)*selector
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn private_values_different_rows_and_wrong_context() {
        let w=Whir::new_testing(5); let maxima=[10,20,30,40].map(Goldilocks::from_u64);
        let logits: Vec<_>=(0..32).map(|i| Goldilocks::from_u64(([10,20,30,40][i/8]-i%8) as u64)).collect();
        let mut padded=vec![Goldilocks::ZERO;32]; padded[..4].copy_from_slice(&maxima);
        let (xr,xd,_)=w.commit(&logits); let (mr,md,_)=w.commit(&padded); let ids=[0,0,0,0];
        let p=prove(&xr,&mr,xd,md,&w,&w,&logits,&maxima,4,8,&ids,b"context").unwrap();
        assert!(verify(&p,&xr,&mr,&w,&w,4,8,&ids,b"context"));
        assert!(!verify(&p,&xr,&mr,&w,&w,4,8,&ids,b"wrong"));
        assert!(!verify(&p,&xr,&mr,&w,&w,4,8,&[0,1,0,0],b"context"));
    }
}
