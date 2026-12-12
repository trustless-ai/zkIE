//! Private sequential-FS fractional chain prototype. Returned leaf claims must
//! be authenticated against the same commitments absorbed into the transcript.
use zkie_core::common::field::{Field, Goldilocks, PrimeCharacteristicRing};
use zkie_core::common::{mle, transcript::Transcript};

#[derive(serde::Serialize, serde::Deserialize)]
struct Layer { rounds: Vec<[Goldilocks; 4]>, terminal: [Goldilocks; 4] }
#[derive(serde::Serialize, serde::Deserialize)]
struct Chain { layers: Vec<Layer>, top_num: Goldilocks, top_den: Goldilocks }

fn start(statement: &[u8], roots: &[Vec<u8>], n: usize) -> Transcript {
    let mut t = Transcript::new(b"zkie-argmax-v2-fractional-chain-v1");
    t.absorb_u64(statement.len() as u64); t.absorb(statement);
    t.absorb_u64(roots.len() as u64);
    for root in roots { t.absorb_u64(root.len() as u64); t.absorb(root); }
    t.absorb_u64(n as u64); t
}
fn interp(v: &[Goldilocks; 4], x: Goldilocks) -> Goldilocks {
    let mut out = Goldilocks::ZERO;
    for i in 0..4 {
        let mut p = v[i];
        for j in 0..4 { if i != j {
            let a = Goldilocks::from_u64(i as u64) - Goldilocks::from_u64(j as u64);
            p *= (x - Goldilocks::from_u64(j as u64)) * a.inverse();
        }}
        out += p;
    }
    out
}
fn product(v: &[Goldilocks; 5], c: Goldilocks) -> Goldilocks {
    v[0] * (v[1]*v[4] + v[2]*v[3] + c*v[3]*v[4])
}
fn prove(num: &[Goldilocks], den: &[Goldilocks], statement: &[u8], roots: &[Vec<u8>]) -> Option<Chain> {
    if num.len() != den.len() || !num.len().is_power_of_two() || num.len() < 2 { return None; }
    let n = num.len();
    let mut ns = vec![num.to_vec()]; let mut ds = vec![den.to_vec()];
    while ns.last()?.len() > 1 {
        let a = ns.last()?; let b = ds.last()?; let h = a.len()/2;
        ns.push((0..h).map(|i| a[i]*b[i+h] + a[i+h]*b[i]).collect());
        ds.push((0..h).map(|i| b[i]*b[i+h]).collect());
    }
    let top_num = ns.last()?[0]; let top_den = ds.last()?[0];
    let mut t = start(statement, roots, n);
    t.absorb_field(top_num); t.absorb_field(top_den);
    let mut point = Vec::new(); let mut layers = Vec::new();
    for level in (0..ns.len()-1).rev() {
        let c = t.field(); let h = ns[level].len()/2;
        let mut bufs = vec![mle::eq_evals(&point), ns[level][..h].to_vec(), ns[level][h..].to_vec(), ds[level][..h].to_vec(), ds[level][h..].to_vec()];
        let mut rounds = Vec::new(); let mut next_point = Vec::new();
        while bufs[0].len() > 1 {
            let mut msg = [Goldilocks::ZERO; 4];
            for i in 0..bufs[0].len()/2 { for k in 0..4 {
                let x = Goldilocks::from_u64(k as u64); let mut v = [Goldilocks::ZERO; 5];
                for j in 0..5 { v[j] = bufs[j][2*i] + x*(bufs[j][2*i+1]-bufs[j][2*i]); }
                msg[k] += product(&v,c);
            }}
            t.absorb_fields(&msg); let r = t.field(); rounds.push(msg); next_point.push(r);
            for buf in &mut bufs { for i in 0..buf.len()/2 { buf[i] = buf[2*i]+r*(buf[2*i+1]-buf[2*i]); } buf.truncate(buf.len()/2); }
        }
        let terminal = [bufs[1][0],bufs[2][0],bufs[3][0],bufs[4][0]];
        t.absorb_fields(&terminal); let fold = t.field(); next_point.push(fold);
        point = next_point; layers.push(Layer { rounds, terminal });
    }
    Some(Chain { layers, top_num, top_den })
}
fn verify(proof: &Chain, n: usize, claimed: Goldilocks, statement: &[u8], roots: &[Vec<u8>]) -> Option<(Vec<Goldilocks>, Goldilocks, Goldilocks)> {
    if !n.is_power_of_two() || n < 2 || proof.layers.len() != n.trailing_zeros() as usize || proof.top_den == Goldilocks::ZERO || proof.top_num != claimed*proof.top_den { return None; }
    let mut t = start(statement, roots, n); t.absorb_field(proof.top_num); t.absorb_field(proof.top_den);
    let mut point = Vec::new(); let mut num = proof.top_num; let mut den = proof.top_den;
    for (i, layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len() != i { return None; }
        let c = t.field(); let mut current = num + c*den; let mut u = Vec::new();
        for msg in &layer.rounds {
            if msg[0]+msg[1] != current { return None; }
            t.absorb_fields(msg); let r=t.field(); u.push(r); current=interp(msg,r);
        }
        let eq = mle::eq_poly(&point, &u);
        let [nl,nh,dl,dh] = layer.terminal;
        if current != product(&[eq,nl,nh,dl,dh],c) { return None; }
        t.absorb_fields(&layer.terminal); let r=t.field();
        num=nl+r*(nh-nl); den=dl+r*(dh-dl); u.push(r); point=u;
    }
    Some((point,num,den))
}

// Private prototype only: this checks a split identity lookup, not an Argmax.
// As in the existing split lookup, count commitments precede the random
// denominator challenges; no explicit count range/sum proof is added here.
// This prototype still requires independent protocol review before use.
#[derive(serde::Serialize, serde::Deserialize)]
struct IdentityLookupProof {
    witness: Chain,
    table: Chain,
    witness_open: zkie_core::pcs::whir::Proof,
    count_open: zkie_core::pcs::whir::Proof,
}

fn identity_challenges(statement: &[u8], roots: &[Vec<u8>], n: usize) -> (Goldilocks, Goldilocks) {
    let mut t = start(statement, roots, n);
    t.absorb(b"identity-16-logup");
    (t.field(), t.field())
}

fn identity_prove(
    limb: &[Goldilocks], counts: &[Goldilocks], statement: &[u8],
    limb_root: &zkie_core::pcs::whir::Commitment,
    count_root: &zkie_core::pcs::whir::Commitment,
    limb_data: zkie_core::pcs::whir::ProverData,
    count_data: zkie_core::pcs::whir::ProverData,
    limb_whir: &zkie_core::pcs::whir::Whir,
    count_whir: &zkie_core::pcs::whir::Whir,
) -> Option<IdentityLookupProof> {
    if counts.len() != 1<<16 || !limb.len().is_power_of_two() || limb.len() < 32
        || limb_whir.num_variables() != limb.len().trailing_zeros() as usize
        || count_whir.num_variables() != 16 { return None; }
    let roots = vec![bincode::serialize(limb_root).ok()?, bincode::serialize(count_root).ok()?];
    let (alpha, beta) = identity_challenges(statement, &roots, limb.len());
    let wd: Vec<_> = limb.iter().map(|&x| alpha + x + beta*x).collect();
    let wn = vec![Goldilocks::ONE; limb.len()];
    let td: Vec<_> = (0..1<<16).map(|i| { let x=Goldilocks::from_u64(i); alpha+x+beta*x }).collect();
    let tn: Vec<_> = counts.iter().map(|&x| Goldilocks::ZERO-x).collect();
    let mut w_statement = statement.to_vec(); w_statement.extend_from_slice(b"/witness");
    let mut t_statement = statement.to_vec(); t_statement.extend_from_slice(b"/table");
    let witness = prove(&wn, &wd, &w_statement, &roots)?;
    let table = prove(&tn, &td, &t_statement, &roots)?;
    if witness.top_den == Goldilocks::ZERO || table.top_den == Goldilocks::ZERO
        || witness.top_num*table.top_den + table.top_num*witness.top_den != Goldilocks::ZERO { return None; }
    let wc = witness.top_num * witness.top_den.inverse();
    let tc = table.top_num * table.top_den.inverse();
    let (wp, _, _) = verify(&witness, limb.len(), wc, &w_statement, &roots)?;
    let (tp, _, _) = verify(&table, counts.len(), tc, &t_statement, &roots)?;
    let (witness_open, _) = limb_whir.open(limb_data, &limb_whir.opening_protocol(limb_whir.num_variables(), 1), &wp);
    let (count_open, _) = count_whir.open(count_data, &count_whir.opening_protocol(16, 1), &tp);
    Some(IdentityLookupProof { witness, table, witness_open, count_open })
}

fn identity_verify(
    proof: &IdentityLookupProof, n: usize, statement: &[u8],
    limb_root: &zkie_core::pcs::whir::Commitment, count_root: &zkie_core::pcs::whir::Commitment,
    limb_whir: &zkie_core::pcs::whir::Whir, count_whir: &zkie_core::pcs::whir::Whir,
) -> bool {
    if !n.is_power_of_two() || n < 32 || limb_whir.num_variables() != n.trailing_zeros() as usize || count_whir.num_variables() != 16
        || proof.witness.top_den == Goldilocks::ZERO || proof.table.top_den == Goldilocks::ZERO { return false; }
    if proof.witness.top_num*proof.table.top_den + proof.table.top_num*proof.witness.top_den != Goldilocks::ZERO { return false; }
    let roots = match (bincode::serialize(limb_root),bincode::serialize(count_root)) { (Ok(a),Ok(b))=>vec![a,b], _=>return false };
    let (alpha,beta)=identity_challenges(statement,&roots,n);
    let mut ws=statement.to_vec(); ws.extend_from_slice(b"/witness");
    let mut ts=statement.to_vec(); ts.extend_from_slice(b"/table");
    let Some((wp,wn,wd))=verify(&proof.witness,n,proof.witness.top_num*proof.witness.top_den.inverse(),&ws,&roots) else { return false };
    let Some((tp,tn,td))=verify(&proof.table,1<<16,proof.table.top_num*proof.table.top_den.inverse(),&ts,&roots) else { return false };
    let Ok(x)=limb_whir.verify(limb_root,&proof.witness_open,&limb_whir.opening_protocol(limb_whir.num_variables(),1),&wp) else { return false };
    let Ok(count)=count_whir.verify(count_root,&proof.count_open,&count_whir.opening_protocol(16,1),&tp) else { return false };
    let index = tp.iter().enumerate().fold(Goldilocks::ZERO, |s,(i,&r)| s+Goldilocks::from_u64(1u64<<i)*r);
    wn == Goldilocks::ONE && wd == alpha+x+beta*x && tn == Goldilocks::ZERO-count && td == alpha+index+beta*index
}

// Internal experiment: three independent fractional chains share one identity
// count commitment. Their terminal points are distinct; this does NOT implement
// the common-point batching required by the complete V2 reduction.
#[derive(serde::Serialize, serde::Deserialize)]
struct SharedIdentityProof {
    witnesses: Vec<Chain>, table: Chain,
    witness_opens: Vec<zkie_core::pcs::whir::Proof>, count_open: zkie_core::pcs::whir::Proof,
}
fn shared_statement(statement: &[u8], role: u8) -> Vec<u8> {
    let mut s = b"zkie-argmax-v2-shared-identity-v1".to_vec();
    s.extend_from_slice(&(statement.len() as u64).to_le_bytes()); s.extend_from_slice(statement); s.push(role); s
}
fn shared_identity_prove(
    limbs: [&[Goldilocks]; 3], counts: &[Goldilocks], statement: &[u8],
    roots: &[zkie_core::pcs::whir::Commitment; 3], count_root: &zkie_core::pcs::whir::Commitment,
    data: [zkie_core::pcs::whir::ProverData; 3], count_data: zkie_core::pcs::whir::ProverData,
    w: &zkie_core::pcs::whir::Whir, cw: &zkie_core::pcs::whir::Whir,
) -> Option<SharedIdentityProof> {
    let n = limbs[0].len();
    if !n.is_power_of_two() || n < 32 || limbs.iter().any(|x| x.len()!=n)
        || counts.len()!=1<<16 || w.num_variables()!=n.trailing_zeros() as usize || cw.num_variables()!=16 { return None; }
    let mut encoded: Vec<Vec<u8>> = roots.iter().map(|r| bincode::serialize(r)).collect::<Result<_,_>>().ok()?;
    encoded.push(bincode::serialize(count_root).ok()?);
    let base=shared_statement(statement, 255);
    let (alpha,beta)=identity_challenges(&base,&encoded,n);
    let one=vec![Goldilocks::ONE;n];
    let mut witnesses=Vec::new(); let mut opens=Vec::new();
    for (i, (limb, pd)) in limbs.iter().zip(data).enumerate() {
        let den: Vec<_> = limb.iter().map(|&x| alpha+x+beta*x).collect();
        let st=shared_statement(statement,i as u8);
        let chain=prove(&one,&den,&st,&encoded)?;
        if chain.top_den==Goldilocks::ZERO {return None;}
        let (point,_,_)=verify(&chain,n,chain.top_num*chain.top_den.inverse(),&st,&encoded)?;
        let (opening,_)=w.open(pd,&w.opening_protocol(w.num_variables(),1),&point);
        witnesses.push(chain); opens.push(opening);
    }
    let tn: Vec<_> = counts.iter().map(|&x| Goldilocks::ZERO-x).collect();
    let td: Vec<_> = (0..1<<16).map(|i| {let x=Goldilocks::from_u64(i); alpha+x+beta*x}).collect();
    let st=shared_statement(statement,3);
    let table=prove(&tn,&td,&st,&encoded)?;
    if table.top_den==Goldilocks::ZERO {return None;}
    let total=witnesses.iter().fold(table.top_num*table.top_den.inverse(), |sum,c| sum+c.top_num*c.top_den.inverse());
    if total!=Goldilocks::ZERO {return None;}
    let (point,_,_)=verify(&table,1<<16,table.top_num*table.top_den.inverse(),&st,&encoded)?;
    let (count_open,_)=cw.open(count_data,&cw.opening_protocol(16,1),&point);
    Some(SharedIdentityProof{witnesses,table,witness_opens:opens,count_open})
}
fn shared_identity_verify(
    proof: &SharedIdentityProof, n: usize, statement: &[u8],
    roots: &[zkie_core::pcs::whir::Commitment; 3], count_root: &zkie_core::pcs::whir::Commitment,
    w: &zkie_core::pcs::whir::Whir, cw: &zkie_core::pcs::whir::Whir,
) -> bool {
    if !n.is_power_of_two() || n<32 || w.num_variables()!=n.trailing_zeros() as usize || cw.num_variables()!=16
        || proof.witnesses.len()!=3 || proof.witness_opens.len()!=3 || proof.table.top_den==Goldilocks::ZERO
        || proof.witnesses.iter().any(|c| c.top_den==Goldilocks::ZERO) { return false; }
    let Some(mut encoded)=roots.iter().map(|r| bincode::serialize(r).ok()).collect::<Option<Vec<_>>>() else {return false};
    let Ok(count_encoded)=bincode::serialize(count_root) else{return false}; encoded.push(count_encoded);
    let base=shared_statement(statement,255); let (alpha,beta)=identity_challenges(&base,&encoded,n);
    let total=proof.witnesses.iter().fold(proof.table.top_num*proof.table.top_den.inverse(),|sum,c| sum+c.top_num*c.top_den.inverse());
    if total!=Goldilocks::ZERO {return false;}
    for i in 0..3 {
        let c=&proof.witnesses[i]; let st=shared_statement(statement,i as u8);
        let Some((point,num,den))=verify(c,n,c.top_num*c.top_den.inverse(),&st,&encoded) else{return false};
        let Ok(x)=w.verify(&roots[i],&proof.witness_opens[i],&w.opening_protocol(w.num_variables(),1),&point) else{return false};
        if num!=Goldilocks::ONE || den!=alpha+x+beta*x {return false;}
    }
    let c=&proof.table; let st=shared_statement(statement,3);
    let Some((point,num,den))=verify(c,1<<16,c.top_num*c.top_den.inverse(),&st,&encoded) else{return false};
    let Ok(count)=cw.verify(count_root,&proof.count_open,&cw.opening_protocol(16,1),&point) else{return false};
    let index=point.iter().enumerate().fold(Goldilocks::ZERO,|s,(i,&r)|s+Goldilocks::from_u64(1u64<<i)*r);
    num==Goldilocks::ZERO-count && den==alpha+index+beta*index
}

// Private toy composition only. Its expected roots are supplied by the caller;
// it has no authenticated graph producer or input-token binding.
pub(crate) struct ToyArgmaxProof {
    count_roots: Vec<zkie_core::pcs::whir::Commitment>,
    lookups: Vec<IdentityLookupProof>,
    relation: crate::argmax_v2_range_relation::RelationProof,
    selected: crate::argmax_v2_private_selected::SelectedEquality,
}
fn toy_context(statement: &[u8], rows: usize, cols: usize, vocab: usize, ids: &[u32], roots: &[zkie_core::pcs::whir::Commitment], counts: &[zkie_core::pcs::whir::Commitment]) -> Option<Vec<u8>> {
    if !rows.is_power_of_two() || !cols.is_power_of_two() || ids.len()!=rows || vocab==0 || vocab>cols || roots.len()!=5 || counts.len()!=3 || ids.iter().any(|&i| i as usize>=vocab) { return None; }
    rows.checked_mul(cols)?;
    let mut out=Vec::new();
    out.extend_from_slice(&(statement.len() as u64).to_le_bytes()); out.extend_from_slice(statement);
    for v in [rows,cols,vocab] { out.extend_from_slice(&(v as u64).to_le_bytes()); }
    for &i in ids { out.extend_from_slice(&(i as u64).to_le_bytes()); }
    out.extend(bincode::serialize(roots).ok()?); out.extend(bincode::serialize(counts).ok()?);
    Some(out)
}
pub(crate) fn toy_prove(statement: &[u8], rows: usize, cols: usize, vocab: usize, ids: &[u32], roots: &[zkie_core::pcs::whir::Commitment], data: Vec<zkie_core::pcs::whir::ProverData>, tables: [&[Goldilocks];5], w: &zkie_core::pcs::whir::Whir, rw: &zkie_core::pcs::whir::Whir, cw: &zkie_core::pcs::whir::Whir) -> Option<ToyArgmaxProof> {
    if data.len()!=5 || roots.len()!=5 || tables[0].len()<rows || tables[1..].iter().any(|x| x.len()!=rows.checked_mul(cols).unwrap_or(0)) { return None; }
    let mut counts=Vec::new(); let mut count_roots=Vec::new(); let mut count_data=Vec::new();
    for limb in &tables[2..5] {
        let mut m=vec![Goldilocks::ZERO;1<<16];
        for &value in *limb { let x=zkie_core::common::fixed_point::to_i64(value); if !(0..65536).contains(&x) { return None; } m[x as usize]+=Goldilocks::ONE; }
        let (root,pd,_)=cw.commit(&m); counts.push(m); count_roots.push(root); count_data.push(pd);
    }
    let ctx=toy_context(statement,rows,cols,vocab,ids,roots,&count_roots)?;
    let mut lookups=Vec::new();
    for (i,cd) in count_data.into_iter().enumerate() { lookups.push(identity_prove(tables[i+2],&counts[i],&ctx,&roots[i+2],&count_roots[i],data[i+2].clone(),cd,w,cw)?); }
    let selected=crate::argmax_v2_private_selected::prove(&roots[1],&roots[0],data[1].clone(),data[0].clone(),w,rw,tables[1],&tables[0][..rows],rows,cols,ids,&ctx)?;
    let relation=crate::argmax_v2_range_relation::prove(w,rw,roots,data,rows,cols,&ctx)?;
    Some(ToyArgmaxProof{count_roots,lookups,relation,selected})
}
pub(crate) fn toy_verify(proof: &ToyArgmaxProof, statement: &[u8], rows: usize, cols: usize, vocab: usize, ids: &[u32], roots: &[zkie_core::pcs::whir::Commitment], w: &zkie_core::pcs::whir::Whir, rw: &zkie_core::pcs::whir::Whir, cw: &zkie_core::pcs::whir::Whir) -> bool {
    let Some(ctx)=toy_context(statement,rows,cols,vocab,ids,roots,&proof.count_roots) else {return false};
    if proof.lookups.len()!=3 { return false; }
    (0..3).all(|i| identity_verify(&proof.lookups[i],rows*cols,&ctx,&roots[i+2],&proof.count_roots[i],w,cw))
        && crate::argmax_v2_range_relation::verify(w,rw,roots,&proof.relation,rows,cols,&ctx)
        && crate::argmax_v2_private_selected::verify(&proof.selected,&roots[1],&roots[0],w,rw,rows,cols,ids,&ctx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Whir;

    #[test]
    fn shared_count_three_identity_chains() {
        let w=Whir::new_testing(5); let cw=Whir::new_testing(16);
        let a: Vec<_>=(0..32).map(Goldilocks::from_u64).collect();
        let b: Vec<_>=(0..32).map(|i|Goldilocks::from_u64((i%7) as u64)).collect();
        let c=vec![Goldilocks::ZERO;32];
        let mut counts=vec![Goldilocks::ZERO;1<<16];
        for limb in [&a,&b,&c] { for &x in limb { counts[zkie_core::common::fixed_point::to_i64(x) as usize]+=Goldilocks::ONE; } }
        let (r0,d0,_)=w.commit(&a); let (r1,d1,_)=w.commit(&b); let (r2,d2,_)=w.commit(&c);
        let roots=[r0,r1,r2]; let (cr,cd,_)=cw.commit(&counts);
        let proof=shared_identity_prove([&a,&b,&c],&counts,b"shared-test",&roots,&cr,[d0,d1,d2],cd,&w,&cw).unwrap();
        assert!(shared_identity_verify(&proof,32,b"shared-test",&roots,&cr,&w,&cw));
        assert!(!shared_identity_verify(&proof,32,b"wrong-context",&roots,&cr,&w,&cw));
        let mut wrong=roots.clone(); wrong.swap(0,1);
        assert!(!shared_identity_verify(&proof,32,b"shared-test",&wrong,&cr,&w,&cw));
        let (_,_,_)=(&a,&b,&c);
    }

    // Deliberately tiny, ignored, and test-only: roots are supplied by the caller,
    // not authenticated to any graph. This does not use production parameters.
    fn microbench(rows: usize) {
        use std::time::Instant;
        const COLS: usize = 64;
        assert!(rows == 16 || rows == 64);
        let total = rows * COLS;
        let started = Instant::now();
        let w = Whir::new_testing(total.trailing_zeros() as usize);
        let rw = Whir::new_testing((rows.trailing_zeros() as usize).max(5));
        let cw = Whir::new_testing(16);
        let ids: Vec<u32> = (0..rows).map(|r| ((r * 7 + 3) % COLS) as u32).collect();
        let maxima: Vec<_> = (0..rows).map(|r| Goldilocks::from_u64(1000 + r as u64)).collect();
        let mut logits = Vec::with_capacity(total);
        let mut limbs = [Vec::with_capacity(total), Vec::with_capacity(total), Vec::with_capacity(total)];
        for row in 0..rows { for col in 0..COLS {
            let delta = if col == ids[row] as usize { 0 } else { 1 + (col % 31) as u64 };
            logits.push(maxima[row] - Goldilocks::from_u64(delta));
            limbs[0].push(Goldilocks::from_u64(delta));
            limbs[1].push(Goldilocks::ZERO); limbs[2].push(Goldilocks::ZERO);
        }}
        let mut padded_maxima = maxima.clone();
        padded_maxima.resize(1 << rw.num_variables(), Goldilocks::ZERO);
        let tables: [&[Goldilocks]; 5] = [&padded_maxima, &logits, &limbs[0], &limbs[1], &limbs[2]];
        let mut roots = Vec::new(); let mut data = Vec::new();
        for (i, table) in tables.iter().enumerate() {
            let (root, pd, _) = if i == 0 { rw.commit(table) } else { w.commit(table) };
            roots.push(root); data.push(pd);
        }
        let prep = started.elapsed();
        // Independent stage timing uses the exact same data, roots, ids and WHIR.
        for row in 0..rows {
            assert_eq!(logits[row * COLS + ids[row] as usize], maxima[row]);
            for col in 0..COLS { assert_eq!(logits[row * COLS + col], maxima[row] - Goldilocks::from_u64(if col == ids[row] as usize { 0 } else { 1 + (col % 31) as u64 })); }
        }
        let selected_context = b"offline-selected-stage-v1";
        let selected_data = (data[1].clone(), data[0].clone());
        let started = Instant::now();
        let selected = crate::argmax_v2_private_selected::prove(&roots[1], &roots[0], selected_data.0, selected_data.1, &w, &rw, &logits, &maxima, rows, COLS, &ids, selected_context).expect("selected equality");
        let selected_prove = started.elapsed();
        let started = Instant::now();
        assert!(crate::argmax_v2_private_selected::verify(&selected, &roots[1], &roots[0], &w, &rw, rows, COLS, &ids, selected_context));
        let selected_verify = started.elapsed();
        let started = Instant::now();
        // Includes construction and commitment of three 16-bit count columns.
        let proof = toy_prove(b"offline-argmax-microbench-v1", rows, COLS, COLS, &ids,
            &roots, data, tables, &w, &rw, &cw).expect("honest component proof");
        let prove = started.elapsed();
        let started = Instant::now();
        let ok = toy_verify(&proof, b"offline-argmax-microbench-v1", rows, COLS, COLS,
            &ids, &roots, &w, &rw, &cw);
        let verify = started.elapsed();
        assert!(ok);

        // Isolated legacy-style selector commitment and openings, not a full
        // legacy Argmax proof; verification is outside the measured opening stage.
        let mut selector = vec![Goldilocks::ZERO; total];
        for row in 0..rows { selector[row * COLS + ids[row] as usize] = Goldilocks::ONE; }
        let started = Instant::now(); let (sel_root, sel_data, _) = w.commit(&selector);
        let legacy_commit = started.elapsed();
        let protocol = w.opening_protocol(w.num_variables(), 1);
        let points: Vec<Vec<Goldilocks>> = (0..rows).map(|row| {
            let index = row * COLS + ids[row] as usize;
            (0..w.num_variables()).map(|bit| Goldilocks::from_u64(((index >> bit) & 1) as u64)).collect()
        }).collect();
        let started = Instant::now();
        let mut opens = Vec::with_capacity(rows);
        let mut remaining = Some(sel_data);
        for (row, point) in points.into_iter().enumerate() {
            let opening_data = if row + 1 == rows { remaining.take().unwrap() } else { remaining.as_ref().unwrap().clone() };
            let (opening, value) = w.open(opening_data, &protocol, &point);
            assert_eq!(value, Goldilocks::ONE); opens.push((point, opening));
        }
        let legacy_open = started.elapsed();
        for (point, opening) in &opens { assert_eq!(w.verify(&sel_root, opening, &protocol, point).ok(), Some(Goldilocks::ONE)); }
        println!("argmax_component rows={rows} cols={COLS} whir=new_testing security=32 pow=10 matrix_arity={} row_arity={} count_arity=16 prep_s={:.6} selected_prove_s={:.6} selected_verify_s={:.6} prove_s={:.6} verify_s={:.6} verified={ok} proof_bytes=unavailable_no_canonical_encoding legacy_selector_commit_s={:.6} legacy_selector_open_s={:.6} legacy_openings={rows} logits_root=caller_trusted graph_binding=none", w.num_variables(), rw.num_variables(), prep.as_secs_f64(), selected_prove.as_secs_f64(), selected_verify.as_secs_f64(), prove.as_secs_f64(), verify.as_secs_f64(), legacy_commit.as_secs_f64(), legacy_open.as_secs_f64());
    }

    // Test-only fixture driver. Raw inputs are little-endian signed i64 logits
    // and u32 row IDs. The external runner pins both files by SHA-256.
    #[test]
    #[ignore = "caller-pinned offline component benchmark"]
    fn pinned_component_benchmark() {
        use std::{env, fs, time::Instant};
        use zkie_core::common::fixed_point::from_i64;
        let started = Instant::now();
        let rows: usize = env::var("ZKIE_BENCH_ROWS").unwrap().parse().unwrap();
        let cols: usize = env::var("ZKIE_BENCH_COLS").unwrap().parse().unwrap();
        let cap: usize = env::var("ZKIE_BENCH_MAX_ELEMENTS").unwrap().parse().unwrap();
        let n = rows.checked_mul(cols).unwrap();
        if n > 4096 {
            assert!(cfg!(target_os="linux"), "large fixture requires Linux limits");
            let expected: u64 = env::var("ZKIE_BENCH_AS_BYTES").unwrap().parse().unwrap();
            assert!(expected >= 256 * 1024 * 1024);
            let limits=fs::read_to_string("/proc/self/limits").unwrap();
            let line=limits.lines().find(|l| l.starts_with("Max address space")).expect("missing address-space limit");
            let fields: Vec<_>=line.split_whitespace().collect();
            assert_eq!(fields[3].parse::<u64>().unwrap(),expected);
            assert_eq!(fields[4].parse::<u64>().unwrap(),expected);
        }
        assert!(rows.is_power_of_two() && cols.is_power_of_two() && n >= 32 && n <= cap);
        let raw = fs::read(env::var("ZKIE_BENCH_LOGITS").unwrap()).unwrap();
        let raw_ids = fs::read(env::var("ZKIE_BENCH_IDS").unwrap()).unwrap();
        assert_eq!(raw.len(), n.checked_mul(8).unwrap()); assert_eq!(raw_ids.len(), rows.checked_mul(4).unwrap());
        let ints: Vec<i64> = raw.chunks_exact(8).map(|x| i64::from_le_bytes(x.try_into().unwrap())).collect();
        let ids: Vec<u32> = raw_ids.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
        assert!(ints.iter().all(|&x| (-(1i64<<50)..=(1i64<<50)).contains(&x)));
        println!("row_ids={ids:?}");
        let mode = env::var("ZKIE_BENCH_MODE").unwrap();
        let make_whir = |arity| match mode.as_str() { "test" => Whir::new_testing(arity), "production" => Whir::new(arity), _ => panic!("invalid benchmark mode") };
        let w = make_whir(n.trailing_zeros() as usize);
        let rw = make_whir((rows.trailing_zeros() as usize).max(5));
        let cw = make_whir(16);
        let mut maxima=vec![Goldilocks::ZERO; 1 << rw.num_variables()];
        let mut logits=Vec::with_capacity(n); let mut limbs=[Vec::with_capacity(n),Vec::with_capacity(n),Vec::with_capacity(n)];
        for row in 0..rows {
            let slice=&ints[row*cols..(row+1)*cols]; let max=*slice.iter().max().unwrap();
            assert!((ids[row] as usize)<cols && slice[ids[row] as usize]==max);
            maxima[row]=from_i64(max);
            for &x in slice {
                let diff=(max as i128)-(x as i128); assert!((0..(1i128<<48)).contains(&diff));
                logits.push(from_i64(x));
                for j in 0..3 { limbs[j].push(Goldilocks::from_u64(((diff >> (16*j)) & 65535) as u64)); }
            }
        }
        let tables: [&[Goldilocks];5]=[&maxima,&logits,&limbs[0],&limbs[1],&limbs[2]];
        let mut roots=Vec::new(); let mut data=Vec::new();
        for (i,table) in tables.iter().enumerate() { let (r,d,_)=if i==0 {rw.commit(table)} else {w.commit(table)}; roots.push(r); data.push(d); }
        let prep=started.elapsed();
        let proof_start=Instant::now();
        let start=Instant::now();
        let mut counts=Vec::new(); let mut count_roots=Vec::new(); let mut count_data=Vec::new();
        for limb in &tables[2..5] { let mut m=vec![Goldilocks::ZERO;1<<16];
            for &v in *limb { m[zkie_core::common::fixed_point::to_i64(v) as usize]+=Goldilocks::ONE; }
            let (r,d,_)=cw.commit(&m); counts.push(m); count_roots.push(r); count_data.push(d);
        }
        let count_time=start.elapsed();
        let ctx=toy_context(b"pinned-component-v1",rows,cols,cols,&ids,&roots,&count_roots).unwrap();
        let start=Instant::now();
        let selected=crate::argmax_v2_private_selected::prove(&roots[1],&roots[0],data[1].clone(),data[0].clone(),&w,&rw,&logits,&maxima[..rows],rows,cols,&ids,&ctx).unwrap();
        let selected_time=start.elapsed();
        let start=Instant::now();
        let mut lookups=Vec::new();
        for (i,cd) in count_data.into_iter().enumerate() { lookups.push(identity_prove(tables[i+2],&counts[i],&ctx,&roots[i+2],&count_roots[i],data[i+2].clone(),cd,&w,&cw).unwrap()); }
        let relation=crate::argmax_v2_range_relation::prove(&w,&rw,&roots,data,rows,cols,&ctx).unwrap();
        let range_time=start.elapsed();
        let proof=ToyArgmaxProof{count_roots,lookups,relation,selected};
        let total_prove=proof_start.elapsed();
        let start=Instant::now(); let ok=toy_verify(&proof,b"pinned-component-v1",rows,cols,cols,&ids,&roots,&w,&rw,&cw); let verify=start.elapsed();
        assert!(ok);
        println!("pinned_component mode={mode} rows={rows} cols={cols} prep_s={:.6} count_commit_s={:.6} selected_s={:.6} range_lookup_s={:.6} total_prove_wall_s={:.6} verify_s={:.6} verified=true logits_root=caller_trusted graph_binding=none proof_bytes=unspecified",prep.as_secs_f64(),count_time.as_secs_f64(),selected_time.as_secs_f64(),range_time.as_secs_f64(),total_prove.as_secs_f64(),verify.as_secs_f64());
    }

    #[test]
    #[ignore = "small local Argmax component microbenchmark; not a model proof"]
    fn microbench_argmax_16x64() { microbench(16); }

    #[test]
    #[ignore = "small local Argmax component microbenchmark; not a model proof"]
    fn microbench_argmax_64x64() { microbench(64); }

    #[test]
    fn private_combined_toy_ties_padding_and_context() {
        use zkie_core::common::fixed_point::from_i64;
        let w=Whir::new_testing(5); let cw=Whir::new_testing(16);
        let maxima=[10i64,20,30,40];
        let mut rows=vec![Goldilocks::ZERO;32];
        for i in 0..4 { rows[i]=from_i64(maxima[i]); }
        let mut logits=Vec::new(); let mut limbs=[Vec::new(),Vec::new(),Vec::new()];
        for row in 0..4 { for col in 0..8 {
            let x=if col==7 { -(1i64<<41) } else if col<2 { maxima[row] } else { maxima[row]-col as i64 };
            logits.push(from_i64(x)); let diff=(maxima[row]-x) as u64;
            for j in 0..3 { limbs[j].push(Goldilocks::from_u64((diff>>(16*j))&65535)); }
        }}
        let tables: [&[Goldilocks];5]=[&rows,&logits,&limbs[0],&limbs[1],&limbs[2]];
        let mut roots=Vec::new(); let mut data=Vec::new();
        for t in tables { let (r,d,_)=w.commit(t); roots.push(r); data.push(d); }
        let ids=[0,1,0,1];
        let proof=toy_prove(b"toy-statement",4,8,7,&ids,&roots,data,tables,&w,&w,&cw).unwrap();
        assert!(toy_verify(&proof,b"toy-statement",4,8,7,&ids,&roots,&w,&w,&cw));
        assert!(!toy_verify(&proof,b"wrong",4,8,7,&ids,&roots,&w,&w,&cw));
        assert!(!toy_verify(&proof,b"toy-statement",4,8,7,&[0,7,0,1],&roots,&w,&w,&cw));
        assert!(!toy_verify(&proof,b"toy-statement",4,8,7,&[0,2,0,1],&roots,&w,&w,&cw));
        let mut wrong_roots=roots.clone();
        wrong_roots.swap(1,2);
        assert!(!toy_verify(&proof,b"toy-statement",4,8,7,&ids,&wrong_roots,&w,&w,&cw));
    }

    #[test]
    fn three_identity_lookups_share_recomposition_roots() {
        use crate::argmax_v2_range_relation as relation;
        let w=Whir::new_testing(5); let cw=Whir::new_testing(16);
        let max=vec![Goldilocks::from_u64(31);32];
        let logits: Vec<_>=(0..32).map(Goldilocks::from_u64).collect();
        let low: Vec<_>=(0..32).map(|i| Goldilocks::from_u64(31-i)).collect();
        let zero=vec![Goldilocks::ZERO;32];
        let tables=[&max,&logits,&low,&zero,&zero];
        let mut roots=Vec::new(); let mut data=Vec::new();
        for table in tables { let (root,prover,_) = w.commit(table); roots.push(root); data.push(prover); }
        let mut lookups=Vec::new();
        let mut count_roots=Vec::new();
        for limb in 0..3 {
            let mut counts=vec![Goldilocks::ZERO;1<<16];
            if limb == 0 { for i in 0..32 { counts[i]=Goldilocks::ONE; } }
            else { counts[0]=Goldilocks::from_u64(32); }
            let (cr,cd,_)=cw.commit(&counts);
            let values=if limb == 0 { &low } else { &zero };
            let proof=identity_prove(values,&counts,b"three-limbs",&roots[limb+2],&cr,data[limb+2].clone(),cd,&w,&cw).unwrap();
            lookups.push(proof); count_roots.push(cr);
        }
        let relation_proof=relation::prove(&w,&w,&roots,data,4,8,b"three-limbs").unwrap();
        for i in 0..3 { assert!(identity_verify(&lookups[i],32,b"three-limbs",&roots[i+2],&count_roots[i],&w,&cw)); }
        assert!(relation::verify(&w,&w,&roots,&relation_proof,4,8,b"three-limbs"));
        let (wrong,_,_)=w.commit(&vec![Goldilocks::ONE;32]);
        roots[2]=wrong;
        assert!(!identity_verify(&lookups[0],32,b"three-limbs",&roots[2],&count_roots[0],&w,&cw));
        assert!(!relation::verify(&w,&w,&roots,&relation_proof,4,8,b"three-limbs"));
    }


    #[test]
    fn identity_lookup_two_chains_and_expected_limb_root() {
        let limb: Vec<_> = (0..32).map(Goldilocks::from_u64).collect();
        let mut counts = vec![Goldilocks::ZERO; 1<<16];
        for i in 0..32 { counts[i] = Goldilocks::ONE; }
        let lw = Whir::new_testing(5); let cw = Whir::new_testing(16);
        let (lr, ld, _) = lw.commit(&limb); let (cr, cd, _) = cw.commit(&counts);
        let proof = identity_prove(&limb,&counts,b"toy",&lr,&cr,ld,cd,&lw,&cw).unwrap();
        assert!(identity_verify(&proof,32,b"toy",&lr,&cr,&lw,&cw));
        let (wrong, _, _) = lw.commit(&vec![Goldilocks::ZERO; 32]);
        assert!(!identity_verify(&proof,32,b"toy",&wrong,&cr,&lw,&cw));
        assert!(!identity_verify(&proof,32,b"wrong",&lr,&cr,&lw,&cw));
    }

    #[test]
    fn chain_leaf_openings_use_expected_whir_roots() {
        let num: Vec<_> = (1..=32).map(Goldilocks::from_u64).collect();
        let den = vec![Goldilocks::ONE; 32];
        let whir = Whir::new_testing(5);
        let (nr, nd, np) = whir.commit(&num);
        let (dr, dd, dp) = whir.commit(&den);
        let roots = vec![bincode::serialize(&nr).unwrap(), bincode::serialize(&dr).unwrap()];
        let proof = prove(&num, &den, b"statement", &roots).unwrap();
        let (point, a, b) = verify(&proof, 32, Goldilocks::from_u64(528), b"statement", &roots).unwrap();
        let (no, _) = whir.open(nd, &np, &point);
        let (do_, _) = whir.open(dd, &dp, &point);
        assert_eq!(whir.verify(&nr, &no, &np, &point).ok(), Some(a));
        assert_eq!(whir.verify(&dr, &do_, &dp, &point).ok(), Some(b));
        let (other, _, _) = whir.commit(&vec![Goldilocks::ZERO; 32]);
        assert_ne!(whir.verify(&other, &no, &np, &point).ok(), Some(a));
    }
    #[test]
    fn chain_binds_statement_roots_and_leaf() {
        let num: Vec<_> = [1,2,3,4,5,6,7,8].map(Goldilocks::from_u64).to_vec();
        let den = vec![Goldilocks::ONE; 8];
        let roots = vec![b"root-a".to_vec(), b"root-b".to_vec()];
        let mut p = prove(&num,&den,b"statement",&roots).unwrap();
        let sum=Goldilocks::from_u64(36);
        let (point,a,b)=verify(&p,8,sum,b"statement",&roots).unwrap();
        assert_eq!(a,mle::eval(&num,&point)); assert_eq!(b,mle::eval(&den,&point));
        assert!(verify(&p,8,sum,b"wrong",&roots).map_or(true, |(r,x,y)| x!=mle::eval(&num,&r) || y!=mle::eval(&den,&r)));
        let mut bad_roots=roots.clone(); bad_roots[0].push(0);
        assert!(verify(&p,8,sum,b"statement",&bad_roots).map_or(true, |(r,x,y)| x!=mle::eval(&num,&r) || y!=mle::eval(&den,&r)));
        p.layers[1].terminal[0] += Goldilocks::ONE;
        assert!(verify(&p,8,sum,b"statement",&roots).map_or(true, |(r,x,y)| x!=mle::eval(&num,&r) || y!=mle::eval(&den,&r)));
    }
}
