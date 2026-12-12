//! Private batched fractional-chain experiment.  Terminal claims are not
//! authenticated here; callers must bind every leaf to its commitment.
use zkie_core::common::field::{Field, Goldilocks as F, PrimeCharacteristicRing};
use zkie_core::common::{mle, transcript::Transcript};

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Layer { rounds: Vec<[[F; 4]; 3]>, terminal: [[F; 4]; 3] }
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct BatchedChain { layers: Vec<Layer>, pub(crate) top: [[F; 2]; 3] }
fn start(statement: &[u8], roots: &[Vec<u8>], n: usize) -> Transcript {
    let mut t=Transcript::new(b"zkie-argmax-v2-batched-fractional-chain-v1");
    t.absorb_u64(statement.len() as u64); t.absorb(statement);
    t.absorb_u64(roots.len() as u64);
    for r in roots { t.absorb_u64(r.len() as u64); t.absorb(r); }
    t.absorb_u64(n as u64); t
}
fn interp(v: &[F;4], x: F) -> F {
    let mut out=F::ZERO;
    for i in 0..4 { let mut p=v[i]; for j in 0..4 { if i!=j { p *= (x-F::from_u64(j as u64))*(F::from_u64(i as u64)-F::from_u64(j as u64)).inverse(); } } out+=p; } out
}
fn product(v: &[F;5], c:F)->F { v[0]*(v[1]*v[4]+v[2]*v[3]+c*v[3]*v[4]) }
fn levels(num:&[F],den:&[F])->(Vec<Vec<F>>,Vec<Vec<F>>) {
    let mut ns=vec![num.to_vec()]; let mut ds=vec![den.to_vec()];
    while ns.last().unwrap().len()>1 { let a=ns.last().unwrap(); let b=ds.last().unwrap(); let h=a.len()/2;
        ns.push((0..h).map(|i|a[i]*b[i+h]+a[i+h]*b[i]).collect());
        ds.push((0..h).map(|i|b[i]*b[i+h]).collect()); }
    (ns,ds)
}
// Every chain's round message is absorbed before the shared round challenge.
pub(crate) fn prove(nums:[&[F];3], dens:[&[F];3], statement:&[u8], roots:&[Vec<u8>])->Option<BatchedChain> {
    let n=nums[0].len();
    if n<2 || !n.is_power_of_two() || nums.iter().chain(dens.iter()).any(|v|v.len()!=n) { return None; }
    let trees:Vec<_>=(0..3).map(|i|levels(nums[i],dens[i])).collect();
    let top=std::array::from_fn(|i|[*trees[i].0.last().unwrap().first().unwrap(),*trees[i].1.last().unwrap().first().unwrap()]);
    let mut t=start(statement,roots,n); for x in &top { t.absorb_fields(x); }
    let mut point=Vec::new(); let mut layers=Vec::new();
    for level in (0..n.trailing_zeros() as usize).rev() {
        let c=t.field(); let h=trees[0].0[level].len()/2;
        let mut bufs:Vec<Vec<Vec<F>>>=(0..3).map(|i|vec![mle::eq_evals(&point),trees[i].0[level][..h].to_vec(),trees[i].0[level][h..].to_vec(),trees[i].1[level][..h].to_vec(),trees[i].1[level][h..].to_vec()]).collect();
        let mut rounds=Vec::new(); let mut next=Vec::new();
        while bufs[0][0].len()>1 {
            let mut messages=[[F::ZERO;4];3];
            for j in 0..3 { for i in 0..bufs[j][0].len()/2 { for k in 0..4 { let x=F::from_u64(k as u64); let mut v=[F::ZERO;5]; for z in 0..5 {v[z]=bufs[j][z][2*i]+x*(bufs[j][z][2*i+1]-bufs[j][z][2*i]);} messages[j][k]+=product(&v,c); } } }
            for m in &messages { t.absorb_fields(m); } let r=t.field(); rounds.push(messages); next.push(r);
            for group in &mut bufs { for b in group { for i in 0..b.len()/2 { b[i]=b[2*i]+r*(b[2*i+1]-b[2*i]); } b.truncate(b.len()/2); } }
        }
        let terminal=std::array::from_fn(|j|[bufs[j][1][0],bufs[j][2][0],bufs[j][3][0],bufs[j][4][0]]);
        for x in &terminal {t.absorb_fields(x);} let r=t.field(); next.push(r); point=next; layers.push(Layer{rounds,terminal});
    }
    Some(BatchedChain{layers,top})
}
pub(crate) fn verify(proof:&BatchedChain,n:usize,statement:&[u8],roots:&[Vec<u8>])->Option<(Vec<F>,[[F;2];3])> {
    if n<2 || !n.is_power_of_two() || proof.layers.len()!=n.trailing_zeros() as usize {return None;}
    let mut t=start(statement,roots,n); for x in &proof.top {t.absorb_fields(x);}
    let mut claims=proof.top; let mut point=Vec::new();
    for (idx,layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len()!=idx {return None;}
        let c=t.field(); let mut current=std::array::from_fn::<_,3,_>(|j|claims[j][0]+c*claims[j][1]); let mut next=Vec::new();
        for messages in &layer.rounds {
            for j in 0..3 {if messages[j][0]+messages[j][1]!=current[j] {return None;}}
            for m in messages {t.absorb_fields(m);} let r=t.field(); next.push(r);
            for j in 0..3 {current[j]=interp(&messages[j],r);}
        }
        let eq=mle::eq_poly(&point,&next);
        for j in 0..3 {let [nl,nh,dl,dh]=layer.terminal[j]; if current[j]!=product(&[eq,nl,nh,dl,dh],c) {return None;}}
        for x in &layer.terminal {t.absorb_fields(x);} let r=t.field(); next.push(r);
        for j in 0..3 {let [nl,nh,dl,dh]=layer.terminal[j]; claims[j]=[nl+r*(nh-nl),dl+r*(dh-dl)];} point=next;
    }
    Some((point,claims))
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn shared_points_and_transcript_binding() {
        let nums:Vec<Vec<F>>=(0..3).map(|j|(0..32).map(|i|F::from_u64((i+j+1) as u64)).collect()).collect();
        let dens:Vec<Vec<F>>=(0..3).map(|j|(0..32).map(|i|F::from_u64((3*i+j+9) as u64)).collect()).collect();
        let roots=vec![vec![1],vec![2],vec![3],vec![4]];
        let p=prove([&nums[0],&nums[1],&nums[2]],[&dens[0],&dens[1],&dens[2]],b"statement",&roots).unwrap();
        let (point,claims)=verify(&p,32,b"statement",&roots).unwrap();
        for j in 0..3 {assert_eq!(claims[j],[mle::eval(&nums[j],&point),mle::eval(&dens[j],&point)]);}
        assert!(verify(&p,32,b"wrong",&roots).is_none());
        let mut swapped=roots.clone(); swapped.swap(0,1); assert!(verify(&p,32,b"statement",&swapped).is_none());
        let mut bad=p.clone(); bad.layers[1].terminal[1][0]+=F::ONE; assert!(verify(&bad,32,b"statement",&roots).is_none());
    }
}

// Experimental identity lookup: one count root for all limbs. The returned
// common point/evaluations are useful only after this verifier succeeds.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct IdentityBatch { witness:BatchedChain, table:BatchedChain, limb_open:Vec<zkie_core::pcs::whir::Proof>, count_open:zkie_core::pcs::whir::Proof }
fn identity_ctx(statement:&[u8],roots:&[zkie_core::pcs::whir::Commitment;3],count:&zkie_core::pcs::whir::Commitment,n:usize)->Option<(Vec<Vec<u8>>,F,F)> {
    let mut rs:Vec<Vec<u8>>=roots.iter().map(|x|bincode::serialize(x).ok()).collect::<Option<_>>()?; rs.push(bincode::serialize(count).ok()?);
    let mut t=start(statement,&rs,n); t.absorb(b"shared-identity-16-v1"); Some((rs,t.field(),t.field()))
}
pub(crate) fn identity_prove(limbs:[&[F];3],counts:&[F],statement:&[u8],roots:&[zkie_core::pcs::whir::Commitment;3],count_root:&zkie_core::pcs::whir::Commitment,data:[zkie_core::pcs::whir::ProverData;3],count_data:zkie_core::pcs::whir::ProverData,w:&zkie_core::pcs::whir::Whir,cw:&zkie_core::pcs::whir::Whir)->Option<IdentityBatch> {
    let n=limbs[0].len(); if n<32 || !n.is_power_of_two() || limbs.iter().any(|x|x.len()!=n) || counts.len()!=1<<16 || w.num_variables()!=n.trailing_zeros() as usize || cw.num_variables()!=16 {return None;}
    let (rs,a,b)=identity_ctx(statement,roots,count_root,n)?;
    let one=vec![F::ONE;n]; let den:Vec<Vec<F>>=limbs.iter().map(|v|v.iter().map(|&x|a+x+b*x).collect()).collect();
    let mut ws=statement.to_vec(); ws.extend_from_slice(b"/limbs"); let mut ts=statement.to_vec(); ts.extend_from_slice(b"/count");
    let witness=prove([&one,&one,&one],[&den[0],&den[1],&den[2]],&ws,&rs)?;
    let tn:Vec<_>=counts.iter().map(|&x|F::ZERO-x).collect(); let td:Vec<_>=(0..1<<16).map(|i|{let x=F::from_u64(i);a+x+b*x}).collect();
    // Redundant table lanes are an intentionally unoptimized test wrapper.
    let table=prove([&tn,&tn,&tn],[&td,&td,&td],&ts,&rs)?;
    if witness.top.iter().any(|x|x[1]==F::ZERO) || table.top[0][1]==F::ZERO {return None;}
    if witness.top.iter().fold(table.top[0][0]*table.top[0][1].inverse(),|s,x|s+x[0]*x[1].inverse())!=F::ZERO {return None;}
    let (wp,_)=verify(&witness,n,&ws,&rs)?; let (tp,_)=verify(&table,1<<16,&ts,&rs)?;
    let limb_open=data.into_iter().map(|pd|w.open(pd,&w.opening_protocol(w.num_variables(),1),&wp).0).collect();
    let (count_open,_)=cw.open(count_data,&cw.opening_protocol(16,1),&tp);
    Some(IdentityBatch{witness,table,limb_open,count_open})
}
pub(crate) fn identity_verify(proof:&IdentityBatch,n:usize,statement:&[u8],roots:&[zkie_core::pcs::whir::Commitment;3],count_root:&zkie_core::pcs::whir::Commitment,w:&zkie_core::pcs::whir::Whir,cw:&zkie_core::pcs::whir::Whir)->Option<(Vec<F>,[F;3])> {
    if n<32 || !n.is_power_of_two() || w.num_variables()!=n.trailing_zeros() as usize || cw.num_variables()!=16 || proof.limb_open.len()!=3 || proof.witness.top.iter().any(|x|x[1]==F::ZERO) || proof.table.top[0][1]==F::ZERO {return None;}
    let (rs,a,b)=identity_ctx(statement,roots,count_root,n)?;
    if proof.witness.top.iter().fold(proof.table.top[0][0]*proof.table.top[0][1].inverse(),|s,x|s+x[0]*x[1].inverse())!=F::ZERO {return None;}
    let mut ws=statement.to_vec();ws.extend_from_slice(b"/limbs");let mut ts=statement.to_vec();ts.extend_from_slice(b"/count");
    let (wp,wc)=verify(&proof.witness,n,&ws,&rs)?; let (tp,tc)=verify(&proof.table,1<<16,&ts,&rs)?;
    let mut vals=[F::ZERO;3];
    for i in 0..3 {vals[i]=w.verify(&roots[i],&proof.limb_open[i],&w.opening_protocol(w.num_variables(),1),&wp).ok()?; if wc[i]!=[F::ONE,a+vals[i]+b*vals[i]] {return None;}}
    let cv=cw.verify(count_root,&proof.count_open,&cw.opening_protocol(16,1),&tp).ok()?;
    let index=tp.iter().enumerate().fold(F::ZERO,|s,(i,&x)|s+F::from_u64(1u64<<i)*x);
    if tc[0]!=[F::ZERO-cv,a+index+b*index] {return None;}
    Some((wp,vals))
}
#[cfg(test)] mod identity_tests {
    use super::*;
    #[test] fn shared_count_common_point_whir() {
        let limbs:Vec<Vec<F>>=(0..3).map(|j|(0..32).map(|i|F::from_u64(((i*7+j*11)%101) as u64)).collect()).collect();
        let mut counts=vec![F::ZERO;1<<16]; for j in 0..3 {for i in 0..32 { counts[(i*7+j*11)%101]+=F::ONE; }}
        let w=zkie_core::pcs::whir::Whir::new_testing(5); let cw=zkie_core::pcs::whir::Whir::new_testing(16);
        let (r0,d0,_)=w.commit(&limbs[0]);let (r1,d1,_)=w.commit(&limbs[1]);let (r2,d2,_)=w.commit(&limbs[2]);let roots=[r0,r1,r2];let (cr,cd,_)=cw.commit(&counts);
        let p=identity_prove([&limbs[0],&limbs[1],&limbs[2]],&counts,b"identity",&roots,&cr,[d0,d1,d2],cd,&w,&cw).unwrap();
        let (point,values)=identity_verify(&p,32,b"identity",&roots,&cr,&w,&cw).unwrap(); for j in 0..3 {assert_eq!(values[j],mle::eval(&limbs[j],&point));}
        assert!(identity_verify(&p,32,b"wrong",&roots,&cr,&w,&cw).is_none()); let (wrong_count,_,_)=cw.commit(&vec![F::ZERO;1<<16]); assert!(identity_verify(&p,32,b"identity",&roots,&wrong_count,&w,&cw).is_none()); let mut other=roots.clone();other.swap(0,1);assert!(identity_verify(&p,32,b"identity",&other,&cr,&w,&cw).is_none());
    }
}
