//! Incomplete local reduction experiment: terminal values require authentication.
use zkie_core::common::field::{Field, Goldilocks as F, PrimeCharacteristicRing};
use zkie_core::common::{mle, transcript::Transcript};
use crate::topk::sparse_selector_eval;

struct Proof { rounds: Vec<[F; 4]>, x: F, max: F }

fn expr(v: &[F; 6], gamma: F, n: F) -> F {
    let [x,max,sel,roweq,diffeq,mask] = *v;
    roweq*(max-n*sel*x) + gamma*diffeq*mask*(max-x)
}
fn interp(v: &[F; 4], x: F) -> F {
    let mut z=F::ZERO;
    for i in 0..4 { let mut t=v[i]; for j in 0..4 { if i!=j {
        t *= (x-F::from_u64(j as u64)) * (F::from_u64(i as u64)-F::from_u64(j as u64)).inverse();
    }} z+=t; } z
}
fn start(ctx: &[u8], rows: usize, cols: usize, vocab: usize, ids: &[u32], p: &[F], diff: F) -> Option<(Transcript,F)> {
    if !rows.is_power_of_two() || !cols.is_power_of_two() || vocab==0 || vocab>cols || ids.len()!=rows
        || ids.iter().any(|&id| id as usize>=vocab) || p.len()!=rows.checked_mul(cols)?.trailing_zeros() as usize { return None; }
    let mut t=Transcript::new(b"zkie-argmax-v2-combined-experiment-v1");
    t.absorb_u64(ctx.len() as u64); t.absorb(ctx);
    for x in [rows,cols,vocab] { t.absorb_u64(x as u64); }
    for &id in ids { t.absorb_u64(id as u64); }
    t.absorb_fields(p); t.absorb_field(diff);
    let gamma=t.field(); Some((t,gamma))
}
fn prove(ctx:&[u8], rows:usize, cols:usize, vocab:usize, ids:&[u32], p:&[F], diff:F, x:&[F], maxima:&[F]) -> Option<Proof> {
    let (mut t,gamma)=start(ctx,rows,cols,vocab,ids,p,diff)?;
    let total=rows.checked_mul(cols)?; if x.len()!=total || maxima.len()!=rows {return None;}
    let n=F::from_u64(cols as u64); let mut rowpoint=vec![F::from_u64(2).inverse();cols.trailing_zeros() as usize];
    rowpoint.extend_from_slice(&p[cols.trailing_zeros() as usize..]);
    let mut sel=vec![F::ZERO;total]; for (i,&id) in ids.iter().enumerate(){sel[i*cols+id as usize]=F::ONE;}
    let mut b=vec![x.to_vec(),maxima.iter().flat_map(|&x|std::iter::repeat(x).take(cols)).collect(),sel,
        mle::eq_evals(&rowpoint),mle::eq_evals(p),(0..total).map(|i|if i%cols<vocab {F::ONE}else{F::ZERO}).collect()];
    let mut rounds=Vec::new();
    while b[0].len()>1 { let mut msg=[F::ZERO;4]; for i in 0..b[0].len()/2 { for k in 0..4 {
        let z=F::from_u64(k as u64); let mut v=[F::ZERO;6]; for j in 0..6 {v[j]=b[j][2*i]+z*(b[j][2*i+1]-b[j][2*i]);} msg[k]+=expr(&v,gamma,n);
    }} t.absorb_fields(&msg); let r=t.field(); rounds.push(msg);
    for a in &mut b {for i in 0..a.len()/2 {a[i]=a[2*i]+r*(a[2*i+1]-a[2*i]);} a.truncate(a.len()/2);}}
    Some(Proof{rounds,x:b[0][0],max:b[1][0]})
}
// Returns unauthenticated terminal claims; callers MUST authenticate both.
fn verify(proof:&Proof,ctx:&[u8],rows:usize,cols:usize,vocab:usize,ids:&[u32],p:&[F],diff:F) -> Option<(Vec<F>,F,F)> {
    let (mut t,gamma)=start(ctx,rows,cols,vocab,ids,p,diff)?;
    if proof.rounds.len()!=p.len(){return None;} let mut current=gamma*diff; let mut q=Vec::new();
    for msg in &proof.rounds {if msg[0]+msg[1]!=current{return None;} t.absorb_fields(msg); let r=t.field(); q.push(r); current=interp(msg,r);}
    let cb=cols.trailing_zeros() as usize;
    let mut rowpoint=vec![F::from_u64(2).inverse();cb]; rowpoint.extend_from_slice(&p[cb..]);
    let sel=sparse_selector_eval(ids,rows,cols,&q)?;
    let mask_values: Vec<_>=(0..cols).map(|i|if i<vocab{F::ONE}else{F::ZERO}).collect();
    let mask=mle::eval(&mask_values,&q[..cb]);
    let v=[proof.x,proof.max,sel,mle::eq_poly(&rowpoint,&q),mle::eq_poly(p,&q),mask];
    if current!=expr(&v,gamma,F::from_u64(cols as u64)){return None;}
    Some((q,proof.x,proof.max))
}

/// Benchmark-only experiment: the verifier directly evaluates the supplied
/// forward logits at the reduction point. This is NOT a model proof or API.
#[cfg(feature = "private-argmax-benchmark")]
pub fn benchmark_forward_logits(x: &[F], rows: usize, cols: usize, vocab: usize, ids: &[u32]) -> Option<(f64,f64,f64,f64)> {
    use crate::argmax_v2_batched_chain as batch;
    use zkie_core::pcs::whir::Whir;
    use zkie_core::common::fixed_point::to_i64;
    use std::time::Instant;
    let n = rows.checked_mul(cols)?;
    if !rows.is_power_of_two() || !cols.is_power_of_two() || rows == 0 || vocab == 0 || vocab > cols || x.len() != n || ids.len() != rows || ids.iter().any(|&i| i as usize >= vocab) { return None; }
    let prep_start=Instant::now();
    let maxima: Vec<F> = ids.iter().enumerate().map(|(i,&id)| x[i*cols+id as usize]).collect();
    let mut limbs = [vec![F::ZERO;n],vec![F::ZERO;n],vec![F::ZERO;n]];
    let mut counts=vec![F::ZERO;1<<16];
    for row in 0..rows { for col in 0..cols {
        let d = if col < vocab { to_i64(maxima[row]).checked_sub(to_i64(x[row*cols+col]))? } else { 0 };
        if d < 0 || d >= (1i64<<48) { return None; }
        for j in 0..3 { let v=((d as u64)>>(16*j))&65535; limbs[j][row*cols+col]=F::from_u64(v); counts[v as usize]+=F::ONE; }
    }}
    let mut maxpad=vec![F::ZERO;n]; maxpad[..rows].copy_from_slice(&maxima);
    let prep=prep_start.elapsed().as_secs_f64();
    let w=Whir::new_testing(n.trailing_zeros() as usize); let cw=Whir::new_testing(16);
    let t=Instant::now();
    let (r0,d0,_)=w.commit(&limbs[0]); let (r1,d1,_)=w.commit(&limbs[1]); let (r2,d2,_)=w.commit(&limbs[2]); let roots=[r0,r1,r2];
    let (count,cd,_)=cw.commit(&counts);
    let (max,md,protocol)=w.commit(&maxpad); let commit=t.elapsed().as_secs_f64();
    let mut ctx=b"private-gemma-forward-argmax-benchmark-v1".to_vec();
    ctx.extend(bincode::serialize(&(rows,cols,vocab,ids,&roots,&count,&max)).ok()?);
    let t=Instant::now();
    let lookup=batch::identity_prove([&limbs[0],&limbs[1],&limbs[2]],&counts,&ctx,&roots,&count,[d0,d1,d2],cd,&w,&cw)?;
    let (p,l)=batch::identity_verify(&lookup,n,&ctx,&roots,&count,&w,&cw)?;
    let diff=l[0]+F::from_u64(1<<16)*l[1]+F::from_u64(1u64<<32)*l[2];
    let reduction=prove(&ctx,rows,cols,vocab,ids,&p,diff,x,&maxima)?;
    let (q,_,_)=verify(&reduction,&ctx,rows,cols,vocab,ids,&p,diff)?;
    let mut rp=q[cols.trailing_zeros() as usize..].to_vec(); rp.resize(n.trailing_zeros() as usize,F::ZERO);
    let (opening,_)=w.open(md,&protocol,&rp); let prove_time=t.elapsed().as_secs_f64();
    let t=Instant::now();
    let (p,l)=batch::identity_verify(&lookup,n,&ctx,&roots,&count,&w,&cw)?;
    let diff=l[0]+F::from_u64(1<<16)*l[1]+F::from_u64(1u64<<32)*l[2];
    let (q,actual,maxval)=verify(&reduction,&ctx,rows,cols,vocab,ids,&p,diff)?;
    let mut rp=q[cols.trailing_zeros() as usize..].to_vec(); rp.resize(n.trailing_zeros() as usize,F::ZERO);
    if w.verify(&max,&opening,&protocol,&rp).ok()!=Some(maxval) || mle::eval(x,&q)!=actual {return None;}
    Some((prep,commit,prove_time,t.elapsed().as_secs_f64()))
}

#[cfg(all(test, feature = "private-argmax-benchmark"))]
#[test]
fn benchmark_forward_logits_smoke() {
    let x:Vec<_>=(0..32).map(|i| F::from_u64((i%8) as u64)).collect();
    assert!(benchmark_forward_logits(&x,4,8,6,&[5,5,5,5]).is_some());
    assert!(benchmark_forward_logits(&x,4,8,6,&[4,5,5,5]).is_none());
    assert!(benchmark_forward_logits(&x,4,8,6,&[6,5,5,5]).is_none());
}

#[test]
fn masked_combined_reduction_requires_terminal_authentication() {
    let (rows,cols,vocab)=(4,8,6); let ids=[2,4,1,5];
    let maxima=[10,20,30,40].map(F::from_u64);
    let x:Vec<_>=(0..rows*cols).map(|i|if i%cols==ids[i/cols] as usize {maxima[i/cols]} else {maxima[i/cols]-F::ONE}).collect();
    let p=[2,3,4,5,6].map(F::from_u64);
    let diff:Vec<_>=(0..rows*cols).map(|i|if i%cols<vocab {maxima[i/cols]-x[i]}else{F::ZERO}).collect();
    let d=mle::eval(&diff,&p);
    let mut proof=prove(b"root-bound-context",rows,cols,vocab,&ids,&p,d,&x,&maxima).unwrap();
    let (q,xe,me)=verify(&proof,b"root-bound-context",rows,cols,vocab,&ids,&p,d).unwrap();
    assert_eq!(xe,mle::eval(&x,&q)); assert_eq!(me,mle::eval(&maxima,&q[3..]));
    assert!(verify(&proof,b"wrong",rows,cols,vocab,&ids,&p,d).is_none());
    assert!(verify(&proof,b"root-bound-context",rows,cols,vocab,&[2,4,1,6],&p,d).is_none());
    proof.x+=F::ONE; assert!(verify(&proof,b"root-bound-context",rows,cols,vocab,&ids,&p,d).is_none());
}

#[test]
fn reduction_terminal_at_actual_matmul_point() {
    use zkie_core::common::matmul;
    let (rows,k,cols)=(4usize,8usize,8usize); let ids=[5u32;4];
    let mut at=vec![F::ZERO;k*rows]; for row in 0..rows {at[row]=F::ONE;}
    let mut b=vec![F::ZERO;k*cols]; for col in 0..cols {b[col]=F::from_u64(col as u64);}
    let x:Vec<_>=(0..rows*cols).map(|i|F::from_u64((i%cols) as u64)).collect();
    let maxima=[F::from_u64(5);4]; let p=[2,3,4,5,6].map(F::from_u64);
    let diffs:Vec<_>=(0..rows*cols).map(|i|if i%cols<6 {maxima[i/cols]-x[i]}else{F::ZERO}).collect();
    let diff=mle::eval(&diffs,&p);
    let proof=prove(b"authenticated-range-context",rows,cols,6,&ids,&p,diff,&x,&maxima).unwrap();
    let (q,claimed,row_claim)=verify(&proof,b"authenticated-range-context",rows,cols,6,&ids,&p,diff).unwrap();
    let v=&q[..3]; let u=&q[3..]; let ch=[7,11,13].map(F::from_u64);
    let mat=matmul::prove(&at,&b,&x,rows,k,cols,u,v,&ch);
    assert!(matmul::verify(&mat,&ch)); assert_eq!(mat.claimed,claimed);
    assert_eq!(row_claim,mle::eval(&maxima,u));
    // This test does not authenticate MatMul inputs or the max-row claim.
}

#[test]
fn authenticated_limb_to_combined_to_matmul_toy() {
    use crate::argmax_v2_batched_chain as batch;
    use zkie_core::common::matmul;
    use zkie_core::pcs::whir::Whir;
    let (rows,k,cols)=(4usize,8usize,8usize); let ids=[5u32;4];
    let x:Vec<_>=(0..rows*cols).map(|i|F::from_u64((i%cols) as u64)).collect();
    let maxima=[F::from_u64(5);4];
    let low:Vec<_>=(0..rows*cols).map(|i|F::from_u64(if i%cols<6 {(5-i%cols) as u64}else{0})).collect();
    let zero=vec![F::ZERO;rows*cols]; let mut counts=vec![F::ZERO;1<<16];
    for &v in &low { counts[zkie_core::common::fixed_point::to_i64(v) as usize]+=F::ONE; }
    counts[0]+=F::from_u64((2*rows*cols) as u64);
    let w=Whir::new_testing(5); let cw=Whir::new_testing(16);
    let (r0,d0,_)=w.commit(&low); let (r1,d1,_)=w.commit(&zero); let (r2,d2,_)=w.commit(&zero); let roots=[r0,r1,r2];
    let (cr,cd,_)=cw.commit(&counts);
    let mut maxpad=vec![F::ZERO;32];maxpad[..rows].copy_from_slice(&maxima);
    let (maxroot,maxdata,maxprotocol)=w.commit(&maxpad);
    let mut ctx=b"combined-toy".to_vec();
    ctx.extend(bincode::serialize(&(rows,cols,6usize,ids)).unwrap());
    ctx.extend(bincode::serialize(&roots).unwrap());ctx.extend(bincode::serialize(&cr).unwrap());ctx.extend(bincode::serialize(&maxroot).unwrap());
    let lookup=batch::identity_prove([&low,&zero,&zero],&counts,&ctx,&roots,&cr,[d0,d1,d2],cd,&w,&cw).unwrap();
    let (p,limbs)=batch::identity_verify(&lookup,32,&ctx,&roots,&cr,&w,&cw).unwrap();
    let diff=limbs[0]+F::from_u64(1<<16)*limbs[1]+F::from_u64(1u64<<32)*limbs[2];
    let proof=prove(&ctx,rows,cols,6,&ids,&p,diff,&x,&maxima).unwrap();
    let (q,xe,me)=verify(&proof,&ctx,rows,cols,6,&ids,&p,diff).unwrap();
    let mut rp=q[3..].to_vec();rp.resize(5,F::ZERO);
    let (opening,_)=w.open(maxdata,&maxprotocol,&rp);assert_eq!(w.verify(&maxroot,&opening,&maxprotocol,&rp).ok(),Some(me));
    let mut at=vec![F::ZERO;k*rows];for row in 0..rows{at[row]=F::ONE;}
    let mut b=vec![F::ZERO;k*cols];for col in 0..cols{b[col]=F::from_u64(col as u64);}
    let ch=[7,11,13].map(F::from_u64);let mp=matmul::prove(&at,&b,&x,rows,k,cols,&q[3..],&q[..3],&ch);
    assert!(matmul::verify(&mp,&ch));assert_eq!(mp.claimed,xe);
    assert!(verify(&proof,&ctx,rows,cols,6,&[5,5,5,6],&p,diff).is_none());
    // Deliberately private: input claims and graph/statement handoff remain open.
}

// Test-only, explicitly restricted one-shard graph. Both MatMul inputs are
// verifier-owned public arrays. This is NOT the existing shard wire format or
// a model verifier: it exercises the graph edge and one actual producer proof.
mod public_input_shard {
    use super::*;
    use crate::{argmax_v2_batched_chain as batch, compose::Op};
    use zkie_core::{common::matmul, pcs::whir::{Commitment, Whir}};

    struct PrivateShard {
        roots: [Commitment;3], count: Commitment, max: Commitment,
        lookup: batch::IdentityBatch, reduction: Proof,
        max_open: zkie_core::pcs::whir::Proof, matmul: matmul::MatmulProof,
    }
    fn graph(ops:&[Op])->Option<(usize,usize,usize)> {
        match ops {
            [Op::MatMul{a:0,b:1,c:2,m,k,n}, Op::Argmax{x:2,sel:3,thr:4,gate:5,d1:6,d2:7,out:0,m:mm,n:nn}]
                if m==mm && n==nn && *m==4 && *k==8 && *n==8 => Some((*m,*k,*n)),
            _ => None,
        }
    }
    fn context(ops:&[Op], a:&[F], b:&[F], ids:&[u32], roots:&[Commitment;3], count:&Commitment, max:&Commitment)->Option<Vec<u8>> {
        let (m,k,n)=graph(ops)?;
        if a.len()!=m*k || b.len()!=k*n || ids.len()!=m || ids.iter().any(|&x|x>=6) {return None;}
        let mut ctx=b"zkie-private-public-input-shard-v2-test-only".to_vec();
        ctx.extend(bincode::serialize(&(m,k,n,6usize,a,b,ids,roots,count,max)).ok()?); Some(ctx)
    }
    fn mat_ch(ctx:&[u8], q:&[F], value:F, k:usize)->Vec<F> {
        let mut t=Transcript::new(b"zkie-private-v2-public-shard-matmul-test");
        t.absorb_u64(ctx.len() as u64); t.absorb(ctx); t.absorb_fields(q); t.absorb_field(value);
        (0..k.trailing_zeros()).map(|_|t.field()).collect()
    }
    fn prove(ops:&[Op], a:&[F], b:&[F], ids:&[u32])->Option<PrivateShard> {
        let (m,k,n)=graph(ops)?; if a.len()!=m*k || b.len()!=k*n || ids.len()!=m || ids.iter().any(|&x|x>=6) {return None;}
        let x:Vec<_>=(0..m*n).map(|i| (0..k).fold(F::ZERO, |acc,j|acc+a[(i/n)*k+j]*b[j*n+i%n])).collect();
        let maxima:Vec<_>=ids.iter().enumerate().map(|(i,&id)|x[i*n+id as usize]).collect();
        // Fixture values are small nonnegative integers; reject rather than wrap.
        let mut limbs=[vec![F::ZERO;m*n],vec![F::ZERO;m*n],vec![F::ZERO;m*n]];
        for row in 0..m { for col in 0..6 { let hi=zkie_core::common::fixed_point::to_i64(maxima[row]); let lo=zkie_core::common::fixed_point::to_i64(x[row*n+col]);
            let d=hi.checked_sub(lo)?; if d<0 || d >= (1i64<<48) {return None;} for (j,limb) in limbs.iter_mut().enumerate(){limb[row*n+col]=F::from_u64(((d as u64)>>(16*j))&65535);}
        }}
        let mut counts=vec![F::ZERO;1<<16]; for limb in &limbs {for &v in limb {counts[zkie_core::common::fixed_point::to_i64(v) as usize]+=F::ONE;}}
        let w=Whir::new_testing(5); let cw=Whir::new_testing(16);
        let (r0,d0,_)=w.commit(&limbs[0]);let (r1,d1,_)=w.commit(&limbs[1]);let (r2,d2,_)=w.commit(&limbs[2]);let roots=[r0,r1,r2];
        let (count,cd,_)=cw.commit(&counts); let mut maxpad=vec![F::ZERO;32];maxpad[..m].copy_from_slice(&maxima);
        let (max,md,protocol)=w.commit(&maxpad);let ctx=context(ops,a,b,ids,&roots,&count,&max)?;
        let lookup=batch::identity_prove([&limbs[0],&limbs[1],&limbs[2]],&counts,&ctx,&roots,&count,[d0,d1,d2],cd,&w,&cw)?;
        let (p,l)=batch::identity_verify(&lookup,m*n,&ctx,&roots,&count,&w,&cw)?;
        let diff=l[0]+F::from_u64(1<<16)*l[1]+F::from_u64(1u64<<32)*l[2];
        let reduction=super::prove(&ctx,m,n,6,ids,&p,diff,&x,&maxima)?;
        let (q,value,_)=super::verify(&reduction,&ctx,m,n,6,ids,&p,diff)?;
        let mut rp=q[3..].to_vec();rp.resize(5,F::ZERO); let (max_open,_)=w.open(md,&protocol,&rp);
        let at:Vec<_>=(0..k).flat_map(|j|(0..m).map(move |i|a[i*k+j])).collect();
        let ch=mat_ch(&ctx,&q,value,k); let matmul=matmul::prove(&at,b,&x,m,k,n,&q[3..],&q[..3],&ch);
        Some(PrivateShard{roots,count,max,lookup,reduction,max_open,matmul})
    }
    fn verify(pr:&PrivateShard,ops:&[Op],a:&[F],b:&[F],ids:&[u32])->bool {
        let Some((m,k,n))=graph(ops) else{return false};
        let Some(ctx)=context(ops,a,b,ids,&pr.roots,&pr.count,&pr.max) else{return false};
        let w=Whir::new_testing(5);let cw=Whir::new_testing(16);
        let Some((p,l))=batch::identity_verify(&pr.lookup,m*n,&ctx,&pr.roots,&pr.count,&w,&cw) else{return false};
        let diff=l[0]+F::from_u64(1<<16)*l[1]+F::from_u64(1u64<<32)*l[2];
        let Some((q,value,max))=super::verify(&pr.reduction,&ctx,m,n,6,ids,&p,diff) else{return false};
        let mut rp=q[3..].to_vec();rp.resize(5,F::ZERO);
        if w.verify(&pr.max,&pr.max_open,&w.opening_protocol(5,1),&rp).ok()!=Some(max) {return false;}
        // The legacy MatMul API takes all challenges up front. In this tiny
        // public-input fixture, independently recompute its output rather
        // than treating that transcript as a sequential-FS authentication.
        let output: Vec<_>=(0..m*n).map(|i| (0..k).fold(F::ZERO, |acc,j|acc+a[(i/n)*k+j]*b[j*n+i%n])).collect();
        if mle::eval(&output,&q)!=value {return false;}
        let ch=mat_ch(&ctx,&q,value,k); if !matmul::verify(&pr.matmul,&ch) || pr.matmul.claimed!=value {return false;}
        let mut ap=ch.clone();ap.extend_from_slice(&q[3..]);
        let mut bp=q[..3].to_vec();bp.extend_from_slice(&ch);
        if pr.matmul.sumcheck.f_eval!=mle::eval(a,&ap) || pr.matmul.sumcheck.h_eval!=mle::eval(b,&bp) {return false;}
        // This narrowly scoped public-input fixture authenticates the producer
        // directly, independently of the legacy pre-sampled sumcheck rounds.
        let at:Vec<_>=(0..k).flat_map(|j|(0..m).map(move |i|a[i*k+j])).collect();
        let av=mle::partial_eval(&at,&q[3..]); let bv=mle::partial_eval(b,&q[..3]);
        av.iter().zip(&bv).fold(F::ZERO,|s,(&x,&y)|s+x*y)==value
    }
    #[test] fn actual_public_inputs_single_shard_v2() {
        let ops=vec![Op::MatMul{a:0,b:1,c:2,m:4,k:8,n:8},Op::Argmax{x:2,sel:3,thr:4,gate:5,d1:6,d2:7,out:0,m:4,n:8}];
        let mut a=vec![F::ZERO;32]; for row in 0..4 {a[row*8]=F::ONE;}
        let mut b=vec![F::ZERO;64]; for col in 0..8 {b[col]=F::from_u64(col as u64);}
        let ids=[5,5,5,5]; let pr=prove(&ops,&a,&b,&ids).unwrap(); assert!(verify(&pr,&ops,&a,&b,&ids));
        let mut wrong=a.clone();wrong[0]+=F::ONE; assert!(!verify(&pr,&ops,&wrong,&b,&ids));
        assert!(!verify(&pr,&ops,&a,&b,&[4,5,5,5])); assert!(!verify(&pr,&ops,&a,&b,&[6,5,5,5]));
        let wrong_edge=vec![Op::MatMul{a:0,b:1,c:2,m:4,k:8,n:8},Op::Argmax{x:1,sel:3,thr:4,gate:5,d1:6,d2:7,out:0,m:4,n:8}];
        assert!(!verify(&pr,&wrong_edge,&a,&b,&ids));
    }
}
