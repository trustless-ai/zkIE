//! Fixed Goldilocks relation out=(a+b)*c. This test does not define
//! a generic graph protocol, numeric conversion or commitment publication.
use p3_field::PrimeField64;
use zkie_core::{mul_reduction, OpeningVerifier, Transcript};
use zkie_core::pcs::whir::{Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, Parameters, Scalar};

struct Proof {
    mul: mul_reduction::Proof<Scalar>,
    intermediate: Scalar,
    inputs: [Scalar; 3],
    openings: [Opening; 3],
}
fn output_point(ctx: &mut Context, output: &[Scalar]) -> Vec<Scalar> {
    ctx.append(b"add-mul-public-output-v1", &(output.len() as u64).to_le_bytes());
    for value in output { ctx.append(b"output-element", &value.as_canonical_u64().to_le_bytes()); }
    (0..8).map(|_| ctx.challenge(b"output-point")).collect()
}
fn eval(table: &[Scalar], point: &[Scalar]) -> Scalar {
    table.iter().enumerate().fold(Scalar::new(0), |sum, (i, value)| {
        let weight=point.iter().enumerate().fold(Scalar::new(1), |w,(bit,r)|
            w * if (i>>bit)&1==1 { *r } else { Scalar::new(1)-*r });
        sum + *value * weight
    })
}
fn verify(backend: &Backend, roots: [&Commitment;3], output: &[Scalar], proof: &Proof) -> bool {
    if output.len()!=256 {return false;}
    let mut ctx=backend.context();
    for root in roots {if backend.bind_commitment(root,&mut ctx).is_err(){return false;}}
    let point=output_point(&mut ctx,output);
    let Ok(end)=mul_reduction::verify::<F,_>(&point,&eval(output,&point),&proof.mul,&mut ctx) else {return false;};
    // Both relations use the exact same verifier-derived reduction point.
    if end.claim!=end.weight*proof.intermediate*proof.inputs[2] {return false;}
    if proof.intermediate!=proof.inputs[0]+proof.inputs[1] {return false;}
    for i in 0..3 {
        if backend.verify_opening(roots[i],&end.point,&proof.inputs[i],&proof.openings[i],&mut ctx).is_err(){return false;}
    }
    true
}
#[test]
fn exact_addition_feeds_authenticated_multiplication() {
    let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
    let a:Vec<_>=(0..256).map(|i|Scalar::new((3*i+2) as u64)).collect();
    let b:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7) as u64)).collect();
    let c:Vec<_>=(0..256).map(|i|Scalar::new((5*i+11) as u64)).collect();
    let sum:Vec<_>=a.iter().zip(&b).map(|(x,y)|*x+*y).collect();
    let output:Vec<_>=sum.iter().zip(&c).map(|(x,y)|*x**y).collect();
    let mut ctx=backend.context();
    let (ra,da)=backend.commit(&a,&mut ctx).unwrap();
    let (rb,db)=backend.commit(&b,&mut ctx).unwrap();
    let (rc,dc)=backend.commit(&c,&mut ctx).unwrap();
    let point=output_point(&mut ctx,&output);
    let (out,mul,end)=mul_reduction::prove::<F,_>(&sum,&c,&point,&mut ctx).unwrap();
    assert_eq!(out,eval(&output,&point));
    assert_eq!(end.left,eval(&sum,&end.claim.point));
    assert_eq!(end.left,eval(&a,&end.claim.point)+eval(&b,&end.claim.point));
    let (oa,va)=backend.open(da,&end.claim.point,&mut ctx).unwrap();
    let (ob,vb)=backend.open(db,&end.claim.point,&mut ctx).unwrap();
    let (oc,vc)=backend.open(dc,&end.claim.point,&mut ctx).unwrap();
    let mut proof=Proof{mul,intermediate:end.left,inputs:[va,vb,vc],openings:[oa,ob,oc]};
    assert!(verify(&backend,[&ra,&rb,&rc],&output,&proof));
    proof.intermediate+=Scalar::new(1);
    assert!(!verify(&backend,[&ra,&rb,&rc],&output,&proof));
    proof.intermediate-=Scalar::new(1);
    proof.inputs[0]+=Scalar::new(1);
    assert!(!verify(&backend,[&ra,&rb,&rc],&output,&proof));
    proof.inputs[0]-=Scalar::new(1);
    let mut changed=output.clone(); changed[7]+=Scalar::new(1);
    assert!(!verify(&backend,[&ra,&rb,&rc],&changed,&proof));
    assert!(!verify(&backend,[&rb,&ra,&rc],&output,&proof));
    proof.mul.rounds[2].values[3]+=Scalar::new(1);
    assert!(!verify(&backend,[&ra,&rb,&rc],&output,&proof));
}
