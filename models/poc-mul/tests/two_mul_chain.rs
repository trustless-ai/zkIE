//! Restricted fixed chain: out = (a * b) * c over Goldilocks.
//! Public output and three expected input commitments are verifier-owned.
//! This does not define generic graph routing or commitment publication.
use p3_field::PrimeField64;
use zkie_core::{mul_reduction, OpeningVerifier, Transcript};
use zkie_core::pcs::whir::{Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, Parameters, Scalar};

struct Proof {
    second: mul_reduction::Proof<Scalar>,
    first: mul_reduction::Proof<Scalar>,
    // Intermediate value is not trusted: it becomes the first operator's claim.
    intermediate: Scalar,
    terminal_values: [Scalar; 3],
    openings: [Opening; 3],
}
fn bind_output(ctx: &mut Context, output: &[Scalar]) -> Vec<Scalar> {
    ctx.append(b"two-mul-chain-public-output-v1", &(output.len() as u64).to_le_bytes());
    for x in output { ctx.append(b"output-element", &x.as_canonical_u64().to_le_bytes()); }
    (0..8).map(|_| ctx.challenge(b"output-point")).collect()
}
fn eval(table: &[Scalar], point: &[Scalar]) -> Scalar {
    table.iter().enumerate().fold(Scalar::new(0), |sum, (i, value)| {
        let weight=point.iter().enumerate().fold(Scalar::new(1), |w,(bit,r)|
            w * if (i>>bit)&1==1 { *r } else { Scalar::new(1)-*r });
        sum + *value * weight
    })
}
fn verify(backend:&Backend, roots:[&Commitment;3], output:&[Scalar], proof:&Proof) -> bool {
    if output.len()!=256 {return false;}
    let mut ctx=backend.context();
    for root in roots {if backend.bind_commitment(root,&mut ctx).is_err(){return false;}}
    let output_point=bind_output(&mut ctx,output);
    let output_value=eval(output,&output_point);
    let Ok(second)=mul_reduction::verify::<F,_>(&output_point,&output_value,&proof.second,&mut ctx) else {return false;};
    if second.claim!=second.weight*proof.intermediate*proof.terminal_values[2] {return false;}
    // The exact point and value required by the second reduction feed the
    // first; neither an independent point nor an unchecked copy is accepted.
    let Ok(first)=mul_reduction::verify::<F,_>(&second.point,&proof.intermediate,&proof.first,&mut ctx) else {return false;};
    if first.claim!=first.weight*proof.terminal_values[0]*proof.terminal_values[1] {return false;}
    for i in 0..3 {
        let point=if i==2 {&second.point} else {&first.point};
        if backend.verify_opening(roots[i],point,&proof.terminal_values[i],&proof.openings[i],&mut ctx).is_err(){return false;}
    }
    true
}
#[test]
fn two_real_reductions_share_the_intermediate_claim() {
    let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
    let a:Vec<_>=(0..256).map(|i|Scalar::new((3*i+2) as u64)).collect();
    let b:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7) as u64)).collect();
    let c:Vec<_>=(0..256).map(|i|Scalar::new((5*i+11) as u64)).collect();
    let mid:Vec<_>=a.iter().zip(&b).map(|(x,y)|*x**y).collect();
    let output:Vec<_>=mid.iter().zip(&c).map(|(x,y)|*x**y).collect();
    let mut ctx=backend.context();
    let (ra,da)=backend.commit(&a,&mut ctx).unwrap();
    let (rb,db)=backend.commit(&b,&mut ctx).unwrap();
    let (rc,dc)=backend.commit(&c,&mut ctx).unwrap();
    let output_point=bind_output(&mut ctx,&output);
    let (out,second,s)=mul_reduction::prove::<F,_>(&mid,&c,&output_point,&mut ctx).unwrap();
    assert_eq!(out,eval(&output,&output_point));
    assert_eq!(s.left,eval(&mid,&s.claim.point));
    let (intermediate,first,f)=mul_reduction::prove::<F,_>(&a,&b,&s.claim.point,&mut ctx).unwrap();
    assert_eq!(intermediate,s.left);
    let (oa,va)=backend.open(da,&f.claim.point,&mut ctx).unwrap();
    let (ob,vb)=backend.open(db,&f.claim.point,&mut ctx).unwrap();
    let (oc,vc)=backend.open(dc,&s.claim.point,&mut ctx).unwrap();
    let mut proof=Proof{second,first,intermediate,terminal_values:[va,vb,vc],openings:[oa,ob,oc]};
    assert!(verify(&backend,[&ra,&rb,&rc],&output,&proof));
    proof.intermediate+=Scalar::new(1);
    assert!(!verify(&backend,[&ra,&rb,&rc],&output,&proof));
    proof.intermediate-=Scalar::new(1);
    let mut changed=output.clone(); changed[0]+=Scalar::new(1);
    assert!(!verify(&backend,[&ra,&rb,&rc],&changed,&proof));
    assert!(!verify(&backend,[&rb,&ra,&rc],&output,&proof));
    proof.first.rounds[2].values[3]+=Scalar::new(1);
    assert!(!verify(&backend,[&ra,&rb,&rc],&output,&proof));
}
