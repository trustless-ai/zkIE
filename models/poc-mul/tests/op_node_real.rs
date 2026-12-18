use zkie_core::{OpeningVerifier,pcs::whir::{Backend,Context,GoldilocksSumcheckField,Parameters,Scalar}};
use zkie_graph::mul_node::MulNode;
#[test]
fn mul_reduction_authenticates_real_terminals(){
 type F=GoldilocksSumcheckField;let b=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
 let a:Vec<_>=(0..256).map(|i|Scalar::new(i)).collect();let c:Vec<_>=(0..256).map(|i|Scalar::new(i+1)).collect();
 let product=MulNode::compute::<F>(&a,&c).unwrap();assert_eq!(product[7],Scalar::new(56));
 let mut p=b.context();let (ra,da)=b.commit(&a,&mut p).unwrap();let (rc,dc)=b.commit(&c,&mut p).unwrap();
 let point=vec![Scalar::new(0);8];let (sum,proof,end)=MulNode::prove::<F,Context>(&a,&c,&point,&mut p).unwrap();
 assert_eq!(sum,product[0]);let (oa,va)=b.open(da,&end.claim.point,&mut p).unwrap();let (oc,vc)=b.open(dc,&end.claim.point,&mut p).unwrap();
 let mut v=b.context();b.bind_commitment(&ra,&mut v).unwrap();b.bind_commitment(&rc,&mut v).unwrap();
 let end=MulNode::verify::<F,Context>(&point,&sum,&proof,&mut v).unwrap();assert_eq!(end.claim,end.weight*va*vc);
 b.verify_opening(&ra,&end.point,&va,&oa,&mut v).unwrap();b.verify_opening(&rc,&end.point,&vc,&oc,&mut v).unwrap();
 let mut v=b.context();b.bind_commitment(&ra,&mut v).unwrap();b.bind_commitment(&rc,&mut v).unwrap();
 assert!(MulNode::verify::<F,Context>(&point,&(sum+Scalar::new(1)),&proof,&mut v).is_err());
}
