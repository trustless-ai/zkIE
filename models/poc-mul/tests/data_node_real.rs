use zkie_core::pcs::whir::{Backend,Parameters,Scalar};
use zkie_graph::{Claim,DataKind,data_node::{DataNode,DataProof,Precision,Error}};
#[test]
fn real_static_dynamic_and_virtual_terminals_fail_closed(){
 let b=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
 let data:Vec<_>=(0..256).map(|i|Scalar::new(i)).collect();let mut p=b.context();
 let (root,witness)=b.commit(&data,&mut p).unwrap();let point=vec![Scalar::new(0);8];
 let claim=Claim{point:point.clone(),value:data[0]};
 let node=DataNode::new(DataKind::Static,Precision::new(1).unwrap(),Some(root.clone())).unwrap();
 let proof=node.prove(&b,Some(witness),&claim,&mut p).unwrap();
 let mut v=b.context();b.bind_commitment(&root,&mut v).unwrap();assert!(node.verify(&b,&claim,&proof,None,&mut v).is_ok());
 let mut v=b.context();b.bind_commitment(&root,&mut v).unwrap();let wrong=Claim{point:point.clone(),value:Scalar::new(1)};
 assert!(node.verify(&b,&wrong,&proof,None,&mut v).is_err());
 let dynamic=DataNode::new(DataKind::Dynamic,Precision::new(1).unwrap(),Some(root.clone())).unwrap();
 let mut v=b.context();b.bind_commitment(&root,&mut v).unwrap();assert!(dynamic.verify(&b,&claim,&proof,None,&mut v).is_ok());
 let virtual_node=DataNode::<zkie_core::pcs::whir::Commitment>::new(DataKind::Virtual,Precision::new(1).unwrap(),None).unwrap();
 let mut ctx=b.context();
 assert!(virtual_node.verify(&b,&claim,&DataProof::Virtual,Some(&claim),&mut ctx).is_ok());
 assert!(matches!(virtual_node.verify(&b,&wrong,&DataProof::Virtual,Some(&claim),&mut ctx),Err(Error::ClaimMismatch)));
 assert!(virtual_node.verify(&b,&claim,&DataProof::Virtual,None,&mut ctx).is_err());
 assert!(Precision::new(0).is_none());
 assert!(DataNode::new(DataKind::Static,Precision::new(1).unwrap(),None::<zkie_core::pcs::whir::Commitment>).is_err());
}
