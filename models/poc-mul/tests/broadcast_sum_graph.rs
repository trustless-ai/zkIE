//! A complete test-mode Graph/Engine/WHIR path for field sum, not Softmax.
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend,Parameters,Scalar};
use zkie_engine::serial::execute_program;
use zkie_graph::composable::{Add,BroadcastSum,ComputeState,Plan,Relation,State,Terminal,Virtual,Witness};
use zkie_graph::executable::{Phase,Program,Slot};

fn drive<'a>(p:&Program<State<'a>,&'static str>,s:&mut State<'a>,phase:Phase)->Result<(),&'static str>{
 execute_program(p,phase,s).map_err(|_|"graph dispatch")
}
fn compute(p:&Program<ComputeState,&'static str>,s:&mut ComputeState,phase:Phase)->Result<(),&'static str>{
 execute_program(p,phase,s).map_err(|_|"graph dispatch")
}
fn plan()->Plan{
 let nodes:Vec<Box<dyn Relation>>=vec![Box::new(Add{out:Slot(0),left:Slot(1),right:Slot(3)}),
  Box::new(Virtual{out:Slot(1),upstream:Slot(4)}),
  Box::new(BroadcastSum{out:Slot(4),input:Slot(2)}),
  Box::new(Terminal{slot:Slot(2)}),Box::new(Terminal{slot:Slot(3)})];
 Plan::new(nodes,Slot(0),vec![(Slot(0),Slot(4))]).unwrap()
}
#[test]
fn engine_proves_broadcast_sum_and_rejects_wrong_statement(){
 let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
 let input:Vec<_>=(0..256).map(Scalar::new).collect();
 let offset:Vec<_>=(0..256).map(|i|Scalar::new(i+1)).collect();
 let sum=input.iter().fold(Scalar::new(0),|a,v|a+*v);
 let output:Vec<_>=offset.iter().map(|v|sum+*v).collect();
 let (root,data)=backend.commit(&input,&mut backend.context()).unwrap();
 let (root2,data2)=backend.commit(&offset,&mut backend.context()).unwrap();
 let roots=HashMap::from([(Slot(2),root),(Slot(3),root2)]);
 let openings=HashMap::from([(Slot(2),data),(Slot(3),data2)]);
 let p=plan();let tables=p.compute(&[(Slot(2),&input),(Slot(3),&offset)],compute).unwrap();
 assert_eq!(tables[&Slot(0)],output);
 let witness=Witness{tables:tables.iter().map(|(s,t)|(*s,t.as_slice())).collect(),openings};
 let proof=p.prove(&backend,&roots,witness,&output,drive).unwrap();
 plan().verify(&backend,&roots,&output,&proof,drive).unwrap();
 let mut wrong=output.clone();wrong[0]+=Scalar::new(1);
 assert!(plan().verify(&backend,&roots,&wrong,&proof,drive).is_err());
}
