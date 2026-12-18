//! Real WHIR proof composition; this is not a production proof encoding.
use std::{cell::Cell,collections::HashMap,rc::Rc};
use zkie_core::{Transcript,sumcheck::Field};
use zkie_core::pcs::whir::{Backend,Commitment,GoldilocksSumcheckField as F,Parameters,Scalar};
use zkie_graph::{Claim,NodeKind};
use zkie_graph::composable::{Add,Mul,Plan,Relation,State,ComputeState,Terminal,Virtual,Witness,Item};
use zkie_graph::executable::{Phase,Program,Slot};

#[derive(Clone)] enum Expr { Leaf(u64), Add(Box<Expr>,Box<Expr>), Mul(Box<Expr>,Box<Expr>), Double(Box<Expr>) }
fn add(a:Expr,b:Expr)->Expr{Expr::Add(Box::new(a),Box::new(b))}
fn mul(a:Expr,b:Expr)->Expr{Expr::Mul(Box::new(a),Box::new(b))}
fn double(a:Expr)->Expr{Expr::Double(Box::new(a))}
fn leaf(i:u64)->Expr{Expr::Leaf(i)}
fn drive<'a>(p:&Program<State<'a>,&'static str>,s:&mut State<'a>,phase:Phase)->Result<(),&'static str>{zkie_engine::serial::execute_program(p,phase,s).map_err(|_|"dispatch")}
fn drive_compute(p:&Program<ComputeState,&'static str>,s:&mut ComputeState,phase:Phase)->Result<(),&'static str>{zkie_engine::serial::execute_program(p,phase,s).map_err(|_|"dispatch")}
fn fresh(next:&mut usize)->Slot{let s=Slot(*next);*next+=1;s}
/// This extra relation is defined only in the model/test assembly layer. The
/// generic Graph and Engine do not need a new match arm or a proof structure.
struct Double {out:Slot,input:Slot}
impl Relation for Double {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.input]}
 fn bind(&self,c:&mut zkie_core::pcs::whir::Context){c.append(b"node-type",b"test-double-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let v=s.input(self.input)?.iter().map(|x|*x+*x).collect();s.output(self.out,v)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.out)?;let a=eval(s.table(self.input)?,&c.point);if c.value!=a+a{return Err("double");}s.transcript()?.append(b"test-double-input",&F::encode(&a));s.put(self.input,Claim{point:c.point,value:a})?;Ok(Rc::new(a))}
 fn verify(&self,s:&mut State<'_>,p:&dyn std::any::Any)->Result<(),&'static str>{let &a=p.downcast_ref::<Scalar>().ok_or("double proof")?;let c=s.take(self.out)?;if c.value!=a+a{return Err("double");}s.transcript()?.append(b"test-double-input",&F::encode(&a));s.put(self.input,Claim{point:c.point,value:a})}
}
fn eval(table:&[Scalar],p:&[Scalar])->Scalar{table.iter().enumerate().fold(Scalar::new(0),|sum,(i,v)|sum+*v*p.iter().enumerate().fold(Scalar::new(1),|w,(j,r)|w*if(i>>j)&1==1{*r}else{Scalar::new(1)-*r}))}
fn plan(nodes:Vec<Box<dyn Relation>>)->Plan{let ops:Vec<_>=nodes.iter().filter(|n|n.kind()==NodeKind::Op).map(|n|n.output()).collect();let links=ops.windows(2).map(|w|(w[0],w[1])).collect();Plan::new(nodes,Slot(0),links).unwrap()}
fn skeleton(e:&Expr,out:Slot,next:&mut usize,nodes:&mut Vec<Box<dyn Relation>>){
 match e {
  Expr::Leaf(_)=>nodes.push(Box::new(Terminal{slot:out})),
  Expr::Add(a,b)|Expr::Mul(a,b)=>{let l=fresh(next);let r=fresh(next);if matches!(e,Expr::Add(..)){nodes.push(Box::new(Add{out,left:l,right:r}));}else{nodes.push(Box::new(Mul{out,left:l,right:r}));}skeleton_child(a,l,next,nodes);skeleton_child(b,r,next,nodes);},
  Expr::Double(a)=>{let i=fresh(next);nodes.push(Box::new(Double{out,input:i}));skeleton_child(a,i,next,nodes);}
 }
}
fn skeleton_child(e:&Expr,port:Slot,next:&mut usize,nodes:&mut Vec<Box<dyn Relation>>){if matches!(e,Expr::Leaf(_)){skeleton(e,port,next,nodes)}else{let upstream=fresh(next);nodes.push(Box::new(Virtual{out:port,upstream}));skeleton(e,upstream,next,nodes);}}
fn verifier_plan(e:&Expr)->Plan{let mut nodes:Vec<Box<dyn Relation>>=vec![];let mut next=1;skeleton(e,Slot(0),&mut next,&mut nodes);plan(nodes)}
fn run_case(e:Expr,alter_output:bool)->bool{
 let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
 let plan=verifier_plan(&e);let tables=only_leaves(&e);
 let mut output:Vec<_>=native(&e).into_iter().map(|x|Scalar::new(x as u64)).collect();
 let mut roots:HashMap<Slot,Commitment>=HashMap::new();let mut openings=HashMap::new();
 for (slot,table) in &tables {let (r,d)=backend.commit(table,&mut backend.context()).unwrap();roots.insert(*slot,r);openings.insert(*slot,d);}
 let mut hints:Vec<_>=roots.keys().map(|s|(*s,tables[s].as_slice())).collect();hints.push((Slot(0),output.as_slice()));
 let computed=plan.compute(&hints,drive_compute).unwrap();
 let witness=Witness{tables:computed.iter().map(|(s,t)|(*s,t.as_slice())).collect(),openings};
 let proof=plan.prove(&backend,&roots,witness,&output,drive).unwrap();if alter_output{output[0]+=Scalar::new(1);}
 let verifier=verifier_plan(&e);verifier.verify(&backend,&roots,&output,&proof,drive).is_ok()
}
#[test] fn different_real_trees_and_independently_constructed_verifiers(){
 let cases=[mul(mul(leaf(1),leaf(2)),leaf(3)), add(mul(add(leaf(1),leaf(2)),leaf(3)),leaf(4)),mul(add(mul(leaf(1),leaf(2)),leaf(3)),leaf(4)),add(mul(leaf(1),leaf(2)),mul(leaf(3),leaf(4))),double(mul(leaf(1),leaf(2)))];
 for e in cases {assert!(run_case(e.clone(),false));assert!(!run_case(e,true));}
}
struct FakeLeaf;
impl Relation for FakeLeaf {
 fn kind(&self)->NodeKind{NodeKind::Data}
 fn output(&self)->Slot{Slot(0)} fn inputs(&self)->Vec<Slot>{vec![]}
 fn bind(&self,_:&mut zkie_core::pcs::whir::Context){}
 fn compute(&self,_:&mut ComputeState)->Result<(),&'static str>{Ok(())}
 fn prove(&self,_:&mut State<'_>)->Result<Item,&'static str>{Ok(Rc::new(()))}
 fn verify(&self,_:&mut State<'_>,_:&dyn std::any::Any)->Result<(),&'static str>{Ok(())}
}
#[test] fn untrusted_leaf_cannot_replace_a_committed_terminal(){
 assert!(Plan::new(vec![Box::new(FakeLeaf)],Slot(0),vec![]).is_err());
}
// Exactly representable nonnegative integers for this small test only; not a
// rounding policy or a general float-to-field soundness claim.
fn native(e:&Expr)->Vec<f64>{
 match e {
  Expr::Leaf(i)=>(0..256).map(|j|(*i+j as u64+1) as f64).collect(),
  Expr::Add(a,b)=>native(a).iter().zip(native(b)).map(|(a,b)|a+b).collect(),
  Expr::Mul(a,b)=>native(a).iter().zip(native(b)).map(|(a,b)|a*b).collect(),
  Expr::Double(a)=>native(a).iter().map(|a|a+a).collect(),
 }
}
fn leaf_hints(e:&Expr,out:Slot,next:&mut usize,leaves:&mut HashMap<Slot,Vec<Scalar>>){
 match e {
  Expr::Leaf(i)=>{leaves.insert(out,(0..256).map(|j|Scalar::new(*i+j as u64+1)).collect());},
  Expr::Add(a,b)|Expr::Mul(a,b)=>{let l=fresh(next);let r=fresh(next);leaf_child(a,l,next,leaves);leaf_child(b,r,next,leaves);},
  Expr::Double(a)=>{let i=fresh(next);leaf_child(a,i,next,leaves);}
 }
}
fn leaf_child(e:&Expr,slot:Slot,next:&mut usize,leaves:&mut HashMap<Slot,Vec<Scalar>>){let s=if matches!(e,Expr::Leaf(_)){slot}else{fresh(next)};leaf_hints(e,s,next,leaves);}
fn only_leaves(e:&Expr)->HashMap<Slot,Vec<Scalar>>{let mut values=HashMap::new();leaf_hints(e,Slot(0),&mut 1,&mut values);values}
struct TreeModel {expr:Expr, backend:Backend, calls:Cell<usize>, corrupt_hint:bool}
struct TreeCommits {roots:HashMap<Slot,Commitment>, data:HashMap<Slot,zkie_core::pcs::whir::ProverData>}
impl zkie_engine::Model for TreeModel {
 type Input=();type Statement=Vec<Scalar>;type Output=Vec<Scalar>;type Commitments=TreeCommits;type Proof=zkie_graph::composable::Proof;type Error=&'static str;
 fn commit(&self)->Result<Self::Commitments,Self::Error>{let tables=only_leaves(&self.expr);let mut roots=HashMap::new();let mut data=HashMap::new();for (slot,table) in tables {let (r,d)=self.backend.commit(&table,&mut self.backend.context()).map_err(|_|"commit")?;roots.insert(slot,r);data.insert(slot,d);}Ok(TreeCommits{roots,data})}
 fn inference(&self,_:&())->Result<Self::Output,Self::Error>{self.calls.set(self.calls.get()+1);Ok(native(&self.expr).into_iter().map(|x|Scalar::new(x as u64)).collect())}
 fn prove_observed(&self,_:&(),c:&TreeCommits,_:Option<&mut dyn FnMut(zkie_engine::execution::Event)>)->Result<(Self::Output,Self::Proof),Self::Error>{
  let mut output=self.inference(&())?;if self.corrupt_hint{output[0]+=Scalar::new(1);}
  let plan=verifier_plan(&self.expr);let tables=only_leaves(&self.expr);
  let mut hints:Vec<_>=tables.iter().map(|(slot,table)|(*slot,table.as_slice())).collect();hints.push((Slot(0),output.as_slice()));
  let computed=plan.compute(&hints,drive_compute)?;
  if computed.get(&Slot(0))!=Some(&output){return Err("hint overwritten");}
  let witness=Witness{tables:computed.iter().map(|(k,v)|(*k,v.as_slice())).collect(),openings:c.data.clone()};let p=plan.prove(&self.backend,&c.roots,witness,&output,drive)?;Ok((output,p))
 }
 fn verify(&self,statement:&Vec<Scalar>,c:&TreeCommits,p:&Self::Proof)->Result<(),Self::Error>{let plan=verifier_plan(&self.expr);plan.verify(&self.backend,&c.roots,statement,p,drive)}
}
#[test] fn same_real_path_through_model_entry(){
 use zkie_engine::Model;
 let expr=mul(add(mul(leaf(1),leaf(2)),leaf(3)),leaf(4));
 let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let prover=TreeModel{expr:expr.clone(),backend:Backend::new(params).unwrap(),calls:Cell::new(0),corrupt_hint:false};
 let c=prover.commit().unwrap();let (out,p)=prover.prove(&(),&c).unwrap();
 assert_eq!(prover.calls.get(),1);
 let verifier=TreeModel{expr:expr.clone(),backend:Backend::new(params).unwrap(),calls:Cell::new(0),corrupt_hint:false};
 let verifier_c=TreeCommits{roots:c.roots.clone(),data:HashMap::new()};assert!(verifier.verify(&out,&verifier_c,&p).is_ok());assert_eq!(verifier.calls.get(),0);
 let bad_prover=TreeModel{expr,backend:Backend::new(params).unwrap(),calls:Cell::new(0),corrupt_hint:true};assert!(bad_prover.prove(&(),&c).is_err());assert_eq!(bad_prover.calls.get(),1);
 let mut bad=out;bad[0]+=Scalar::new(1);assert!(verifier.verify(&bad,&verifier_c,&p).is_err());
}
#[test] fn missing_transcript_edge_and_shared_claim_are_rejected(){
 let expr=mul(mul(leaf(1),leaf(2)),leaf(3));let mut nodes:Vec<Box<dyn Relation>>=vec![];let mut next=1;skeleton(&expr,Slot(0),&mut next,&mut nodes);
 assert!(Plan::new(nodes,Slot(0),vec![]).is_err());
 let mut nodes:Vec<Box<dyn Relation>>=vec![];let mut next=1;skeleton(&expr,Slot(0),&mut next,&mut nodes);
 let ops:Vec<_>=nodes.iter().filter(|n|n.kind()==NodeKind::Op).map(|n|n.output()).collect();
 assert!(Plan::new(nodes,Slot(0),vec![(ops[1],ops[0])]).is_err());
 let nodes:Vec<Box<dyn Relation>>=vec![Box::new(Add{out:Slot(0),left:Slot(1),right:Slot(1)}),Box::new(Virtual{out:Slot(1),upstream:Slot(2)}),Box::new(Terminal{slot:Slot(2)})];
 assert!(Plan::new(nodes,Slot(0),vec![]).is_err());
}

// Test-only identity operators: the first appends an actual proof message;
// the second samples a challenge from the context received over TranscriptEdge.
// They retain the input claim and finish with a real committed WHIR terminal.
struct MessageNode { message:u64 }
impl Relation for MessageNode {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{Slot(0)} fn inputs(&self)->Vec<Slot>{vec![Slot(1)]}
 fn bind(&self,c:&mut zkie_core::pcs::whir::Context){c.append(b"node-type",b"test-message-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let x=s.input(Slot(1))?.to_vec();s.output(Slot(0),x)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let claim=s.take(Slot(0))?;s.transcript()?.append(b"test-upstream-message",&self.message.to_le_bytes());s.put(Slot(1),claim)?;Ok(Rc::new(self.message))}
 fn verify(&self,s:&mut State<'_>,p:&dyn std::any::Any)->Result<(),&'static str>{let message=p.downcast_ref::<u64>().ok_or("message")?;let claim=s.take(Slot(0))?;s.transcript()?.append(b"test-upstream-message",&message.to_le_bytes());s.put(Slot(1),claim)}
}
struct ChallengeNode { observed:Rc<Cell<Option<Scalar>>> }
impl Relation for ChallengeNode {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{Slot(2)} fn inputs(&self)->Vec<Slot>{vec![Slot(3)]}
 fn bind(&self,c:&mut zkie_core::pcs::whir::Context){c.append(b"node-type",b"test-challenge-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let x=s.input(Slot(3))?.to_vec();s.output(Slot(2),x)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let claim=s.take(Slot(2))?;let challenge=s.transcript()?.challenge(b"test-downstream-challenge");self.observed.set(Some(challenge));s.put(Slot(3),claim)?;Ok(Rc::new(()))}
 fn verify(&self,s:&mut State<'_>,p:&dyn std::any::Any)->Result<(),&'static str>{p.downcast_ref::<()>().ok_or("challenge proof")?;let claim=s.take(Slot(2))?;let challenge=s.transcript()?.challenge(b"test-downstream-challenge");self.observed.set(Some(challenge));s.put(Slot(3),claim)}
}
fn edge_plan(message:u64,observed:Rc<Cell<Option<Scalar>>>)->Plan{
 let nodes:Vec<Box<dyn Relation>>=vec![Box::new(MessageNode{message}),Box::new(Virtual{out:Slot(1),upstream:Slot(2)}),Box::new(ChallengeNode{observed}),Box::new(Terminal{slot:Slot(3)})];
 Plan::new(nodes,Slot(0),vec![(Slot(0),Slot(2))]).unwrap()
}
#[test] fn transcript_edge_transfers_upstream_message_into_real_downstream_challenge(){
 let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
 let table:Vec<_>=(0..256).map(|i|Scalar::new(i+1)).collect();
 let (root,data)=backend.commit(&table,&mut backend.context()).unwrap();
 let roots=HashMap::from([(Slot(3),root)]);
 let run=|message|{
  let prover_challenge=Rc::new(Cell::new(None));let plan=edge_plan(message,prover_challenge.clone());
  let computed=plan.compute(&[(Slot(0),&table),(Slot(3),&table)],drive_compute).unwrap();
  let witness=Witness{tables:computed.iter().map(|(k,v)|(*k,v.as_slice())).collect(),openings:HashMap::from([(Slot(3),data.clone())])};
  let proof=plan.prove(&backend,&roots,witness,&table,drive).unwrap();
  let verifier_challenge=Rc::new(Cell::new(None));let verifier=edge_plan(0,verifier_challenge.clone());
  verifier.verify(&backend,&roots,&table,&proof,drive).unwrap();
  assert_eq!(prover_challenge.get(),verifier_challenge.get());prover_challenge.get().unwrap()
 };
 assert_ne!(run(17),run(18));
}

#[test]
fn wrong_virtual_intermediate_hint_is_rejected_by_real_graph_proof(){
 let expr=mul(add(leaf(1),leaf(2)),leaf(3));
 let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
 let plan=verifier_plan(&expr);let tables=only_leaves(&expr);
 let output:Vec<_>=native(&expr).into_iter().map(|x|Scalar::new(x as u64)).collect();
 let wrong_mid=vec![Scalar::new(0);256];
 let mut roots=HashMap::new();let mut openings=HashMap::new();
 for (slot,table) in &tables {let (root,data)=backend.commit(table,&mut backend.context()).unwrap();roots.insert(*slot,root);openings.insert(*slot,data);}
 // The first child of the final multiplication is the Virtual node carrying
 // the preceding addition. The graph must retain this hint, then reject it.
 let mut hints:Vec<_>=tables.iter().map(|(slot,table)|(*slot,table.as_slice())).collect();
 hints.push((Slot(0),output.as_slice()));hints.push((Slot(1),wrong_mid.as_slice()));
 let computed=plan.compute(&hints,drive_compute).unwrap();
 assert_eq!(computed.get(&Slot(1)),Some(&wrong_mid));
 let witness=Witness{tables:computed.iter().map(|(slot,table)|(*slot,table.as_slice())).collect(),openings};
 let outcome=plan.prove(&backend,&roots,witness,&output,drive);
 if let Ok(proof)=outcome {assert!(verifier_plan(&expr).verify(&backend,&roots,&output,&proof,drive).is_err());}
}
