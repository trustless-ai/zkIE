//! Transparent Phase I Model: native f64 addition followed by square lookup.
//! Only exact nonnegative quarter-grid values are supported; no general rounding,
//! private lookup, float-execution proof, or production security is claimed.
use std::{any::Any, cell::Cell, collections::HashMap, rc::Rc};
use zkie_core::Transcript;
use zkie_core::pcs::whir::{Backend, Commitment, Context, Parameters, ProverData, Scalar};
use zkie_engine::{execution::{Event, NativeExecution, prove_from_native_execution_observed}, Model};
use zkie_graph::{Claim, Graph, NodeId, NodeKind};
use zkie_graph::composable::{Add, ComputeState, Item, Plan, Relation, State, Terminal, Virtual, Witness};
use zkie_graph::executable::{Phase, Program, Slot};
use zkie_graph::public_lookup::IndexedPublicTable;

const N: usize = 256;
const VALID: usize = 15; // 0..=14; all other committed rows are padding.
fn field(values: &[u64]) -> Vec<Scalar> { values.iter().map(|&x| Scalar::new(x)).collect() }
fn eval(values:&[Scalar], point:&[Scalar])->Scalar {
 values.iter().enumerate().fold(Scalar::new(0), |sum,(i,v)| sum+*v*point.iter().enumerate().fold(Scalar::new(1), |w,(j,r)| w*if i>>j&1==1 {*r} else {Scalar::new(1)-*r}))
}
fn quantize(values:&[f64], scale:f64, max:u64)->Result<Vec<u64>, &'static str> {
 if values.len()!=N{return Err("shape");}
 values.iter().map(|&v| { let x=v*scale; if !v.is_finite()||v<0.0||!x.is_finite()||x.fract()!=0.0||x>max as f64 {return Err("outside exact grid");} Ok(x as u64) }).collect()
}
fn table()->Vec<u64>{(0..N).map(|i|if i<VALID {(i*i) as u64}else{0}).collect()}
// Observability wraps the existing operation only; it never inspects values or transcript state.
fn observe_node<T, E>(enabled:bool, kind:&str, label:&str, phase:&str, run:impl FnOnce()->Result<T,E>)->Result<T,E>{
 let started=if enabled {Some(std::time::Instant::now())} else {None};
 let result=run();
 if let Some(started)=started {eprintln!("node={label} kind={kind} phase={phase} elapsed_s={:.6} ok={}",started.elapsed().as_secs_f64(),result.is_ok());}
 result
}
fn dispatch<C>(p:&Program<C,&'static str>,s:&mut C,phase:Phase,log:bool)->Result<(),&'static str>{
 zkie_engine::serial::execute(p.graph(),p.order(),|id,kind|{
  let started=if log {Some(std::time::Instant::now())} else {None};
  let result=p.run_node(id,phase,s);
  if let Some(started)=started {let label=match id.0 {0=>"Lookup",1=>"Virtual",2=>"Add",3=>"InputTerminal",4=>"WeightTerminal",_=>"Unknown"};let action=if phase==Phase::Compute {"dispatch_hint_may_be_reused"}else{"dispatch"};eprintln!("node={id:?} type={label} kind={kind:?} phase={phase:?} action={action} elapsed_s={:.6} ok={}",started.elapsed().as_secs_f64(),result.is_ok());}
  result
 }).map_err(|e|match e {zkie_engine::serial::Error::Node{source:zkie_graph::executable::DispatchError::Node(e),..}=>e,_=>"node traversal"})
}

/// The verifier owns both vectors before Plan derives its output point. This
/// node is transparent: all lookup indices and outputs are public.
struct PublicLookup { out:Slot, input:Slot, middle:Vec<u64>, output:Vec<u64>, table:Vec<u64> }
impl PublicLookup {
 fn check(&self)->Result<(),&'static str>{
  if self.middle.len()!=N||self.output.len()!=N||self.table.len()!=N{return Err("lookup shape");}
  let indices:Vec<_>=self.middle.iter().map(|&x|usize::try_from(x).unwrap_or(usize::MAX)).collect();
  let t:Vec<_>=self.table.iter().map(|&x|x as i64).collect();
  let y:Vec<_>=self.output.iter().map(|&x|x as i64).collect();
  IndexedPublicTable::new(&t,VALID).map_err(|_|"table")?.verify(&indices,&y).map_err(|_|"lookup")
 }
 fn apply(&self,s:&mut State<'_>)->Result<(),&'static str>{
  self.check()?;let claim=s.take(self.out)?;
  if claim.value!=eval(&field(&self.output),&claim.point){return Err("lookup output claim");}
  let value=eval(&field(&self.middle),&claim.point);
  s.put(self.input,Claim{point:claim.point,value})
 }
}
impl Relation for PublicLookup {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.input]}
 fn bind(&self,c:&mut Context){
  c.append(b"node-type",b"transparent-indexed-square-v1");
  c.append(b"valid-length",&(VALID as u64).to_le_bytes());
  for (tag,v) in [(b"table" as &[u8],&self.table),(b"middle",&self.middle),(b"output",&self.output)] {
   c.append(tag,&(v.len() as u64).to_le_bytes());for value in v {c.append(tag,&value.to_le_bytes());}
  }
 }
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{
  self.check()?;if s.input(self.input)?!=field(&self.middle){return Err("middle mismatch");}s.output(self.out,field(&self.output))
 }
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{self.apply(s)?;Ok(Rc::new(()))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{p.downcast_ref::<()>().ok_or("lookup proof")?;self.apply(s)}
}
fn plan(middle:Vec<u64>,output:Vec<u64>,table:Vec<u64>)->Result<Plan,&'static str>{
 let nodes:Vec<Box<dyn Relation>>=vec![Box::new(PublicLookup{out:Slot(0),input:Slot(4),middle,output,table}),Box::new(Virtual{out:Slot(4),upstream:Slot(1)}),Box::new(Add{out:Slot(1),left:Slot(2),right:Slot(3)}),Box::new(Terminal{slot:Slot(2)}),Box::new(Terminal{slot:Slot(3)})];
 Plan::new(nodes,Slot(0),vec![(Slot(0),Slot(1))])
}
#[derive(Clone, Debug, PartialEq)]
pub struct Output { pub middle:Vec<f64>, pub values:Vec<f64> }
pub struct Statement { pub input:Vec<f64>, pub output:Output }
pub struct Commitments { weight:Commitment, table:Commitment, weight_data:Option<ProverData> }
pub type Proof=zkie_graph::composable::Proof;
pub struct NativeLinearLookup { backend:Backend, weights:Vec<f64>, graph:Graph, nodes:[NodeId;2], calls:Cell<usize>, node_logs:bool }
impl NativeLinearLookup {
 pub fn new(params:Parameters,weights:Vec<f64>)->Result<Self,&'static str>{
  if params.num_variables!=8{return Err("shape");}quantize(&weights,4.0,7)?;
  let mut graph=Graph::default();let nodes=[graph.add_node(NodeKind::Data),graph.add_node(NodeKind::Data)];
  Ok(Self{backend:Backend::new(params).map_err(|_|"backend")?,weights,graph,nodes,calls:Cell::new(0),node_logs:false})
 }
 pub fn with_node_logs(mut self,enabled:bool)->Self{self.node_logs=enabled;self}
 pub fn native_calls(&self)->usize{self.calls.get()}
 fn native(&self,input:&[f64])->Result<NativeExecution<Output,Vec<f64>>,&'static str>{
  if input.len()!=N||input.iter().any(|v|!v.is_finite()){return Err("native input");}
  self.calls.set(self.calls.get()+1);
  let middle:Vec<_>=observe_node(self.node_logs,"ModelOp","NativeAdd","Inference",|| Ok::<_,&'static str>(input.iter().zip(&self.weights).map(|(x,w)| x+w).collect()))?;
  let values:Vec<_>=observe_node(self.node_logs,"ModelOp","NativeSquare","Inference",|| Ok::<_,&'static str>(middle.iter().map(|v|v*v).collect()))?;
  Ok(NativeExecution{output:Output{middle:middle.clone(),values},hints:vec![(self.nodes[0],input.to_vec()),(self.nodes[1],middle)]})
 }
 fn fixed(&self,output:&Output)->Result<(Vec<u64>,Vec<u64>),&'static str>{Ok((quantize(&output.middle,4.0,14)?,quantize(&output.values,16.0,196)?))}
 fn check_commitments(&self,c:&Commitments)->Result<(),&'static str>{
  let (w,_)=self.backend.commit(&field(&quantize(&self.weights,4.0,7)?),&mut self.backend.context()).map_err(|_|"weight commit")?;
  let (t,_)=self.backend.commit(&field(&table()),&mut self.backend.context()).map_err(|_|"table commit")?;
  if w!=c.weight||t!=c.table{return Err("static commitment mismatch");}Ok(())
 }
}
impl Model for NativeLinearLookup {
 type Input=Vec<f64>;type Output=Output;type Statement=Statement;type Commitments=Commitments;type Proof=Proof;type Error=&'static str;
 fn commit(&self)->Result<Commitments,Self::Error>{
  let (weight,weight_data)=observe_node(self.node_logs,"StaticDataNode","Weight","Commit",|| self.backend.commit(&field(&quantize(&self.weights,4.0,7)?),&mut self.backend.context()).map_err(|_|"weight commit"))?;
  let (table,_)=observe_node(self.node_logs,"StaticDataNode","LookupTable","Commit",|| self.backend.commit(&field(&table()),&mut self.backend.context()).map_err(|_|"table commit"))?;
  Ok(Commitments{weight,table,weight_data:Some(weight_data)})
 }
 fn inference(&self,input:&Vec<f64>)->Result<Output,Self::Error>{Ok(self.native(input)?.output)}
 fn prove_observed(&self,input:&Vec<f64>,c:&Commitments,observer:Option<&mut dyn FnMut(Event)>)->Result<(Output,Proof),Self::Error>{
  prove_from_native_execution_observed(&self.graph,input,|x|self.native(x),|output,witness|->Result<Proof,&'static str>{
   let x=witness.get(self.nodes[0]).map_err(|_|"input hint")?.ok_or("input hint")?.0;
   let mid=witness.get(self.nodes[1]).map_err(|_|"middle hint")?.ok_or("middle hint")?.0;
   if mid!=&output.middle{return Err("trace mismatch");}
   let x=field(&quantize(x,4.0,7)?);let w=field(&quantize(&self.weights,4.0,7)?);
   let (middle,y)=self.fixed(output)?;let mf=field(&middle);let yf=field(&y);
   let (root,data)=self.backend.commit(&x,&mut self.backend.context()).map_err(|_|"input commit")?;
   let roots=HashMap::from([(Slot(2),root),(Slot(3),c.weight.clone())]);
   let openings=HashMap::from([(Slot(2),data),(Slot(3),c.weight_data.clone().ok_or("weight prover data")?)]);
   let p=plan(middle,y,table())?;
   let values=p.compute(&[(Slot(0),&yf),(Slot(1),&mf),(Slot(4),&mf),(Slot(2),&x),(Slot(3),&w)],|p,s,phase|dispatch(p,s,phase,self.node_logs))?;
   let witness=Witness{tables:values.iter().map(|(k,v)|(*k,v.as_slice())).collect(),openings};
   p.prove(&self.backend,&roots,witness,&yf,|p,s,phase|dispatch(p,s,phase,self.node_logs))
  },observer).map_err(|e|match e {zkie_engine::execution::ExecutionError::Inference(e)|zkie_engine::execution::ExecutionError::Prove(e)=>e,zkie_engine::execution::ExecutionError::Graph(_)=>"graph validation",zkie_engine::execution::ExecutionError::Hint(_)=>"hint preparation"})
 }
 fn verify(&self,statement:&Statement,c:&Commitments,proof:&Proof)->Result<(),Self::Error>{
  self.check_commitments(c)?;
  let x=field(&quantize(&statement.input,4.0,7)?);let (middle,y)=self.fixed(&statement.output)?;let yf=field(&y);
  let (root,_)=self.backend.commit(&x,&mut self.backend.context()).map_err(|_|"input commit")?;
  let roots=HashMap::from([(Slot(2),root),(Slot(3),c.weight.clone())]);
  plan(middle,y,table())?.verify(&self.backend,&roots,&yf,proof,|p,s,phase|dispatch(p,s,phase,self.node_logs))
 }
}
#[cfg(test)]
mod tests {
 use super::*;
 fn model()->NativeLinearLookup{NativeLinearLookup::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10},(0..N).map(|i|(i%8) as f64/4.0).collect()).unwrap()}
 #[test]
 fn lookup_rejects_padding_even_when_padded_value_matches(){let mut middle=vec![0;N];middle[0]=15;let node=PublicLookup{out:Slot(0),input:Slot(1),middle,output:vec![0;N],table:table()};assert_eq!(node.check(),Err("lookup"));}
 #[test]
 fn self_consistent_lookup_cannot_disconnect_from_committed_addition(){
  let m=model();let c=m.commit().unwrap();
  let x=field(&vec![1;N]);let w=field(&quantize(&m.weights,4.0,7).unwrap());
  let mut middle:Vec<u64>=(0..N).map(|i|1+(i%8) as u64).collect();
  middle[0]=2; // valid input and square; not the committed addition result
  let y:Vec<_>=middle.iter().map(|v|v*v).collect();let mf=field(&middle);let yf=field(&y);
  let (root,data)=m.backend.commit(&x,&mut m.backend.context()).unwrap();
  let roots=HashMap::from([(Slot(2),root),(Slot(3),c.weight.clone())]);
  let openings=HashMap::from([(Slot(2),data),(Slot(3),c.weight_data.clone().unwrap())]);
  let p=plan(middle,y,table()).unwrap();
  let values=p.compute(&[(Slot(0),&yf),(Slot(1),&mf),(Slot(4),&mf),(Slot(2),&x),(Slot(3),&w)],|p,s,phase|dispatch(p,s,phase,false)).unwrap();
  let witness=Witness{tables:values.iter().map(|(k,v)|(*k,v.as_slice())).collect(),openings};
  assert!(p.prove(&m.backend,&roots,witness,&yf,|p,s,phase|dispatch(p,s,phase,false)).is_err());
 }
 #[test]
 fn optional_node_logging_preserves_output_and_verification(){
  let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
  let weights=(0..N).map(|i|(i%8) as f64/4.0).collect::<Vec<_>>();
  let plain=NativeLinearLookup::new(params,weights.clone()).unwrap();
  let logged=NativeLinearLookup::new(params,weights).unwrap().with_node_logs(true);
  let input=(0..N).map(|i|((i+1)%8) as f64/4.0).collect::<Vec<_>>();
  let c1=plain.commit().unwrap();let c2=logged.commit().unwrap();
  let (o1,p1)=plain.prove(&input,&c1).unwrap();let (o2,p2)=logged.prove(&input,&c2).unwrap();
  assert_eq!(o1,o2);let stmt=Statement{input,output:o1};
  assert!(plain.verify(&stmt,&c1,&p1).is_ok());assert!(logged.verify(&stmt,&c2,&p2).is_ok());
  // Both settings accept each other's proof under the same static commitments.
  assert!(plain.verify(&stmt,&c2,&p2).is_ok());assert!(logged.verify(&stmt,&c1,&p1).is_ok());
  assert_eq!(plain.native_calls(),1);assert_eq!(logged.native_calls(),1);
 }
 #[test]
 fn native_trace_proves_and_verifier_rejects_changed_public_context(){
  let m=model();let c=m.commit().unwrap();
  for shift in [1,3] {
   let input:Vec<_>=(0..N).map(|i|((i+shift)%8) as f64/4.0).collect();
   let before=m.native_calls();let (out,p)=m.prove(&input,&c).unwrap();assert_eq!(m.native_calls(),before+1);
   assert!(out.middle.iter().zip(&out.values).all(|(x,y)|x*x==*y));
   let s=Statement{input:input.clone(),output:out.clone()};let verifier=model();assert!(verifier.verify(&s,&c,&p).is_ok());
   let mut consistent_wrong=out.clone(); consistent_wrong.middle[0]=if out.middle[0]==0.0 {0.25}else{0.0}; consistent_wrong.values[0]=consistent_wrong.middle[0]*consistent_wrong.middle[0]; assert!(verifier.verify(&Statement{input:input.clone(),output:consistent_wrong},&c,&p).is_err());
   let mut wrong=s.output.clone();wrong.middle[0]+=0.25;
   assert!(m.verify(&Statement{input:input.clone(),output:wrong},&c,&p).is_err());
   let mut wrong=s.output.clone();wrong.values[0]+=0.0625;
   assert!(m.verify(&Statement{input:input.clone(),output:wrong},&c,&p).is_err());
   let mut wrong_input=input.clone();wrong_input[0]=if wrong_input[0]==0.0 {0.25}else{0.0};
   assert!(m.verify(&Statement{input:wrong_input,output:out.clone()},&c,&p).is_err());
   let mut wrong_table=table();wrong_table[1]+=1;
   let (wrong_root,_)=m.backend.commit(&field(&wrong_table),&mut m.backend.context()).unwrap();
   let bad=Commitments{weight:c.weight.clone(),table:wrong_root,weight_data:None};
   assert!(m.verify(&s,&bad,&p).is_err());
   let mut padding=s.output.clone();padding.middle[0]=3.75;
   assert!(m.verify(&Statement{input:input.clone(),output:padding},&c,&p).is_err());
   let mut off=input.clone();off[0]=0.1;let calls=m.native_calls();assert!(m.prove(&off,&c).is_err());assert_eq!(m.native_calls(),calls+1);
  }
 }
}
