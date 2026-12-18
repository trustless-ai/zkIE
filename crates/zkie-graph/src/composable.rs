//! Restricted verifier-configured proof trees with shared committed terminals. This is a POC,
//! not a general claim aggregation, routing, serialization, or privacy scheme.
//! V2 binds each terminal opening role and index and stores a list of openings;
//! it is intentionally incompatible with the earlier V1 proof/transcript.
use std::{any::Any, collections::{HashMap, HashSet}, rc::Rc};
use crate::{Claim,Direction,Edge,EdgeKind,Graph,NodeKind,Port,PortId};
use crate::executable::{ExecutableNode,Phase,Program,Slot};
use crate::data_node::{DataNode,DataProof,Precision};
use crate::DataKind;
use zkie_core::{Transcript, mul_reduction, sumcheck::Field};
use zkie_core::pcs::whir::{Backend,Commitment,Context,GoldilocksSumcheckField as F,Opening,ProverData,Scalar};

type C = Claim<Vec<Scalar>, Scalar>;
pub type Item = Rc<dyn Any>;

/// Node logic and statement metadata are verifier-owned; proof objects cannot
/// choose a node implementation, ordering, roots, or a wiring configuration.
pub trait Relation: Any {
 fn kind(&self)->NodeKind;
 fn output(&self)->Slot;
 fn inputs(&self)->Vec<Slot>;
 fn bind(&self,ctx:&mut Context);
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>;
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>;
 fn verify(&self,s:&mut State<'_>,proof:&dyn Any)->Result<(),&'static str>;
}
/// Prover-only tables and opening data never enter the verifier's state.
pub struct Witness<'a>{pub tables:HashMap<Slot,&'a [Scalar]>,pub openings:HashMap<Slot,ProverData>}
pub struct State<'a>{pub backend:&'a Backend,ctx:Option<Context>,handoff:Option<Context>,target:Option<usize>,claims:HashMap<Slot,Vec<C>>,shared_terminals:HashSet<Slot>,roots:&'a HashMap<Slot,Commitment>,witness:Option<Witness<'a>>,proof:Vec<Option<Item>>,cursor:usize,bad:bool,active:Option<(Slot,Vec<Slot>)>}
impl State<'_>{
 pub fn transcript(&mut self)->Result<&mut Context,&'static str>{self.ctx.as_mut().ok_or("no transcript ownership")}
 pub fn take(&mut self,slot:Slot)->Result<C,&'static str>{if self.active.as_ref().map(|x|x.0)!=Some(slot){return Err("wrong output port");}{let mut claims=self.claims.remove(&slot).ok_or("missing claim")?;if claims.len()!=1{return Err("multiple nonterminal claims");}Ok(claims.remove(0))}}
 pub fn put(&mut self,slot:Slot,claim:C)->Result<(),&'static str>{if !self.active.as_ref().is_some_and(|x|x.1.contains(&slot)){return Err("wrong input port");}let claims=self.claims.entry(slot).or_default();if !claims.is_empty()&&!self.shared_terminals.contains(&slot){return Err("duplicate claim");}claims.push(claim);Ok(())}
 pub fn table(&self,slot:Slot)->Result<&[Scalar],&'static str>{self.witness.as_ref().and_then(|w|w.tables.get(&slot).copied()).ok_or("missing witness")}
}
fn bind_slot(ctx:&mut Context,label:&'static [u8],slot:Slot){ctx.append(label,&(slot.0 as u64).to_le_bytes());}
fn bind_pair(ctx:&mut Context,slot:Slot,value:Scalar){bind_slot(ctx,b"claim-slot",slot);ctx.append(b"claim-value",&F::encode(&value));}
fn eval(table:&[Scalar],p:&[Scalar])->Result<Scalar,&'static str>{
 if table.len()!=1usize.checked_shl(p.len() as u32).ok_or("size")?{return Err("shape");}
 Ok(table.iter().enumerate().fold(Scalar::new(0),|sum,(i,v)|sum+*v*p.iter().enumerate().fold(Scalar::new(1),|w,(j,r)|w*if (i>>j)&1==1 {*r}else{Scalar::new(1)-*r})))
}

/// Exact elementwise linear relation; both child values are bound before any
/// later node can draw challenges.
pub struct Add {pub out:Slot,pub left:Slot,pub right:Slot}
impl Relation for Add {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.left,self.right]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"add-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let out=crate::add_node::AddNode::compute::<F>(s.input(self.left)?,s.input(self.right)?).map_err(|_|"add compute")?;s.output(self.out,out)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.out)?;let a=eval(s.table(self.left)?,&c.point)?;let b=eval(s.table(self.right)?,&c.point)?; self.apply(s,c,a,b)?;Ok(Rc::new((a,b)))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{let &(a,b)=p.downcast_ref::<(Scalar,Scalar)>().ok_or("add proof")?;let c=s.take(self.out)?;self.apply(s,c,a,b)}
}
impl Add {fn apply(&self,s:&mut State<'_>,c:C,a:Scalar,b:Scalar)->Result<(),&'static str>{let ca=C{point:c.point.clone(),value:a};let cb=C{point:c.point.clone(),value:b};crate::add_node::AddNode::verify::<F>(&c,&ca,&cb).map_err(|_|"add relation")?;bind_pair(s.transcript()?,self.left,a);bind_pair(s.transcript()?,self.right,b);s.put(self.left,ca)?;s.put(self.right,cb)}}

/// Exact elementwise subtraction in Goldilocks. This is a field relation;
/// signed interpretation, integer range and absence of wraparound require
/// separate authenticated checks and are not established by this node.
pub struct Sub {pub out:Slot,pub left:Slot,pub right:Slot}
impl Relation for Sub {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.left,self.right]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"sub-field-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{
  let a=s.input(self.left)?;let b=s.input(self.right)?;
  if a.len()!=b.len(){return Err("sub shape");}
  let out=a.iter().zip(b).map(|(x,y)|*x-*y).collect();s.output(self.out,out)
 }
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.out)?;let a=eval(s.table(self.left)?,&c.point)?;let b=eval(s.table(self.right)?,&c.point)?;self.apply(s,c,a,b)?;Ok(Rc::new((a,b)))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{let &(a,b)=p.downcast_ref::<(Scalar,Scalar)>().ok_or("sub proof")?;let c=s.take(self.out)?;self.apply(s,c,a,b)}
}
impl Sub {
 fn apply(&self,s:&mut State<'_>,c:C,a:Scalar,b:Scalar)->Result<(),&'static str>{
  if c.value!=a-b{return Err("sub relation");}
  bind_pair(s.transcript()?,self.left,a);bind_pair(s.transcript()?,self.right,b);
  s.put(self.left,C{point:c.point.clone(),value:a})?;
  s.put(self.right,C{point:c.point,value:b})
 }
}

pub struct Mul {pub out:Slot,pub left:Slot,pub right:Slot}
struct MulProof {proof:mul_reduction::Proof<Scalar>,left:Scalar,right:Scalar}
impl Relation for Mul {
 fn kind(&self)->NodeKind{NodeKind::Op} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.left,self.right]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"mul-cubic-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let out=crate::mul_node::MulNode::compute::<F>(s.input(self.left)?,s.input(self.right)?).map_err(|_|"mul compute")?;s.output(self.out,out)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.out)?;let a=s.table(self.left)?.to_vec();let b=s.table(self.right)?.to_vec();let (v,p,end)=crate::mul_node::MulNode::prove::<F,Context>(&a,&b,&c.point,s.transcript()?).map_err(|_|"mul prove")?;if v!=c.value{return Err("mul output");} let l=end.left;let r=end.right;self.apply(s,end.claim,l,r)?;Ok(Rc::new(MulProof{proof:p,left:l,right:r}))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{let p=p.downcast_ref::<MulProof>().ok_or("mul proof")?;let c=s.take(self.out)?;let end=crate::mul_node::MulNode::verify::<F,Context>(&c.point,&c.value,&p.proof,s.transcript()?).map_err(|_|"mul verify")?;self.apply(s,end,p.left,p.right)}
}
impl Mul {fn apply(&self,s:&mut State<'_>,end:mul_reduction::Terminal<Scalar>,left:Scalar,right:Scalar)->Result<(),&'static str>{if end.claim!=end.weight*left*right{return Err("mul terminal");}bind_pair(s.transcript()?,self.left,left);bind_pair(s.transcript()?,self.right,right);s.put(self.left,C{point:end.point.clone(),value:left})?;s.put(self.right,C{point:end.point,value:right})}}

/// Sum a 256-element field vector and broadcast the result to all positions.
/// This proves a Goldilocks relation only: it does not establish an integer
/// range, absence of wraparound, or a floating-point rounding relation.
pub struct BroadcastSum { pub out: Slot, pub input: Slot }
struct BroadcastSumProof { reduction: zkie_core::sumcheck::Proof<Scalar> }
impl Relation for BroadcastSum {
 fn kind(&self)->NodeKind{NodeKind::Op}
 fn output(&self)->Slot{self.out}
 fn inputs(&self)->Vec<Slot>{vec![self.input]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"broadcast-field-sum-256-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{
  let input=s.input(self.input)?;
  if input.len()!=256{return Err("sum shape");}
  let sum=input.iter().fold(Scalar::new(0),|a,x|a+*x);
  s.output(self.out,vec![sum;256])
 }
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{
  let claim=s.take(self.out)?;
  let input=s.table(self.input)?.to_vec();
  if input.len()!=256||claim.point.len()!=8{return Err("sum shape");}
  let (sum,reduction,end)=zkie_core::sumcheck::prove::<F,Context>(&input,s.transcript()?).map_err(|_|"sum prove")?;
  if sum!=claim.value{return Err("sum output");}
  s.put(self.input,C{point:end.point,value:end.value})?;
  Ok(Rc::new(BroadcastSumProof{reduction}))
 }
 fn verify(&self,s:&mut State<'_>,proof:&dyn Any)->Result<(),&'static str>{
  let p=proof.downcast_ref::<BroadcastSumProof>().ok_or("sum proof")?;
  let claim=s.take(self.out)?;
  if claim.point.len()!=8{return Err("sum shape");}
  let end=zkie_core::sumcheck::verify::<F,Context>(8,&claim.value,&p.reduction,s.transcript()?).map_err(|_|"sum verify")?;
  s.put(self.input,C{point:end.point,value:end.value})
 }
}

/// Single-use virtual edge; no commitment is created or claimed here.
pub struct Virtual {pub out:Slot,pub upstream:Slot}
impl Relation for Virtual {
 fn kind(&self)->NodeKind{NodeKind::Data} fn output(&self)->Slot{self.out} fn inputs(&self)->Vec<Slot>{vec![self.upstream]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"virtual-v1");}
 fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{let v=s.input(self.upstream)?.to_vec();s.output(self.out,v)}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let c=s.take(self.out)?;let node=DataNode::<Commitment>::new(DataKind::Virtual,Precision::new(1).unwrap(),None).map_err(|_|"virtual")?;let pending=node.forward_virtual(&c).map_err(|_|"virtual")?;s.put(self.upstream,pending)?;Ok(Rc::new(()))}
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{p.downcast_ref::<()>().ok_or("virtual proof")?;let c=s.take(self.out)?;let node=DataNode::<Commitment>::new(DataKind::Virtual,Precision::new(1).unwrap(),None).map_err(|_|"virtual")?;let pending=node.forward_virtual(&c).map_err(|_|"virtual")?;s.put(self.upstream,pending)}
}
/// A leaf is authenticated only by the verifier-owned matching commitment.
pub struct Terminal {pub slot:Slot}
impl Relation for Terminal {
 fn kind(&self)->NodeKind{NodeKind::Data} fn output(&self)->Slot{self.slot} fn inputs(&self)->Vec<Slot>{vec![]}
 fn bind(&self,c:&mut Context){c.append(b"node-type",b"whir-terminal-v1");}
 fn compute(&self,_:&mut ComputeState)->Result<(),&'static str>{Err("missing terminal hint")}
 fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{
  let claims=s.claims.remove(&self.slot).ok_or("missing terminal claims")?;if claims.is_empty(){return Err("empty terminal claims");}
  let root=s.roots.get(&self.slot).ok_or("root")?.clone();let data=s.witness.as_mut().ok_or("witness")?.openings.remove(&self.slot).ok_or("opening data")?;
  let n=DataNode::new(DataKind::Dynamic,Precision::new(1).unwrap(),Some(root)).map_err(|_|"node")?;let backend=s.backend;let mut proofs=Vec::with_capacity(claims.len());
  for (i,c) in claims.iter().enumerate(){bind_slot(s.transcript()?,b"terminal-slot",self.slot);s.transcript()?.append(b"terminal-opening-index",&(i as u64).to_le_bytes());let DataProof::Opening(p)=n.prove(backend,Some(data.clone()),c,s.transcript()?).map_err(|_|"opening")? else{return Err("opening")};proofs.push(p);}
  Ok(Rc::new(proofs))
 }
 fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{
  let claims=s.claims.remove(&self.slot).ok_or("missing terminal claims")?;let proofs=p.downcast_ref::<Vec<Opening>>().ok_or("opening proofs")?;
  if claims.is_empty()||claims.len()!=proofs.len(){return Err("opening count");}
  let n=DataNode::new(DataKind::Dynamic,Precision::new(1).unwrap(),Some(s.roots.get(&self.slot).ok_or("root")?.clone())).map_err(|_|"node")?;let backend=s.backend;
  for (i,(c,p)) in claims.iter().zip(proofs).enumerate(){bind_slot(s.transcript()?,b"terminal-slot",self.slot);s.transcript()?.append(b"terminal-opening-index",&(i as u64).to_le_bytes());n.verify_committed(backend,c,p,s.transcript()?).map_err(|_|"opening")?;}Ok(())
 }
}
/// Per-node restricted computation state. A hint is already present before
/// dispatch and causes that node to be skipped; a node cannot replace it.
pub struct ComputeState{tables:HashMap<Slot,Vec<Scalar>>,active:Option<(Slot,Vec<Slot>)>,cursor:usize,bad:bool}
impl ComputeState{
 pub fn input(&self,slot:Slot)->Result<&[Scalar],&'static str>{if !self.active.as_ref().is_some_and(|x|x.1.contains(&slot)){return Err("wrong input port");}self.tables.get(&slot).map(Vec::as_slice).ok_or("missing input")}
 pub fn output(&mut self,slot:Slot,value:Vec<Scalar>)->Result<(),&'static str>{if self.active.as_ref().map(|x|x.0)!=Some(slot)||value.len()!=256||self.tables.contains_key(&slot){return Err("invalid output");}self.tables.insert(slot,value);Ok(())}
}
struct ComputeNode{index:usize,rel:Rc<dyn Relation>,ports:Vec<(PortId,Slot)>}
impl ExecutableNode<ComputeState> for ComputeNode{
 type Error=&'static str;
 fn kind(&self)->NodeKind{self.rel.kind()}
 fn claim_ports(&self)->Vec<(PortId,Slot)>{self.ports.clone()}
 fn compute(&self,s:&mut ComputeState)->Result<(),Self::Error>{
  if s.bad||s.cursor!=self.index{s.bad=true;return Err("compute order");}
  if !s.tables.contains_key(&self.rel.output()){
   s.active=Some((self.rel.output(),self.rel.inputs()));let result=self.rel.compute(s);s.active=None;
   if let Err(e)=result{s.bad=true;return Err(e);}
   if !s.tables.contains_key(&self.rel.output()){s.bad=true;return Err("missing computed output");}
  }
  s.cursor+=1;Ok(())
 }
 fn prove(&self,_:&mut ComputeState)->Result<(),Self::Error>{Err("compute only")}
 fn verify(&self,_:&mut ComputeState)->Result<(),Self::Error>{Err("compute only")}
}
struct Adapter {index:usize,rel:Rc<dyn Relation>,ports:Vec<(PortId,Slot)>,transcript:bool,next:Option<usize>}
impl Adapter {
 fn enter(&self,s:&mut State<'_>)->Result<(),&'static str>{
  if s.bad||s.cursor!=self.index{s.bad=true;return Err("node order");}
  if self.transcript {if s.target!=Some(self.index){s.bad=true;return Err("transcript edge");}s.ctx=Some(s.handoff.take().ok_or("transcript missing")?);}
  Ok(())
 }
 fn leave(&self,s:&mut State<'_>)->Result<(),&'static str>{
  if self.transcript {s.handoff=Some(s.ctx.take().ok_or("transcript missing")?);s.target=self.next;}
  Ok(())
 }
}
impl<'a> ExecutableNode<State<'a>> for Adapter {
 type Error=&'static str;
 fn kind(&self)->NodeKind{self.rel.kind()}
 fn claim_ports(&self)->Vec<(PortId,Slot)>{self.ports.clone()}
 fn compute(&self,_:&mut State<'a>)->Result<(),Self::Error>{Err("compute unavailable")}
 fn prove(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  self.enter(s)?;let before=s.claims.clone();s.active=Some((self.rel.output(),self.rel.inputs()));let r=self.rel.prove(s);s.active=None;
  let r=r.and_then(|p|{check_transition(&before,&s.claims,self.rel.as_ref())?;self.leave(s)?;Ok(p)});
  match r{Ok(p)=>{s.proof.push(Some(p));s.cursor+=1;Ok(())},Err(e)=>{s.bad=true;Err(e)}}
 }
 fn verify(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  self.enter(s)?;let p=s.proof.get_mut(s.cursor).and_then(Option::take).ok_or("proof length")?;
  let before=s.claims.clone();s.active=Some((self.rel.output(),self.rel.inputs()));let r=self.rel.verify(s,p.as_ref());s.active=None;
  let r=r.and_then(|()|{check_transition(&before,&s.claims,self.rel.as_ref())?;self.leave(s)});
  if r.is_err(){s.bad=true;}s.cursor+=1;r
 }
}

fn check_transition(before:&HashMap<Slot,Vec<C>>,after:&HashMap<Slot,Vec<C>>,node:&dyn Relation)->Result<(),&'static str>{
 let mut expected:HashMap<Slot,usize>=before.iter().map(|(k,v)|(*k,v.len())).collect();
 if expected.remove(&node.output()).is_none(){return Err("output missing");}
 for child in node.inputs(){*expected.entry(child).or_default()+=1;}
 if expected.len()!=after.len()||expected.iter().any(|(k,n)|after.get(k).map(Vec::len)!=Some(*n)){return Err("claim coverage");}
 for (k,v) in before {if *k!=node.output()&&after.get(k).is_none_or(|x|!x.starts_with(v)){return Err("unrelated claim changed");}}Ok(())
}

/// Constructs a reviewed, explicitly ordered proof tree. Only committed terminals may be shared; each claim receives an independent
/// opening. Intermediate fan-out and missing terminals are rejected.
pub struct Plan {nodes:Vec<Rc<dyn Relation>>,root:Slot,links:Vec<(Slot,Slot)>}
impl Plan {
 /// Execute the same configured nodes in the opposite direction. Existing
 /// hints are never replaced; all proof relations still have to verify.
 pub fn compute(&self,hints:&[(Slot,&[Scalar])],drive:impl FnOnce(&Program<ComputeState,&'static str>,&mut ComputeState,Phase)->Result<(),&'static str>)->Result<HashMap<Slot,Vec<Scalar>>,&'static str>{
  let mut graph=Graph::default();let ids:Vec<_>=self.nodes.iter().map(|n|graph.add_node(n.kind())).collect();let mut ports=vec![Vec::new();ids.len()];
  for (i,n) in self.nodes.iter().enumerate(){for child in n.inputs(){
   let j=self.nodes.iter().position(|x|x.output()==child).ok_or("child")?;
   let a=graph.add_port(Port{node:ids[j],kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
   let b=graph.add_port(Port{node:ids[i],kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
   graph.add_edge(Edge{from:a,to:b,kind:EdgeKind::Claim}).map_err(|_|"edge")?;ports[j].push((a,child));ports[i].push((b,child));
  }}
  let order:Vec<_>=ids.iter().rev().copied().collect();
  let entries=self.nodes.iter().enumerate().map(|(i,n)|(ids[i],Box::new(ComputeNode{index:ids.len()-1-i,rel:n.clone(),ports:ports[i].clone()}) as Box<dyn ExecutableNode<ComputeState,Error=&'static str>>)).collect();
  let p=Program::new(graph,order,entries).map_err(|_|"compute program")?;
  let mut state=ComputeState{tables:HashMap::new(),active:None,cursor:0,bad:false};
  for &(slot,table) in hints {
   if table.len()!=256||!self.nodes.iter().any(|n|n.output()==slot)||state.tables.insert(slot,table.to_vec()).is_some(){return Err("invalid hint");}
  }
  drive(&p,&mut state,Phase::Compute)?;
  if state.bad||state.cursor!=p.order().len()||self.nodes.iter().any(|n|!state.tables.contains_key(&n.output())){return Err("incomplete compute");}
  Ok(state.tables)
 }
 /// Caller supplies the exact operator transcript chain. There is no transcript
 /// aggregation or forking, and an omitted/extra/reordered edge is rejected.
 pub fn new(nodes:Vec<Box<dyn Relation>>,root:Slot,links:Vec<(Slot,Slot)>)->Result<Self,&'static str>{
  let terminals:HashSet<_>=nodes.iter().filter(|n|(&***n as &dyn Any).is::<Terminal>()).map(|n|n.output()).collect();
  let mut available=HashMap::new();available.insert(root,1usize);
  let mut seen=HashSet::new();
  for n in &nodes{
   if !seen.insert(n.output()){return Err("duplicate node output");}
   let count=available.remove(&n.output()).ok_or("missing output")?;
   if count!=1&&!terminals.contains(&n.output()){return Err("nonterminal fan out");}
   if n.inputs().is_empty()&&!(&**n as &dyn Any).is::<Terminal>(){return Err("untrusted terminal");}
   for slot in n.inputs(){let count=available.entry(slot).or_insert(0);*count+=1;if *count>1&&!terminals.contains(&slot){return Err("nonterminal fan out");}}
  }
  if !available.is_empty()||nodes.is_empty(){return Err("unclosed claims");}
  let ops:Vec<_>=nodes.iter().filter(|n|n.kind()==NodeKind::Op).map(|n|n.output()).collect();
  let expected:Vec<_>=ops.windows(2).map(|w|(w[0],w[1])).collect();
  if ops.is_empty()||links!=expected{return Err("transcript chain");}
  Ok(Self{nodes:nodes.into_iter().map(Rc::from).collect(),root,links})
 }
 pub fn prove<'a>(self,backend:&'a Backend,roots:&'a HashMap<Slot,Commitment>,witness:Witness<'a>,output:&[Scalar],drive:impl FnOnce(&Program<State<'a>,&'static str>,&mut State<'a>,Phase)->Result<(),&'static str>)->Result<Proof,&'static str>{
  let (program,mut s)=self.start(backend,roots,output,Some(witness))?;drive(&program,&mut s,Phase::Prove)?;
  if s.bad||s.cursor!=program.order().len()||!s.claims.is_empty()||s.target.is_some()||s.handoff.is_none(){return Err("incomplete");}Ok(Proof{items:s.proof})
 }
 pub fn verify<'a>(self,backend:&'a Backend,roots:&'a HashMap<Slot,Commitment>,output:&[Scalar],proof:&Proof,drive:impl FnOnce(&Program<State<'a>,&'static str>,&mut State<'a>,Phase)->Result<(),&'static str>)->Result<(),&'static str>{
  let (program,mut s)=self.start(backend,roots,output,None)?;s.proof=proof.items.clone();if s.proof.len()!=program.order().len(){return Err("proof length");}drive(&program,&mut s,Phase::Verify)?;
  if s.bad||s.cursor!=program.order().len()||!s.claims.is_empty()||s.proof.iter().any(Option::is_some)||s.target.is_some()||s.handoff.is_none(){return Err("incomplete");}Ok(())
 }
 fn start<'a>(self,backend:&'a Backend,roots:&'a HashMap<Slot,Commitment>,output:&[Scalar],witness:Option<Witness<'a>>)->Result<(Program<State<'a>,&'static str>,State<'a>),&'static str>{
  if output.len()!=256{return Err("shape");}
  let mut ctx=backend.context();ctx.append(b"composable-tree-v2",b"");
  let mut expected_roots=HashSet::new();let mut graph=Graph::default();
  let ids:Vec<_>=self.nodes.iter().map(|n|graph.add_node(n.kind())).collect();let mut ports=vec![Vec::new();ids.len()];
  for (i,n) in self.nodes.iter().enumerate(){
   n.bind(&mut ctx);bind_slot(&mut ctx,b"node-output",n.output());ctx.append(b"node-input-count",&(n.inputs().len() as u64).to_le_bytes());
   for child in n.inputs(){
    bind_slot(&mut ctx,b"node-input",child);let j=self.nodes.iter().position(|x|x.output()==child).ok_or("child")?;if j<=i{return Err("order");}
    let a=graph.add_port(Port{node:ids[i],kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
    let b=graph.add_port(Port{node:ids[j],kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
    graph.add_edge(Edge{from:a,to:b,kind:EdgeKind::Claim}).map_err(|_|"edge")?;ports[i].push((a,child));ports[j].push((b,child));
   }
   if n.inputs().is_empty(){expected_roots.insert(n.output());}
  }
  for &(from,to) in &self.links{
   bind_slot(&mut ctx,b"transcript-source",from);bind_slot(&mut ctx,b"transcript-target",to);
   let i=self.nodes.iter().position(|n|n.output()==from).ok_or("source")?;
   let j=self.nodes.iter().position(|n|n.output()==to).ok_or("target")?;
   let a=graph.add_port(Port{node:ids[i],kind:EdgeKind::Transcript,direction:Direction::Output}).map_err(|_|"transcript port")?;
   let b=graph.add_port(Port{node:ids[j],kind:EdgeKind::Transcript,direction:Direction::Input}).map_err(|_|"transcript port")?;
   graph.add_edge(Edge{from:a,to:b,kind:EdgeKind::Transcript}).map_err(|_|"transcript edge")?;
  }
  if expected_roots.len()!=roots.len()||!expected_roots.iter().all(|s|roots.contains_key(s)){return Err("roots");}
  for n in &self.nodes {if n.inputs().is_empty(){let slot=n.output();bind_slot(&mut ctx,b"root-slot",slot);backend.bind_commitment(&roots[&slot],&mut ctx).map_err(|_|"bind root")?;}}
  ctx.append(b"output-length",&(output.len() as u64).to_le_bytes());for v in output{ctx.append(b"output-value",&F::encode(v));}
  let point:Vec<_>=(0..8).map(|_|ctx.challenge(b"output-point")).collect();let claim=C{value:eval(output,&point)?,point};let mut claims=HashMap::new();claims.insert(self.root,vec![claim]);
  let shared_terminals:HashSet<_>=self.nodes.iter().filter(|n|n.inputs().is_empty()).map(|n|n.output()).collect();
  // All operator relations first, then a fixed sequential PCS-opening tail.
  // Virtual nodes do not touch the transcript.
  let mut schedule:Vec<usize>=(0..self.nodes.len()).filter(|&i|!self.nodes[i].inputs().is_empty()).collect();
  schedule.extend((0..self.nodes.len()).filter(|&i|self.nodes[i].inputs().is_empty()));
  let mut positions=vec![0;ids.len()];for (i,&n) in schedule.iter().enumerate(){positions[n]=i;}
  let order:Vec<_>=schedule.iter().map(|&i|ids[i]).collect();
  let op_nodes:Vec<usize>=schedule.iter().copied().filter(|&i|self.nodes[i].kind()==NodeKind::Op).collect();
  let tail:Vec<usize>=schedule.iter().copied().filter(|&i|self.nodes[i].inputs().is_empty()).collect();
  let first=positions[*op_nodes.first().ok_or("no transcript owner")?];
  let mut next_by_slot=HashMap::new();for &(from,to) in &self.links{if next_by_slot.insert(from,to).is_some(){return Err("duplicate transcript edge");}}
  let mut next_by_index=vec![None;self.nodes.len()];
  for &i in &op_nodes{
   next_by_index[i]=if let Some(target)=next_by_slot.get(&self.nodes[i].output()){
    let j=self.nodes.iter().position(|n|n.output()==*target).ok_or("transcript target")?;Some(positions[j])
   }else{tail.first().map(|&j|positions[j])};
  }
  for (i,&node) in tail.iter().enumerate(){next_by_index[node]=tail.get(i+1).map(|&j|positions[j]);}
  let entries=self.nodes.into_iter().enumerate().map(|(i,rel)|{
   let transcript=rel.kind()==NodeKind::Op||rel.inputs().is_empty();
   (ids[i],Box::new(Adapter{index:positions[i],rel,ports:ports[i].clone(),transcript,next:next_by_index[i]}) as Box<dyn ExecutableNode<State<'a>,Error=&'static str>>)
  }).collect();
  let p=Program::new(graph,order,entries).map_err(|_|"program")?;
  Ok((p,State{backend,ctx:None,handoff:Some(ctx),target:Some(first),claims,shared_terminals,roots,witness,proof:Vec::new(),cursor:0,bad:false,active:None}))
 }
}

pub struct Proof {items:Vec<Option<Item>>}

#[cfg(test)]
mod shared_terminal_tests {
 use super::*;
 use std::{cell::RefCell, rc::Rc};
 use crate::executable::Phase;
 use zkie_core::pcs::whir::Parameters;

 fn drive<'a>(p:&Program<State<'a>,&'static str>,s:&mut State<'a>,phase:Phase)->Result<(),&'static str>{
  for &id in p.order(){p.run_node(id,phase,s).map_err(|_|"dispatch")?;}Ok(())
 }
 fn compute(p:&Program<ComputeState,&'static str>,s:&mut ComputeState,phase:Phase)->Result<(),&'static str>{
  for &id in p.order(){p.run_node(id,phase,s).map_err(|_|"dispatch")?;}Ok(())
 }
 // Observe the actual claims produced by the existing Mul relation without
 // changing its mathematics, challenges, or proof.
 struct ObservedMul { node:Mul, points:Rc<RefCell<Vec<Vec<Scalar>>>>, mutate:u8 }
 impl Relation for ObservedMul {
  fn kind(&self)->NodeKind{self.node.kind()} fn output(&self)->Slot{self.node.output()} fn inputs(&self)->Vec<Slot>{self.node.inputs()}
  fn bind(&self,c:&mut Context){self.node.bind(c)} fn compute(&self,s:&mut ComputeState)->Result<(),&'static str>{self.node.compute(s)}
  fn prove(&self,s:&mut State<'_>)->Result<Item,&'static str>{let p=self.node.prove(s)?;self.points.borrow_mut().push(s.claims[&Slot(3)].last().ok_or("claim")?.point.clone());Ok(p)}
  fn verify(&self,s:&mut State<'_>,p:&dyn Any)->Result<(),&'static str>{self.node.verify(s,p)?;let claim=s.claims.get_mut(&self.node.left).and_then(|v|v.last_mut()).ok_or("claim")?;if self.mutate==1{claim.value+=Scalar::new(1);}if self.mutate==2{claim.point[0]+=Scalar::new(1);}self.points.borrow_mut().push(claim.point.clone());Ok(())}
 }
 fn plan(points:Rc<RefCell<Vec<Vec<Scalar>>>>)->Plan{plan_with(points,0,false)}
 fn plan_with(points:Rc<RefCell<Vec<Vec<Scalar>>>>,mutate:u8,wrong_branch:bool)->Plan{
  let nodes:Vec<Box<dyn Relation>>=vec![
   Box::new(Add{out:Slot(0),left:Slot(1),right:Slot(2)}),
   Box::new(Virtual{out:Slot(1),upstream:Slot(6)}),
   Box::new(ObservedMul{node:Mul{out:Slot(6),left:Slot(3),right:Slot(4)},points:points.clone(),mutate:0}),
   Box::new(Virtual{out:Slot(2),upstream:Slot(7)}),
   Box::new(ObservedMul{node:Mul{out:Slot(7),left:if wrong_branch {Slot(4)} else {Slot(3)},right:Slot(5)},points,mutate}),
   Box::new(Terminal{slot:Slot(3)}),Box::new(Terminal{slot:Slot(4)}),Box::new(Terminal{slot:Slot(5)})];
  Plan::new(nodes,Slot(0),vec![(Slot(0),Slot(6)),(Slot(6),Slot(7))]).unwrap()
 }
 #[test]
 fn shared_committed_node_has_two_independently_authenticated_claims(){
  let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
  let table=|n:u64| (0..256).map(|i|Scalar::new(n+i)).collect::<Vec<_>>();
  let a=table(1);let b=table(2);let c=table(3);
  let output:Vec<_>=a.iter().zip(&b).zip(&c).map(|((x,y),z)|*x**y+*x**z).collect();
  let mut roots=HashMap::new();let mut openings=HashMap::new();
  for (slot,t) in [(Slot(3),&a),(Slot(4),&b),(Slot(5),&c)]{let (root,data)=backend.commit(t,&mut backend.context()).unwrap();roots.insert(slot,root);openings.insert(slot,data);}
  let points=Rc::new(RefCell::new(Vec::new()));let p=plan(points.clone());
  let tables=p.compute(&[(Slot(0),&output),(Slot(3),&a),(Slot(4),&b),(Slot(5),&c)],compute).unwrap();
  let witness=Witness{tables:tables.iter().map(|(s,t)|(*s,t.as_slice())).collect(),openings};
  let mut proof=p.prove(&backend,&roots,witness,&output,drive).unwrap();
  let seen=points.borrow();assert_eq!(seen.len(),2);assert_ne!(seen[0],seen[1]);drop(seen);
  let verifier_points=Rc::new(RefCell::new(Vec::new()));
  plan(verifier_points.clone()).verify(&backend,&roots,&output,&proof,drive).unwrap();
  assert_eq!(*points.borrow(),*verifier_points.borrow());
  let (wrong,_)=backend.commit(&b,&mut backend.context()).unwrap();let mut wrong_roots=roots.clone();wrong_roots.insert(Slot(3),wrong);
  assert!(plan(Rc::new(RefCell::new(Vec::new()))).verify(&backend,&wrong_roots,&output,&proof,drive).is_err());
  // Each branch claim is individually authenticated at its own point.
  for mutation in [1,2] {
   assert!(plan_with(Rc::new(RefCell::new(Vec::new())),mutation,false).verify(&backend,&roots,&output,&proof,drive).is_err());
  }
  // A different verifier-owned branch wiring is a different statement.
  assert!(plan_with(Rc::new(RefCell::new(Vec::new())),0,true).verify(&backend,&roots,&output,&proof,drive).is_err());
  // The single shared terminal's two openings cannot be reordered or omitted.
  let shared=proof.items[5].as_mut().unwrap();let values=Rc::get_mut(shared).unwrap().downcast_mut::<Vec<Opening>>().unwrap();assert_eq!(values.len(),2);values.swap(0,1);
  assert!(plan(Rc::new(RefCell::new(Vec::new()))).verify(&backend,&roots,&output,&proof,drive).is_err());
  // Even if a caller ignores dispatch errors, the final completeness check
  // must reject the failed terminal opening.
  fn ignore_errors<'a>(p:&Program<State<'a>,&'static str>,s:&mut State<'a>,phase:Phase)->Result<(),&'static str> {
   for &id in p.order(){let _=p.run_node(id,phase,s);}Ok(())
  }
  assert!(plan(Rc::new(RefCell::new(Vec::new()))).verify(&backend,&roots,&output,&proof,ignore_errors).is_err());
  let shared=proof.items[5].as_mut().unwrap();let values=Rc::get_mut(shared).unwrap().downcast_mut::<Vec<Opening>>().unwrap();values.pop();
  assert!(plan(Rc::new(RefCell::new(Vec::new()))).verify(&backend,&roots,&output,&proof,drive).is_err());
 }
}

#[cfg(test)]
mod transcript_handoff_tests {
 use super::*;
 use zkie_core::pcs::whir::Parameters;

 fn state<'a>(backend:&'a Backend,roots:&'a HashMap<Slot,Commitment>)->State<'a>{
  State{backend,ctx:Some(backend.context()),handoff:None,target:None,claims:HashMap::new(),shared_terminals:HashSet::new(),roots,witness:None,proof:Vec::new(),cursor:0,bad:false,active:None}
 }
 fn adapter(index:usize,next:Option<usize>)->Adapter{
  Adapter{index,rel:Rc::new(Add{out:Slot(index),left:Slot(10),right:Slot(11)}),ports:Vec::new(),transcript:true,next}
 }
 #[test]
 fn edge_handoff_is_required_and_only_target_can_receive_it(){
  let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
  let roots=HashMap::new();let mut s=state(&backend,&roots);
  s.transcript().unwrap().append(b"upstream-message",b"bound-before-challenge");
  adapter(0,Some(1)).leave(&mut s).unwrap();
  s.cursor=1;
  let exact_handoff=s.handoff.take().unwrap();
  assert_eq!(adapter(1,None).enter(&mut s),Err("transcript missing"));
  assert!(s.ctx.is_none());
  s.handoff=Some(exact_handoff);
  adapter(1,None).enter(&mut s).unwrap();
  let actual=s.transcript().unwrap().challenge(b"downstream");
  let mut independently_replayed=backend.context();
  independently_replayed.append(b"upstream-message",b"bound-before-challenge");
  assert_eq!(actual,independently_replayed.challenge(b"downstream"));

  let mut wrong=state(&backend,&roots);
  adapter(0,Some(1)).leave(&mut wrong).unwrap();
  wrong.cursor=2;
  assert_eq!(adapter(2,None).enter(&mut wrong),Err("transcript edge"));
  assert!(wrong.handoff.is_some());
  assert!(wrong.ctx.is_none());
  assert!(wrong.bad);
 }
}

#[cfg(test)]
mod broadcast_sum_tests {
 use super::*;
 use zkie_core::pcs::whir::Parameters;

 fn drive<'a>(p:&Program<State<'a>,&'static str>,s:&mut State<'a>,phase:Phase)->Result<(),&'static str>{
  for &id in p.order(){p.run_node(id,phase,s).map_err(|_|"dispatch")?;}Ok(())
 }
 fn compute(p:&Program<ComputeState,&'static str>,s:&mut ComputeState,phase:Phase)->Result<(),&'static str>{
  for &id in p.order(){p.run_node(id,phase,s).map_err(|_|"dispatch")?;}Ok(())
 }
 fn plan()->Plan{
  Plan::new(vec![Box::new(Add{out:Slot(0),left:Slot(1),right:Slot(3)}),
   Box::new(Virtual{out:Slot(1),upstream:Slot(4)}),
   Box::new(BroadcastSum{out:Slot(4),input:Slot(2)}),
   Box::new(Terminal{slot:Slot(2)}),Box::new(Terminal{slot:Slot(3)})],
   Slot(0),vec![(Slot(0),Slot(4))]).unwrap()
 }
 #[test]
 fn broadcast_sum_authenticates_terminal_and_rejects_invalid_proofs(){
  let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
  let input:Vec<_>=(0..256).map(Scalar::new).collect();
  let offset:Vec<_>=(0..256).map(|i|Scalar::new(i+1)).collect();
  let sum=input.iter().fold(Scalar::new(0),|a,v|a+*v);
  let output:Vec<_>=offset.iter().map(|v|sum+*v).collect();
  let (root,data)=backend.commit(&input,&mut backend.context()).unwrap();
  let (offset_root,offset_data)=backend.commit(&offset,&mut backend.context()).unwrap();
  let roots=HashMap::from([(Slot(2),root),(Slot(3),offset_root)]);
  let openings=HashMap::from([(Slot(2),data),(Slot(3),offset_data)]);
  let p=plan();let tables=p.compute(&[(Slot(2),&input),(Slot(3),&offset)],compute).unwrap();
  assert_eq!(tables[&Slot(0)],output);assert!(tables[&Slot(1)].iter().all(|v|*v==sum));
  let witness=Witness{tables:tables.iter().map(|(s,t)|(*s,t.as_slice())).collect(),openings};
  let mut proof=p.prove(&backend,&roots,witness,&output,drive).unwrap();
  plan().verify(&backend,&roots,&output,&proof,drive).unwrap();
  let mut wrong_output=output.clone();wrong_output[0]+=Scalar::new(1);
  assert!(plan().verify(&backend,&roots,&wrong_output,&proof,drive).is_err());
  let (wrong_root,_)=backend.commit(&offset,&mut backend.context()).unwrap();
  let mut wrong_roots=roots.clone();wrong_roots.insert(Slot(2),wrong_root);
  assert!(plan().verify(&backend,&wrong_roots,&output,&proof,drive).is_err());
  let saved=proof.items[2].take().unwrap();
  let original=saved.downcast_ref::<BroadcastSumProof>().unwrap();
  let mut bad=original.reduction.clone();bad.rounds[0].at_zero+=Scalar::new(1);
  proof.items[2]=Some(Rc::new(BroadcastSumProof{reduction:bad}));
  assert!(plan().verify(&backend,&roots,&output,&proof,drive).is_err());
  proof.items[2]=Some(saved);
  proof.items.pop();
  assert!(plan().verify(&backend,&roots,&output,&proof,drive).is_err());
 }
}

#[cfg(test)]
mod sub_relation_tests {
 use super::*;
 use zkie_core::pcs::whir::Parameters;

 fn drive<'a>(p:&Program<State<'a>,&'static str>,s:&mut State<'a>,phase:Phase)->Result<(),&'static str>{
  for &id in p.order(){p.run_node(id,phase,s).map_err(|_|"dispatch")?;}Ok(())
 }
 fn compute(p:&Program<ComputeState,&'static str>,s:&mut ComputeState,phase:Phase)->Result<(),&'static str>{
  for &id in p.order(){p.run_node(id,phase,s).map_err(|_|"dispatch")?;}Ok(())
 }
 fn plan(swap:bool)->Plan{
  Plan::new(vec![Box::new(Sub{out:Slot(0),left:if swap {Slot(2)} else {Slot(1)},right:if swap {Slot(1)} else {Slot(2)}}),
   Box::new(Terminal{slot:Slot(1)}),Box::new(Terminal{slot:Slot(2)})],Slot(0),vec![]).unwrap()
 }
 #[test]
 fn field_subtraction_binds_ordered_inputs_and_output_to_whir_terminals(){
  let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
  let left:Vec<_>=(0..256).map(Scalar::new).collect();
  // Includes negative integer differences, represented as field elements;
  // this is not a proof of signed interpretation or no modular wraparound.
  let right:Vec<_>=(0..256).map(|i|Scalar::new(255-i)).collect();
  let output:Vec<_>=left.iter().zip(&right).map(|(a,b)|*a-*b).collect();
  let (left_root,left_data)=backend.commit(&left,&mut backend.context()).unwrap();
  let (right_root,right_data)=backend.commit(&right,&mut backend.context()).unwrap();
  let roots=HashMap::from([(Slot(1),left_root),(Slot(2),right_root)]);
  let openings=HashMap::from([(Slot(1),left_data),(Slot(2),right_data)]);
  let p=plan(false);let tables=p.compute(&[(Slot(1),&left),(Slot(2),&right)],compute).unwrap();
  assert_eq!(tables[&Slot(0)],output);
  let witness=Witness{tables:tables.iter().map(|(s,t)|(*s,t.as_slice())).collect(),openings};
  let mut proof=p.prove(&backend,&roots,witness,&output,drive).unwrap();
  plan(false).verify(&backend,&roots,&output,&proof,drive).unwrap();
  let mut wrong_output=output.clone();wrong_output[0]+=Scalar::new(1);
  assert!(plan(false).verify(&backend,&roots,&wrong_output,&proof,drive).is_err());
  let mut wrong_roots=roots.clone();wrong_roots.insert(Slot(1),roots[&Slot(2)].clone());
  assert!(plan(false).verify(&backend,&wrong_roots,&output,&proof,drive).is_err());
  assert!(plan(true).verify(&backend,&roots,&output,&proof,drive).is_err());
  let saved=proof.items[0].take().unwrap();
  let &(a,b)=saved.downcast_ref::<(Scalar,Scalar)>().unwrap();
  proof.items[0]=Some(Rc::new((a+Scalar::new(1),b)));
  assert!(plan(false).verify(&backend,&roots,&output,&proof,drive).is_err());
  proof.items[0]=Some(saved);
  proof.items.pop();
  assert!(plan(false).verify(&backend,&roots,&output,&proof,drive).is_err());
 }
}
