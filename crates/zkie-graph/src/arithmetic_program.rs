//! Restricted, verifier-configured arithmetic graph. Slot/edge wiring is
//! structural; relations and every terminal are still checked separately.
use std::collections::HashMap;
use crate::{Claim,DataKind,Direction,Edge,EdgeKind,Graph,NodeId,NodeKind,Port,PortId};
use crate::data_node::{DataNode,DataProof,Precision};
use crate::executable::{ExecutableNode,Program,Slot};
use crate::mul_node::MulNode;
use zkie_core::{mul_reduction,sumcheck::Field,Transcript};
use zkie_core::pcs::whir::{Backend,Commitment,Context,GoldilocksSumcheckField as F,Opening,ProverData,Scalar};

/// These are concrete node configurations, not a proof-selected program.
/// The verifier constructs and holds its own identical graph.
#[derive(Clone,Debug)]
pub enum NodeSpec {
 Mul { weight:Slot, input:Slot, weight_root:usize, weight_left:bool },
 Terminal { slot:Slot, root:usize },
 Virtual { slot:Slot },
 Add { output:Slot, left:Slot, right:Slot },
}
impl NodeSpec {
 fn kind(&self)->NodeKind {match self {Self::Mul{..}|Self::Add{..}=>NodeKind::Op,_=>NodeKind::Data}}
 fn uses(&self,slot:Slot)->bool {
  match self {
   Self::Mul{weight,input,..}=>slot==*weight||slot==*input,
   Self::Terminal{slot:s,..}|Self::Virtual{slot:s}=>slot==*s,
   Self::Add{output,left,right}=>slot==*output||slot==*left||slot==*right,
  }
 }
}
/// Claim edges, in the verifier-owned execution order. Each edge's endpoints
/// name the same slot; malformed or disconnected edges fail program creation.
#[derive(Clone,Copy)] pub struct Wire {pub from:usize,pub to:usize,pub slot:Slot}
pub struct Plan { nodes:Vec<NodeSpec>, wires:Vec<Wire>, roots:Vec<Slot>, prefix:Option<&'static [u8]> }
impl Plan {
 pub fn new(nodes:Vec<NodeSpec>,wires:Vec<Wire>,roots:Vec<Slot>,prefix:Option<&'static [u8]>)->Result<Self,&'static str>{
  if nodes.is_empty() || roots.len()<2 {return Err("shape");}
  let mut seen=std::collections::HashSet::new();
  if roots.iter().any(|s|!seen.insert(*s)){return Err("duplicate roots");}
  for w in &wires {
   if w.from>=nodes.len()||w.to>=nodes.len()||w.from>=w.to||!nodes[w.from].uses(w.slot)||!nodes[w.to].uses(w.slot){return Err("wire");}
   let allowed=match (&nodes[w.from],&nodes[w.to]) {
    (NodeSpec::Mul{weight,input,..},NodeSpec::Terminal{slot,..})=>w.slot==*slot&&(w.slot==*weight||w.slot==*input),
    (NodeSpec::Mul{input,..},NodeSpec::Virtual{slot})=>w.slot==*input&&w.slot==*slot,
    (NodeSpec::Virtual{slot},NodeSpec::Add{output,..})=>w.slot==*slot&&w.slot==*output,
    (NodeSpec::Add{left,right,..},NodeSpec::Terminal{slot,..})=>w.slot==*slot&&(w.slot==*left||w.slot==*right),
    _=>false,
   };
   if !allowed{return Err("wire role");}
  }
  let mut mul_count=0;let mut terminals=vec![0usize;roots.len()];
  for (i,n) in nodes.iter().enumerate(){
   let connected=|slot:Slot| wires.iter().filter(|w|w.slot==slot&&(w.from==i||w.to==i)).count();
   match *n {
    NodeSpec::Mul{weight,input,weight_root,..}=>{
     mul_count+=1;
     if weight==input||weight_root!=0||roots.get(weight_root)!=Some(&weight)||connected(weight)!=1||connected(input)!=1{return Err("mul wiring");}
    }
    NodeSpec::Terminal{slot,root}=>{
     if roots.get(root)!=Some(&slot)||connected(slot)!=1{return Err("terminal wiring");}
     terminals[root]+=1;
    }
    NodeSpec::Virtual{slot}=>if connected(slot)!=2{return Err("virtual wiring");},
    NodeSpec::Add{output,left,right}=>{
     if output==left||output==right||left==right||connected(output)!=1||connected(left)!=1||connected(right)!=1{return Err("add wiring");}
    }
   }
  }
  if mul_count!=1||terminals.iter().any(|n|*n!=1){return Err("coverage");}
  let plan=Self{nodes,wires,roots,prefix};
  // Program validation checks both port slot agreement and edge kinds.
  let _=program(&plan)?;
  Ok(plan)
 }
}
pub struct Proof { reduction:mul_reduction::Proof<Scalar>, intermediate:Scalar, values:Vec<Scalar>, openings:Vec<Opening> }
fn eval(table:&[Scalar],point:&[Scalar])->Scalar {
 table.iter().enumerate().fold(Scalar::new(0),|sum,(i,v)|{
 let w=point.iter().enumerate().fold(Scalar::new(1),|w,(bit,r)|w*if (i>>bit)&1==1 {*r}else{Scalar::new(1)-*r});sum+*v*w})
}
fn point(t:&mut Context,output:&[Scalar],prefix:Option<&[u8]>)->Vec<Scalar>{
 if let Some(label)=prefix {t.append(label,b"");}
 t.append(b"fixed-mul-public-output-v1",&(output.len() as u64).to_le_bytes());
 for v in output {t.append(b"output-element",&F::encode(v));}
 (0..8).map(|_|t.challenge(b"output-point")).collect()
}
type C=Claim<Vec<Scalar>,Scalar>;
pub struct State<'a> {
 backend:&'a Backend,ctx:Context,output_point:Vec<Scalar>,output:&'a [Scalar],
 tables:HashMap<Slot,&'a [Scalar]>,roots:Vec<Commitment>,data:Vec<Option<ProverData>>, supplied:Option<&'a Proof>,
 reduction:Option<mul_reduction::Proof<Scalar>>,terminal:Option<mul_reduction::Terminal<Scalar>>,intermediate:Option<Scalar>,
 values:Vec<Option<Scalar>>,openings:Vec<Option<Opening>>,claims:HashMap<Slot,C>,authenticated:std::collections::HashSet<Slot>,
 pending_virtual:HashMap<Slot,C>, pending_add:Vec<(Slot,Slot,Slot)>,
 expected:Vec<NodeId>,position:usize,
}
impl State<'_> {
 fn advance(&mut self,id:NodeId)->Result<(),&'static str>{
  if self.expected.get(self.position)!=Some(&id){return Err("node order");}
  self.position+=1;Ok(())
 }
}
#[derive(Clone)] struct Base { id:NodeId, ports:Vec<(PortId,Slot)> }
struct MulProofNode { base:Base, weight:Slot, input:Slot, root:usize, weight_left:bool }
struct TerminalProofNode { base:Base, slot:Slot, root:usize }
struct VirtualProofNode { base:Base, slot:Slot }
struct AddProofNode { base:Base, output:Slot,left:Slot,right:Slot }


fn put_claim(s:&mut State<'_>,slot:Slot,claim:C)->Result<(),&'static str>{
 if let Some(old)=s.claims.get(&slot) {if old!=&claim{return Err("claim mismatch");}}
 else {s.claims.insert(slot,claim);}
 Ok(())
}
impl<'a> ExecutableNode<State<'a>> for MulProofNode {
 type Error=&'static str;
 fn kind(&self)->NodeKind {NodeKind::Op}
 fn claim_ports(&self)->Vec<(PortId,Slot)>{self.base.ports.clone()}
 fn compute(&self,_:&mut State<'a>)->Result<(),Self::Error>{Err("proof program")}
 fn prove(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  s.advance(self.base.id)?;
  let w=*s.tables.get(&self.weight).ok_or("weight witness")?;
  let x=*s.tables.get(&self.input).ok_or("input witness")?;
  let (left,right)=if self.weight_left {(w,x)} else {(x,w)};
  let (value,proof,end)=MulNode::prove::<F,Context>(left,right,&s.output_point,&mut s.ctx).map_err(|_|"reduce")?;
  if value!=eval(s.output,&s.output_point){return Err("output");}
  let (weight,mid)=if self.weight_left {(end.left,end.right)}else{(end.right,end.left)};
  put_claim(s,self.weight,Claim{point:end.claim.point.clone(),value:weight})?;
  put_claim(s,self.input,Claim{point:end.claim.point.clone(),value:mid})?;
  s.intermediate=Some(mid);s.terminal=Some(end.claim);s.reduction=Some(proof);Ok(())
 }
 fn verify(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  s.advance(self.base.id)?;
  let p=s.supplied.ok_or("proof")?;
  let end=MulNode::verify::<F,Context>(&s.output_point,&eval(s.output,&s.output_point),&p.reduction,&mut s.ctx).map_err(|_|"reduce")?;
  let weight=*p.values.get(self.root).ok_or("weight value")?;
  if end.claim!=end.weight*p.intermediate*weight{return Err("relation");}
  put_claim(s,self.weight,Claim{point:end.point.clone(),value:weight})?;
  put_claim(s,self.input,Claim{point:end.point.clone(),value:p.intermediate})?;
  s.intermediate=Some(p.intermediate);s.terminal=Some(end);Ok(())
 }
}
impl<'a> ExecutableNode<State<'a>> for TerminalProofNode {
 type Error=&'static str;
 fn kind(&self)->NodeKind {NodeKind::Data}
 fn claim_ports(&self)->Vec<(PortId,Slot)>{self.base.ports.clone()}
 fn compute(&self,_:&mut State<'a>)->Result<(),Self::Error>{Err("proof program")}
 fn prove(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  s.advance(self.base.id)?;
  let end=s.terminal.as_ref().ok_or("terminal")?;
  let table=*s.tables.get(&self.slot).ok_or("witness")?;
  let claim=Claim{point:end.point.clone(),value:eval(table,&end.point)};
  let node=DataNode::new(if self.root==0 {DataKind::Static}else{DataKind::Dynamic},Precision::new(1).ok_or("precision")?,Some(s.roots.get(self.root).ok_or("root")?.clone())).map_err(|_|"node")?;
  let DataProof::Opening(opening)=node.prove(s.backend,s.data.get_mut(self.root).ok_or("data")?.take(),&claim,&mut s.ctx).map_err(|_|"opening")? else{return Err("opening type")};
  if s.values[self.root].is_some(){return Err("duplicate terminal");}
  s.values[self.root]=Some(claim.value);s.openings[self.root]=Some(opening);
  put_claim(s,self.slot,claim)?;s.authenticated.insert(self.slot);Ok(())
 }
 fn verify(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  s.advance(self.base.id)?;
  let p=s.supplied.ok_or("proof")?;let end=s.terminal.as_ref().ok_or("terminal")?;
  let value=*p.values.get(self.root).ok_or("value")?;
  let claim=Claim{point:end.point.clone(),value};
  let node=DataNode::new(if self.root==0 {DataKind::Static}else{DataKind::Dynamic},Precision::new(1).ok_or("precision")?,Some(s.roots.get(self.root).ok_or("root")?.clone())).map_err(|_|"node")?;
  node.verify_committed(s.backend,&claim,p.openings.get(self.root).ok_or("opening")?,&mut s.ctx).map_err(|_|"opening")?;
  if s.values[self.root].replace(value).is_some(){return Err("duplicate terminal");}
  put_claim(s,self.slot,claim)?;s.authenticated.insert(self.slot);Ok(())
 }
}
impl<'a> ExecutableNode<State<'a>> for VirtualProofNode {
 type Error=&'static str;
 fn kind(&self)->NodeKind {NodeKind::Data}
 fn claim_ports(&self)->Vec<(PortId,Slot)>{self.base.ports.clone()}
 fn compute(&self,_:&mut State<'a>)->Result<(),Self::Error>{Err("proof program")}
 fn prove(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  s.advance(self.base.id)?;
  let claim=s.claims.get(&self.slot).ok_or("missing source claim")?.clone();
  let node=DataNode::<Commitment>::new(DataKind::Virtual,Precision::new(1).ok_or("precision")?,None).map_err(|_|"node")?;
  if !matches!(node.prove(s.backend,None,&claim,&mut s.ctx).map_err(|_|"virtual")?,DataProof::Virtual){return Err("virtual type");}
  if s.pending_virtual.insert(self.slot,claim).is_some(){return Err("duplicate virtual");} Ok(())
 }
 fn verify(&self,s:&mut State<'a>)->Result<(),Self::Error>{
  s.advance(self.base.id)?;
  let claim=s.claims.get(&self.slot).ok_or("missing source claim")?.clone();
  if s.pending_virtual.insert(self.slot,claim).is_some(){return Err("duplicate virtual");} Ok(())
 }
}
impl<'a> ExecutableNode<State<'a>> for AddProofNode {
 type Error=&'static str;
 fn kind(&self)->NodeKind {NodeKind::Op}
 fn claim_ports(&self)->Vec<(PortId,Slot)>{self.base.ports.clone()}
 fn compute(&self,_:&mut State<'a>)->Result<(),Self::Error>{Err("proof program")}
 fn prove(&self,s:&mut State<'a>)->Result<(),Self::Error>{s.advance(self.base.id)?;self.register(s)}
 fn verify(&self,s:&mut State<'a>)->Result<(),Self::Error>{s.advance(self.base.id)?;self.register(s)}
}
impl AddProofNode {
 fn register(&self,s:&mut State<'_>)->Result<(),&'static str>{
  if !s.pending_virtual.contains_key(&self.output){return Err("missing virtual");}
  s.pending_add.push((self.output,self.left,self.right));Ok(())
 }
}


fn program<'a>(plan:&Plan)->Result<Program<State<'a>,&'static str>,&'static str>{
 let mut g=Graph::default();
 let ids:Vec<_>=plan.nodes.iter().map(|n|g.add_node(n.kind())).collect();
 let mut ports=vec![Vec::new();ids.len()];
 for wire in &plan.wires {
  let from=g.add_port(Port{node:ids[wire.from],kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
  let to=g.add_port(Port{node:ids[wire.to],kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
  g.add_edge(Edge{from,to,kind:EdgeKind::Claim}).map_err(|_|"edge")?;
  ports[wire.from].push((from,wire.slot));ports[wire.to].push((to,wire.slot));
 }
 let mut entries:Vec<(NodeId,Box<dyn ExecutableNode<State<'a>,Error=&'static str>>)>=Vec::new();
 for (i,spec) in plan.nodes.iter().enumerate(){
  let base=Base{id:ids[i],ports:ports[i].clone()};
  let node:Box<dyn ExecutableNode<State<'a>,Error=&'static str>>=match *spec {
   NodeSpec::Mul{weight,input,weight_root,weight_left}=>Box::new(MulProofNode{base,weight,input,root:weight_root,weight_left}),
   NodeSpec::Terminal{slot,root}=>Box::new(TerminalProofNode{base,slot,root}),
   NodeSpec::Virtual{slot}=>Box::new(VirtualProofNode{base,slot}),
   NodeSpec::Add{output,left,right}=>Box::new(AddProofNode{base,output,left,right}),
  };
  entries.push((ids[i],node));
 }
 Program::new(g,ids,entries).map_err(|_|"program")
}
fn finish(s:&mut State<'_>,input:Slot,weight:Slot)->Result<(),&'static str>{
 if s.position!=s.expected.len()||s.values.iter().any(Option::is_none){return Err("incomplete traversal");}
 for &(output,left,right) in &s.pending_add {
  if !s.authenticated.contains(&left)||!s.authenticated.contains(&right){return Err("unauthenticated add");}
  let downstream=s.pending_virtual.get(&output).ok_or("missing virtual")?;
  let a=s.claims.get(&left).ok_or("missing left")?;let b=s.claims.get(&right).ok_or("missing right")?;
  crate::add_node::AddNode::verify::<F>(downstream,a,b).map_err(|_|"add relation")?;
  let original=s.claims.get(&output).ok_or("missing source")?;
  let node=DataNode::<Commitment>::new(DataKind::Virtual,Precision::new(1).ok_or("precision")?,None).map_err(|_|"virtual")?;
  node.verify(s.backend,downstream,&DataProof::Virtual,Some(original),&mut s.ctx).map_err(|_|"virtual claim")?;
  s.authenticated.insert(output);
 }
 if !s.authenticated.contains(&input)||!s.authenticated.contains(&weight){return Err("unauthenticated mul");}
 if s.pending_add.len()!=s.pending_virtual.len(){return Err("unclosed virtual");}
 Ok(())
}
fn mul_config(plan:&Plan)->Result<(Slot,Slot,usize),&'static str>{
 let mut found=None;
 for n in &plan.nodes {
  if let NodeSpec::Mul{weight,input,weight_root,..}=*n {
   if found.replace((weight,input,weight_root)).is_some(){return Err("multiple mul");}
  }
 }
 found.ok_or("missing mul")
}
fn state<'a>(backend:&'a Backend,ctx:Context,output_point:Vec<Scalar>,output:&'a [Scalar],roots:Vec<Commitment>,expected:Vec<NodeId>)->State<'a>{
 let n=roots.len();
 State{backend,ctx,output_point,output,tables:HashMap::new(),roots,data:vec![],supplied:None,reduction:None,terminal:None,intermediate:None,
 values:vec![None;n],openings:(0..n).map(|_|None).collect(),claims:HashMap::new(),authenticated:Default::default(),
 pending_virtual:HashMap::new(),pending_add:vec![],expected,position:0}
}
/// Only a verifier-owned reviewed plan may be used. All nodes must execute
/// once, in its fixed order, and every root and virtual claim must close.
pub fn prove<'a>(backend:&'a Backend,plan:&Plan,weights:&'a [Scalar],weight_root:&Commitment,weight_data:&ProverData,
 inputs:&[&'a [Scalar]],intermediate:&'a [Scalar],output:&'a [Scalar],
 drive:impl FnOnce(&Program<State<'a>,&'static str>,&mut State<'a>)->Result<(),&'static str>)->Result<Proof,&'static str>{
 let (weight_slot,input_slot,root)=mul_config(plan)?;
 if root!=0||inputs.len()+1!=plan.roots.len()||weights.len()!=256||intermediate.len()!=256||output.len()!=256||inputs.iter().any(|x|x.len()!=256){return Err("shape");}
 let mut ctx=backend.context();backend.bind_commitment(weight_root,&mut ctx).map_err(|_|"bind")?;
 let mut roots=vec![weight_root.clone()];let mut data=vec![Some(weight_data.clone())];
 for input in inputs {let (r,d)=backend.commit(input,&mut ctx).map_err(|_|"commit")?;roots.push(r);data.push(Some(d));}
 let outpoint=point(&mut ctx,output,plan.prefix);let p=program(plan)?;
 let mut s=state(backend,ctx,outpoint,output,roots,p.order().to_vec());s.data=data;
 s.tables.insert(weight_slot,weights);
 for (slot,table) in plan.roots.iter().skip(1).zip(inputs.iter()){s.tables.insert(*slot,*table);}
 if let Some(existing)=s.tables.insert(input_slot,intermediate){if existing!=intermediate{return Err("witness mismatch");}}
 drive(&p,&mut s)?;finish(&mut s,input_slot,weight_slot)?;
 Ok(Proof{reduction:s.reduction.ok_or("proof")?,intermediate:s.intermediate.ok_or("mid")?,
  values:s.values.into_iter().collect::<Option<Vec<_>>>().ok_or("values")?,
  openings:s.openings.into_iter().collect::<Option<Vec<_>>>().ok_or("openings")?})
}
pub fn verify<'a>(backend:&'a Backend,plan:&Plan,weight_root:&Commitment,input_roots:&[&Commitment],output:&'a [Scalar],proof:&'a Proof,
 drive:impl FnOnce(&Program<State<'a>,&'static str>,&mut State<'a>)->Result<(),&'static str>)->Result<(),&'static str>{
 let (weight_slot,input_slot,root)=mul_config(plan)?;
 if root!=0||input_roots.len()+1!=plan.roots.len()||output.len()!=256||proof.values.len()!=plan.roots.len()||proof.openings.len()!=plan.roots.len(){return Err("shape");}
 let mut roots=vec![weight_root.clone()];roots.extend(input_roots.iter().map(|r|(*r).clone()));
 let mut ctx=backend.context();for r in &roots {backend.bind_commitment(r,&mut ctx).map_err(|_|"bind")?;}
 let outpoint=point(&mut ctx,output,plan.prefix);let p=program(plan)?;
 let mut s=state(backend,ctx,outpoint,output,roots,p.order().to_vec());s.supplied=Some(proof);
 drive(&p,&mut s)?;finish(&mut s,input_slot,weight_slot)
}


#[derive(Clone)]
pub enum ComputeSpec { Data{slot:Slot}, Add{left:Slot,right:Slot,output:Slot}, Mul{left:Slot,right:Slot,output:Slot} }
impl ComputeSpec {
 fn kind(&self)->NodeKind{match self {Self::Data{..}=>NodeKind::Data,_=>NodeKind::Op}}
 fn uses(&self,s:Slot)->bool{match *self {Self::Data{slot}=>slot==s,Self::Add{left,right,output}|Self::Mul{left,right,output}=>s==left||s==right||s==output}}
}
pub struct ComputePlan{nodes:Vec<ComputeSpec>,wires:Vec<Wire>}
impl ComputePlan {
 pub fn new(nodes:Vec<ComputeSpec>,wires:Vec<Wire>)->Result<Self,&'static str>{
  let mut data_slots=std::collections::HashSet::new();
  for node in &nodes {
   if let ComputeSpec::Data{slot}=node {
    if !data_slots.insert(*slot){return Err("duplicate data slot");}
   }
  }
  let mut seen=std::collections::HashSet::new();
  for w in &wires {
   if w.from>=nodes.len()||w.to>=nodes.len()||w.from>=w.to
      ||!nodes[w.from].uses(w.slot)||!nodes[w.to].uses(w.slot)
      ||!seen.insert((w.from,w.to,w.slot)){return Err("wire");}
   // Data carries a value into an operator input; an operator can only
   // produce its output into Data. Mere shared slot names are insufficient.
   let allowed=match (&nodes[w.from],&nodes[w.to]) {
    (ComputeSpec::Data{slot},ComputeSpec::Add{left,right,..}|ComputeSpec::Mul{left,right,..})=>
      *slot==w.slot&&(w.slot==*left||w.slot==*right),
    (ComputeSpec::Add{output,..}|ComputeSpec::Mul{output,..},ComputeSpec::Data{slot})=>
      *output==w.slot&&*slot==w.slot,
    _=>false,
   };
   if !allowed{return Err("wire role");}
  }
  for (i,node) in nodes.iter().enumerate(){
   match *node {
    ComputeSpec::Data{slot}=>{
     let incoming=wires.iter().filter(|w|w.to==i&&w.slot==slot).count();
     let outgoing=wires.iter().filter(|w|w.from==i&&w.slot==slot).count();
     if incoming>1||incoming+outgoing==0{return Err("data coverage");}
    }
    ComputeSpec::Add{left,right,output}|ComputeSpec::Mul{left,right,output}=>{
     if left==right||left==output||right==output{return Err("ambiguous slots");}
     let incoming=|slot:Slot|wires.iter().filter(|w|w.to==i&&w.slot==slot).count();
     let outgoing=|slot:Slot|wires.iter().filter(|w|w.from==i&&w.slot==slot).count();
     if incoming(left)!=1||incoming(right)!=1||outgoing(output)!=1{return Err("op coverage");}
    }
   }
  }
  let plan=Self{nodes,wires};let _=compute_program(&plan)?;Ok(plan)
 }
}
pub struct ComputeState { tables:HashMap<Slot,Vec<Scalar>>, expected:Vec<NodeId>, position:usize, failed:bool }
impl ComputeState {
 fn advance(&mut self,id:NodeId)->Result<(),&'static str>{
  if self.failed{return Err("compute already failed");}
  if self.expected.get(self.position)!=Some(&id){return Err("compute node order");}
  self.position+=1;Ok(())
 }
}
struct ComputeData {id:NodeId,ports:Vec<(PortId,Slot)>}
struct ComputeAdd {id:NodeId,ports:Vec<(PortId,Slot)>,left:Slot,right:Slot,output:Slot}
struct ComputeMul {id:NodeId,ports:Vec<(PortId,Slot)>,left:Slot,right:Slot,output:Slot}
macro_rules! compute_only {
 ($typ:ty,$kind:expr,$body:expr) => {
  impl ExecutableNode<ComputeState> for $typ {
   type Error=&'static str;
   fn kind(&self)->NodeKind{$kind}
   fn claim_ports(&self)->Vec<(PortId,Slot)>{self.ports.clone()}
   fn compute(&self,s:&mut ComputeState)->Result<(),Self::Error>{
    let result=s.advance(self.id).and_then(|()|($body)(self,s));
    if result.is_err(){s.failed=true;} result
   }
   fn prove(&self,_:&mut ComputeState)->Result<(),Self::Error>{Err("compute only")}
   fn verify(&self,_:&mut ComputeState)->Result<(),Self::Error>{Err("compute only")}
  }
 }
}
compute_only!(ComputeData,NodeKind::Data,|_:&ComputeData,_:&mut ComputeState|Ok(()));
compute_only!(ComputeAdd,NodeKind::Op,|n:&ComputeAdd,s:&mut ComputeState|{
 let a=s.tables.get(&n.left).ok_or("left")?;let b=s.tables.get(&n.right).ok_or("right")?;
 let out=crate::add_node::AddNode::compute::<F>(a,b).map_err(|_|"add")?;
 if s.tables.contains_key(&n.output){return Err("overwrite");}
 s.tables.insert(n.output,out);Ok(())
});
compute_only!(ComputeMul,NodeKind::Op,|n:&ComputeMul,s:&mut ComputeState|{
 let a=s.tables.get(&n.left).ok_or("left")?;let b=s.tables.get(&n.right).ok_or("right")?;
 let out=MulNode::compute::<F>(a,b).map_err(|_|"mul")?;
 if s.tables.contains_key(&n.output){return Err("overwrite");}
 s.tables.insert(n.output,out);Ok(())
});
fn compute_program(plan:&ComputePlan)->Result<Program<ComputeState,&'static str>,&'static str>{
 let mut g=Graph::default();let ids:Vec<_>=plan.nodes.iter().map(|n|g.add_node(n.kind())).collect();let mut ports=vec![Vec::new();ids.len()];
 for w in &plan.wires {
  let from=g.add_port(Port{node:ids[w.from],kind:EdgeKind::Claim,direction:Direction::Output}).map_err(|_|"port")?;
  let to=g.add_port(Port{node:ids[w.to],kind:EdgeKind::Claim,direction:Direction::Input}).map_err(|_|"port")?;
  g.add_edge(Edge{from,to,kind:EdgeKind::Claim}).map_err(|_|"edge")?;ports[w.from].push((from,w.slot));ports[w.to].push((to,w.slot));
 }
 let mut entries:Vec<(NodeId,Box<dyn ExecutableNode<ComputeState,Error=&'static str>>)>=Vec::new();
 for (i,spec) in plan.nodes.iter().enumerate(){
  let ports=ports[i].clone();
  let node:Box<dyn ExecutableNode<ComputeState,Error=&'static str>>=match *spec {
   ComputeSpec::Data{..}=>Box::new(ComputeData{id:ids[i],ports}),
   ComputeSpec::Add{left,right,output}=>Box::new(ComputeAdd{id:ids[i],ports,left,right,output}),
   ComputeSpec::Mul{left,right,output}=>Box::new(ComputeMul{id:ids[i],ports,left,right,output}),
  };
  entries.push((ids[i],node));
 }
 Program::new(g,ids,entries).map_err(|_|"compute program")
}
pub fn compute(plan:&ComputePlan,inputs:&[(Slot,&[Scalar])],output:Slot,intermediate:Option<Slot>,
 drive:impl FnOnce(&Program<ComputeState,&'static str>,&mut ComputeState)->Result<(),&'static str>)->Result<(Vec<Scalar>,Option<Vec<Scalar>>),&'static str>{
 let p=compute_program(plan)?;
 let mut state=ComputeState{tables:HashMap::new(),expected:p.order().to_vec(),position:0,failed:false};
 for (slot,table) in inputs {if table.len()!=256||state.tables.insert(*slot,table.to_vec()).is_some(){return Err("input");}}
 drive(&p,&mut state)?;
 if state.failed{return Err("compute node failed");}
 if state.position!=state.expected.len(){return Err("incomplete compute traversal");}
 let mid=match intermediate {Some(slot)=>Some(state.tables.remove(&slot).ok_or("intermediate")?),None=>None};
 Ok((state.tables.remove(&output).ok_or("output")?,mid))
}


#[cfg(test)]
mod tests {
 use super::*;
 use crate::executable::Phase;
 use zkie_core::pcs::whir::Parameters;
 fn run<'a>(p:&Program<State<'a>,&'static str>,s:&mut State<'a>,phase:Phase)->Result<(),&'static str>{
  for id in p.order(){p.run_node(*id,phase,s).map_err(|_|"node")?;}Ok(())
 }
 fn configured(w:Slot,a:Slot,b:Slot,mid:Slot)->Result<Plan,&'static str>{
  Plan::new(vec![NodeSpec::Mul{weight:w,input:mid,weight_root:0,weight_left:false},NodeSpec::Terminal{slot:w,root:0},
   NodeSpec::Virtual{slot:mid},NodeSpec::Add{output:mid,left:a,right:b},NodeSpec::Terminal{slot:a,root:1},NodeSpec::Terminal{slot:b,root:2}],
   vec![Wire{from:0,to:1,slot:w},Wire{from:0,to:2,slot:mid},Wire{from:2,to:3,slot:mid},
        Wire{from:3,to:4,slot:a},Wire{from:3,to:5,slot:b}],vec![w,a,b],Some(b"zkie-add-mul-model-v1"))
 }
 #[test]
 fn real_nodes_reuse_different_slots_and_virtual_must_close(){
  let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
  let w:Vec<_>=(0..256).map(|i|Scalar::new(i as u64+2)).collect();
  let a:Vec<_>=(0..256).map(|i|Scalar::new(i as u64+3)).collect();
  let b:Vec<_>=(0..256).map(|i|Scalar::new(i as u64+7)).collect();
  let mid:Vec<_>=a.iter().zip(&b).map(|(x,y)|*x+*y).collect();
  let out:Vec<_>=mid.iter().zip(&w).map(|(x,y)|*x**y).collect();
  let (wr,wd)=backend.commit(&w,&mut backend.context()).unwrap();
  let (ar,_)=backend.commit(&a,&mut backend.context()).unwrap();
  let (br,_)=backend.commit(&b,&mut backend.context()).unwrap();
  for slots in [[Slot(0),Slot(1),Slot(2),Slot(3)],[Slot(91),Slot(27),Slot(36),Slot(14)]]{
   let [ws,as_,bs,ms]=slots;let plan=configured(ws,as_,bs,ms).unwrap();
   let mut proof=prove(&backend,&plan,&w,&wr,&wd,&[&a,&b],&mid,&out,|p,s|run(p,s,Phase::Prove)).unwrap();
   let check=|alter:u8|verify(&backend,&plan,&wr,&[&ar,&br],&out,&proof,|p,s|{
    for (i,id) in p.order().iter().enumerate() {
     if alter==4&&i==2 {continue;}
     p.run_node(*id,Phase::Verify,s).map_err(|_|"node")?;
     if i==2 {
      if alter==1 {s.pending_virtual.get_mut(&ms).unwrap().value+=Scalar::new(1);}
      if alter==2 {s.pending_virtual.get_mut(&ms).unwrap().point[0]+=Scalar::new(1);}
      if alter==3 {s.pending_virtual.remove(&ms);}
     }
    }
    assert_eq!(s.authenticated.len(),3);Ok(())
   });
   assert!(check(0).is_ok());
   for alter in 1..=4 {assert!(check(alter).is_err());}
   drop(check);
   proof.intermediate+=Scalar::new(1);
   assert!(verify(&backend,&plan,&wr,&[&ar,&br],&out,&proof,|p,s|run(p,s,Phase::Verify)).is_err());
   proof.intermediate-=Scalar::new(1);
   proof.values[1]+=Scalar::new(1);
   assert!(verify(&backend,&plan,&wr,&[&ar,&br],&out,&proof,|p,s|run(p,s,Phase::Verify)).is_err());
  }
 }
 #[test]
 fn verifier_plan_rejects_wrong_slot_and_missing_edge(){
  let (w,a,b,m)=(Slot(0),Slot(1),Slot(2),Slot(3));
  let nodes=vec![NodeSpec::Mul{weight:w,input:m,weight_root:0,weight_left:false},NodeSpec::Terminal{slot:w,root:0},
   NodeSpec::Virtual{slot:m},NodeSpec::Add{output:m,left:a,right:b},NodeSpec::Terminal{slot:a,root:1},NodeSpec::Terminal{slot:b,root:2}];
  let mut wires=vec![Wire{from:0,to:1,slot:w},Wire{from:0,to:2,slot:m},Wire{from:2,to:3,slot:m},
   Wire{from:3,to:4,slot:a},Wire{from:3,to:5,slot:b}];
  assert!(Plan::new(nodes.clone(),wires.clone(),vec![w,a,b],None).is_ok());
  wires[3].slot=b;
  assert!(Plan::new(nodes.clone(),wires.clone(),vec![w,a,b],None).is_err());
  wires.pop();
  assert!(Plan::new(nodes,wires,vec![w,a,b],None).is_err());
 }
}


#[cfg(test)]
mod compute_wiring_tests {
 use super::*;
 fn chain(add:bool)->(Vec<ComputeSpec>,Vec<Wire>){
  let (a,b,out)=(Slot(10),Slot(20),Slot(30));
  let op=if add {ComputeSpec::Add{left:a,right:b,output:out}} else {ComputeSpec::Mul{left:a,right:b,output:out}};
  (vec![ComputeSpec::Data{slot:a},ComputeSpec::Data{slot:b},op,ComputeSpec::Data{slot:out}],
   vec![Wire{from:0,to:2,slot:a},Wire{from:1,to:2,slot:b},Wire{from:2,to:3,slot:out}])
 }
 #[test]
 fn compute_requires_all_operator_ports_and_correct_edges(){
  for add in [false,true] {
   let (nodes,wires)=chain(add);
   assert!(ComputePlan::new(nodes.clone(),wires.clone()).is_ok());
   for missing in 0..3 {
    let mut bad=wires.clone();bad.remove(missing);
    assert!(ComputePlan::new(nodes.clone(),bad).is_err());
   }
   let mut duplicate=wires.clone();duplicate.push(wires[0]);
   assert!(ComputePlan::new(nodes.clone(),duplicate).is_err());
   let mut reversed=wires.clone();reversed[0]=Wire{from:2,to:0,slot:Slot(10)};
   assert!(ComputePlan::new(nodes.clone(),reversed).is_err());
   let mut wrong_slot=wires.clone();wrong_slot[2].slot=Slot(10);
   assert!(ComputePlan::new(nodes,wrong_slot).is_err());
  }
 }
 #[test]
 fn compute_rejects_disconnected_data_and_ambiguous_ports(){
  let (mut nodes,wires)=chain(true);
  nodes.push(ComputeSpec::Data{slot:Slot(99)});
  assert!(ComputePlan::new(nodes,wires).is_err());
  let nodes=vec![ComputeSpec::Data{slot:Slot(10)},ComputeSpec::Add{left:Slot(10),right:Slot(10),output:Slot(30)},
   ComputeSpec::Data{slot:Slot(30)}];
  let wires=vec![Wire{from:0,to:1,slot:Slot(10)},Wire{from:1,to:2,slot:Slot(30)}];
  assert!(ComputePlan::new(nodes,wires).is_err());
 }
 #[test]
 fn compute_rejects_duplicate_data_slot_and_incomplete_or_reordered_execution(){
  let duplicated=vec![ComputeSpec::Data{slot:Slot(7)},ComputeSpec::Data{slot:Slot(7)}];
  assert!(ComputePlan::new(duplicated,vec![]).is_err());
  let (nodes,wires)=chain(false);let plan=ComputePlan::new(nodes,wires).unwrap();
  let a=vec![Scalar::new(3);256];let b=vec![Scalar::new(5);256];
  let inputs=[(Slot(10),a.as_slice()),(Slot(20),b.as_slice())];
  let complete=compute(&plan,&inputs,Slot(30),None,|p,s|{
   for id in p.order(){p.run_node(*id,crate::executable::Phase::Compute,s).map_err(|_|"node")?;}
   Ok(())
  });
  assert_eq!(complete.unwrap().0,vec![Scalar::new(15);256]);
  let skipped=compute(&plan,&inputs,Slot(30),None,|p,s|{
   for id in &p.order()[..p.order().len()-1]{p.run_node(*id,crate::executable::Phase::Compute,s).map_err(|_|"node")?;}
   Ok(())
  });
  assert!(skipped.is_err());
  let reordered=compute(&plan,&inputs,Slot(30),None,|p,s|{
   p.run_node(p.order()[1],crate::executable::Phase::Compute,s).map_err(|_|"node")
  });
  assert!(reordered.is_err());
 }

 #[test]
 fn compute_remembers_swallowed_node_errors_and_does_not_overwrite(){
  let (nodes,wires)=chain(false);let plan=ComputePlan::new(nodes,wires).unwrap();
  let a=vec![Scalar::new(3);256];let b=vec![Scalar::new(5);256];
  let existing=vec![Scalar::new(77);256];
  let inputs=[(Slot(10),a.as_slice()),(Slot(20),b.as_slice()),(Slot(30),existing.as_slice())];
  let result=compute(&plan,&inputs,Slot(30),None,|p,s|{
   for id in &p.order()[..2]{p.run_node(*id,crate::executable::Phase::Compute,s).map_err(|_|"node")?;}
   assert!(p.run_node(p.order()[2],crate::executable::Phase::Compute,s).is_err());
   assert_eq!(s.tables.get(&Slot(30)),Some(&existing));
   assert!(p.run_node(p.order()[3],crate::executable::Phase::Compute,s).is_err());
   Ok(())
  });
  assert!(result.is_err());
  let clean_inputs=[(Slot(10),a.as_slice()),(Slot(20),b.as_slice())];
  let reordered=compute(&plan,&clean_inputs,Slot(30),None,|p,s|{
   assert!(p.run_node(p.order()[1],crate::executable::Phase::Compute,s).is_err());
   for id in p.order(){let _=p.run_node(*id,crate::executable::Phase::Compute,s);}
   Ok(())
  });
  assert!(reordered.is_err());
 }

}
