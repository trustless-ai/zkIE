//! Fixed test graph, with verifier-owned public output and input commitments.
//! Not a general graph protocol or a private-output Model proof.
use p3_field::PrimeField64;
use std::collections::HashMap;
use zkie_core::{mul_reduction, OpeningVerifier, Transcript};
use zkie_engine::verifier::AllActivePlan;
use zkie_graph::{Claim, Direction, Edge, EdgeKind, Graph, NodeId, NodeKind, Port};
use zkie_core::pcs::whir::{Backend, Commitment, Context, GoldilocksSumcheckField as F, Opening, Parameters, Scalar};

type C = Claim<Vec<Scalar>, Scalar>;
struct Statement<'a> { roots: [&'a Commitment; 2], output: &'a [Scalar] }
enum NodeProof<'a> { Mul(&'a mul_reduction::Proof<Scalar>), Input(&'a Opening), Output }

fn bind_and_sample(ctx: &mut Context, output: &[Scalar]) -> Vec<Scalar> {
    ctx.append(b"fixed-mul-public-output-v1", &(output.len() as u64).to_le_bytes());
    for value in output { ctx.append(b"output-element", &value.as_canonical_u64().to_le_bytes()); }
    (0..8).map(|_| ctx.challenge(b"output-point")).collect()
}
fn eval(table: &[Scalar], point: &[Scalar]) -> Scalar {
    table.iter().enumerate().fold(Scalar::new(0), |sum, (index, value)| {
        let weight = point.iter().enumerate().fold(Scalar::new(1), |w, (bit, r)| {
            w * if (index >> bit) & 1 == 1 { *r } else { Scalar::new(1) - *r }
        });
        sum + *value * weight
    })
}
fn verify<'a>(backend: &Backend, s: &Statement<'a>, proof: &'a mul_reduction::Proof<Scalar>,
              openings: [&'a Opening; 2], input_claims: [C; 2], output_claim: C) -> bool {
    if s.output.len() != 256 { return false; }
    let mut graph=Graph::default();
    let op=graph.add_node(NodeKind::Op);
    let nodes=[graph.add_node(NodeKind::Data),graph.add_node(NodeKind::Data),graph.add_node(NodeKind::Data)];
    let mut edges=Vec::new();
    for node in nodes {
        let from=graph.add_port(Port{node:op,kind:EdgeKind::Claim,direction:Direction::Output}).unwrap();
        let to=graph.add_port(Port{node,kind:EdgeKind::Claim,direction:Direction::Input}).unwrap();
        let edge=Edge{from,to,kind:EdgeKind::Claim}; graph.add_edge(edge).unwrap(); edges.push(edge);
    }
    let plan=AllActivePlan::new(&graph,vec![op,nodes[0],nodes[1],nodes[2]]).unwrap();
    let mut ctx=backend.context();
    for root in s.roots { if backend.bind_commitment(root,&mut ctx).is_err() {return false;} }
    let output_point=bind_and_sample(&mut ctx,s.output);
    let proofs=vec![(op,NodeProof::Mul(proof)),(nodes[0],NodeProof::Input(openings[0])),
        (nodes[1],NodeProof::Input(openings[1])),(nodes[2],NodeProof::Output)];
    let claims=vec![(edges[0],input_claims[0].clone()),(edges[1],input_claims[1].clone()),(edges[2],output_claim)];
    plan.verify(s,proofs,claims,&mut ctx,
        |node:NodeId, _kind:NodeKind, expected:&Statement<'_>, proof:&NodeProof<'_>, claims:&HashMap<Edge,C>, ctx:&mut Context| -> Result<(),()> {
            let a=claims.get(&edges[0]).ok_or(())?; let b=claims.get(&edges[1]).ok_or(())?; let out=claims.get(&edges[2]).ok_or(())?;
            if node==op {
                let NodeProof::Mul(proof)=proof else {return Err(());};
                if out.point!=output_point || out.value!=eval(expected.output,&output_point) {return Err(());}
                let end=mul_reduction::verify::<F,_>(&out.point,&out.value,proof,ctx).map_err(|_|())?;
                if a.point!=end.point || b.point!=end.point || end.claim!=end.weight*a.value*b.value {return Err(());}
                Ok(())
            } else if node==nodes[0] || node==nodes[1] {
                let NodeProof::Input(opening)=proof else {return Err(());};
                let i=usize::from(node==nodes[1]); let c=if i==0 {a} else {b};
                backend.verify_opening(expected.roots[i],&c.point,&c.value,opening,ctx).map_err(|_|())
            } else if node==nodes[2] {
                if !matches!(proof,NodeProof::Output) || out.point!=output_point || out.value!=eval(expected.output,&out.point) {return Err(());}
                Ok(())
            } else {Err(())}
        }).is_ok()
}

#[test]
fn fixed_multiplication_graph_verifies_real_openings_and_public_output() {
    let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
    let a:Vec<_>=(0..256).map(|i|Scalar::new((i*3+2) as u64)).collect();
    let b:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7) as u64)).collect();
    let output:Vec<_>=a.iter().zip(&b).map(|(x,y)|*x**y).collect();
    let mut ctx=backend.context(); let (ra,da)=backend.commit(&a,&mut ctx).unwrap(); let (rb,db)=backend.commit(&b,&mut ctx).unwrap();
    let point=bind_and_sample(&mut ctx,&output);
    let (value,proof,end)=mul_reduction::prove::<F,_>(&a,&b,&point,&mut ctx).unwrap();
    assert_eq!(value,eval(&output,&point));
    let (oa,va)=backend.open(da,&end.claim.point,&mut ctx).unwrap(); let (ob,vb)=backend.open(db,&end.claim.point,&mut ctx).unwrap();
    let inputs=[Claim{point:end.claim.point.clone(),value:va},Claim{point:end.claim.point.clone(),value:vb}];
    let out=Claim{point,value}; let statement=Statement{roots:[&ra,&rb],output:&output};
    assert!(verify(&backend,&statement,&proof,[&oa,&ob],inputs.clone(),out.clone()));
    let mut wrong=inputs.clone(); wrong[1].value+=Scalar::new(1);
    assert!(!verify(&backend,&statement,&proof,[&oa,&ob],wrong,out.clone()));
    let mut wrong=out.clone(); wrong.value+=Scalar::new(1);
    assert!(!verify(&backend,&statement,&proof,[&oa,&ob],inputs.clone(),wrong));
    let mut other=output.clone(); other[1]+=Scalar::new(1);
    let wrong_statement=Statement{roots:[&ra,&rb],output:&other};
    assert!(!verify(&backend,&wrong_statement,&proof,[&oa,&ob],inputs.clone(),out.clone()));
    let wrong_roots=Statement{roots:[&rb,&ra],output:&output};
    assert!(!verify(&backend,&wrong_roots,&proof,[&oa,&ob],inputs.clone(),out.clone()));
    let mut wrong_proof=proof.clone(); wrong_proof.rounds[1].values[2]+=Scalar::new(1);
    assert!(!verify(&backend,&statement,&wrong_proof,[&oa,&ob],inputs,out));
}

// This field-valued test model exercises the common Model API; it does not
// establish a float-to-field conversion or a general commitment publication.
struct MulModel {
    backend: Backend,
    weights: Vec<Scalar>,
    graph: Graph,
    input_node: NodeId,
    native_calls: std::cell::Cell<usize>,
}
struct ModelCommitments { weight_root: Commitment, weight_data: zkie_core::pcs::whir::ProverData }
struct ModelStatement { input_root: Commitment, output: Vec<Scalar> }
struct ModelProof {
    reduction: mul_reduction::Proof<Scalar>,
    openings: [Opening; 2],
    inputs: [C; 2],
    output: C,
}
impl MulModel {
    fn native(&self, input: &[Scalar]) -> Result<zkie_engine::execution::NativeExecution<Vec<Scalar>, Vec<Scalar>>, &'static str> {
        if input.len() != self.weights.len() { return Err("input shape"); }
        self.native_calls.set(self.native_calls.get()+1);
        Ok(zkie_engine::execution::NativeExecution {
            output: self.weights.iter().zip(input).map(|(a,b)| *a * *b).collect(),
            hints: vec![(self.input_node,input.to_vec())],
        })
    }
}
impl zkie_engine::Model for MulModel {
    type Input=Vec<Scalar>; type Output=Vec<Scalar>; type Statement=ModelStatement;
    type Commitments=ModelCommitments; type Proof=ModelProof; type Error=&'static str;
    fn commit(&self) -> Result<Self::Commitments,Self::Error> {
        let (weight_root,weight_data)=self.backend.commit(&self.weights,&mut self.backend.context()).map_err(|_|"commit")?;
        Ok(ModelCommitments{weight_root,weight_data})
    }
    fn inference(&self,input:&Self::Input)->Result<Self::Output,Self::Error> {Ok(self.native(input)?.output)}
    fn prove_observed(&self,input:&Self::Input, commitments:&Self::Commitments,
        observer:Option<&mut dyn FnMut(zkie_engine::execution::Event)>) -> Result<(Self::Output,Self::Proof),Self::Error> {
        zkie_engine::execution::prove_from_native_execution_observed(&self.graph,input,
            |input| self.native(input),
            |output,witness| -> Result<ModelProof,&'static str> {
                let input=witness.get(self.input_node).map_err(|_|"hint")?.ok_or("missing hint")?.0;
                let mut ctx=self.backend.context();
                self.backend.bind_commitment(&commitments.weight_root,&mut ctx).map_err(|_|"bind")?;
                let (_,data)=self.backend.commit(input,&mut ctx).map_err(|_|"input commit")?;
                let point=bind_and_sample(&mut ctx,output);
                let (value,reduction,end)=mul_reduction::prove::<F,_>(&self.weights,input,&point,&mut ctx).map_err(|_|"reduce")?;
                if value!=eval(output,&point) {return Err("output");}
                let (oa,va)=self.backend.open(commitments.weight_data.clone(),&end.claim.point,&mut ctx).map_err(|_|"open weight")?;
                let (ob,vb)=self.backend.open(data,&end.claim.point,&mut ctx).map_err(|_|"open input")?;
                Ok(ModelProof { reduction, openings:[oa,ob], inputs:[
                    Claim{point:end.claim.point.clone(),value:va},Claim{point:end.claim.point.clone(),value:vb}],
                    output:Claim{point,value} })
            },observer).map_err(|_|"prove")
    }
    fn verify(&self, statement:&Self::Statement, commitments:&Self::Commitments, proof:&Self::Proof)->Result<(),Self::Error> {
        let expected=Statement{roots:[&commitments.weight_root,&statement.input_root],output:&statement.output};
        if verify(&self.backend,&expected,&proof.reduction,[&proof.openings[0],&proof.openings[1]],proof.inputs.clone(),proof.output.clone()) {Ok(())} else {Err("verification")}
    }
}
#[test]
fn unified_model_proves_multiple_elements_from_one_native_trace() {
    use zkie_engine::Model;
    let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
    let weights:Vec<_>=(0..256).map(|i|Scalar::new((i*3+2) as u64)).collect();
    let input:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7) as u64)).collect();
    let mut graph=Graph::default(); let input_node=graph.add_node(NodeKind::Data);
    let model=MulModel{backend,weights,graph,input_node,native_calls:std::cell::Cell::new(0)};
    let committed=model.commit().unwrap();
    // Simulate a verifier which obtained the correct input commitment through
    // a trusted channel; do not take its expected root from the proof.
    let mut ctx=model.backend.context(); model.backend.bind_commitment(&committed.weight_root,&mut ctx).unwrap();
    let (input_root,_)=model.backend.commit(&input,&mut ctx).unwrap();
    let mut events=Vec::new();
    let (output,proof)=model.prove_observed(&input,&committed,Some(&mut |event|events.push(event))).unwrap();
    assert_eq!(model.native_calls.get(),1);
    assert_eq!(output,model.weights.iter().zip(&input).map(|(a,b)|*a**b).collect::<Vec<_>>());
    assert!(zkie_engine::timing::ExecutionTimings::from_events(&events).is_ok());
    let statement=ModelStatement{input_root:input_root.clone(),output:output.clone()};
    assert_eq!(model.verify(&statement,&committed,&proof),Ok(()));
    let mut wrong_output=output; wrong_output[7]+=Scalar::new(1);
    assert!(model.verify(&ModelStatement{input_root,output:wrong_output},&committed,&proof).is_err());
    let mut other=input.clone(); other[0]+=Scalar::new(1);
    let mut ctx=model.backend.context(); model.backend.bind_commitment(&committed.weight_root,&mut ctx).unwrap();
    let (wrong_root,_)=model.backend.commit(&other,&mut ctx).unwrap();
    assert!(model.verify(&ModelStatement{input_root:wrong_root,output:statement.output.clone()},&committed,&proof).is_err());
    assert_eq!(model.native_calls.get(),1);
}
