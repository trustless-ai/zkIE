//! Exact public dyadic trace experiment, not general IEEE-754 verification.
use std::cell::Cell;
use super::{ModelCommitments,ModelProof,ModelStatement,MulModel};
use zkie_core::pcs::whir::{Backend,Parameters,Scalar};
use zkie_engine::{Model,execution::{Event,NativeExecution,prove_from_native_execution_observed}};
use zkie_graph::{Graph,NodeId,NodeKind};

fn convert(values:&[f64],scale:f64,max:u64)->Result<Vec<Scalar>,&'static str>{
    if values.len()!=256{return Err("shape");}
    values.iter().map(|&v|{
        let q=v*scale;
        if !v.is_finite()||v<0.0||!q.is_finite()||q.fract()!=0.0||q>max as f64{return Err("not exact");}
        Ok(Scalar::new(q as u64))
    }).collect()
}
pub struct NativeFloatMul { weights:Vec<f64>, inner:MulModel, backend:Backend, graph:Graph, input_node:NodeId, native_calls:Cell<usize> }
pub struct Statement { pub input:Vec<f64>,pub output:Vec<f64> }
impl NativeFloatMul {
    /// Weights are public in this experiment; caller authenticates the resulting commitment.
    pub fn new(params:Parameters,weights:Vec<f64>)->Result<Self,&'static str>{
        let q=convert(&weights,4.0,7)?;
        let mut graph=Graph::default();let input_node=graph.add_node(NodeKind::Data);
        Ok(Self{weights,inner:MulModel::new_prover(params,q)?,backend:Backend::new(params).map_err(|_|"backend")?,graph,input_node,native_calls:Cell::new(0)})
    }
    fn native(&self,input:&[f64])->Result<NativeExecution<Vec<f64>,Vec<f64>>,&'static str>{
        if input.len()!=self.weights.len(){return Err("shape");}
        self.native_calls.set(self.native_calls.get()+1);
        Ok(NativeExecution{output:input.iter().zip(&self.weights).map(|(x,w)|x*w).collect(),hints:vec![(self.input_node,input.to_vec())]})
    }
    pub fn native_calls(&self)->usize{self.native_calls.get()}
    pub fn field_forward_calls(&self)->usize{self.inner.field_native_calls()}
}
impl Model for NativeFloatMul {
    type Input=Vec<f64>;type Output=Vec<f64>;type Statement=Statement;
    type Commitments=ModelCommitments;type Proof=ModelProof;type Error=&'static str;
    fn commit(&self)->Result<Self::Commitments,Self::Error>{self.inner.commit()}
    fn inference(&self,input:&Self::Input)->Result<Self::Output,Self::Error>{Ok(self.native(input)?.output)}
    fn prove_observed(&self,input:&Self::Input,c:&Self::Commitments,observer:Option<&mut dyn FnMut(Event)>)->Result<(Self::Output,Self::Proof),Self::Error>{
        prove_from_native_execution_observed(&self.graph,input,|x|self.native(x),|out,witness|->Result<ModelProof,&'static str>{
            let x=witness.get(self.input_node).map_err(|_|"hint")?.ok_or("hint")?.0;
            let qx=convert(x,4.0,7)?;let qout=convert(out,16.0,49)?;
            self.inner.prove_from_boundary(&qx,&qout,c)
        },observer).map_err(|_|"native proof")
    }
    fn verify(&self,statement:&Self::Statement,c:&Self::Commitments,proof:&Self::Proof)->Result<(),Self::Error>{
        let qx=convert(&statement.input,4.0,7)?;let qout=convert(&statement.output,16.0,49)?;
        let mut context=self.backend.context();self.backend.bind_commitment(c.weight_root(),&mut context).map_err(|_|"bind")?;
        let (root,_)=self.backend.commit(&qx,&mut context).map_err(|_|"commit")?;
        self.inner.verify(&ModelStatement{input_root:root,output:qout},c,proof)
    }
}
