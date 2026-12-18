//! POC only: public f64 on an exact quarter grid [0, 7/4]. No rounding.
//! Verifier recomputes quantization and commitments from caller-owned inputs.
use super::public_linear_lookup::{Output, Proof, PublicLinearLookup, Statement};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_engine::{execution::Event, Model};

const N: usize = 256;
/// Every allowed native value is exactly representable in binary. Reject all
/// other values rather than choosing a rounding or saturation policy.
fn quantize(input: &[Vec<f64>;2]) -> Result<[Vec<u64>;2], &'static str> {
    if input.iter().any(|v|v.len()!=N) {return Err("shape");}
    let mut q=[Vec::with_capacity(N),Vec::with_capacity(N)];
    for i in 0..2 { for &x in &input[i] {
        if !x.is_finite() || !(0.0..=1.75).contains(&x) {return Err("range");}
        let scaled=x*4.0;
        if scaled.fract()!=0.0 {return Err("off grid");}
        q[i].push(scaled as u64);
    }}
    Ok(q)
}
/// Public table entries are exact squares of indices at output scale 16.
fn table()->Vec<i64>{(0..16).map(|i|i*i).collect()}
pub struct ExactDyadicLookup { inner: PublicLinearLookup, backend: Backend }
pub struct PublicStatement { pub inputs: [Vec<f64>;2], pub output: Output }
impl ExactDyadicLookup {
    pub fn new(params:Parameters)->Result<Self,&'static str>{
        Ok(Self {inner:PublicLinearLookup::new(params,table())?,backend:Backend::new(params).map_err(|_|"backend")?})
    }
}
impl Model for ExactDyadicLookup {
    type Input=[Vec<f64>;2]; type Output=Output; type Statement=PublicStatement;
    type Commitments=(); type Proof=Proof; type Error=&'static str;
    fn commit(&self)->Result<(),Self::Error>{self.inner.commit()}
    fn inference(&self,input:&Self::Input)->Result<Output,Self::Error>{self.inner.inference(&quantize(input)?)}
    fn prove_observed(&self,input:&Self::Input,c:&(),observer:Option<&mut dyn FnMut(Event)>)->Result<(Output,Proof),Self::Error>{
        self.inner.prove_observed(&quantize(input)?,c,observer)
    }
    fn verify(&self,statement:&PublicStatement,c:&(),proof:&Proof)->Result<(),Self::Error>{
        let q=quantize(&statement.inputs)?;
        let mut ctx=self.backend.context();
        let a:Vec<_>=q[0].iter().map(|&v|Scalar::new(v)).collect();
        let b:Vec<_>=q[1].iter().map(|&v|Scalar::new(v)).collect();
        let (ra,_)=self.backend.commit(&a,&mut ctx).map_err(|_|"commit")?;
        let (rb,_)=self.backend.commit(&b,&mut ctx).map_err(|_|"commit")?;
        self.inner.verify(&Statement {input_roots:[ra,rb],output:statement.output.clone()},c,proof)
    }
}
