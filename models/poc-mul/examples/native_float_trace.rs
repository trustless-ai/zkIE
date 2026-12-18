//! Restricted public-input experiment: native f64 multiplication runs first;
//! exact dyadic conversion of its recorded boundaries happens afterwards.
//! The resulting field proof does not prove IEEE-754 semantics in general.
use std::cell::{Cell, RefCell};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_engine::Model;
use zkie_poc_mul::{ModelCommitments, ModelStatement, MulModel};

fn exact(values: &[f64], scale: f64, max: u64) -> Result<Vec<Scalar>, &'static str> {
    values.iter().map(|&v| {
        let x=v*scale;
        if !v.is_finite() || v<0.0 || !x.is_finite() || x.fract()!=0.0 || x>max as f64 {return Err("off-grid or range");}
        Ok(Scalar::new(x as u64))
    }).collect()
}
fn main(){run();println!("native float trace then exact field witness: verified; public inputs, test parameters");}
fn run(){
    let events=RefCell::new(Vec::new()); let native_calls=Cell::new(0);
    let input:Vec<f64>=(0..256).map(|i|(i%8) as f64/4.0).collect();
    let weights:Vec<f64>=(0..256).map(|i|((i/8)%8) as f64/4.0).collect();
    let native=|x:&[f64],w:&[f64]| {
        native_calls.set(native_calls.get()+1); events.borrow_mut().push("native");
        // These are the actual inputs and output of this invocation.
        (x.to_vec(),w.to_vec(),x.iter().zip(w).map(|(a,b)|a*b).collect::<Vec<f64>>())
    };
    let (trace_x,trace_w,trace_y)=native(&input,&weights);
    events.borrow_mut().push("quantize");
    let qx=exact(&trace_x,4.0,7).unwrap(); let qw=exact(&trace_w,4.0,7).unwrap();
    let qy=exact(&trace_y,16.0,49).unwrap();
    assert!(exact(&[0.125],4.0,7).is_err());
    assert!(exact(&[f64::NAN],4.0,7).is_err());
    let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
    let prover=MulModel::new_prover(p,qw.clone()).unwrap();let verifier=MulModel::new_verifier(p).unwrap();
    let committed=prover.commit().unwrap();let trusted=ModelCommitments::from_trusted_weight(committed.weight_root().clone());
    let backend=Backend::new(p).unwrap();let mut ctx=backend.context();backend.bind_commitment(trusted.weight_root(),&mut ctx).unwrap();
    let (input_root,_)=backend.commit(&qx,&mut ctx).unwrap();
    events.borrow_mut().push("prove");let (out,proof)=prover.prove(&qx,&committed).unwrap();
    assert_eq!(out,qy);
    events.borrow_mut().push("verify");
    assert!(verifier.verify(&ModelStatement{input_root:input_root.clone(),output:qy.clone()},&trusted,&proof).is_ok());
    let mut wrong=qy.clone();wrong[0]+=Scalar::new(1);
    assert!(verifier.verify(&ModelStatement{input_root,output:wrong},&trusted,&proof).is_err());
    assert_eq!(native_calls.get(),1);assert_eq!(&*events.borrow(),&["native","quantize","prove","verify"]);
}
#[cfg(test)] mod tests {#[test]fn native_once_before_quantization_and_verified_field_relation(){super::run();}}
