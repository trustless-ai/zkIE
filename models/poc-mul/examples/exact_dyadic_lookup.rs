use zkie_core::pcs::whir::Parameters;
use zkie_engine::Model;
use zkie_poc_mul::exact_dyadic_lookup::{ExactDyadicLookup,PublicStatement};
fn main(){check();println!("exact dyadic public-input linear-to-square lookup verified; test parameters only");}
fn check(){
    let params=Parameters {version:1,num_variables:8,security_bits:32,pow_bits:10};
    let prover=ExactDyadicLookup::new(params).unwrap();let verifier=ExactDyadicLookup::new(params).unwrap();
    let inputs=[(0..256).map(|i|(i%8) as f64/4.0).collect::<Vec<_>>(),(0..256).map(|i|((i/8)%8) as f64/4.0).collect::<Vec<_>>()];
    let (out,proof)=prover.prove(&inputs,&()).unwrap();assert_eq!(prover.inference(&inputs).unwrap(),out);
    let mut max_error=0.0_f64;
    for i in 0..256 {let native=(inputs[0][i]+inputs[1][i]).powi(2);let quantized=out.values[i] as f64/16.0;max_error=max_error.max((native-quantized).abs());}
    assert_eq!(max_error,0.0); // Only this exact grid; not a general precision bound.
    let statement=PublicStatement {inputs:inputs.clone(),output:out.clone()};
    assert!(verifier.verify(&statement,&(),&proof).is_ok());
    let mut bad=inputs.clone();bad[0][0]=0.125;
    assert!(prover.inference(&bad).is_err());assert!(verifier.verify(&PublicStatement{inputs:bad,output:out.clone()},&(),&proof).is_err());
    let mut bad=inputs.clone();bad[0][0]=2.0;assert!(prover.inference(&bad).is_err());
    let mut bad=inputs.clone();bad[0][0]=f64::NAN;assert!(prover.inference(&bad).is_err());
    let mut bad=inputs.clone();bad[0][0]=0.25;assert!(verifier.verify(&PublicStatement{inputs:bad,output:out.clone()},&(),&proof).is_err());
    let mut bad=out.clone();bad.indices[0]=1;bad.values[0]=1;
    assert!(verifier.verify(&PublicStatement{inputs:inputs.clone(),output:bad},&(),&proof).is_err());
    let mut bad=out.clone();bad.values[0]=1;
    assert!(verifier.verify(&PublicStatement{inputs,output:bad},&(),&proof).is_err());
    println!("256 cases, scale 4→16, input max 7 (3 bits), sum max 14 (4 bits), square max 196 (8 bits), observed max residual {max_error}");
}
#[cfg(test)] mod tests{#[test]fn exact_reference_and_rejections(){super::check();}}
