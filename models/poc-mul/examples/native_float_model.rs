use zkie_core::pcs::whir::Parameters;
use zkie_engine::{Model,execution::{Event,Phase}};
use zkie_poc_mul::native_float_model::{NativeFloatMul,Statement};
fn main(){check();println!("native-float Model: one native trace, exact witness, verified; public inputs and test parameters");}
fn check(){
 let p=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
 let weights:Vec<_>=(0..256).map(|i|((i/8)%8) as f64/4.0).collect();
 let input:Vec<_>=(0..256).map(|i|(i%8) as f64/4.0).collect();
 let prover=NativeFloatMul::new(p,weights.clone()).unwrap();let verifier=NativeFloatMul::new(p,weights.clone()).unwrap();
 let committed=prover.commit().unwrap();let trusted=verifier.commit().unwrap();let mut events=Vec::new();
 let (output,proof)=prover.prove_observed(&input,&committed,Some(&mut |e|events.push(e))).unwrap();
 assert_eq!(prover.native_calls(),1);assert_eq!(prover.field_forward_calls(),0);assert_eq!(verifier.native_calls(),0);
 assert_eq!(events.iter().filter(|e|matches!(e,Event::Started(Phase::NativeInference))).count(),1);
 let pos=|phase|events.iter().position(|e|matches!(e,Event::Started(p) if *p==phase)).unwrap();
 assert!(pos(Phase::NativeInference)<pos(Phase::HintPreparation));assert!(pos(Phase::HintPreparation)<pos(Phase::Proving));
 let expected:Vec<_>=input.iter().zip(&weights).map(|(a,b)|a*b).collect();assert_eq!(output,expected);
 assert!(verifier.verify(&Statement{input:input.clone(),output:expected.clone()},&trusted,&proof).is_ok());
 let mut wrong=expected;wrong[0]=0.0625;assert!(verifier.verify(&Statement{input:input.clone(),output:wrong},&trusted,&proof).is_err());
 let mut bad=input;bad[0]=0.125;assert!(prover.prove(&bad,&committed).is_err());
}
#[cfg(test)] mod tests{#[test]fn model_executes_native_once_then_proves(){super::check();}}
