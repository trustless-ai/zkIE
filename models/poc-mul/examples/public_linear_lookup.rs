//! Public-intermediate POC: real WHIR input openings, transparent fixed table.
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_engine::Model;
use zkie_poc_mul::public_linear_lookup::{PublicLinearLookup, Statement};
fn params()->Parameters { Parameters {version:1,num_variables:8,security_bits:32,pow_bits:10} }
fn check() {
    let table:Vec<i64>=(0..16).map(|x|x*x).collect();
    let input=[(0..256).map(|i|(i%4) as u64).collect::<Vec<_>>(),(0..256).map(|i|(i%3) as u64).collect::<Vec<_>>()];
    let prover=PublicLinearLookup::new(params(),table.clone()).unwrap();
    let verifier=PublicLinearLookup::new(params(),table.clone()).unwrap();
    let backend=Backend::new(params()).unwrap(); let mut context=backend.context();
    let a:Vec<_>=input[0].iter().map(|&v|Scalar::new(v)).collect();
    let b:Vec<_>=input[1].iter().map(|&v|Scalar::new(v)).collect();
    let (ra,_)=backend.commit(&a,&mut context).unwrap(); let (rb,_)=backend.commit(&b,&mut context).unwrap();
    let (out,proof)=prover.prove(&input,&()).unwrap();
    assert_eq!(out,prover.inference(&input).unwrap());
    let oracle:Vec<_>=input[0].iter().zip(&input[1]).map(|(&a,&b)|table[(a+b) as usize]).collect();
    assert_eq!(out.values,oracle);
    let statement=Statement{input_roots:[ra,rb],output:out};
    assert!(verifier.verify(&statement,&(),&proof).is_ok());
    let mut wrong_middle=statement.output.clone(); wrong_middle.indices[0]=1; wrong_middle.values[0]=table[1];
    assert!(verifier.verify(&Statement{input_roots:statement.input_roots.clone(),output:wrong_middle},&(),&proof).is_err());
    let mut wrong_output=statement.output.clone(); wrong_output.values[1]+=1;
    assert!(verifier.verify(&Statement{input_roots:statement.input_roots.clone(),output:wrong_output},&(),&proof).is_err());
    let mut changed=table.clone();changed[0]+=1;
    assert!(PublicLinearLookup::new(params(),changed).unwrap().verify(&statement,&(),&proof).is_err());
    let mut wrong_input=a.clone();wrong_input[0]+=Scalar::new(1);
    let (wrong_root,_)=backend.commit(&wrong_input,&mut backend.context()).unwrap();
    assert!(verifier.verify(&Statement{input_roots:[wrong_root,statement.input_roots[1].clone()],output:statement.output.clone()},&(),&proof).is_err());
    let mut short=statement.output.clone();short.indices.pop();
    assert!(verifier.verify(&Statement{input_roots:statement.input_roots.clone(),output:short},&(),&proof).is_err());
}
fn main(){check();println!("public linear-to-lookup POC verified; WHIR test parameters; intermediate and table public");}
#[cfg(test)] mod tests { #[test] fn honest_and_wrong_connection_table_output(){super::check();} }
