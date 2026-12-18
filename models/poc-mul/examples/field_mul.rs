use zkie_engine::Model;
use zkie_poc_mul::{ModelCommitments, ModelStatement, MulModel};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};

fn main() {
    let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
    let weights:Vec<_>=(0..256).map(|i|Scalar::new((3*i+2) as u64)).collect();
    let input:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7) as u64)).collect();
    let prover=MulModel::new_prover(params,weights.clone()).unwrap();
    let verifier=MulModel::new_verifier(params).unwrap();
    let commitments=prover.commit().unwrap();
    let verifier_commitments=ModelCommitments::from_trusted_weight(commitments.weight_root().clone());
    // The expected input root is independently prepared by the caller.
    let backend=Backend::new(params).unwrap(); let mut ctx=backend.context();
    backend.bind_commitment(verifier_commitments.weight_root(),&mut ctx).unwrap();
    let (input_root,_)=backend.commit(&input,&mut ctx).unwrap();
    let (output,proof)=prover.prove(&input,&commitments).unwrap();
    assert_eq!(output,weights.iter().zip(&input).map(|(a,b)|*a**b).collect::<Vec<_>>());
    let statement=ModelStatement{input_root:input_root.clone(),output:output.clone()};
    assert_eq!(verifier.verify(&statement,&verifier_commitments,&proof),Ok(()));
    let mut bad_output=output.clone(); bad_output[3]+=Scalar::new(1);
    assert!(verifier.verify(&ModelStatement{input_root,output:bad_output},&verifier_commitments,&proof).is_err());
    let mut wrong=input.clone(); wrong[0]+=Scalar::new(1);
    let mut ctx=backend.context(); backend.bind_commitment(verifier_commitments.weight_root(),&mut ctx).unwrap();
    let (wrong_root,_)=backend.commit(&wrong,&mut ctx).unwrap();
    assert!(verifier.verify(&ModelStatement{input_root:wrong_root,output},&verifier_commitments,&proof).is_err());
    assert!(verifier.commit().is_err());
    assert!(verifier.inference(&input).is_err());
    assert!(prover.prove(&input,&verifier_commitments).is_err());
    assert!(prover.inference(&input[..8].to_vec()).is_err());
    println!("field multiplication POC verified for 256 elements; test security parameters only");
}
