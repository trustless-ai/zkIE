use zkie_engine::{execution::{Event, Phase}, Model};
use zkie_poc_mul::{add_mul::{AddMulModel, Statement}, ModelCommitments};
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};

#[test]
fn independent_verifier_checks_add_mul_and_all_trusted_roots() {
    let params=Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10};
    let weights:Vec<_>=(0..256).map(|i|Scalar::new((5*i+11) as u64)).collect();
    let input=[(0..256).map(|i|Scalar::new((3*i+2) as u64)).collect::<Vec<_>>(),
               (0..256).map(|i|Scalar::new((i*i+7) as u64)).collect::<Vec<_>>()];
    let prover=AddMulModel::new_prover(params,weights.clone()).unwrap();
    let verifier=AddMulModel::new_verifier(params).unwrap();
    let commitments=prover.commit().unwrap();
    let trusted=ModelCommitments::from_trusted_weight(commitments.weight_root().clone());
    let backend=Backend::new(params).unwrap(); let mut ctx=backend.context();
    backend.bind_commitment(trusted.weight_root(),&mut ctx).unwrap();
    let (a,_)=backend.commit(&input[0],&mut ctx).unwrap();
    let (b,_)=backend.commit(&input[1],&mut ctx).unwrap();
    let mut events=Vec::new();
    let (output,proof)=prover.prove_observed(&input,&commitments,Some(&mut |event|events.push(event))).unwrap();
    assert_eq!(events.iter().filter(|e|**e==Event::Started(Phase::NativeInference)).count(),1);
    assert!(zkie_engine::timing::ExecutionTimings::from_events(&events).is_ok());
    let expected:Vec<_>=input[0].iter().zip(&input[1]).zip(&weights).map(|((a,b),w)|(*a+*b)**w).collect();
    assert_eq!(output,expected);
    let statement=Statement{input_roots:[a.clone(),b.clone()],output:output.clone()};
    assert_eq!(verifier.verify(&statement,&trusted,&proof),Ok(()));
    let mut wrong_output=output.clone();wrong_output[9]+=Scalar::new(1);
    assert!(verifier.verify(&Statement{input_roots:[a.clone(),b.clone()],output:wrong_output},&trusted,&proof).is_err());
    assert!(verifier.verify(&Statement{input_roots:[b,a],output:output.clone()},&trusted,&proof).is_err());
    let wrong_weight=ModelCommitments::from_trusted_weight(statement.input_roots[0].clone());
    assert!(verifier.verify(&statement,&wrong_weight,&proof).is_err());
    assert!(verifier.commit().is_err());
    assert!(prover.prove(&input,&trusted).is_err());
    assert!(prover.inference(&[input[0].clone(),input[1][..8].to_vec()]).is_err());
}
