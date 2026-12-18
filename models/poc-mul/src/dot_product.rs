//! Exact 256-element Goldilocks dot product, not a quantized model operator.
//! The verifier must independently select/authenticate both expected roots and
//! the claimed sum. Test parameters are not production security parameters.
use zkie_core::{product_sumcheck, Transcript};
use zkie_core::pcs::whir::{Backend, Commitment, GoldilocksSumcheckField, Opening, Scalar};

const VARIABLES: usize = 8;
const LENGTH: usize = 1 << VARIABLES;

pub struct Proof {
    reduction: product_sumcheck::Proof<Scalar>,
    values: [Scalar; 2],
    openings: [Opening; 2],
}

/// Commit in left/right order and prove the exact field dot product.
/// Returned commitments are not automatically trusted by a verifier.
pub fn prove(backend: &Backend, left: &[Scalar], right: &[Scalar])
    -> Result<([Commitment; 2], Scalar, Proof), &'static str>
{
    if left.len() != LENGTH || right.len() != LENGTH { return Err("invalid shape"); }
    let mut context = backend.context();
    let (left_root, left_data) = backend.commit(left, &mut context).map_err(|_| "left commitment")?;
    let (right_root, right_data) = backend.commit(right, &mut context).map_err(|_| "right commitment")?;
    context.append(b"zkie-dot-product-v1", b"");
    let (sum, reduction, terminal) = product_sumcheck::prove::<GoldilocksSumcheckField, _>(left, right, &mut context)
        .map_err(|_| "sumcheck")?;
    let (left_opening, left_value) = backend.open(left_data, &terminal.claim.point, &mut context).map_err(|_| "left opening")?;
    let (right_opening, right_value) = backend.open(right_data, &terminal.claim.point, &mut context).map_err(|_| "right opening")?;
    if [left_value, right_value] != [terminal.left, terminal.right] { return Err("terminal mismatch"); }
    Ok(([left_root, right_root], sum, Proof { reduction, values: [left_value, right_value], openings: [left_opening, right_opening] }))
}

/// Verify the claimed sum against two verifier-selected roots, in order.
pub fn verify(backend: &Backend, expected_roots: [&Commitment; 2], expected_sum: Scalar, proof: &Proof)
    -> Result<(), &'static str>
{
    let mut context = backend.context();
    for root in expected_roots { backend.bind_commitment(root, &mut context).map_err(|_| "commitment binding")?; }
    context.append(b"zkie-dot-product-v1", b"");
    zkie_graph::verify_product_sumcheck_terminals::<GoldilocksSumcheckField, _>(
        backend, expected_roots, &expected_sum, VARIABLES, &proof.reduction,
        [&proof.values[0], &proof.values[1]], [&proof.openings[0], &proof.openings[1]], &mut context,
    ).map_err(|_| "dot-product verification")
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;

    #[test]
    fn independent_statement_and_authenticated_terminals() {
        let backend = Backend::new(Parameters { version: 1, num_variables: VARIABLES, security_bits: 32, pow_bits: 10 }).unwrap();
        let left: Vec<_> = (0..LENGTH).map(|i| Scalar::new((3 * i + 7) as u64)).collect();
        let right: Vec<_> = (0..LENGTH).map(|i| Scalar::new((i * i + 2) as u64)).collect();
        let expected = left.iter().zip(&right).fold(Scalar::new(0), |s, (x, y)| s + *x * *y);
        // In this fixture the verifier derives its roots independently, before
        // receiving the proof; the verification API never receives witnesses.
        let mut verifier_setup = backend.context();
        let (left_root, _) = backend.commit(&left, &mut verifier_setup).unwrap();
        let (right_root, _) = backend.commit(&right, &mut verifier_setup).unwrap();
        let (_, sum, mut proof) = prove(&backend, &left, &right).unwrap();
        assert_eq!(sum, expected);
        let roots = [&left_root, &right_root];
        assert!(verify(&backend, roots, expected, &proof).is_ok());
        assert!(verify(&backend, roots, expected + Scalar::new(1), &proof).is_err());
        assert!(verify(&backend, [&right_root, &left_root], expected, &proof).is_err());
        let mut different = right.clone(); different[0] += Scalar::new(1);
        let (different_root, _) = backend.commit(&different, &mut backend.context()).unwrap();
        assert!(verify(&backend, [&left_root, &different_root], expected, &proof).is_err());
        proof.values[0] += Scalar::new(1);
        assert!(verify(&backend, roots, expected, &proof).is_err());
        proof.values[0] -= Scalar::new(1);
        proof.reduction.rounds[2].two += Scalar::new(1);
        assert!(verify(&backend, roots, expected, &proof).is_err());
        assert!(prove(&backend, &left[..LENGTH - 1], &right).is_err());
    }
}

/// Independently proved rows sharing one input commitment. This is not a batch
/// proof and does not authenticate how the verifier acquired its statement.
pub struct LinearRowsProof { rows: Vec<Proof> }

/// Commit the common input once, then prove each ordered weight-row dot product
/// independently. Returned roots and outputs still require external trust.
pub fn prove_linear_rows(backend: &Backend, input: &[Scalar], weights: &[Vec<Scalar>])
    -> Result<(Commitment, Vec<Commitment>, Vec<Scalar>, LinearRowsProof), &'static str>
{
    if input.len() != LENGTH || weights.is_empty() || weights.iter().any(|row| row.len() != LENGTH) {
        return Err("invalid shape");
    }
    let (input_root, input_data) = backend.commit(input, &mut backend.context()).map_err(|_| "input commitment")?;
    let mut roots = Vec::with_capacity(weights.len());
    let mut outputs = Vec::with_capacity(weights.len());
    let mut rows = Vec::with_capacity(weights.len());
    for weight in weights {
        let mut context = backend.context();
        backend.bind_commitment(&input_root, &mut context).map_err(|_| "input binding")?;
        let (weight_root, weight_data) = backend.commit(weight, &mut context).map_err(|_| "weight commitment")?;
        context.append(b"zkie-dot-product-v1", b"");
        let (sum, reduction, terminal) = product_sumcheck::prove::<GoldilocksSumcheckField, _>(input, weight, &mut context)
            .map_err(|_| "sumcheck")?;
        let (input_opening, input_value) = backend.open(input_data.clone(), &terminal.claim.point, &mut context).map_err(|_| "input opening")?;
        let (weight_opening, weight_value) = backend.open(weight_data, &terminal.claim.point, &mut context).map_err(|_| "weight opening")?;
        if [input_value, weight_value] != [terminal.left, terminal.right] { return Err("terminal mismatch"); }
        roots.push(weight_root);
        outputs.push(sum);
        rows.push(Proof { reduction, values: [input_value, weight_value], openings: [input_opening, weight_opening] });
    }
    Ok((input_root, roots, outputs, LinearRowsProof { rows }))
}

/// The verifier supplies the expected common input root, ordered weight roots,
/// and ordered outputs. Each row is checked independently, without fallback.
pub fn verify_linear_rows(backend: &Backend, expected_input: &Commitment, expected_weights: &[Commitment],
                          expected_outputs: &[Scalar], proof: &LinearRowsProof) -> Result<(), &'static str>
{
    if expected_weights.is_empty() || expected_weights.len() != expected_outputs.len() || expected_weights.len() != proof.rows.len() {
        return Err("invalid row count");
    }
    for ((weight, output), row) in expected_weights.iter().zip(expected_outputs).zip(&proof.rows) {
        verify(backend, [expected_input, weight], *output, row)?;
    }
    Ok(())
}

#[cfg(test)]
mod linear_tests {
    use super::*;
    use zkie_core::pcs::whir::Parameters;

    #[test]
    fn shared_input_and_verifier_owned_row_order() {
        let backend = Backend::new(Parameters { version: 1, num_variables: VARIABLES, security_bits: 32, pow_bits: 10 }).unwrap();
        let input: Vec<_> = (0..LENGTH).map(|i| Scalar::new((i + 2) as u64)).collect();
        let weights: Vec<Vec<_>> = (0..2).map(|row| (0..LENGTH).map(|i| Scalar::new((i * (row + 2) + row + 1) as u64)).collect()).collect();
        let expected_outputs: Vec<_> = weights.iter().map(|row| input.iter().zip(row).fold(Scalar::new(0), |s, (x, y)| s + *x * *y)).collect();
        // Verifier independently fixes the common input and each ordered row.
        let (input_root, _) = backend.commit(&input, &mut backend.context()).unwrap();
        let expected_weights: Vec<_> = weights.iter().map(|w| backend.commit(w, &mut backend.context()).unwrap().0).collect();
        let (_, _, outputs, mut proof) = prove_linear_rows(&backend, &input, &weights).unwrap();
        assert_eq!(outputs, expected_outputs);
        assert!(verify_linear_rows(&backend, &input_root, &expected_weights, &expected_outputs, &proof).is_ok());
        let mut altered = expected_outputs.clone(); altered[1] += Scalar::new(1);
        assert!(verify_linear_rows(&backend, &input_root, &expected_weights, &altered, &proof).is_err());
        let mut swapped_weights = expected_weights.clone(); swapped_weights.swap(0, 1);
        assert!(verify_linear_rows(&backend, &input_root, &swapped_weights, &expected_outputs, &proof).is_err());
        proof.rows.swap(0, 1);
        assert!(verify_linear_rows(&backend, &input_root, &expected_weights, &expected_outputs, &proof).is_err());
        proof.rows.swap(0, 1);
        let mut changed_input = input.clone(); changed_input[0] += Scalar::new(1);
        let (wrong_input, _) = backend.commit(&changed_input, &mut backend.context()).unwrap();
        assert!(verify_linear_rows(&backend, &wrong_input, &expected_weights, &expected_outputs, &proof).is_err());
        assert!(verify_linear_rows(&backend, &input_root, &expected_weights, &expected_outputs[..1], &proof).is_err());
        assert!(verify_linear_rows(&backend, &input_root, &[], &[], &proof).is_err());
        assert!(prove_linear_rows(&backend, &input, &[]).is_err());
        assert!(prove_linear_rows(&backend, &input[..LENGTH - 1], &weights).is_err());
    }
}
