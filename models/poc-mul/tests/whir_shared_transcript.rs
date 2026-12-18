use p3_field::PrimeField64;
use zkie_core::{OpeningVerifier, Transcript};
use zkie_graph::{Claim, CommittedKind, CommittedTerminal};
use zkie_core::pcs::whir::{Backend, Commitment, Context, Opening, Parameters, Scalar};

fn start(ctx: &mut Context, statement: u64, claimed: Scalar) {
    ctx.append(b"test-statement", &statement.to_le_bytes());
    ctx.append(b"test-sum", &claimed.as_canonical_u64().to_le_bytes());
}
fn absorb_round(ctx: &mut Context, round: &[Scalar; 2]) {
    for value in round { ctx.append(b"test-round-eval", &value.as_canonical_u64().to_le_bytes()); }
}
fn prove_rounds(ctx: &mut Context, table: &[Scalar]) -> (Vec<[Scalar; 2]>, Vec<Scalar>, Scalar) {
    let mut layer = table.to_vec(); let mut rounds = Vec::new(); let mut point = Vec::new();
    while layer.len() > 1 {
        let mut message = [Scalar::new(0), Scalar::new(0)];
        for pair in layer.chunks_exact(2) { message[0] += pair[0]; message[1] += pair[1]; }
        absorb_round(ctx, &message);
        let r = ctx.challenge(b"test-sumcheck-round");
        for i in 0..layer.len()/2 { layer[i] = layer[2*i] + r * (layer[2*i+1] - layer[2*i]); }
        layer.truncate(layer.len()/2); point.push(r); rounds.push(message);
    }
    (rounds, point, layer[0])
}
fn verify(backend: &Backend, commitment: &Commitment, opening: &Opening,
          statement: u64, claimed: Scalar, rounds: &[[Scalar; 2]]) -> Option<Vec<Scalar>> {
    if rounds.len() != 8 { return None; }
    let mut ctx = backend.context(); backend.bind_commitment(commitment, &mut ctx).ok()?;
    start(&mut ctx, statement, claimed);
    let mut value = claimed; let mut point = Vec::new();
    for round in rounds {
        if round[0] + round[1] != value { return None; }
        absorb_round(&mut ctx, round);
        let r = ctx.challenge(b"test-sumcheck-round");
        value = round[0] + r * (round[1] - round[0]); point.push(r);
    }
    let terminal = CommittedTerminal::new(CommittedKind::Dynamic, commitment.clone());
    terminal.verify(backend, &[Claim { point: point.clone(), value }], std::slice::from_ref(opening), &mut ctx).ok()?;
    Some(point)
}
#[test]
fn shared_context_sumcheck_and_whir_roundtrip_and_rejections() {
    let backend = Backend::new(Parameters { version: 1, num_variables: 8, security_bits: 32, pow_bits: 10 }).unwrap();
    let table: Vec<Scalar> = (0..256).map(|i| Scalar::new((i*i + 5*i + 9) as u64)).collect();
    let claimed = table.iter().fold(Scalar::new(0), |sum, x| sum + *x);
    let mut ctx = backend.context();
    let (root, data) = backend.commit(&table, &mut ctx).unwrap();
    start(&mut ctx, 4123, claimed);
    let (rounds, point, terminal) = prove_rounds(&mut ctx, &table);
    // Independent direct Lagrange-basis evaluator, rather than another fold.
    let independent = table.iter().enumerate().fold(Scalar::new(0), |sum, (index, value)| {
        let weight = point.iter().enumerate().fold(Scalar::new(1), |acc, (bit, r)| {
            acc * if (index >> bit) & 1 == 1 { *r } else { Scalar::new(1) - *r }
        });
        sum + *value * weight
    });
    assert_eq!(terminal, independent);
    let (opening, opened) = backend.open(data, &point, &mut ctx).unwrap();
    assert_eq!(opened, terminal);
    let mut unbound = backend.context();
    assert_eq!(backend.verify_opening(&root, &point, &terminal, &opening, &mut unbound), Err(zkie_core::pcs::whir::Error::UnboundCommitment));
    assert_eq!(backend.verify_opening(&root, &point[..7].to_vec(), &terminal, &opening, &mut unbound), Err(zkie_core::pcs::whir::Error::InvalidShape));
    assert_eq!(verify(&backend, &root, &opening, 4123, claimed, &rounds), Some(point));
    assert!(verify(&backend, &root, &opening, 4124, claimed, &rounds).is_none());
    assert!(verify(&backend, &root, &opening, 4123, claimed + Scalar::new(1), &rounds).is_none());
    let mut altered = rounds.clone(); altered[2][0] += Scalar::new(1);
    assert!(verify(&backend, &root, &opening, 4123, claimed, &altered).is_none());
    assert!(verify(&backend, &root, &opening, 4123, claimed, &rounds[..7]).is_none());
    let mut other = table; other[0] += Scalar::new(1);
    let mut other_context = backend.context();
    let (other_root, _) = backend.commit(&other, &mut other_context).unwrap();
    assert!(verify(&backend, &other_root, &opening, 4123, claimed, &rounds).is_none());
}

#[test]
fn context_framing_distinguishes_different_labels_and_messages() {
    let backend = Backend::new(Parameters { version: 1, num_variables: 8, security_bits: 32, pow_bits: 10 }).unwrap();
    let mut left = backend.context(); left.append(b"a", b"bc");
    let mut right = backend.context(); right.append(b"ab", b"c");
    assert_ne!(left.challenge(b"point"), right.challenge(b"point"));
    let mut left = backend.context(); left.append(b"x", b"y");
    let mut right = backend.context();
    assert_ne!(left.challenge(b"z"), right.challenge(b"xyz"));
}

#[test]
fn unsupported_versions_and_bad_shapes_reject() {
    assert!(matches!(Backend::new(Parameters { version: 2, num_variables: 8, security_bits: 32, pow_bits: 10 }), Err(zkie_core::pcs::whir::Error::UnsupportedVersion)));
    assert!(matches!(Backend::new(Parameters { version: 1, num_variables: 4, security_bits: 32, pow_bits: 10 }), Err(zkie_core::pcs::whir::Error::InvalidParameters)));
    let backend = Backend::new(Parameters { version: 1, num_variables: 8, security_bits: 32, pow_bits: 10 }).unwrap();
    let mut ctx = backend.context();
    assert!(matches!(backend.commit(&[Scalar::new(1)], &mut ctx), Err(zkie_core::pcs::whir::Error::InvalidShape)));
}

#[test]
fn prover_data_cannot_be_opened_in_an_unbound_context() {
    let backend = Backend::new(Parameters { version: 1, num_variables: 8, security_bits: 32, pow_bits: 10 }).unwrap();
    let table = vec![Scalar::new(1); 256];
    let mut commit_context = backend.context();
    let (_, data) = backend.commit(&table, &mut commit_context).unwrap();
    let mut unrelated_context = backend.context();
    assert!(matches!(backend.open(data, &vec![Scalar::new(0); 8], &mut unrelated_context), Err(zkie_core::pcs::whir::Error::UnboundCommitment)));
}

#[test]
fn same_committed_node_verifies_two_independent_openings_in_order() {
    let backend = Backend::new(Parameters { version: 1, num_variables: 8, security_bits: 32, pow_bits: 10 }).unwrap();
    let table: Vec<_> = (0..256).map(|i| Scalar::new((i * 3 + 1) as u64)).collect();
    let mut prover = backend.context();
    let (root, data) = backend.commit(&table, &mut prover).unwrap();
    let p1: Vec<_> = (0..8).map(|i| Scalar::new(i + 2)).collect();
    let p2: Vec<_> = (0..8).map(|i| Scalar::new(i + 11)).collect();
    let (opening1, value1) = backend.open(data.clone(), &p1, &mut prover).unwrap();
    let (opening2, value2) = backend.open(data, &p2, &mut prover).unwrap();
    let mut verifier = backend.context(); backend.bind_commitment(&root, &mut verifier).unwrap();
    let terminal = CommittedTerminal::new(CommittedKind::Static, root);
    let claims = [Claim { point: p1, value: value1 }, Claim { point: p2, value: value2 }];
    assert!(terminal.verify(&backend, &claims, &[opening1, opening2], &mut verifier).is_ok());
}

#[test]
fn core_linear_sumcheck_authenticates_whir_terminal() {
    use zkie_core::sumcheck::{self, Proof};
    use zkie_core::pcs::whir::GoldilocksSumcheckField as Field;
    fn check(backend: &Backend, root: &Commitment, opening: &Opening, statement: u64,
             sum: Scalar, proof: &Proof<Scalar>) -> bool {
        let mut t = backend.context();
        if backend.bind_commitment(root, &mut t).is_err() { return false; }
        t.append(b"test-statement", &statement.to_le_bytes());
        let Ok(end) = sumcheck::verify::<Field, _>(8, &sum, proof, &mut t) else { return false; };
        CommittedTerminal::new(CommittedKind::Dynamic, root.clone())
            .verify(backend, &[Claim { point: end.point, value: end.value }],
                    std::slice::from_ref(opening), &mut t).is_ok()
    }
    let backend = Backend::new(Parameters { version: 1, num_variables: 8, security_bits: 32, pow_bits: 10 }).unwrap();
    let table: Vec<Scalar> = (0..256).map(|i| Scalar::new((i*i + 5*i + 9) as u64)).collect();
    let mut t = backend.context();
    let (root, data) = backend.commit(&table, &mut t).unwrap();
    t.append(b"test-statement", &4123_u64.to_le_bytes());
    let (sum, proof, end) = sumcheck::prove::<Field, _>(&table, &mut t).unwrap();
    let direct = table.iter().enumerate().fold(Scalar::new(0), |total, (index, x)| {
        let weight = end.point.iter().enumerate().fold(Scalar::new(1), |a, (bit, r)|
            a * if (index >> bit) & 1 == 1 { *r } else { Scalar::new(1) - *r });
        total + *x * weight
    });
    assert_eq!(end.value, direct);
    let (opening, opened) = backend.open(data, &end.point, &mut t).unwrap();
    assert_eq!(opened, direct);
    assert!(check(&backend, &root, &opening, 4123, sum, &proof));
    assert!(!check(&backend, &root, &opening, 4124, sum, &proof));
    assert!(!check(&backend, &root, &opening, 4123, sum + Scalar::new(1), &proof));
    let mut bad = proof.clone(); bad.rounds[2].at_zero += Scalar::new(1);
    assert!(!check(&backend, &root, &opening, 4123, sum, &bad));
    let mut short = proof.clone(); short.rounds.pop();
    assert!(!check(&backend, &root, &opening, 4123, sum, &short));
    let mut other = table.clone(); other[0] += Scalar::new(1);
    let (other_root, _) = backend.commit(&other, &mut backend.context()).unwrap();
    assert!(!check(&backend, &other_root, &opening, 4123, sum, &proof));
    assert!(sumcheck::prove::<Field, _>(&[], &mut backend.context()).is_err());
    assert!(sumcheck::verify::<Field, _>(usize::BITS as usize, &sum, &proof, &mut backend.context()).is_err());
}

#[test]
fn product_sumcheck_two_authenticated_whir_terminals() {
    use zkie_core::product_sumcheck::{self, Proof};
    use zkie_core::pcs::whir::GoldilocksSumcheckField as Field;
    fn check(backend: &Backend, roots: [&Commitment; 2], openings: [&Opening; 2],
             values: [Scalar; 2], statement: u64, sum: Scalar, proof: &Proof<Scalar>) -> bool {
        let mut t = backend.context();
        for root in roots { if backend.bind_commitment(root, &mut t).is_err() { return false; } }
        t.append(b"test-product-statement", &statement.to_le_bytes());
        zkie_graph::verify_product_sumcheck_terminals::<Field, _>(
            backend, roots, &sum, 8, proof, [&values[0], &values[1]], openings, &mut t,
        ).is_ok()
    }
    let backend = Backend::new(Parameters { version: 1, num_variables: 8, security_bits: 32, pow_bits: 10 }).unwrap();
    let a: Vec<_> = (0..256).map(|i| Scalar::new((3*i + 7) as u64)).collect();
    let b: Vec<_> = (0..256).map(|i| Scalar::new((i*i + 2) as u64)).collect();
    let mut t = backend.context();
    let (ra, da) = backend.commit(&a, &mut t).unwrap();
    let (rb, db) = backend.commit(&b, &mut t).unwrap();
    t.append(b"test-product-statement", &517_u64.to_le_bytes());
    let (sum, proof, end) = product_sumcheck::prove::<Field, _>(&a, &b, &mut t).unwrap();
    let expected = a.iter().zip(&b).fold(Scalar::new(0), |s, (x,y)| s + *x * *y);
    assert_eq!(sum, expected);
    let direct = |table: &[Scalar]| table.iter().enumerate().fold(Scalar::new(0), |s,(index,x)| {
        let w = end.claim.point.iter().enumerate().fold(Scalar::new(1), |v,(bit,r)|
            v * if (index >> bit) & 1 == 1 { *r } else { Scalar::new(1) - *r }); s + *x * w
    });
    assert_eq!(end.left, direct(&a)); assert_eq!(end.right, direct(&b));
    let (oa, va) = backend.open(da, &end.claim.point, &mut t).unwrap();
    let (ob, vb) = backend.open(db, &end.claim.point, &mut t).unwrap();
    assert_eq!((va,vb), (end.left,end.right));
    assert!(check(&backend, [&ra,&rb], [&oa,&ob], [va,vb], 517, sum, &proof));
    assert!(!check(&backend, [&ra,&rb], [&oa,&ob], [va,vb], 518, sum, &proof));
    assert!(!check(&backend, [&ra,&rb], [&oa,&ob], [va,vb], 517, sum + Scalar::new(1), &proof));
    let mut bad = proof.clone(); bad.rounds[2].two += Scalar::new(1);
    assert!(!check(&backend, [&ra,&rb], [&oa,&ob], [va,vb], 517, sum, &bad));
    let mut short = proof.clone(); short.rounds.pop();
    assert!(!check(&backend, [&ra,&rb], [&oa,&ob], [va,vb], 517, sum, &short));
    assert!(!check(&backend, [&ra,&rb], [&oa,&ob], [va + Scalar::new(1),vb], 517, sum, &proof));
    let mut changed = b.clone(); changed[0] += Scalar::new(1);
    let (other, _) = backend.commit(&changed, &mut backend.context()).unwrap();
    assert!(!check(&backend, [&ra,&other], [&oa,&ob], [va,vb], 517, sum, &proof));
    assert!(product_sumcheck::prove::<Field, _>(&a, &b[..8], &mut backend.context()).is_err());
    assert!(product_sumcheck::prove::<Field, _>(&[], &[], &mut backend.context()).is_err());
    assert!(product_sumcheck::verify::<Field, _>(usize::BITS as usize, &sum, &proof, &mut backend.context()).is_err());
}

#[test]
fn elementwise_mul_output_reduces_to_two_authenticated_inputs() {
    use zkie_core::mul_reduction::{self, Proof};
    use zkie_core::pcs::whir::GoldilocksSumcheckField as F;
    fn check(backend:&Backend, roots:[&Commitment;2], openings:[&Opening;2], values:[Scalar;2],
             output_point:&[Scalar], output:Scalar, proof:&Proof<Scalar>) -> bool {
        let mut ctx=backend.context();
        for root in roots { if backend.bind_commitment(root,&mut ctx).is_err() {return false;} }
        ctx.append(b"mul-fixture-statement", b"test-v1");
        let Ok(end)=mul_reduction::verify::<F,_>(output_point,&output,proof,&mut ctx) else {return false;};
        for i in 0..2 {
            if backend.verify_opening(roots[i],&end.point,&values[i],openings[i],&mut ctx).is_err() {return false;}
        }
        end.claim == end.weight*values[0]*values[1]
    }
    let backend=Backend::new(Parameters{version:1,num_variables:8,security_bits:32,pow_bits:10}).unwrap();
    let a:Vec<_>=(0..256).map(|i|Scalar::new((i*3+2) as u64)).collect();
    let b:Vec<_>=(0..256).map(|i|Scalar::new((i*i+7) as u64)).collect();
    let point:Vec<_>=(0..8).map(|i|Scalar::new(i+3)).collect();
    let direct=|table:&[Scalar],p:&[Scalar]| table.iter().enumerate().fold(Scalar::new(0),|s,(i,v)|{
        let w=p.iter().enumerate().fold(Scalar::new(1),|w,(bit,x)| w*if (i>>bit)&1==1 {*x} else {Scalar::new(1)-*x});
        s+*v*w
    });
    let product:Vec<_>=a.iter().zip(&b).map(|(x,y)|*x**y).collect();
    let output=direct(&product,&point);
    let mut ctx=backend.context();
    let (ra,da)=backend.commit(&a,&mut ctx).unwrap();
    let (rb,db)=backend.commit(&b,&mut ctx).unwrap();
    ctx.append(b"mul-fixture-statement",b"test-v1");
    let (claimed,proof,end)=mul_reduction::prove::<F,_>(&a,&b,&point,&mut ctx).unwrap();
    assert_eq!(claimed,output);
    assert_eq!(end.left,direct(&a,&end.claim.point)); assert_eq!(end.right,direct(&b,&end.claim.point));
    assert_eq!(end.claim.weight,mul_reduction::equality::<F>(&point,&end.claim.point).unwrap());
    let (oa,va)=backend.open(da,&end.claim.point,&mut ctx).unwrap();
    let (ob,vb)=backend.open(db,&end.claim.point,&mut ctx).unwrap();
    assert_eq!((va,vb),(end.left,end.right));
    assert!(check(&backend,[&ra,&rb],[&oa,&ob],[va,vb],&point,output,&proof));
    assert!(!check(&backend,[&ra,&rb],[&oa,&ob],[va,vb],&point,output+Scalar::new(1),&proof));
    let mut altered_point=point.clone(); altered_point[0]+=Scalar::new(1);
    assert!(!check(&backend,[&ra,&rb],[&oa,&ob],[va,vb],&altered_point,output,&proof));
    let mut wrong=proof.clone(); wrong.rounds[2].values[3]+=Scalar::new(1);
    assert!(!check(&backend,[&ra,&rb],[&oa,&ob],[va,vb],&point,output,&wrong));
    let mut short=proof.clone(); short.rounds.pop();
    assert!(!check(&backend,[&ra,&rb],[&oa,&ob],[va,vb],&point,output,&short));
    assert!(!check(&backend,[&ra,&rb],[&oa,&ob],[va+Scalar::new(1),vb],&point,output,&proof));
    let mut other=b.clone();other[0]+=Scalar::new(1);
    let (other_root,_)=backend.commit(&other,&mut backend.context()).unwrap();
    assert!(!check(&backend,[&ra,&other_root],[&oa,&ob],[va,vb],&point,output,&proof));
    assert!(mul_reduction::prove::<F,_>(&a,&b[..8],&point,&mut backend.context()).is_err());
}
