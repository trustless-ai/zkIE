//! Exact field Sub composed with Mul and a virtual claim via the Engine.
//! The test does not prove signed ranges, absence of wraparound, or float semantics.
use std::collections::HashMap;
use zkie_core::pcs::whir::{Backend, Parameters, Scalar};
use zkie_graph::composable::{ComputeState, Mul, Plan, State, Sub, Terminal, Virtual, Witness};
use zkie_graph::executable::{Phase, Program, Slot};

fn drive<'a>(p: &Program<State<'a>, &'static str>, s: &mut State<'a>, phase: Phase) -> Result<(), &'static str> {
    zkie_engine::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
}
fn compute(p: &Program<ComputeState, &'static str>, s: &mut ComputeState, phase: Phase) -> Result<(), &'static str> {
    zkie_engine::serial::execute_program(p, phase, s).map_err(|_| "dispatch")
}
fn plan() -> Plan {
    Plan::new(vec![
        Box::new(Sub { out: Slot(0), left: Slot(1), right: Slot(2) }),
        Box::new(Virtual { out: Slot(1), upstream: Slot(4) }),
        Box::new(Mul { out: Slot(4), left: Slot(3), right: Slot(5) }),
        Box::new(Terminal { slot: Slot(3) }),
        Box::new(Terminal { slot: Slot(5) }),
        Box::new(Terminal { slot: Slot(2) }),
    ], Slot(0), vec![(Slot(0), Slot(4))]).unwrap()
}

#[test]
fn serial_engine_proves_sub_mul_graph_and_rejects_changed_statement() {
    let backend = Backend::new(Parameters { version: 1, num_variables: 8, security_bits: 32, pow_bits: 10 }).unwrap();
    let a: Vec<_> = (0..256).map(Scalar::new).collect();
    let b: Vec<_> = (0..256).map(|i| Scalar::new(i + 2)).collect();
    let c: Vec<_> = (0..256).map(|i| Scalar::new(255 - i)).collect();
    let expected: Vec<_> = a.iter().zip(&b).zip(&c).map(|((x, y), z)| *x * *y - *z).collect();
    let mut roots = HashMap::new();
    let mut openings = HashMap::new();
    for (slot, table) in [(Slot(3), &a), (Slot(5), &b), (Slot(2), &c)] {
        let (root, data) = backend.commit(table, &mut backend.context()).unwrap();
        roots.insert(slot, root);
        openings.insert(slot, data);
    }
    let p = plan();
    let tables = p.compute(&[(Slot(3), &a), (Slot(5), &b), (Slot(2), &c)], compute).unwrap();
    assert_eq!(tables[&Slot(0)], expected);
    let witness = Witness { tables: tables.iter().map(|(slot, table)| (*slot, table.as_slice())).collect(), openings };
    let proof = p.prove(&backend, &roots, witness, &expected, drive).unwrap();
    plan().verify(&backend, &roots, &expected, &proof, drive).unwrap();

    let mut wrong_output = expected.clone();
    wrong_output[0] += Scalar::new(1);
    assert!(plan().verify(&backend, &roots, &wrong_output, &proof, drive).is_err());
    let mut wrong_roots = roots.clone();
    wrong_roots.insert(Slot(2), roots[&Slot(3)].clone());
    assert!(plan().verify(&backend, &wrong_roots, &expected, &proof, drive).is_err());
}
