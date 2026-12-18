//! Dispatch only: reviewed implementations must verify the complete relation,
//! statement, graph, transcript, claims and all authenticated terminals.
use std::collections::HashMap;
use std::hash::Hash;

/// Implementations are installed by the verifier, never selected as code by a proof.
pub trait ReviewedVerifier<S, P, E> {
    fn verify(&self, expected_statement: &S, proof: &P) -> Result<(), E>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum DispatchError<E> {
    UnknownProofDag,
    Rejected(E),
}

pub struct VerifierRegistry<I, S, P, E> {
    implementations: HashMap<I, Box<dyn ReviewedVerifier<S, P, E>>>,
}

impl<I: Eq + Hash, S, P, E> Default for VerifierRegistry<I, S, P, E> {
    fn default() -> Self { Self { implementations: HashMap::new() } }
}

impl<I: Eq + Hash, S, P, E> VerifierRegistry<I, S, P, E> {
    /// Only trusted setup may register reviewed implementations. Replacing a
    /// registered identity is rejected rather than silently changing its meaning.
    pub fn register(&mut self, id: I, implementation: Box<dyn ReviewedVerifier<S, P, E>>) -> Result<(), ()> {
        use std::collections::hash_map::Entry;
        match self.implementations.entry(id) {
            Entry::Vacant(entry) => { entry.insert(implementation); Ok(()) }
            Entry::Occupied(_) => Err(()),
        }
    }

    pub fn verify(&self, id: &I, expected_statement: &S, proof: &P) -> Result<(), DispatchError<E>> {
        let verifier = self.implementations.get(id).ok_or(DispatchError::UnknownProofDag)?;
        verifier.verify(expected_statement, proof).map_err(DispatchError::Rejected)
    }
}


/// Verifier-owned fixed order for the restricted all-active case. The caller
/// must select a reviewed graph, order and node verification implementation;
/// structure/coverage alone does not establish proof soundness.
pub struct AllActivePlan<'g> {
    graph: &'g zkie_graph::Graph,
    order: Vec<zkie_graph::NodeId>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PlanError<E> {
    Order(zkie_graph::OrderError),
    Claim(zkie_graph::ClaimCollectionError),
    UnknownNodeProof(zkie_graph::NodeId),
    DuplicateNodeProof(zkie_graph::NodeId),
    MissingNodeProof(zkie_graph::NodeId),
    NodeRejected { node: zkie_graph::NodeId, source: E },
}

impl<'g> AllActivePlan<'g> {
    pub fn new(graph: &'g zkie_graph::Graph, order: Vec<zkie_graph::NodeId>) -> Result<Self, zkie_graph::OrderError> {
        graph.validate_verifier_order(&order)?;
        Ok(Self { graph, order })
    }

    /// Inputs are untrusted. Reject missing, extra, duplicate and inactive
    /// claims/proofs before invoking any node. The verifier-owned callback must
    /// check its actual node relation and all relevant claim/terminal bindings.
    /// Every callback sees the same immutable claims. Context aggregation and
    /// protocol-specific transcript replay are intentionally not selected here.
    pub fn verify<S, P, X, Y, C, E>(
        &self, expected_statement: &S,
        node_proofs: impl IntoIterator<Item = (zkie_graph::NodeId, P)>,
        claims: impl IntoIterator<Item = (zkie_graph::Edge, zkie_graph::Claim<X, Y>)>,
        context: &mut C,
        mut verify_node: impl FnMut(zkie_graph::NodeId, zkie_graph::NodeKind, &S, &P,
            &HashMap<zkie_graph::Edge, zkie_graph::Claim<X, Y>>, &mut C) -> Result<(), E>,
    ) -> Result<(), PlanError<E>> {
        let mut proofs = HashMap::new();
        for (node, proof) in node_proofs {
            if self.graph.node_kind(node).is_none() { return Err(PlanError::UnknownNodeProof(node)); }
            if proofs.insert(node, proof).is_some() { return Err(PlanError::DuplicateNodeProof(node)); }
        }
        for node in &self.order {
            if !proofs.contains_key(node) { return Err(PlanError::MissingNodeProof(*node)); }
        }
        let mut collected = zkie_graph::AllActiveClaims::new(self.graph)
            .map_err(|e| PlanError::Order(zkie_graph::OrderError::Graph(e)))?;
        for (edge, claim) in claims { collected.insert(edge, claim).map_err(PlanError::Claim)?; }
        let claims = collected.complete().map_err(PlanError::Claim)?;
        for node in &self.order {
            let kind = self.graph.node_kind(*node).expect("validated immutable graph");
            let proof = proofs.get(node).expect("proofs checked above");
            verify_node(*node, kind, expected_statement, proof, &claims, context)
                .map_err(|source| PlanError::NodeRejected { node: *node, source })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Deliberately not a proof protocol; only exercises dispatch and ownership.
    struct ExactStatement;
    impl ReviewedVerifier<u8, u8, &'static str> for ExactStatement {
        fn verify(&self, statement: &u8, proof: &u8) -> Result<(), &'static str> {
            if statement == proof { Ok(()) } else { Err("statement mismatch") }
        }
    }

    #[test]
    fn dispatch_is_whitelisted_and_uses_verifier_statement() {
        let mut registry = VerifierRegistry::default();
        assert_eq!(registry.register(1_u8, Box::new(ExactStatement)), Ok(()));
        assert_eq!(registry.register(1_u8, Box::new(ExactStatement)), Err(()));
        assert_eq!(registry.verify(&2, &7, &7), Err(DispatchError::UnknownProofDag));
        assert_eq!(registry.verify(&1, &7, &8), Err(DispatchError::Rejected("statement mismatch")));
        assert_eq!(registry.verify(&1, &7, &7), Ok(()));
    }

    // A fully public, deterministic fixture tests plumbing only: it is not a
    // zero-knowledge proof and makes no statement about a private model.
    struct PublicStatement { coefficients: [i64; 2], expected_output: i64 }
    struct PublicProof { claim: zkie_graph::Claim<i64, i64>, output: i64 }
    struct PublicRelation;
    impl ReviewedVerifier<PublicStatement, PublicProof, &'static str> for PublicRelation {
        fn verify(&self, statement: &PublicStatement, proof: &PublicProof) -> Result<(), &'static str> {
            if proof.output != statement.expected_output { return Err("statement"); }
            if proof.claim.value.checked_add(proof.claim.point) != Some(proof.output) { return Err("relation"); }
            let valid = zkie_graph::check_public_terminal(&proof.claim, |point| {
                statement.coefficients[1].checked_mul(*point)
                    .and_then(|v| v.checked_add(statement.coefficients[0])).ok_or("overflow")
            })?;
            if !valid { return Err("terminal"); }
            Ok(())
        }
    }

    #[test]
    fn public_fixture_requires_statement_relation_and_terminal() {
        let mut registry = VerifierRegistry::default();
        registry.register(1_u8, Box::new(PublicRelation)).unwrap();
        let statement = PublicStatement { coefficients: [2, 3], expected_output: 10 };
        let proof = PublicProof { claim: zkie_graph::Claim { point: 2, value: 8 }, output: 10 };
        assert_eq!(registry.verify(&1, &statement, &proof), Ok(()));
        let bad_statement = PublicStatement { coefficients: [2, 3], expected_output: 11 };
        assert_eq!(registry.verify(&1, &bad_statement, &proof), Err(DispatchError::Rejected("statement")));
        let bad_relation = PublicProof { claim: zkie_graph::Claim { point: 3, value: 8 }, output: 10 };
        assert_eq!(registry.verify(&1, &statement, &bad_relation), Err(DispatchError::Rejected("relation")));
        let bad_terminal = PublicStatement { coefficients: [3, 3], expected_output: 10 };
        assert_eq!(registry.verify(&1, &bad_terminal, &proof), Err(DispatchError::Rejected("terminal")));
        assert_eq!(registry.verify(&2, &statement, &proof), Err(DispatchError::UnknownProofDag));
    }


    #[test]
    fn graph_data_and_public_verifier_remain_independent() {
        use crate::witness::{GraphWitness, NodeAccessError, ComputeError, Origin};
        use zkie_graph::{Graph, NodeId, NodeKind};
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data);
        let op = graph.add_node(NodeKind::Op);
        let mut witness = GraphWitness::new(&graph).unwrap();
        witness.insert_hint(data, 8_i64).unwrap();
        assert_eq!(witness.get(op), Err(NodeAccessError::NotDataNode));
        assert_eq!(witness.get(NodeId(999)), Err(NodeAccessError::UnknownNode));
        assert_eq!(witness.get_or_try_compute(op, || -> Result<i64, ()> { panic!("must not compute") }),
                   Err(ComputeError::Node(NodeAccessError::NotDataNode)));
        let (value, origin) = witness.get(data).unwrap().unwrap();
        assert_eq!(origin, Origin::Hint);
        let proof = PublicProof { claim: zkie_graph::Claim { point: 2, value: *value }, output: 10 };
        let mut registry = VerifierRegistry::default();
        registry.register(1_u8, Box::new(PublicRelation)).unwrap();
        let correct = PublicStatement { coefficients: [2, 3], expected_output: 10 };
        let different_public_data = PublicStatement { coefficients: [3, 3], expected_output: 10 };
        assert_eq!(registry.verify(&1, &correct, &proof), Ok(()));
        assert_eq!(registry.verify(&1, &different_public_data, &proof), Err(DispatchError::Rejected("terminal")));
    }


    #[test]
    fn complete_claim_coverage_is_not_terminal_authentication() {
        use zkie_graph::{AllActiveClaims, Claim, Direction, Edge, EdgeKind, Graph, NodeKind, Port};
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data); let op = graph.add_node(NodeKind::Op);
        let from = graph.add_port(Port { node: data, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let to = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        let edge = Edge { from, to, kind: EdgeKind::Claim }; graph.add_edge(edge).unwrap();
        let mut claims = AllActiveClaims::new(&graph).unwrap();
        claims.insert(edge, Claim { point: 2, value: 7 }).unwrap();
        let claim = claims.complete().unwrap().remove(&edge).unwrap();
        // Coverage alone accepts this claim; a separately reviewed verifier
        // still has to check both its relation and trusted public terminal.
        let proof = PublicProof { claim, output: 9 };
        let statement = PublicStatement { coefficients: [2, 3], expected_output: 9 };
        let mut registry = VerifierRegistry::default();
        registry.register(1_u8, Box::new(PublicRelation)).unwrap();
        assert_eq!(registry.verify(&1, &statement, &proof), Err(DispatchError::Rejected("terminal")));
    }


    // Public arithmetic fixture checks scheduling and propagation, not a
    // cryptographic proof, trusted graph registration, or hidden witness.
    #[test]
    fn all_active_plan_checks_coverage_order_and_verifier_errors() {
        use zkie_graph::{Claim, Direction, Edge, EdgeKind, Graph, NodeId, NodeKind, OrderError, Port};
        let mut graph = Graph::default();
        let input = graph.add_node(NodeKind::Data); let op = graph.add_node(NodeKind::Op); let output = graph.add_node(NodeKind::Data);
        let a = graph.add_port(Port { node: input, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let b = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        let c = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let d = graph.add_port(Port { node: output, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        let edge_in = Edge { from: a, to: b, kind: EdgeKind::Claim };
        let edge_out = Edge { from: c, to: d, kind: EdgeKind::Claim };
        graph.add_edge(edge_in).unwrap(); graph.add_edge(edge_out).unwrap();
        assert!(matches!(AllActivePlan::new(&graph, vec![op, input, output]), Err(OrderError::DependencyViolation)));
        assert!(matches!(AllActivePlan::new(&graph, vec![input, op, op]), Err(OrderError::DuplicateNode)));
        assert!(matches!(AllActivePlan::new(&graph, vec![input, op, NodeId(99)]), Err(OrderError::UnknownNode)));
        let plan = AllActivePlan::new(&graph, vec![input, op, output]).unwrap();
        let proofs = vec![(input, ()), (op, ()), (output, ())];
        let claims = vec![(edge_in, Claim { point: 0, value: 2 }), (edge_out, Claim { point: 0, value: 6 })];
        let mut visited = Vec::new();
        let check = |node, _kind, statement: &(i32, i32), _: &(), claims: &HashMap<Edge, Claim<i32, i32>>, visited: &mut Vec<NodeId>| -> Result<(), &'static str> {
            visited.push(node);
            let x = claims.get(&edge_in).ok_or("missing input")?.value;
            let y = claims.get(&edge_out).ok_or("missing output")?.value;
            if node == input && x != statement.0 { return Err("input"); }
            if node == op && x * 3 != y { return Err("relation"); }
            if node == output && y != statement.1 { return Err("output"); }
            Ok(())
        };
        assert_eq!(plan.verify(&(2, 6), proofs.clone(), claims.clone(), &mut visited, check), Ok(()));
        assert_eq!(visited, vec![input, op, output]);
        visited.clear();
        assert_eq!(plan.verify(&(2, 6), proofs.clone(), claims[..1].to_vec(), &mut visited, check), Err(PlanError::Claim(zkie_graph::ClaimCollectionError::MissingClaims)));
        assert!(visited.is_empty());
        assert_eq!(plan.verify(&(2, 6), proofs[..2].to_vec(), claims.clone(), &mut visited, check), Err(PlanError::MissingNodeProof(output)));
        assert!(visited.is_empty());
        let mut duplicate = proofs.clone(); duplicate.push((input, ()));
        assert_eq!(plan.verify(&(2, 6), duplicate, claims.clone(), &mut visited, check), Err(PlanError::DuplicateNodeProof(input)));
        let mut unknown = proofs.clone(); unknown.push((NodeId(99), ()));
        assert_eq!(plan.verify(&(2, 6), unknown, claims.clone(), &mut visited, check), Err(PlanError::UnknownNodeProof(NodeId(99))));
        let invalid_relation = vec![(edge_in, Claim { point: 0, value: 2 }), (edge_out, Claim { point: 0, value: 7 })];
        assert_eq!(plan.verify(&(2, 6), proofs, invalid_relation, &mut visited, check), Err(PlanError::NodeRejected { node: op, source: "relation" }));
        assert_eq!(visited, vec![input, op]);
    }

}
