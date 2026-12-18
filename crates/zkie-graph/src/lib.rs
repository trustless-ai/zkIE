//! Structural validation only. Validation does not establish proof soundness.
use std::collections::{HashSet, VecDeque};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct NodeId(pub usize);
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct PortId(pub usize);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NodeKind { Data, Op }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DataKind { Static, Dynamic, Virtual }
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum EdgeKind { Claim, Transcript }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction { Input, Output }
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Port { pub node: NodeId, pub kind: EdgeKind, pub direction: Direction }
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Edge { pub from: PortId, pub to: PortId, pub kind: EdgeKind }
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GraphError { InvalidNode, InvalidPort, DirectionMismatch, KindMismatch, InvalidClaimEndpoints, InvalidTranscriptTarget, DuplicateTranscriptPort, DuplicateEdge, Cycle }
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OrderError { Graph(GraphError), EmptyGraph, WrongLength, UnknownNode, DuplicateNode, DependencyViolation }
#[derive(Default)]
pub struct Graph { nodes: Vec<NodeKind>, ports: Vec<Port>, edges: Vec<Edge> }
impl Graph {
    /// Node IDs are local to this graph; this query does not authenticate data.
    /// Read an immutable port from a verifier-owned graph.
    pub fn port(&self, id: PortId) -> Option<Port> { self.ports.get(id.0).copied() }
    pub fn node_kind(&self, id: NodeId) -> Option<NodeKind> {
        self.nodes.get(id.0).copied()
    }
    /// Returns fixed graph edges, not runtime claims or proof authentication.
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.edges.iter().copied()
    }
    /// Validate a verifier-selected fixed order against both edge types.
    /// This does not establish that transcript wiring is cryptographically sound.
    pub fn validate_verifier_order(&self, order: &[NodeId]) -> Result<(), OrderError> {
        self.validate().map_err(OrderError::Graph)?;
        if self.nodes.is_empty() { return Err(OrderError::EmptyGraph); }
        if order.len() != self.nodes.len() { return Err(OrderError::WrongLength); }
        let mut position = vec![None; self.nodes.len()];
        for (index, id) in order.iter().enumerate() {
            let slot = position.get_mut(id.0).ok_or(OrderError::UnknownNode)?;
            if slot.replace(index).is_some() { return Err(OrderError::DuplicateNode); }
        }
        for edge in &self.edges {
            let from = self.ports[edge.from.0].node.0;
            let to = self.ports[edge.to.0].node.0;
            if position[from] >= position[to] { return Err(OrderError::DependencyViolation); }
        }
        Ok(())
    }
    pub fn add_node(&mut self, kind: NodeKind) -> NodeId {
        let id = NodeId(self.nodes.len()); self.nodes.push(kind); id
    }
    pub fn add_port(&mut self, port: Port) -> Result<PortId, GraphError> {
        if port.node.0 >= self.nodes.len() { return Err(GraphError::InvalidNode); }
        if self.nodes[port.node.0] == NodeKind::Op && port.kind == EdgeKind::Transcript
            && self.ports.iter().any(|p| p.node == port.node && p.kind == port.kind && p.direction == port.direction)
        { return Err(GraphError::DuplicateTranscriptPort); }
        let id = PortId(self.ports.len()); self.ports.push(port); Ok(id)
    }
    pub fn add_edge(&mut self, edge: Edge) -> Result<(), GraphError> {
        self.check_edge(edge)?;
        if self.edges.contains(&edge) { return Err(GraphError::DuplicateEdge); }
        self.edges.push(edge); Ok(())
    }
    fn check_edge(&self, edge: Edge) -> Result<(), GraphError> {
        let a = self.ports.get(edge.from.0).ok_or(GraphError::InvalidPort)?;
        let b = self.ports.get(edge.to.0).ok_or(GraphError::InvalidPort)?;
        if a.direction != Direction::Output || b.direction != Direction::Input { return Err(GraphError::DirectionMismatch); }
        if a.kind != edge.kind || b.kind != edge.kind { return Err(GraphError::KindMismatch); }
        if edge.kind == EdgeKind::Claim && self.nodes[a.node.0] == self.nodes[b.node.0] { return Err(GraphError::InvalidClaimEndpoints); }
        if edge.kind == EdgeKind::Transcript && self.nodes[b.node.0] != NodeKind::Op { return Err(GraphError::InvalidTranscriptTarget); }
        Ok(())
    }
    /// Check endpoints and acyclicity over the union of both dependency types.
    /// This cannot validate protocol security, claims, or terminal bindings.
    pub fn validate(&self) -> Result<(), GraphError> {
        let mut seen = HashSet::new();
        let mut degree = vec![0usize; self.nodes.len()];
        let mut next = vec![Vec::new(); self.nodes.len()];
        for &edge in &self.edges {
            self.check_edge(edge)?;
            if !seen.insert(edge) { return Err(GraphError::DuplicateEdge); }
            let a = self.ports[edge.from.0].node.0; let b = self.ports[edge.to.0].node.0;
            degree[b] += 1; next[a].push(b);
        }
        let mut queue: VecDeque<_> = degree.iter().enumerate().filter_map(|(i, d)| (*d == 0).then_some(i)).collect();
        let mut visited = 0;
        while let Some(i) = queue.pop_front() {
            visited += 1;
            for &j in &next[i] { degree[j] -= 1; if degree[j] == 0 { queue.push_back(j); } }
        }
        if visited == self.nodes.len() { Ok(()) } else { Err(GraphError::Cycle) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn port(g: &mut Graph, n: NodeId, kind: EdgeKind, direction: Direction) -> PortId {
        g.add_port(Port { node: n, kind, direction }).unwrap()
    }
    #[test] fn accepts_acyclic_claim_and_transcript_dependencies() {
        let mut g = Graph::default(); let d = g.add_node(NodeKind::Data); let o = g.add_node(NodeKind::Op);
        let a = port(&mut g,d,EdgeKind::Claim,Direction::Output); let b = port(&mut g,o,EdgeKind::Claim,Direction::Input);
        let c = port(&mut g,d,EdgeKind::Transcript,Direction::Output); let e = port(&mut g,o,EdgeKind::Transcript,Direction::Input);
        g.add_edge(Edge { from:a,to:b,kind:EdgeKind::Claim }).unwrap(); g.add_edge(Edge { from:c,to:e,kind:EdgeKind::Transcript }).unwrap();
        assert_eq!(g.validate(),Ok(()));
    }
    #[test] fn rejects_joint_cycle() {
        let mut g=Graph::default(); let d=g.add_node(NodeKind::Data); let o=g.add_node(NodeKind::Op);
        let a=port(&mut g,d,EdgeKind::Transcript,Direction::Output); let b=port(&mut g,o,EdgeKind::Transcript,Direction::Input);
        let c=port(&mut g,o,EdgeKind::Claim,Direction::Output); let e=port(&mut g,d,EdgeKind::Claim,Direction::Input);
        g.add_edge(Edge {from:a,to:b,kind:EdgeKind::Transcript}).unwrap(); g.add_edge(Edge {from:c,to:e,kind:EdgeKind::Claim}).unwrap();
        assert_eq!(g.validate(),Err(GraphError::Cycle));
    }
    #[test] fn rejects_bad_endpoints_and_duplicate() {
        let mut g=Graph::default(); let d=g.add_node(NodeKind::Data); let o=g.add_node(NodeKind::Op);
        assert_eq!(g.add_port(Port {node:NodeId(99),kind:EdgeKind::Claim,direction:Direction::Input}),Err(GraphError::InvalidNode));
        let a=port(&mut g,d,EdgeKind::Claim,Direction::Output); let b=port(&mut g,o,EdgeKind::Claim,Direction::Input);
        assert_eq!(g.add_edge(Edge {from:PortId(99),to:b,kind:EdgeKind::Claim}),Err(GraphError::InvalidPort));
        assert_eq!(g.add_edge(Edge {from:b,to:a,kind:EdgeKind::Claim}),Err(GraphError::DirectionMismatch));
        assert_eq!(g.add_edge(Edge {from:a,to:b,kind:EdgeKind::Transcript}),Err(GraphError::KindMismatch));
        let e=Edge {from:a,to:b,kind:EdgeKind::Claim};g.add_edge(e).unwrap();assert_eq!(g.add_edge(e),Err(GraphError::DuplicateEdge));
    }
    #[test] fn rejects_transcript_to_data_and_claim_between_ops() {
        let mut g=Graph::default();let d=g.add_node(NodeKind::Data);let a=g.add_node(NodeKind::Op);let b=g.add_node(NodeKind::Op);
        let x=port(&mut g,a,EdgeKind::Transcript,Direction::Output);let y=port(&mut g,d,EdgeKind::Transcript,Direction::Input);
        assert_eq!(g.add_edge(Edge {from:x,to:y,kind:EdgeKind::Transcript}),Err(GraphError::InvalidTranscriptTarget));
        let x=port(&mut g,a,EdgeKind::Claim,Direction::Output);let y=port(&mut g,b,EdgeKind::Claim,Direction::Input);
        assert_eq!(g.add_edge(Edge {from:x,to:y,kind:EdgeKind::Claim}),Err(GraphError::InvalidClaimEndpoints));
    }
    #[test] fn op_transcript_ports_are_unique_but_allow_fan_in_and_out() {
        let mut g = Graph::default();
        let a = g.add_node(NodeKind::Data); let b = g.add_node(NodeKind::Data);
        let op = g.add_node(NodeKind::Op); let downstream = g.add_node(NodeKind::Op);
        let out_a = port(&mut g, a, EdgeKind::Transcript, Direction::Output);
        let out_b = port(&mut g, b, EdgeKind::Transcript, Direction::Output);
        let input = port(&mut g, op, EdgeKind::Transcript, Direction::Input);
        let output = port(&mut g, op, EdgeKind::Transcript, Direction::Output);
        let dst = port(&mut g, downstream, EdgeKind::Transcript, Direction::Input);
        for from in [out_a, out_b] {
            g.add_edge(Edge { from, to: input, kind: EdgeKind::Transcript }).unwrap();
        }
        g.add_edge(Edge { from: output, to: dst, kind: EdgeKind::Transcript }).unwrap();
        let another = g.add_node(NodeKind::Op);
        let dst2 = port(&mut g, another, EdgeKind::Transcript, Direction::Input);
        g.add_edge(Edge { from: output, to: dst2, kind: EdgeKind::Transcript }).unwrap();
        for direction in [Direction::Input, Direction::Output] {
            assert_eq!(g.add_port(Port { node: op, kind: EdgeKind::Transcript, direction }),
                       Err(GraphError::DuplicateTranscriptPort));
        }
        assert_eq!(g.validate(), Ok(()));
    }

}

/// A claim is only a statement about an evaluation; it is not authenticated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Claim<P, V> {
    pub point: P,
    pub value: V,
}

/// Algebraically transform `(r, v)` into `(r, scale * v)`.
/// The caller must independently establish and bind the exact relation
/// `target = scale * source` and the scale; this operation proves neither.
/// It is not valid for rounded, truncated or independently quantized data.
pub fn scale_claim_assuming_exact_relation<P: Clone, V: Clone + std::ops::Mul<Output = V>>(
    claim: &Claim<P, V>, scale: &V,
) -> Claim<P, V> {
    Claim { point: claim.point.clone(), value: scale.clone() * claim.value.clone() }
}

/// Evaluates verifier-owned public data at the claim point. This is a terminal
/// consistency check, not a proof of the preceding computation relation.
pub fn check_public_terminal<P, V: PartialEq, E>(
    claim: &Claim<P, V>,
    evaluate_trusted_data: impl FnOnce(&P) -> Result<V, E>,
) -> Result<bool, E> {
    Ok(evaluate_trusted_data(&claim.point)? == claim.value)
}

#[cfg(test)]
mod public_terminal_tests {
    use super::*;

    // The coefficients belong to the verifier, never to the supplied claim.
    #[test]
    fn terminal_checks_claim_against_caller_owned_public_data() {
        let coefficients = [2_i64, 3, 1];
        let eval = |x: &i64| -> Result<i64, ()> {
            Ok(coefficients.iter().rev().fold(0, |acc, c| acc * x + c))
        };
        assert_eq!(check_public_terminal(&Claim { point: 2, value: 12 }, eval), Ok(true));
        assert_eq!(check_public_terminal(&Claim { point: 2, value: 13 }, eval), Ok(false));
        assert_eq!(check_public_terminal(&Claim { point: 3, value: 12 }, eval), Ok(false));
        assert_eq!(check_public_terminal(&Claim { point: 2, value: 12 }, |_| Err::<i64, _>("bad data")), Err("bad data"));
    }
}

/// Collect claims for the restricted, all-active case. This only checks that
/// every graph ClaimEdge is represented once; claims remain unauthenticated.
/// Inactive edges require a reviewed operator-specific verification protocol
/// and are deliberately unsupported by this collector.
pub struct AllActiveClaims<'g, P, V> {
    graph: &'g Graph,
    claims: std::collections::HashMap<Edge, Claim<P, V>>,
}

#[derive(Debug, Eq, PartialEq)]
pub enum ClaimCollectionError { NotClaimEdge, UnknownEdge, DuplicateEdge, MissingClaims }

impl<'g, P, V> AllActiveClaims<'g, P, V> {
    pub fn new(graph: &'g Graph) -> Result<Self, GraphError> {
        graph.validate()?;
        Ok(Self { graph, claims: std::collections::HashMap::new() })
    }

    pub fn insert(&mut self, edge: Edge, claim: Claim<P, V>) -> Result<(), ClaimCollectionError> {
        if edge.kind != EdgeKind::Claim { return Err(ClaimCollectionError::NotClaimEdge); }
        if !self.graph.edges().any(|existing| existing == edge) { return Err(ClaimCollectionError::UnknownEdge); }
        match self.claims.entry(edge) {
            std::collections::hash_map::Entry::Vacant(entry) => { entry.insert(claim); Ok(()) }
            std::collections::hash_map::Entry::Occupied(_) => Err(ClaimCollectionError::DuplicateEdge),
        }
    }

    /// Consume only when all fixed ClaimEdges have supplied one claim.
    pub fn complete(self) -> Result<std::collections::HashMap<Edge, Claim<P, V>>, ClaimCollectionError> {
        if self.graph.edges().filter(|edge| edge.kind == EdgeKind::Claim).count() != self.claims.len() {
            return Err(ClaimCollectionError::MissingClaims);
        }
        Ok(self.claims)
    }
}

#[cfg(test)]
mod active_claim_tests {
    use super::*;
    #[test]
    fn requires_exact_all_active_claim_edges_without_authenticating_values() {
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data); let op = graph.add_node(NodeKind::Op);
        let claim_out = graph.add_port(Port { node: data, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let claim_in = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        let transcript_out = graph.add_port(Port { node: data, kind: EdgeKind::Transcript, direction: Direction::Output }).unwrap();
        let transcript_in = graph.add_port(Port { node: op, kind: EdgeKind::Transcript, direction: Direction::Input }).unwrap();
        let claim_edge = Edge { from: claim_out, to: claim_in, kind: EdgeKind::Claim };
        let transcript_edge = Edge { from: transcript_out, to: transcript_in, kind: EdgeKind::Transcript };
        graph.add_edge(claim_edge).unwrap(); graph.add_edge(transcript_edge).unwrap();
        assert_eq!(AllActiveClaims::<i32, i32>::new(&graph).unwrap().complete(), Err(ClaimCollectionError::MissingClaims));
        let mut set = AllActiveClaims::new(&graph).unwrap();
        assert_eq!(set.insert(transcript_edge, Claim { point: 1, value: 3 }), Err(ClaimCollectionError::NotClaimEdge));
        let unknown = Edge { from: PortId(999), to: claim_in, kind: EdgeKind::Claim };
        assert_eq!(set.insert(unknown, Claim { point: 1, value: 3 }), Err(ClaimCollectionError::UnknownEdge));
        assert_eq!(set.insert(claim_edge, Claim { point: 1, value: 3 }), Ok(()));
        assert_eq!(set.insert(claim_edge, Claim { point: 2, value: 4 }), Err(ClaimCollectionError::DuplicateEdge));
        let entries = set.complete().unwrap();
        assert_eq!(entries.get(&claim_edge), Some(&Claim { point: 1, value: 3 }));
    }
}

/// Independently evaluate a verifier-owned public table at the supplied claim
/// point. This helper does not authorize public termination for any ProofDAG,
/// authenticate private commitments, or verify a computation relation.
pub fn check_public_multilinear_terminal<F>(
    table: &[F], claim: &Claim<Vec<F>, F>,
) -> Result<bool, zkie_core::multilinear::EvaluationError>
where
    F: zkie_core::multilinear::Ring + PartialEq,
{
    check_public_terminal(claim, |point| zkie_core::multilinear::evaluate(table, point))
}

#[cfg(test)]
mod public_multilinear_tests {
    use super::*;
    use std::ops::{Add, Mul, Sub};
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct F(u32); // Test fixture only, not a production field selection.
    impl Add for F { type Output = Self; fn add(self, rhs: Self) -> Self { F((self.0 + rhs.0) % 17) } }
    impl Sub for F { type Output = Self; fn sub(self, rhs: Self) -> Self { F((self.0 + 17 - rhs.0) % 17) } }
    impl Mul for F { type Output = Self; fn mul(self, rhs: Self) -> Self { F((self.0 * rhs.0) % 17) } }
    impl zkie_core::multilinear::Ring for F { fn one() -> Self { F(1) } }
    #[test]
    fn exact_scaling_commutes_with_multilinear_evaluation() {
        let table = [F(1), F(2), F(4), F(8)];
        for scale in [F(0), F(1), F(3), F(16)] {
            let scaled_table: Vec<_> = table.iter().map(|value| scale * *value).collect();
            for point in [vec![F(0), F(0)], vec![F(1), F(1)], vec![F(2), F(3)]] {
                let value = zkie_core::multilinear::evaluate(&table, &point).unwrap();
                let original = Claim { point: point.clone(), value };
                let transformed = scale_claim_assuming_exact_relation(&original, &scale);
                assert_eq!(transformed.point, point);
                assert_eq!(check_public_multilinear_terminal(&scaled_table, &transformed), Ok(true));
            }
        }
    }
    #[test]
    fn scale_does_not_authorize_a_nonmatching_target() {
        let original = Claim { point: vec![F(2), F(3)], value: F(13) };
        let transformed = scale_claim_assuming_exact_relation(&original, &F(3));
        let mut independently_modified_table = [F(3), F(6), F(12), F(7)];
        independently_modified_table[0] = F(4);
        assert_eq!(check_public_multilinear_terminal(&independently_modified_table, &transformed), Ok(false));
    }
    #[test]
    fn evaluates_verifier_table_and_rejects_wrong_claim_or_shape() {
        let trusted = [F(1), F(2), F(4), F(8)];
        assert_eq!(check_public_multilinear_terminal(&trusted, &Claim { point: vec![F(2), F(3)], value: F(13) }), Ok(true));
        assert_eq!(check_public_multilinear_terminal(&trusted, &Claim { point: vec![F(3), F(2)], value: F(13) }), Ok(false));
        assert_eq!(check_public_multilinear_terminal(&trusted, &Claim { point: vec![F(2), F(3)], value: F(12) }), Ok(false));
        assert_eq!(check_public_multilinear_terminal(&trusted, &Claim { point: vec![F(2)], value: F(13) }), Err(zkie_core::multilinear::EvaluationError::InvalidTableLength));
    }
}


/// A committed DataNode terminal configured by the verifier. The commitment
/// must have been bound according to the protocol before relevant challenges.
/// Virtual nodes do not have PCS commitments and are not represented here.
pub struct CommittedTerminal<C> {
    pub kind: CommittedKind,
    commitment: C,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommittedKind { Static, Dynamic }

#[derive(Debug, Eq, PartialEq)]
pub enum TerminalError<E> {
    EmptyClaims,
    OpeningCountMismatch,
    OpeningRejected { index: usize, source: E },
}

impl<C> CommittedTerminal<C> {
    /// Construct only from a verifier-selected, protocol-bound commitment;
    /// merely receiving a root from a proof does not make it trusted.
    pub fn new(kind: CommittedKind, expected_commitment: C) -> Self {
        Self { kind, commitment: expected_commitment }
    }

    /// Every expected claim comes from verifier-replayed and authenticated
    /// upstream logic. Openings are untrusted; this function does not replay
    /// transcripts, establish upstream claims, or check graph completeness.
    pub fn verify<V: zkie_core::OpeningVerifier<Commitment = C>>(
        &self, verifier: &V, expected_claims: &[Claim<V::Point, V::Value>], openings: &[V::Opening],
        context: &mut V::Context,
    ) -> Result<(), TerminalError<V::Error>> {
        if expected_claims.is_empty() { return Err(TerminalError::EmptyClaims); }
        if expected_claims.len() != openings.len() { return Err(TerminalError::OpeningCountMismatch); }
        for (index, (claim, opening)) in expected_claims.iter().zip(openings).enumerate() {
            verifier.verify_opening(&self.commitment, &claim.point, &claim.value, opening, context)
                .map_err(|source| TerminalError::OpeningRejected { index, source })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod committed_terminal_tests {
    use super::*;
    use std::cell::Cell;
    use std::ops::{Add, Mul, Sub};
    use zkie_core::OpeningVerifier;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct F(u32); // Test-only F_17. The "commitment" below is the public table.
    impl Add for F { type Output = Self; fn add(self, rhs: Self) -> Self { F((self.0 + rhs.0) % 17) } }
    impl Sub for F { type Output = Self; fn sub(self, rhs: Self) -> Self { F((self.0 + 17 - rhs.0) % 17) } }
    impl Mul for F { type Output = Self; fn mul(self, rhs: Self) -> Self { F((self.0 * rhs.0) % 17) } }
    impl zkie_core::multilinear::Ring for F { fn one() -> Self { F(1) } }

    // An actual transparent public-table check, not a cryptographic PCS.
    struct PublicTableVerifier { calls: Cell<usize> }
    impl OpeningVerifier for PublicTableVerifier {
        type Commitment = Vec<F>; type Point = Vec<F>; type Value = F; type Opening = (); type Error = &'static str; type Context = ();
        fn verify_opening(&self, table: &Vec<F>, point: &Vec<F>, value: &F, _: &(), _: &mut ()) -> Result<(), Self::Error> {
            self.calls.set(self.calls.get() + 1);
            let expected = zkie_core::multilinear::evaluate(table, point).map_err(|_| "shape")?;
            if expected == *value { Ok(()) } else { Err("mismatch") }
        }
    }
    fn claims() -> Vec<Claim<Vec<F>, F>> {
        vec![Claim { point: vec![F(2), F(3)], value: F(13) }, Claim { point: vec![F(0), F(1)], value: F(4) }]
    }
    #[test]
    fn committed_terminal_checks_every_verifier_claim_against_the_same_expected_root() {
        let verifier = PublicTableVerifier { calls: Cell::new(0) };
        for kind in [CommittedKind::Static, CommittedKind::Dynamic] {
            let terminal = CommittedTerminal::new(kind, vec![F(1), F(2), F(4), F(8)]);
            assert_eq!(terminal.verify(&verifier, &claims(), &[(), ()], &mut ()), Ok(()));
        }
        assert_eq!(verifier.calls.get(), 4);
        let other_root = CommittedTerminal::new(CommittedKind::Static, vec![F(1), F(2), F(5), F(8)]);
        assert_eq!(other_root.verify(&verifier, &claims(), &[(), ()], &mut ()), Err(TerminalError::OpeningRejected { index: 0, source: "mismatch" }));
    }
    #[test]
    fn committed_terminal_rejects_missing_extra_or_wrong_claims_and_openings() {
        let verifier = PublicTableVerifier { calls: Cell::new(0) };
        let terminal = CommittedTerminal::new(CommittedKind::Dynamic, vec![F(1), F(2), F(4), F(8)]);
        assert_eq!(terminal.verify(&verifier, &[], &[], &mut ()), Err(TerminalError::EmptyClaims));
        assert_eq!(terminal.verify(&verifier, &claims(), &[()], &mut ()), Err(TerminalError::OpeningCountMismatch));
        assert_eq!(terminal.verify(&verifier, &claims(), &[(), (), ()], &mut ()), Err(TerminalError::OpeningCountMismatch));
        assert_eq!(verifier.calls.get(), 0);
        let mut wrong = claims(); wrong[1].value = F(5);
        assert_eq!(terminal.verify(&verifier, &wrong, &[(), ()], &mut ()), Err(TerminalError::OpeningRejected { index: 1, source: "mismatch" }));
        let mut wrong = claims(); wrong[0].point = vec![F(3), F(2)];
        assert_eq!(terminal.verify(&verifier, &wrong, &[(), ()], &mut ()), Err(TerminalError::OpeningRejected { index: 0, source: "mismatch" }));
    }
}


/// Fail-closed verification of one product-sum reduction and both terminal
/// openings. This is a component boundary, not a graph or model verifier.
/// The caller must select and bind both expected commitments, their roles,
/// the application statement and protocol/field configuration in `context`
/// before invoking this function. `expected_sum` is verifier-owned. The same
/// context is advanced through sumcheck and the two ordered openings; discard
/// it on failure. Neither commitment publication nor graph routing is implied.
#[derive(Debug, PartialEq, Eq)]
pub enum ProductTerminalError<E> {
    Reduction(zkie_core::product_sumcheck::Error),
    Opening { index: usize, source: E },
    ProductMismatch,
}

pub fn verify_product_sumcheck_terminals<F, V>(
    verifier: &V,
    expected_commitments: [&V::Commitment; 2],
    expected_sum: &F::Element,
    variables: usize,
    proof: &zkie_core::product_sumcheck::Proof<F::Element>,
    terminal_values: [&F::Element; 2],
    openings: [&V::Opening; 2],
    context: &mut V::Context,
) -> Result<(), ProductTerminalError<V::Error>>
where
    F: zkie_core::product_sumcheck::ProductField,
    V: zkie_core::OpeningVerifier<Point = Vec<F::Element>, Value = F::Element>,
    V::Context: zkie_core::Transcript<Challenge = F::Element>,
{
    let terminal = zkie_core::product_sumcheck::verify::<F, _>(variables, expected_sum, proof, context)
        .map_err(ProductTerminalError::Reduction)?;
    for index in 0..2 {
        verifier.verify_opening(expected_commitments[index], &terminal.point, terminal_values[index], openings[index], context)
            .map_err(|source| ProductTerminalError::Opening { index, source })?;
    }
    if F::mul(terminal_values[0], terminal_values[1]) != terminal.product {
        return Err(ProductTerminalError::ProductMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod product_terminal_tests {
    use super::*;
    use std::cell::Cell;
    use zkie_core::{OpeningVerifier, Transcript};
    struct F;
    impl zkie_core::sumcheck::Field for F {
        type Element = u32;
        fn zero() -> u32 { 0 }
        fn add(a: &u32,b: &u32) -> u32 { (a+b)%17 }
        fn sub(a: &u32,b: &u32) -> u32 { (a+17-b)%17 }
        fn mul(a: &u32,b: &u32) -> u32 { (a*b)%17 }
        fn encode(a: &u32) -> Vec<u8> { a.to_le_bytes().to_vec() }
    }
    impl zkie_core::product_sumcheck::ProductField for F { fn inverse_two() -> u32 { 9 } }
    struct TestContext;
    impl Transcript for TestContext {
        type Challenge = u32;
        fn append(&mut self, _: &[u8], _: &[u8]) {}
        fn challenge(&mut self, _: &[u8]) -> u32 { 2 }
    }
    struct Open(Cell<usize>);
    impl OpeningVerifier for Open {
        type Commitment = u32; type Point = Vec<u32>; type Value = u32;
        type Opening = (); type Error = (); type Context = TestContext;
        fn verify_opening(&self, commitment: &u32, point: &Vec<u32>, value: &u32, _: &(), _: &mut TestContext) -> Result<(), ()> {
            self.0.set(self.0.get()+1);
            if point.is_empty() && commitment == value { Ok(()) } else { Err(()) }
        }
    }
    #[test]
    fn requires_both_openings_and_their_product() {
        let v = Open(Cell::new(0));
        let proof = zkie_core::product_sumcheck::Proof { rounds: vec![] };
        let check = |sum, right| verify_product_sumcheck_terminals::<F,_>(&v, [&2,&right], &sum, 0, &proof, [&2,&3], [&(),&()], &mut TestContext);
        assert_eq!(check(6,3), Ok(()));
        assert_eq!(v.0.get(),2);
        assert_eq!(check(7,3), Err(ProductTerminalError::ProductMismatch));
        assert_eq!(check(6,4), Err(ProductTerminalError::Opening { index: 1, source: () }));
        assert_eq!(v.0.get(),6);
    }
}

pub mod public_lookup;

/// Reviewed elementwise multiplication reduction; terminal authentication is separate.
pub mod mul_node;

/// Executable data-terminal operations, independent of a concrete PCS.
pub mod data_node;

/// Caller-configured executable graph nodes.
pub mod executable;

/// Exact addition node and its linear evaluation relation.
pub mod add_node;

/// Reviewed arithmetic proof nodes with authenticated terminal obligations.
pub mod arithmetic_program;

pub mod composable;
