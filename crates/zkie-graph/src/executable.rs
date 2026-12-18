//! Node dispatch for an explicitly configured, reviewed graph.
//!
//! A successful dispatch only means each node returned success. In particular,
//! an implementation must fail closed when any relation, claim, or terminal
//! authentication is missing. This module does not define graph routing,
//! transcript aggregation, or a proof protocol.
use crate::{EdgeKind, Graph, NodeId, NodeKind, OrderError, PortId};
use std::collections::HashMap;

/// Shared logical value/claim selected by the verifier-owned program.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Slot(pub usize);

/// Generic dispatch adapter for graph execution, not a second operator relation.
/// Node implementations own their mathematical and proof semantics; context is
/// owned by the caller, so dispatch does not know the operator or backend.
pub trait ExecutableNode<C> {
    type Error;
    fn kind(&self) -> NodeKind;
    /// Each Claim port used by this node must declare its exact shared slot.
    fn claim_ports(&self) -> Vec<(PortId, Slot)> { Vec::new() }
    fn compute(&self, context: &mut C) -> Result<(), Self::Error>;
    fn prove(&self, context: &mut C) -> Result<(), Self::Error>;
    fn verify(&self, context: &mut C) -> Result<(), Self::Error>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase { Compute, Prove, Verify }

#[derive(Debug, PartialEq, Eq)]
pub enum BuildError { Order(OrderError), DuplicateNode, MissingNode, WrongKind, InvalidWiring }

#[derive(Debug, PartialEq, Eq)]
pub enum DispatchError<E> { UnknownNode, Node(E) }

/// All nodes and the exact order are supplied by the caller, not by a proof.
/// Construct separate programs for different phase orders when necessary.
pub struct Program<C, E> {
    graph: Graph,
    order: Vec<NodeId>,
    nodes: HashMap<NodeId, Box<dyn ExecutableNode<C, Error = E>>>,
}
impl<C, E> Program<C, E> {
    pub fn new(graph: Graph, order: Vec<NodeId>, nodes: Vec<(NodeId, Box<dyn ExecutableNode<C, Error = E>>)>) -> Result<Self, BuildError> {
        graph.validate_verifier_order(&order).map_err(BuildError::Order)?;
        let mut implementations = HashMap::new();
        for (id, node) in nodes {
            if graph.node_kind(id) != Some(node.kind()) { return Err(BuildError::WrongKind); }
            if implementations.insert(id, node).is_some() { return Err(BuildError::DuplicateNode); }
        }
        if implementations.len() != order.len() || order.iter().any(|id| !implementations.contains_key(id)) {
            return Err(BuildError::MissingNode);
        }
        let mut ports = HashMap::new();
        for (id, node) in &implementations {
            for (port, slot) in node.claim_ports() {
                let spec = graph.port(port).ok_or(BuildError::InvalidWiring)?;
                if spec.node != *id || spec.kind != EdgeKind::Claim || ports.insert(port, slot).is_some() {
                    return Err(BuildError::InvalidWiring);
                }
            }
        }
        for edge in graph.edges().filter(|edge| edge.kind == EdgeKind::Claim) {
            let from = ports.get(&edge.from).ok_or(BuildError::InvalidWiring)?;
            let to = ports.get(&edge.to).ok_or(BuildError::InvalidWiring)?;
            if from != to { return Err(BuildError::InvalidWiring); }
        }
        Ok(Self { graph, order, nodes: implementations })
    }
    pub fn graph(&self) -> &Graph { &self.graph }
    pub fn order(&self) -> &[NodeId] { &self.order }
    pub fn run_node(&self, id: NodeId, phase: Phase, context: &mut C) -> Result<(), DispatchError<E>> {
        let node = self.nodes.get(&id).ok_or(DispatchError::UnknownNode)?;
        match phase {
            Phase::Compute => node.compute(context),
            Phase::Prove => node.prove(context),
            Phase::Verify => node.verify(context),
        }.map_err(DispatchError::Node)
    }
}
