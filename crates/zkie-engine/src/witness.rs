//! Per-execution witness preparation. A Hint is untrusted input to proving;
//! preserving it does not establish any computation or binding relation.
use std::collections::{hash_map::Entry, HashMap};
use std::hash::Hash;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Origin { Hint, Computed }

struct Value<V> { value: V, origin: Origin }

/// Owned by one inference/prove execution; no cross-execution cache is implied.
pub struct WitnessStore<K, V> { values: HashMap<K, Value<V>> }

impl<K, V> Default for WitnessStore<K, V> {
    fn default() -> Self { Self { values: HashMap::new() } }
}

impl<K: Eq + Hash, V> WitnessStore<K, V> {
    /// Insert native inference boundary data once. Never replace any existing
    /// value: duplicates or hints arriving after computation require explicit
    /// handling by the caller, not an implicit change of witness.
    pub fn insert_hint(&mut self, key: K, value: V) -> Result<(), V> {
        match self.values.entry(key) {
            Entry::Vacant(entry) => { entry.insert(Value { value, origin: Origin::Hint }); Ok(()) }
            Entry::Occupied(_) => Err(value),
        }
    }

    /// Compute only absent data. If computation fails no entry is installed.
    pub fn get_or_try_compute<E>(
        &mut self, key: K, compute: impl FnOnce() -> Result<V, E>,
    ) -> Result<(&V, Origin), E> {
        let value = match self.values.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(Value { value: compute()?, origin: Origin::Computed }),
        };
        Ok((&value.value, value.origin))
    }

    pub fn get(&self, key: &K) -> Option<(&V, Origin)> {
        self.values.get(key).map(|value| (&value.value, value.origin))
    }
}

/// Events disclose the graph-local node ID and timing, not witness values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ComputeEvent {
    Started(zkie_graph::NodeId),
    Finished { node: zkie_graph::NodeId, elapsed: std::time::Duration, success: bool },
}

/// A witness store tied to one structurally valid graph and one execution.
/// Structural validity and node membership are not proof verification.
pub struct GraphWitness<'g, V> {
    graph: &'g zkie_graph::Graph,
    store: WitnessStore<zkie_graph::NodeId, V>,
}

#[derive(Debug, Eq, PartialEq)]
pub enum NodeAccessError { UnknownNode, NotDataNode }

#[derive(Debug, Eq, PartialEq)]
pub enum InsertError<V> { Node(NodeAccessError, V), Duplicate(V) }

#[derive(Debug, Eq, PartialEq)]
pub enum ComputeError<E> { Node(NodeAccessError), Compute(E) }

impl<'g, V> GraphWitness<'g, V> {
    pub fn new(graph: &'g zkie_graph::Graph) -> Result<Self, zkie_graph::GraphError> {
        graph.validate()?;
        Ok(Self { graph, store: WitnessStore::default() })
    }

    fn check_data_node(&self, id: zkie_graph::NodeId) -> Result<(), NodeAccessError> {
        match self.graph.node_kind(id) {
            None => Err(NodeAccessError::UnknownNode),
            Some(zkie_graph::NodeKind::Op) => Err(NodeAccessError::NotDataNode),
            Some(zkie_graph::NodeKind::Data) => Ok(()),
        }
    }

    pub fn insert_hint(&mut self, id: zkie_graph::NodeId, value: V) -> Result<(), InsertError<V>> {
        if let Err(error) = self.check_data_node(id) { return Err(InsertError::Node(error, value)); }
        self.store.insert_hint(id, value).map_err(InsertError::Duplicate)
    }

    pub fn get_or_try_compute<E>(
        &mut self, id: zkie_graph::NodeId, compute: impl FnOnce() -> Result<V, E>,
    ) -> Result<(&V, Origin), ComputeError<E>> {
        self.check_data_node(id).map_err(ComputeError::Node)?;
        self.store.get_or_try_compute(id, compute).map_err(ComputeError::Compute)
    }

    /// Emit events only for a real missing-data Compute, not Hint reuse.
    /// The trusted observer must not influence execution or panic. No data is
    /// included in events; unknown/Op nodes are rejected before invoking it.
    pub fn get_or_try_compute_observed<E>(
        &mut self, id: zkie_graph::NodeId, compute: impl FnOnce() -> Result<V, E>,
        observer: Option<&mut dyn FnMut(ComputeEvent)>,
    ) -> Result<(&V, Origin), ComputeError<E>> {
        self.check_data_node(id).map_err(ComputeError::Node)?;
        self.store.get_or_try_compute(id, || match observer {
            None => compute(),
            Some(sink) => {
                sink(ComputeEvent::Started(id));
                let started = std::time::Instant::now();
                let result = compute();
                sink(ComputeEvent::Finished { node: id, elapsed: started.elapsed(), success: result.is_ok() });
                result
            }
        }).map_err(ComputeError::Compute)
    }

    pub fn get(&self, id: zkie_graph::NodeId) -> Result<Option<(&V, Origin)>, NodeAccessError> {
        self.check_data_node(id)?;
        Ok(self.store.get(&id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn hint_is_reused_and_duplicate_never_overwrites() {
        let mut store = WitnessStore::default();
        store.insert_hint(1, 41).unwrap();
        assert_eq!(store.insert_hint(1, 99), Err(99));
        let calls = Cell::new(0);
        let result = store.get_or_try_compute(1, || -> Result<i32, ()> {
            calls.set(calls.get() + 1); Ok(42)
        }).unwrap();
        assert_eq!(result, (&41, Origin::Hint));
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn missing_values_compute_once_and_failure_leaves_no_entry() {
        let mut store = WitnessStore::default();
        let calls = Cell::new(0);
        assert_eq!(store.get_or_try_compute(2, || -> Result<i32, &str> { Err("missing input") }), Err("missing input"));
        assert_eq!(store.get(&2), None);
        assert_eq!(store.get_or_try_compute(2, || -> Result<i32, &str> {
            calls.set(calls.get() + 1); Ok(7)
        }), Ok((&7, Origin::Computed)));
        assert_eq!(store.get_or_try_compute(2, || -> Result<i32, &str> {
            calls.set(calls.get() + 1); Ok(9)
        }), Ok((&7, Origin::Computed)));
        assert_eq!(store.insert_hint(2, 8), Err(8));
        assert_eq!(store.get(&2), Some((&7, Origin::Computed)));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn executions_do_not_share_witness_values() {
        let mut first = WitnessStore::default();
        let mut second = WitnessStore::default();
        first.insert_hint(0, 123).unwrap();
        assert_eq!(second.get(&0), None);
        assert_eq!(second.get_or_try_compute(0, || -> Result<i32, ()> { Ok(456) }), Ok((&456, Origin::Computed)));
        assert_eq!(first.get(&0), Some((&123, Origin::Hint)));
    }

    #[test]
    fn graph_witness_rejects_invalid_graph_and_node_ids() {
        use zkie_graph::{Direction, Edge, EdgeKind, Graph, GraphError, NodeId, NodeKind, Port};
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data); let op = graph.add_node(NodeKind::Op);
        let a = graph.add_port(Port { node: data, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let b = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        let c = graph.add_port(Port { node: op, kind: EdgeKind::Claim, direction: Direction::Output }).unwrap();
        let d = graph.add_port(Port { node: data, kind: EdgeKind::Claim, direction: Direction::Input }).unwrap();
        graph.add_edge(Edge { from: a, to: b, kind: EdgeKind::Claim }).unwrap();
        graph.add_edge(Edge { from: c, to: d, kind: EdgeKind::Claim }).unwrap();
        assert!(matches!(GraphWitness::<i32>::new(&graph), Err(GraphError::Cycle)));
        let mut graph = Graph::default();
        let op = graph.add_node(NodeKind::Op);
        let mut witness = GraphWitness::new(&graph).unwrap();
        assert_eq!(witness.insert_hint(op, 7), Err(InsertError::Node(NodeAccessError::NotDataNode, 7)));
        assert_eq!(witness.insert_hint(NodeId(9), 7), Err(InsertError::Node(NodeAccessError::UnknownNode, 7)));
    }


    #[test]
    fn compute_events_cover_only_real_missing_data_and_errors() {
        use zkie_graph::{Graph, NodeKind};
        let mut graph = Graph::default();
        let hint = graph.add_node(NodeKind::Data);
        let missing = graph.add_node(NodeKind::Data);
        let failed = graph.add_node(NodeKind::Data);
        let op = graph.add_node(NodeKind::Op);
        let mut witness = GraphWitness::new(&graph).unwrap();
        witness.insert_hint(hint, 12).unwrap();
        let mut events = Vec::new();
        assert_eq!(witness.get_or_try_compute_observed(hint, || -> Result<i32, &str> { panic!("hint") }, Some(&mut |e| events.push(e))), Ok((&12, Origin::Hint)));
        assert!(events.is_empty());
        assert_eq!(witness.get_or_try_compute_observed(op, || -> Result<i32, &str> { panic!("op") }, Some(&mut |e| events.push(e))), Err(ComputeError::Node(NodeAccessError::NotDataNode)));
        assert!(events.is_empty());
        assert_eq!(witness.get_or_try_compute_observed(missing, || -> Result<i32, &str> { Ok(9) }, Some(&mut |e| events.push(e))), Ok((&9, Origin::Computed)));
        assert_eq!(events[0], ComputeEvent::Started(missing));
        assert!(matches!(events[1], ComputeEvent::Finished { node, success: true, .. } if node == missing));
        assert_eq!(witness.get_or_try_compute_observed(failed, || -> Result<i32, &str> { Err("compute") }, Some(&mut |e| events.push(e))), Err(ComputeError::Compute("compute")));
        assert_eq!(events[2], ComputeEvent::Started(failed));
        assert!(matches!(events[3], ComputeEvent::Finished { node, success: false, .. } if node == failed));
        assert_eq!(witness.get(failed), Ok(None));
    }

}
