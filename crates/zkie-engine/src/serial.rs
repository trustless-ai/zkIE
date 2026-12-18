//! Sequential graph dispatch. Structural order checking does not authenticate
//! operations or claims; callers must use reviewed node implementations.
use zkie_graph::{Graph,NodeId,NodeKind,OrderError};
#[derive(Debug,PartialEq,Eq)]
pub enum Error<E>{Order(OrderError),Node{node:NodeId,source:E}}
/// Visit every node exactly once in a dependency-respecting caller-owned order.
pub fn execute<E>(graph:&Graph,order:&[NodeId],mut node:impl FnMut(NodeId,NodeKind)->Result<(),E>)->Result<(),Error<E>> {
    graph.validate_verifier_order(order).map_err(Error::Order)?;
    for &id in order {node(id,graph.node_kind(id).expect("validated node")).map_err(|source|Error::Node{node:id,source})?;}
    Ok(())
}
#[cfg(test)] mod tests {
 use super::*;
 #[test] fn rejects_missing_order_and_propagates_failure(){
  let mut g=Graph::default();let a=g.add_node(NodeKind::Data);let b=g.add_node(NodeKind::Op);
  let mut seen=Vec::new();assert!(execute(&g,&[a],|n,_|{seen.push(n);Ok::<(),()>(())}).is_err());assert!(seen.is_empty());
  assert_eq!(execute(&g,&[a,b],|n,_|if n==b {Err("bad")}else{Ok(())}),Err(Error::Node{node:b,source:"bad"}));
 }
}

/// Dispatch a reviewed executable graph. A node failure stops the traversal;
/// this function does not itself authenticate claims or define a protocol.
pub fn execute_program<C, E>(program: &zkie_graph::executable::Program<C, E>, phase: zkie_graph::executable::Phase, context: &mut C) -> Result<(), Error<zkie_graph::executable::DispatchError<E>>> {
    execute(program.graph(), program.order(), |id, _| program.run_node(id, phase, context))
}

#[cfg(test)]
mod extensibility_tests {
    use super::*;
    use zkie_graph::executable::{ExecutableNode, Phase, Program};
    struct RecordingNode { kind: NodeKind, label: u8 }
    impl ExecutableNode<Vec<(u8, Phase)>> for RecordingNode {
        type Error = ();
        fn kind(&self) -> NodeKind { self.kind }
        fn compute(&self, c: &mut Vec<(u8, Phase)>) -> Result<(), ()> { c.push((self.label, Phase::Compute)); Ok(()) }
        fn prove(&self, c: &mut Vec<(u8, Phase)>) -> Result<(), ()> { c.push((self.label, Phase::Prove)); Ok(()) }
        fn verify(&self, c: &mut Vec<(u8, Phase)>) -> Result<(), ()> { c.push((self.label, Phase::Verify)); Ok(()) }
    }
    #[test]
    fn a_new_node_kind_of_behavior_needs_no_engine_change() {
        let mut graph = Graph::default();
        let data = graph.add_node(NodeKind::Data);
        let arbitrary_op = graph.add_node(NodeKind::Op);
        let program = Program::new(graph, vec![data, arbitrary_op], vec![
            (data, Box::new(RecordingNode {kind:NodeKind::Data,label: 1})),
            (arbitrary_op, Box::new(RecordingNode {kind:NodeKind::Op,label: 9})),
        ]).unwrap();
        let mut visits = Vec::new();
        for phase in [Phase::Compute, Phase::Prove, Phase::Verify] {
            execute_program(&program, phase, &mut visits).unwrap();
        }
        assert_eq!(visits, vec![(1,Phase::Compute),(9,Phase::Compute),(1,Phase::Prove),(9,Phase::Prove),(1,Phase::Verify),(9,Phase::Verify)]);
    }
}

#[cfg(test)]
mod fail_closed_program_tests {
    use super::*;
    use zkie_graph::executable::{DispatchError, ExecutableNode, Phase, Program};
    struct N;
    impl ExecutableNode<()> for N {
        type Error = ();
        fn kind(&self) -> NodeKind { NodeKind::Data }
        fn compute(&self, _: &mut ())->Result<(),()>{ Ok(()) }
        fn prove(&self, _: &mut ())->Result<(),()>{ Err(()) }
        fn verify(&self, _: &mut ())->Result<(),()>{ Err(()) }
    }
    #[test]
    fn unknown_node_and_unsupported_phases_fail_closed() {
        let mut g=Graph::default();
        let id=g.add_node(NodeKind::Data);
        let p=Program::new(g,vec![id],vec![(id,Box::new(N))]).unwrap();
        assert_eq!(p.run_node(NodeId(123),Phase::Verify,&mut ()),Err(DispatchError::UnknownNode));
        assert_eq!(execute_program(&p,Phase::Prove,&mut ()),Err(Error::Node{node:id,source:DispatchError::Node(())}));
        assert_eq!(execute_program(&p,Phase::Verify,&mut ()),Err(Error::Node{node:id,source:DispatchError::Node(())}));
    }
}
