//! A public-intermediate POC: exact nonnegative integer addition, followed by
//! a verifier-owned indexed table. Not private lookup or floating-point proof.
use super::eval;
use zkie_core::{OpeningVerifier, Transcript};
use zkie_core::pcs::whir::{Backend, Commitment, Opening, Parameters, Scalar};
use zkie_engine::{execution::{Event, NativeExecution, prove_from_native_execution_observed}, Model};
use zkie_graph::{Graph, NodeId, NodeKind, public_lookup::IndexedPublicTable};

const N: usize = 256;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output { pub indices: Vec<usize>, pub values: Vec<i64> }
pub struct Statement { pub input_roots: [Commitment; 2], pub output: Output }
pub struct Proof { values: [Scalar; 2], openings: [Opening; 2] }
pub struct PublicLinearLookup { backend: Backend, table: Vec<i64>, graph: Graph, nodes: [NodeId; 2] }
impl PublicLinearLookup {
    /// The caller selects/authenticates the entire exact table externally.
    pub fn new(params: Parameters, table: Vec<i64>) -> Result<Self, &'static str> {
        if params.num_variables != 8 || table.is_empty() || table.len() > N { return Err("shape"); }
        let backend = Backend::new(params).map_err(|_| "backend")?;
        let mut graph = Graph::default();
        let nodes = [graph.add_node(NodeKind::Data), graph.add_node(NodeKind::Data)];
        Ok(Self { backend, table, graph, nodes })
    }
    fn native(&self, input: &[Vec<u64>; 2]) -> Result<NativeExecution<Output, Vec<Scalar>>, &'static str> {
        if input.iter().any(|v| v.len() != N) { return Err("input shape"); }
        let mut indices=Vec::with_capacity(N); let mut values=Vec::with_capacity(N);
        for (&a, &b) in input[0].iter().zip(&input[1]) {
            // Bounded before field encoding: exact integer addition, no wrap or rounding.
            if a >= self.table.len() as u64 || b >= self.table.len() as u64 { return Err("input range"); }
            let sum=a.checked_add(b).ok_or("overflow")?;
            let index=usize::try_from(sum).map_err(|_| "index")?;
            values.push(*self.table.get(index).ok_or("index")?); indices.push(index);
        }
        let hints=(0..2).map(|i| (self.nodes[i], input[i].iter().map(|&v| Scalar::new(v)).collect())).collect();
        Ok(NativeExecution {output:Output {indices,values}, hints})
    }
    fn transcript(&self, roots: [&Commitment; 2], output: &Output) -> Result<(zkie_core::pcs::whir::Context, Vec<Scalar>), &'static str> {
        let mut context=self.backend.context();
        for root in roots { self.backend.bind_commitment(root,&mut context).map_err(|_| "bind")?; }
        context.append(b"public-linear-indexed-lookup-v1", b"");
        context.append(b"table-len", &(self.table.len() as u64).to_le_bytes());
        for v in &self.table { context.append(b"table", &v.to_le_bytes()); }
        context.append(b"output-len", &(output.indices.len() as u64).to_le_bytes());
        for (&i,&v) in output.indices.iter().zip(&output.values) {
            context.append(b"index", &(i as u64).to_le_bytes()); context.append(b"value", &v.to_le_bytes());
        }
        let point=(0..8).map(|_|context.challenge(b"linear-point")).collect();
        Ok((context,point))
    }
}
impl Model for PublicLinearLookup {
    type Input=[Vec<u64>;2]; type Output=Output; type Statement=Statement;
    type Commitments=(); type Proof=Proof; type Error=&'static str;
    fn commit(&self) -> Result<(),Self::Error> { Ok(()) } // table is public, selected externally
    fn inference(&self,input:&Self::Input)->Result<Output,Self::Error>{Ok(self.native(input)?.output)}
    fn prove_observed(&self,input:&Self::Input,_:&(),observer:Option<&mut dyn FnMut(Event)>)->Result<(Output,Proof),Self::Error>{
        prove_from_native_execution_observed(&self.graph,input,|i|self.native(i),|output,witness|->Result<Proof,&'static str>{
            let a=witness.get(self.nodes[0]).map_err(|_|"hint")?.ok_or("hint")?.0;
            let b=witness.get(self.nodes[1]).map_err(|_|"hint")?.ok_or("hint")?.0;
            let mut commit_ctx=self.backend.context();
            let (ra,da)=self.backend.commit(a,&mut commit_ctx).map_err(|_|"commit")?;
            let (rb,db)=self.backend.commit(b,&mut commit_ctx).map_err(|_|"commit")?;
            let (mut ctx,point)=self.transcript([&ra,&rb],output)?;
            let (oa,va)=self.backend.open(da,&point,&mut ctx).map_err(|_|"open")?;
            let (ob,vb)=self.backend.open(db,&point,&mut ctx).map_err(|_|"open")?;
            Ok(Proof {values:[va,vb],openings:[oa,ob]})
        },observer).map_err(|_|"prove")
    }
    fn verify(&self,statement:&Statement,_:&(),proof:&Proof)->Result<(),Self::Error>{
        let output=&statement.output;
        if output.indices.len()!=N || output.values.len()!=N { return Err("output shape"); }
        // This same caller-owned intermediate is used by both relation checks.
        IndexedPublicTable::new(&self.table,self.table.len()).map_err(|_|"table")?
            .verify(&output.indices,&output.values).map_err(|_|"lookup")?;
        let (mut ctx,point)=self.transcript([&statement.input_roots[0],&statement.input_roots[1]],output)?;
        let middle:Vec<_>=output.indices.iter().map(|&i|Scalar::new(i as u64)).collect();
        if eval(&middle,&point)!=proof.values[0]+proof.values[1] {return Err("linear relation");}
        for i in 0..2 { self.backend.verify_opening(&statement.input_roots[i],&point,&proof.values[i],&proof.openings[i],&mut ctx).map_err(|_|"opening")?; }
        Ok(())
    }
}
