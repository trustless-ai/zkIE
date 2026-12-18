//! Reusable terminal operations. Virtual equality is not an authentication:
//! the upstream claim must already be verified by a reviewed proof path.
use crate::{Claim, DataKind};
use zkie_core::{OpeningProver, OpeningVerifier};

/// Metadata only: the exact scale relation is selected and bound by the caller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Precision { pub scale: u64 }
impl Precision { pub fn new(scale:u64)->Option<Self>{if scale==0 {None} else {Some(Self{scale})}} }

/// Root is supplied by the verifier for Static/Dynamic, not by the proof.
pub struct DataNode<C> { pub kind: DataKind, pub precision: Precision, pub expected_root: Option<C> }
pub enum DataProof<O> { Opening(O), Virtual }
#[derive(Debug, Eq, PartialEq)]
pub enum Error<E> { KindMismatch, MissingRoot, UnexpectedData, MissingData, ClaimMismatch, Backend(E) }
impl<C> DataNode<C> {
    pub fn new(kind:DataKind,precision:Precision,root:Option<C>)->Result<Self,Error<()>> {
        if (kind==DataKind::Virtual) != root.is_none() {return Err(Error::KindMismatch);}
        Ok(Self{kind,precision,expected_root:root})
    }
    /// Forward an unverified claim unchanged; authentication remains with the producer and terminals.
    pub fn forward_virtual<P:Clone,V:Clone>(&self,claim:&Claim<P,V>)->Result<Claim<P,V>,Error<()>> {
        if self.kind != DataKind::Virtual { return Err(Error::KindMismatch); }
        Ok(claim.clone())
    }
    /// A virtual node only propagates an existing claim; the engine must bind
    /// it to the already-verified producer and consumer relations.
    pub fn prove<P>(&self,pcs:&P,data:Option<P::ProverData>,claim:&Claim<P::Point,P::Value>,
                    context:&mut P::Context)->Result<DataProof<P::Opening>,Error<P::Error>>
    where P:OpeningProver<Commitment=C>, P::Value:PartialEq {
        match self.kind {
            DataKind::Virtual => if data.is_some(){Err(Error::UnexpectedData)} else {Ok(DataProof::Virtual)},
            DataKind::Static|DataKind::Dynamic => {
                if self.expected_root.is_none(){return Err(Error::MissingRoot);}
                let (opening,value)=pcs.prove_opening(data.ok_or(Error::MissingData)?,&claim.point,context).map_err(Error::Backend)?;
                if value!=claim.value {return Err(Error::ClaimMismatch);} Ok(DataProof::Opening(opening))
            }
        }
    }
    /// Authenticate a committed terminal against this verifier-owned root.
    pub fn verify_committed<V>(&self,pcs:&V,claim:&Claim<V::Point,V::Value>,opening:&V::Opening,context:&mut V::Context)->Result<(),Error<V::Error>>
    where V:OpeningVerifier<Commitment=C> {
        if self.kind==DataKind::Virtual {return Err(Error::KindMismatch);}
        pcs.verify_opening(self.expected_root.as_ref().ok_or(Error::MissingRoot)?,&claim.point,&claim.value,opening,context).map_err(Error::Backend)
    }
    pub fn verify<V>(&self,pcs:&V,claim:&Claim<V::Point,V::Value>,proof:&DataProof<V::Opening>,
                     verified_upstream:Option<&Claim<V::Point,V::Value>>,context:&mut V::Context)->Result<(),Error<V::Error>>
    where V:OpeningVerifier<Commitment=C>, V::Point:PartialEq,V::Value:PartialEq {
        match (self.kind,proof) {
            (DataKind::Virtual,DataProof::Virtual) => {
                let up=verified_upstream.ok_or(Error::MissingData)?;
                if up.point!=claim.point || up.value!=claim.value {return Err(Error::ClaimMismatch);} Ok(())
            }
            (DataKind::Static|DataKind::Dynamic,DataProof::Opening(opening)) => {
                if verified_upstream.is_some(){return Err(Error::UnexpectedData);}
                pcs.verify_opening(self.expected_root.as_ref().ok_or(Error::MissingRoot)?,&claim.point,&claim.value,opening,context).map_err(Error::Backend)
            }
            _=>Err(Error::KindMismatch),
        }
    }
}
