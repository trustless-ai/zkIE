//! Replaceable WHIR/Goldilocks backend. Security parameters must be selected
//! explicitly; this component has not received a production security audit.
use p3_challenger::{CanObserve, CanSample, DuplexChallenger};
use p3_commit::MultilinearPcs;
use p3_dft::Radix2DFTSmallBatch;
use p3_field::{extension::BinomialExtensionField, ExtensionField, Field};
use p3_goldilocks::{Goldilocks, Poseidon2Goldilocks};
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_sumcheck::layout::{Layout as _, SuffixProver, Table};
use p3_sumcheck::{OpeningBatch, OpeningProtocol, PointSchedule, PrescribedPointPcs, TableShape, TableSpec};
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use p3_whir::fiat_shamir::domain_separator::DomainSeparator;
use p3_whir::parameters::{FoldingFactor, ProtocolParameters, SecurityAssumption, WhirConfig};
use p3_whir::pcs::prover::WhirProver;
use rand::{rngs::SmallRng, SeedableRng};
use crate::{OpeningVerifier, Transcript};

pub type Scalar = Goldilocks;

/// Goldilocks arithmetic and canonical encoding for the Core sumcheck.
pub struct GoldilocksSumcheckField;
impl crate::sumcheck::Field for GoldilocksSumcheckField {
    type Element = Scalar;
    fn zero() -> Scalar { Scalar::new(0) }
    fn add(a: &Scalar, b: &Scalar) -> Scalar { *a + *b }
    fn sub(a: &Scalar, b: &Scalar) -> Scalar { *a - *b }
    fn mul(a: &Scalar, b: &Scalar) -> Scalar { *a * *b }
    fn encode(value: &Scalar) -> Vec<u8> {
        use p3_field::PrimeField64;
        value.as_canonical_u64().to_le_bytes().to_vec()
    }
}

impl crate::product_sumcheck::ProductField for GoldilocksSumcheckField {
    fn inverse_two() -> Scalar { Scalar::new(2).inverse() }
}
impl crate::mul_reduction::CubicField for GoldilocksSumcheckField {
    fn inverse_six() -> Scalar { Scalar::new(6).inverse() }
}
type Ext = BinomialExtensionField<Scalar, 2>;
type Perm = Poseidon2Goldilocks<16>;
type Challenger = DuplexChallenger<Scalar, Perm, 16, 8>;
type Packed = <Scalar as Field>::Packing;
type Hash = PaddingFreeSponge<Perm, 16, 8, 8>;
type Compress = TruncatedPermutation<Perm, 2, 8, 16>;
type Mmcs = MerkleTreeMmcs<Packed, Packed, Hash, Compress, 2, 8>;
type Layout = SuffixProver<Scalar, Ext>;
type Pcs = WhirProver<Ext, Scalar, Radix2DFTSmallBatch<Scalar>, Mmcs, Challenger, Layout>;
type RawCommitment = <Pcs as MultilinearPcs<Ext, Challenger>>::Commitment;
type RawData = <Pcs as MultilinearPcs<Ext, Challenger>>::ProverData;
type RawProof = <Pcs as MultilinearPcs<Ext, Challenger>>::Proof;

/// Explicit version and parameters. Values used for testing are not a security
/// recommendation; verifier must select the exact expected configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Parameters { pub version: u32, pub num_variables: usize, pub security_bits: usize, pub pow_bits: usize }
#[derive(Debug, Eq, PartialEq)]
pub enum Error { UnsupportedVersion, InvalidParameters, InvalidShape, ContextMismatch, UnboundCommitment, OpeningRejected, ValueMismatch }
#[derive(Clone, PartialEq)]
pub struct Commitment(RawCommitment);
/// Cloning retains the committed prover data for separate single-point
/// openings. It may be expensive; no batched opening claim is made.
#[derive(Clone)]
pub struct ProverData { data: RawData, commitment: RawCommitment }
pub struct Opening(RawProof);
pub struct Backend { pcs: Pcs, permutation: Perm, protocol: OpeningProtocol, params: Parameters }
pub struct Context { challenger: Challenger, params: Parameters, bound_commitments: Vec<RawCommitment> }

// Length framing is required: arbitrary byte labels/messages become injective
// sequences of field elements, using <=7 bytes per limb (< Goldilocks prime).
fn absorb_bytes(ch: &mut Challenger, bytes: &[u8]) {
    ch.observe(Scalar::new(bytes.len() as u64));
    for chunk in bytes.chunks(7) {
        let mut limb = [0_u8; 8]; limb[..chunk.len()].copy_from_slice(chunk);
        ch.observe(Scalar::new(u64::from_le_bytes(limb)));
    }
}
impl Transcript for Context {
    type Challenge = Scalar;
    fn append(&mut self, label: &[u8], message: &[u8]) {
        self.challenger.observe(Scalar::new(1));
        absorb_bytes(&mut self.challenger, label); absorb_bytes(&mut self.challenger, message);
    }
    fn challenge(&mut self, label: &[u8]) -> Scalar {
        // Distinct operation tag prevents append/challenge framing ambiguity.
        self.challenger.observe(Scalar::new(2));
        absorb_bytes(&mut self.challenger, label);
        self.challenger.sample()
    }
}

impl Backend {
    pub fn new(params: Parameters) -> Result<Self, Error> {
        if params.version != 1 { return Err(Error::UnsupportedVersion); }
        let variable_bits = u32::try_from(params.num_variables).map_err(|_| Error::InvalidParameters)?;
        1_usize.checked_shl(variable_bits).ok_or(Error::InvalidParameters)?;
        let folding = FoldingFactor::Constant(5);
        let (rounds, _) = folding.compute_number_of_rounds(params.num_variables).map_err(|_| Error::InvalidParameters)?;
        let mut rate = 1; let mut rates = Vec::with_capacity(rounds);
        for round in 0..rounds { rate += folding.at_round(round) - 1; rates.push(rate); }
        let p = ProtocolParameters { security_level: params.security_bits, pow_bits: params.pow_bits,
            folding_factor: folding.clone(), soundness_type: SecurityAssumption::CapacityBound,
            starting_log_inv_rate: 1, round_log_inv_rates: rates };
        let config = WhirConfig::<Ext, Scalar, Challenger>::new(params.num_variables, p).map_err(|_| Error::InvalidParameters)?;
        let fft_size = 1_usize.checked_shl(config.max_fft_size() as u32).ok_or(Error::InvalidParameters)?;
        let permutation = Perm::new_from_rng_128(&mut SmallRng::seed_from_u64(1));
        let mmcs = Mmcs::new(Hash::new(permutation.clone()), Compress::new(permutation.clone()), 0);
        let pcs = Pcs::new(config, Radix2DFTSmallBatch::new(fft_size), mmcs);
        let schedule: PointSchedule = std::iter::once(OpeningBatch::new(vec![0], Vec::new())).collect();
        let protocol = OpeningProtocol::new(vec![TableSpec::new(TableShape::new(params.num_variables, 1), schedule)])
            .pad_to_min_num_variables(folding.at_round(0));
        Ok(Self { pcs, permutation, protocol, params })
    }
    pub fn context(&self) -> Context {
        let mut challenger = Challenger::new(self.permutation.clone());
        let mut domain = DomainSeparator::new(vec![]);
        self.pcs.add_domain_separator::<8>(&mut domain);
        domain.observe_domain_separator(&mut challenger);
        let mut context = Context { challenger, params: self.params, bound_commitments: Vec::new() };
        context.append(b"zkie-whir-backend-version", &self.params.version.to_le_bytes());
        context
    }
    fn check_context(&self, context: &Context) -> Result<(), Error> {
        if context.params != self.params { Err(Error::ContextMismatch) } else { Ok(()) }
    }
    /// Caller must bind the public statement and protocol metadata in the same
    /// context at the protocol-specified points, before sampling challenges.
    pub fn commit(&self, table: &[Scalar], context: &mut Context) -> Result<(Commitment, ProverData), Error> {
        self.check_context(context)?;
        let len = 1_usize.checked_shl(self.params.num_variables as u32).ok_or(Error::InvalidShape)?;
        if table.len() != len { return Err(Error::InvalidShape); }
        let witness = Layout::new_witness(vec![Table::new(RowMajorMatrix::new(table.to_vec(), len))], 5);
        context.append(b"zkie-whir-commitment-v1", b"");
        let (commitment, data) = <Pcs as MultilinearPcs<Ext, Challenger>>::commit(&self.pcs, witness, &mut context.challenger);
        context.bound_commitments.push(commitment.clone());
        Ok((Commitment(commitment.clone()), ProverData { data, commitment }))
    }
    /// Mirror the prover commit in the verifier-owned context before sampling.
    pub fn bind_commitment(&self, commitment: &Commitment, context: &mut Context) -> Result<(), Error> {
        self.check_context(context)?;
        context.append(b"zkie-whir-commitment-v1", b"");
        context.challenger.observe(commitment.0.clone());
        context.bound_commitments.push(commitment.0.clone());
        Ok(())
    }
    pub fn open(&self, data: ProverData, point: &[Scalar], context: &mut Context) -> Result<(Opening, Scalar), Error> {
        self.check_context(context)?;
        if point.len() != self.params.num_variables { return Err(Error::InvalidShape); }
        if !context.bound_commitments.contains(&data.commitment) { return Err(Error::UnboundCommitment); }
        let point = Point::new(point.iter().rev().map(|&x| Ext::from(x)).collect());
        let proof = self.pcs.open_at(data.data, &self.protocol, std::slice::from_ref(&point), &mut context.challenger);
        let value: Scalar = proof.evals[0].current()[0].as_base().ok_or(Error::OpeningRejected)?;
        Ok((Opening(proof), value))
    }
}

impl OpeningVerifier for Backend {
    type Commitment = Commitment; type Point = Vec<Scalar>; type Value = Scalar;
    type Opening = Opening; type Error = Error; type Context = Context;
    fn verify_opening(&self, commitment: &Commitment, point: &Vec<Scalar>, value: &Scalar,
                      opening: &Opening, context: &mut Context) -> Result<(), Error> {
        self.check_context(context)?;
        if point.len() != self.params.num_variables { return Err(Error::InvalidShape); }
        if !context.bound_commitments.contains(&commitment.0) { return Err(Error::UnboundCommitment); }
        let point = Point::new(point.iter().rev().map(|&x| Ext::from(x)).collect());
        let evals = self.pcs.verify_at(&commitment.0, &opening.0, &self.protocol,
            std::slice::from_ref(&point), &mut context.challenger).map_err(|_| Error::OpeningRejected)?;
        let checked: Scalar = evals[0].current()[0].as_base().ok_or(Error::OpeningRejected)?;
        if checked != *value { return Err(Error::ValueMismatch); }
        Ok(())
    }
}

impl crate::OpeningProver for Backend {
    type ProverData = ProverData;
    fn prove_opening(&self, data: ProverData, point: &Vec<Scalar>, context: &mut Context)
        -> Result<(Opening, Scalar), Error> { self.open(data, point, context) }
}
