//! Elementwise multiplication node. The caller binds the statement before
//! challenges and authenticates both returned input evaluations separately.
use zkie_core::{mul_reduction::{self, CubicField}, Transcript};

/// This subtype is the existing cubic Sumcheck reduction, not an entire proof.
pub struct MulNode;
impl MulNode {
    pub fn compute<F: CubicField>(left: &[F::Element], right: &[F::Element]) -> Result<Vec<F::Element>, mul_reduction::Error> {
        if left.len()!=right.len() || !left.len().is_power_of_two() {return Err(mul_reduction::Error::InvalidShape);}
        Ok(left.iter().zip(right).map(|(a,b)|F::mul(a,b)).collect())
    }
    pub fn prove<F: CubicField,T:Transcript<Challenge=F::Element>>(left:&[F::Element],right:&[F::Element],point:&[F::Element],context:&mut T)
        ->Result<(F::Element,mul_reduction::Proof<F::Element>,mul_reduction::ProverTerminal<F::Element>),mul_reduction::Error>{
        mul_reduction::prove::<F,T>(left,right,point,context)
    }
    /// Return the two terminal point and product claim; caller must compare
    /// `claim = weight * left * right` and authenticate both inputs.
    pub fn verify<F:CubicField,T:Transcript<Challenge=F::Element>>(point:&[F::Element],value:&F::Element,proof:&mul_reduction::Proof<F::Element>,context:&mut T)
        ->Result<mul_reduction::Terminal<F::Element>,mul_reduction::Error>{
        mul_reduction::verify::<F,T>(point,value,proof,context)
    }
}
