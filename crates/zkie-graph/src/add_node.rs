//! Exact elementwise addition and its linear evaluation relation.
//! A successful relation check does not authenticate either input: the caller
//! must authenticate both claims at the same point before accepting it.
use crate::Claim;
use zkie_core::sumcheck::Field;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error { InvalidShape, PointMismatch, ValueMismatch }

pub struct AddNode;
impl AddNode {
    pub fn compute<F: Field>(a: &[F::Element], b: &[F::Element]) -> Result<Vec<F::Element>, Error> {
        if a.len() != b.len() || !a.len().is_power_of_two() { return Err(Error::InvalidShape); }
        Ok(a.iter().zip(b).map(|(x,y)| F::add(x,y)).collect())
    }
    /// The output and both input claims refer to the same multilinear point.
    /// Calling this before the input claims are authenticated only creates a
    /// pending relation; it does not close the verification obligation.
    pub fn verify<F: Field>(out: &Claim<Vec<F::Element>, F::Element>, a: &Claim<Vec<F::Element>, F::Element>, b: &Claim<Vec<F::Element>, F::Element>) -> Result<(), Error> {
        if out.point != a.point || out.point != b.point { return Err(Error::PointMismatch); }
        if out.value != F::add(&a.value, &b.value) { return Err(Error::ValueMismatch); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct F;
    impl Field for F {
        type Element = u32;
        fn zero() -> u32 { 0 }
        fn add(a:&u32,b:&u32)->u32 { (a+b)%17 }
        fn sub(a:&u32,b:&u32)->u32 { (a+17-b)%17 }
        fn mul(a:&u32,b:&u32)->u32 { (a*b)%17 }
        fn encode(a:&u32)->Vec<u8> { a.to_le_bytes().to_vec() }
    }
    #[test]
    fn exact_relation_requires_same_point_and_values() {
        let a=Claim{point:vec![3,4],value:5};
        let b=Claim{point:vec![3,4],value:14};
        let out=Claim{point:vec![3,4],value:2};
        assert_eq!(AddNode::verify::<F>(&out,&a,&b),Ok(()));
        assert_eq!(AddNode::verify::<F>(&Claim{point:vec![4,3],value:2},&a,&b),Err(Error::PointMismatch));
        assert_eq!(AddNode::verify::<F>(&Claim{point:vec![3,4],value:3},&a,&b),Err(Error::ValueMismatch));
        assert_eq!(AddNode::compute::<F>(&[1,2],&[3,4]),Ok(vec![4,6]));
        assert_eq!(AddNode::compute::<F>(&[1],&[2,3]),Err(Error::InvalidShape));
    }
}
