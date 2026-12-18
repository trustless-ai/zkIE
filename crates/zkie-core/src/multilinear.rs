//! Multilinear extension evaluation over caller-provided ring arithmetic.
//! The caller is responsible for supplying a valid arithmetic implementation;
//! this module does not select a field or prove a statement.
use std::ops::{Add, Mul, Sub};

/// The operations required by multilinear interpolation. Domain-specific
/// implementations should satisfy ring laws; this trait cannot enforce them.
pub trait Ring: Clone + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    fn one() -> Self;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvaluationError { DimensionTooLarge, InvalidTableLength }

/// Evaluate the unique multilinear extension of a Boolean-hypercube table.
/// Coordinate 0 controls the least significant table index bit; a zero-variable
/// table has one entry. Reject invalid dimensions before allocating a copy.
pub fn evaluate<F: Ring>(table: &[F], point: &[F]) -> Result<F, EvaluationError> {
    let bits = u32::try_from(point.len()).map_err(|_| EvaluationError::DimensionTooLarge)?;
    let expected = 1_usize.checked_shl(bits).ok_or(EvaluationError::DimensionTooLarge)?;
    if table.len() != expected { return Err(EvaluationError::InvalidTableLength); }
    let mut layer = table.to_vec();
    for coordinate in point {
        let one_minus = F::one() - coordinate.clone();
        for i in 0..layer.len() / 2 {
            layer[i] = layer[2*i].clone() * one_minus.clone() + layer[2*i+1].clone() * coordinate.clone();
        }
        layer.truncate(layer.len() / 2);
    }
    Ok(layer.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct F(u32); // Test-only F_17; not a protocol or production field choice.
    impl Add for F { type Output = Self; fn add(self, rhs: Self) -> Self { F((self.0 + rhs.0) % 17) } }
    impl Sub for F { type Output = Self; fn sub(self, rhs: Self) -> Self { F((self.0 + 17 - rhs.0) % 17) } }
    impl Mul for F { type Output = Self; fn mul(self, rhs: Self) -> Self { F((self.0 * rhs.0) % 17) } }
    impl Ring for F { fn one() -> Self { F(1) } }

    #[test]
    fn boolean_corners_match_lsb_first_table() {
        let table: Vec<_> = (0..8).map(F).collect();
        for index in 0..8 {
            let point: Vec<_> = (0..3).map(|bit| F((index >> bit) & 1)).collect();
            assert_eq!(evaluate(&table, &point), Ok(table[index as usize]));
        }
    }
    #[test]
    fn non_boolean_point_matches_independent_polynomial_and_axis_order() {
        let table = [F(1), F(2), F(4), F(8)];
        // f(x,y)=1+x+3y+3xy over F_17, f(2,3)=13, f(3,2)=11.
        assert_eq!(evaluate(&table, &[F(2), F(3)]), Ok(F(13)));
        assert_eq!(evaluate(&table, &[F(3), F(2)]), Ok(F(11)));
    }
    #[test]
    fn checks_dimensions_and_supports_constant() {
        assert_eq!(evaluate(&[F(7)], &[]), Ok(F(7)));
        assert_eq!(evaluate::<F>(&[], &[]), Err(EvaluationError::InvalidTableLength));
        assert_eq!(evaluate(&[F(1), F(2), F(3)], &[F(1), F(0)]), Err(EvaluationError::InvalidTableLength));
        assert_eq!(evaluate::<F>(&[], &vec![F(0); usize::BITS as usize]), Err(EvaluationError::DimensionTooLarge));
    }
}
