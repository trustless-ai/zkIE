# Engineering records

Initial local orthogonality test used atol3e-15 for a768-term float dot.
Apple BLAS returned an off-diagonal3.1493471223406508e-15. The exact Kronecker
identity is unchanged. Test now uses4*768*binary64epsilon (6.82e-13), covering
the standard dot-product gamma_n bound and basis construction roundoff; rtol0.
This is a floating test tolerance, not an integer or proof constraint.
