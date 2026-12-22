//! The C-motivic Steenrod algebra at the prime 2, in the classical Milnor basis.

use algebra::{
    Algebra, MilnorAlgebra,
    milnor_algebra::{PPart, batch::basis_starts},
};
use fp::prime::TWO;

/// The degree of $\xi_{j+1}$, and so of the operation with a single $r_{j+1} = 1$.
pub(super) fn xi_degree(j: usize) -> i32 {
    (2 << j) - 1
}

/// The motivic weight of the operation $Sq(R)$, read as a basis element of $A_C$.
///
/// $Sq(r_1, r_2, \dots)$ stands for the dual of $\tau(E) \xi(R')$ with $r_j = 2 r'_j + e_{j-1}$,
/// where $\xi_j$ and $\tau_j$ both have weight $2^j - 1$.
pub(super) fn weight(r: PPart) -> i32 {
    r.iter()
        .enumerate()
        .map(|(j, e)| (e >> 1) as i32 * xi_degree(j) + (e & 1) as i32 * ((1 << j) - 1))
        .sum()
}

/// $A_C$ as the classical Steenrod algebra with weights.
///
/// Setting $\tau = 1$ sends the Milnor basis of $A_C$ to the classical one, and a product over
/// $A_C$ to the classical product; the power of $\tau$ on a term is the amount by which its weight
/// falls short of the sum of the weights of the factors. So one multiplication serves both $A_C$
/// and $A_C/\tau$, whose product consists of the terms of full weight.
pub(super) struct Operations {
    pub(super) algebra: MilnorAlgebra,
    /// See [`basis_starts`].
    pub(super) starts: Vec<u32>,
    /// The weight of each basis element, by degree and index.
    weights: Vec<Vec<i32>>,
}

impl Operations {
    /// The operations of degree at most `max_degree`.
    pub(super) fn new(max_degree: i32) -> Self {
        let algebra = MilnorAlgebra::new(TWO, false);
        algebra.compute_basis(max_degree);
        algebra.compute_seqno_tables(max_degree);
        let weights = (0..=max_degree)
            .map(|d| algebra.ppart_table(d).iter().copied().map(weight).collect())
            .collect();
        Self {
            starts: basis_starts(&algebra, max_degree),
            weights,
            algebra,
        }
    }

    /// The largest degree computed.
    pub(super) fn max_degree(&self) -> i32 {
        self.weights.len() as i32 - 1
    }

    /// The number of basis elements of the given degree, which may be negative.
    pub(super) fn dimension(&self, degree: i32) -> usize {
        self.basis(degree).len()
    }

    /// The basis in the given degree, which may be negative.
    pub(super) fn basis(&self, degree: i32) -> &[PPart] {
        if degree < 0 {
            &[]
        } else {
            self.algebra.ppart_table(degree)
        }
    }

    /// The weight of a basis element.
    pub(super) fn weight(&self, degree: i32, index: u32) -> i32 {
        self.weights[degree as usize][index as usize]
    }
}

#[cfg(test)]
mod tests {
    use algebra::motivic::milnor::{
        Bigraded, Dual, Monomial, MotivicMilnorAlgebra, multiply_closed,
    };
    use fp::vector::FpVector;

    use super::*;

    /// The basis element of $A_C$ that `r` stands for.
    fn motivic(r: PPart) -> Dual<Monomial> {
        let q_part = r.iter().enumerate().fold(0, |q, (j, e)| q | (e & 1) << j);
        let halves: Vec<u32> = r.iter().map(|e| e >> 1).collect();
        Dual(Monomial::new(
            q_part,
            PPart::try_from_slice(&halves).unwrap(),
        ))
    }

    /// The basis of $A_C$ is the classical one, and an operation of weight `w` lowers weights by `w`.
    #[test]
    fn bases_correspond() {
        let max_degree = 60;
        let operations = Operations::new(max_degree);
        let motivic_algebra = MotivicMilnorAlgebra::new();
        motivic_algebra.compute_basis(max_degree);
        for d in 0..=max_degree {
            assert_eq!(operations.dimension(d), motivic_algebra.dimension(d));
            for (i, &r) in operations.basis(d).iter().enumerate() {
                assert!(motivic_algebra.index_of(d, &motivic(r)).is_some());
                assert_eq!(motivic(r).bidegree(), (d, -operations.weight(d, i as u32)));
            }
        }
    }

    /// Every product over $A_C$ through degree 24 is the classical one, up to powers of $\tau$.
    ///
    /// `multiply_closed` orders its factors oppositely to [`MilnorAlgebra`].
    #[test]
    fn products_are_classical() {
        let max_degree = 24;
        let operations = Operations::new(max_degree);
        let algebra = &operations.algebra;
        for d in 0..=max_degree {
            for e in 0..=max_degree - d {
                for (i, &r) in operations.basis(d).iter().enumerate() {
                    for (j, &s) in operations.basis(e).iter().enumerate() {
                        let mut product = FpVector::new(TWO, algebra.dimension(d + e));
                        algebra.multiply_basis_elements(product.as_slice_mut(), 1, d, i, e, j);
                        let mut got: Vec<_> = product
                            .iter_nonzero()
                            .map(|(k, _)| motivic(operations.basis(d + e)[k]))
                            .collect();
                        got.sort();
                        let mut want: Vec<_> = multiply_closed(motivic(s), motivic(r))
                            .into_iter()
                            .collect();
                        want.sort();
                        assert_eq!(got, want, "Sq({r:?}) Sq({s:?})");
                    }
                }
            }
        }
    }
}
