//! Shared dense LU solve checks used by nodal and MNA solvers.

use nalgebra::{DMatrix, DVector, Dyn, LU};
use num_complex::Complex;

use crate::math::Scalar;

/// Relative pivot test for LU factors.
///
/// The threshold is scaled by the largest pivot so valid but poorly scaled
/// circuit matrices, such as a small capacitor at low frequency, remain solvable.
#[must_use]
pub fn lu_pivots_are_singular(min_pivot: Scalar, max_pivot: Scalar) -> bool {
    if !min_pivot.is_finite() || !max_pivot.is_finite() || max_pivot == 0.0 {
        return true;
    }
    min_pivot <= 1e-14 * max_pivot
}

/// Returns true when the U factor is singular or nonfinite.
#[must_use]
pub fn dense_lu_pivots_are_singular(u: &DMatrix<Complex<Scalar>>) -> bool {
    let dim = u.nrows().min(u.ncols());
    if dim == 0 {
        return true;
    }
    let mut max_diag: Scalar = 0.0;
    let mut min_diag = Scalar::INFINITY;
    for i in 0..dim {
        let d = u[(i, i)].norm();
        max_diag = max_diag.max(d);
        min_diag = min_diag.min(d);
    }
    lu_pivots_are_singular(min_diag, max_diag)
}

/// Condition estimate from the ratio of largest to smallest U pivot.
#[must_use]
pub fn lu_condition_estimate(u: &DMatrix<Complex<Scalar>>) -> Option<Scalar> {
    let dim = u.nrows().min(u.ncols());
    if dim == 0 {
        return None;
    }
    let mut max_diag: Scalar = 0.0;
    let mut min_diag = Scalar::INFINITY;
    for i in 0..dim {
        let d = u[(i, i)].norm();
        max_diag = max_diag.max(d);
        min_diag = min_diag.min(d);
    }
    if min_diag.is_finite() && min_diag > 0.0 {
        Some(max_diag / min_diag)
    } else {
        None
    }
}

/// Solves `A x = b` and rejects singular, nonfinite, or residual-inconsistent results.
#[must_use]
pub fn solve_dense_lu(
    matrix: &DMatrix<Complex<Scalar>>,
    rhs: &DVector<Complex<Scalar>>,
) -> Option<(DVector<Complex<Scalar>>, Option<Scalar>)> {
    let n = matrix.nrows();
    if n != matrix.ncols() || n != rhs.len() {
        return None;
    }
    if matrix.iter().chain(rhs.iter()).any(|v| !v.is_finite()) {
        return None;
    }
    let lu: LU<Complex<Scalar>, Dyn, Dyn> = matrix.clone().lu();
    if dense_lu_pivots_are_singular(&lu.u()) {
        return None;
    }
    let solution = lu.solve(rhs)?;
    if solution.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let residual = matrix * &solution - rhs;
    let scale = rhs.norm().max(1.0);
    if residual.norm() > 1e-8 * scale {
        return None;
    }
    Some((solution, lu_condition_estimate(&lu.u())))
}
