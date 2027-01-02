//! Sparse LU factorization with partial pivoting.

#![cfg(feature = "sparse")]

use std::collections::HashMap;
use std::time::Instant;

use nalgebra::DVector;
use nalgebra_sparse::CscMatrix;
use num_complex::Complex;

use super::solver::{
    SolverError, SolverStats, SparseSolver, lu_pivots_are_singular, validate_numeric,
};
use crate::math::Scalar;

type EntryMap = HashMap<usize, Complex<Scalar>>;

/// Sparse LU solver with partial pivoting and fill-in.
///
/// This is a direct solver for moderate sparse systems. It stores L and U in
/// compressed rows, so memory grows with fill-in rather than with n².
pub struct SparseLuSolver {
    n: Option<usize>,
    nnz: Option<usize>,
    matrix: Option<CscMatrix<Complex<Scalar>>>,
    row_perm: Vec<usize>,
    l_rows: Vec<EntryMap>,
    u_rows: Vec<EntryMap>,
    condition_estimate: Option<Scalar>,
    factored: bool,
}

impl SparseLuSolver {
    /// Creates a new sparse LU solver.
    pub const fn new() -> Self {
        Self {
            n: None,
            nnz: None,
            matrix: None,
            row_perm: Vec::new(),
            l_rows: Vec::new(),
            u_rows: Vec::new(),
            condition_estimate: None,
            factored: false,
        }
    }
}

impl Default for SparseLuSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl SparseSolver for SparseLuSolver {
    fn symbolic(&mut self, matrix: &CscMatrix<Complex<Scalar>>) -> Result<(), SolverError> {
        self.factored = false;
        self.matrix = None;
        self.condition_estimate = None;
        self.n = None;
        if matrix.nrows() != matrix.ncols() {
            return Err(SolverError::InvalidMatrix(format!(
                "Matrix must be square: {}x{}",
                matrix.nrows(),
                matrix.ncols()
            )));
        }
        self.n = Some(matrix.nrows());
        self.nnz = Some(matrix.triplet_iter().count());
        Ok(())
    }

    fn numeric(&mut self, matrix: &CscMatrix<Complex<Scalar>>) -> Result<(), SolverError> {
        self.factored = false;
        self.matrix = None;
        self.condition_estimate = None;
        let n = self
            .n
            .ok_or_else(|| SolverError::Other("Must call symbolic() before numeric()".into()))?;
        validate_numeric(matrix, n)?;
        if n == 0 {
            self.row_perm.clear();
            self.l_rows.clear();
            self.u_rows.clear();
            self.matrix = Some(matrix.clone());
            self.factored = true;
            return Ok(());
        }

        let mut rows = vec![EntryMap::new(); n];
        for (row, col, &value) in matrix.triplet_iter() {
            *rows[row].entry(col).or_insert(Complex::new(0.0, 0.0)) += value;
        }

        let mut row_perm: Vec<usize> = (0..n).collect();

        for k in 0..n {
            let mut pivot_row = k;
            let mut pivot_mag = rows[k].get(&k).map(|v| v.norm()).unwrap_or(0.0);
            for (i, row) in rows.iter().enumerate().skip(k + 1) {
                let mag = row.get(&k).map(|v| v.norm()).unwrap_or(0.0);
                if mag > pivot_mag {
                    pivot_mag = mag;
                    pivot_row = i;
                }
            }
            // Reject only a vanishing column here. Mixed-scale circuit matrices
            // are checked later with a relative U-pivot test.
            if !pivot_mag.is_finite() || pivot_mag == 0.0 {
                return Err(SolverError::SingularMatrix);
            }
            if pivot_row != k {
                rows.swap(k, pivot_row);
                row_perm.swap(k, pivot_row);
            }
            let pivot = rows[k][&k];
            let upper: Vec<(usize, Complex<Scalar>)> = rows[k]
                .iter()
                .filter(|(col, _)| **col > k)
                .map(|(col, value)| (*col, *value))
                .collect();
            for row in rows.iter_mut().skip(k + 1) {
                let Some(&aik) = row.get(&k) else {
                    continue;
                };
                let multiplier = aik / pivot;
                row.insert(k, multiplier);
                for &(col, ukj) in &upper {
                    let updated =
                        row.get(&col).copied().unwrap_or(Complex::new(0.0, 0.0)) - multiplier * ukj;
                    if updated.norm() > 0.0 {
                        row.insert(col, updated);
                    } else {
                        row.remove(&col);
                    }
                }
            }
        }

        let mut l_rows = vec![EntryMap::new(); n];
        let mut u_rows = vec![EntryMap::new(); n];
        let mut min_pivot = Scalar::INFINITY;
        let mut max_pivot: Scalar = 0.0;
        for i in 0..n {
            l_rows[i].insert(i, Complex::new(1.0, 0.0));
            for (&col, &value) in &rows[i] {
                if col < i {
                    l_rows[i].insert(col, value);
                } else {
                    u_rows[i].insert(col, value);
                }
            }
            let pivot = u_rows[i]
                .get(&i)
                .copied()
                .ok_or(SolverError::SingularMatrix)?;
            let mag = pivot.norm();
            min_pivot = min_pivot.min(mag);
            max_pivot = max_pivot.max(mag);
        }
        if lu_pivots_are_singular(min_pivot, max_pivot) {
            return Err(SolverError::SingularMatrix);
        }

        self.row_perm = row_perm;
        self.l_rows = l_rows;
        self.u_rows = u_rows;
        self.matrix = Some(matrix.clone());
        self.condition_estimate = if min_pivot > 0.0 {
            Some(max_pivot / min_pivot)
        } else {
            None
        };
        self.factored = true;
        Ok(())
    }

    fn solve(
        &self,
        rhs: &DVector<Complex<Scalar>>,
    ) -> Result<DVector<Complex<Scalar>>, SolverError> {
        if !self.factored {
            return Err(SolverError::Other(
                "Must call numeric() before solve()".into(),
            ));
        }
        let n = self.n.unwrap_or(0);
        if rhs.len() != n {
            return Err(SolverError::InvalidMatrix(
                "RHS length does not match matrix".into(),
            ));
        }
        if n == 0 {
            return Ok(DVector::zeros(0));
        }

        let mut y = DVector::zeros(n);
        for i in 0..n {
            y[i] = rhs[self.row_perm[i]];
        }
        for i in 0..n {
            for (&col, &value) in &self.l_rows[i] {
                if col < i {
                    let y_col = y[col];
                    y[i] -= value * y_col;
                }
            }
        }
        let mut x = y;
        for i in (0..n).rev() {
            for (&col, &value) in &self.u_rows[i] {
                if col > i {
                    let x_col = x[col];
                    x[i] -= value * x_col;
                }
            }
            let diag = self.u_rows[i][&i];
            if diag.norm() < 1e-30 {
                return Err(SolverError::SingularMatrix);
            }
            x[i] /= diag;
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::NumericalInstability(
                "Nonfinite sparse LU solution".into(),
            ));
        }
        if let Some(matrix) = &self.matrix {
            let mut residual = rhs.clone();
            for (row, col, &value) in matrix.triplet_iter() {
                residual[row] -= value * x[col];
            }
            if residual.norm() > 1e-8 * rhs.norm().max(1.0) {
                return Err(SolverError::NumericalInstability(
                    "Sparse LU residual is too large".into(),
                ));
            }
        }
        Ok(x)
    }

    fn solve_with_stats(
        &self,
        rhs: &DVector<Complex<Scalar>>,
    ) -> Result<(DVector<Complex<Scalar>>, SolverStats), SolverError> {
        let start = Instant::now();
        let solution = self.solve(rhs)?;
        let solve_time = start.elapsed();
        let nnz_factor = self
            .l_rows
            .iter()
            .chain(self.u_rows.iter())
            .map(HashMap::len)
            .sum();
        Ok((
            solution,
            SolverStats {
                success: true,
                nnz_matrix: self.nnz.unwrap_or(0),
                nnz_factor: Some(nnz_factor),
                condition_estimate: self.condition_estimate,
                solve_time: Some(solve_time),
                notes: vec!["Sparse LU with partial pivoting".into()],
                ..Default::default()
            },
        ))
    }

    fn name(&self) -> &str {
        "SparseLU"
    }

    fn is_ready(&self) -> bool {
        self.factored
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuits::sparse::SparseMnaBuilder;
    use approx::assert_relative_eq;

    #[test]
    fn sparse_lu_solves_voltage_divider() {
        let mut circuit = SparseMnaBuilder::new(2, 20);
        circuit.stamp_voltage_source(Some(0), None, Complex::new(10.0, 0.0));
        circuit.stamp_resistor(Some(0), Some(1), 1000.0);
        circuit.stamp_resistor(Some(1), None, 2000.0);
        let (matrix, rhs) = circuit.finalize();
        let mut solver = SparseLuSolver::new();
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();
        let (solution, stats) = solver.solve_with_stats(&rhs).unwrap();
        assert_relative_eq!(solution[0].re, 10.0, epsilon = 1e-10);
        assert_relative_eq!(solution[1].re, 10.0 * 2000.0 / 3000.0, epsilon = 1e-10);
        assert!(stats.condition_estimate.is_some());
    }

    #[test]
    fn sparse_lu_solves_small_admittance() {
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(1, 1);
        coo.push(0, 0, Complex::new(0.0, 1e-16));
        let matrix = CscMatrix::from(&coo);
        let rhs = DVector::from_vec(vec![Complex::new(1.0, 0.0)]);
        let mut solver = SparseLuSolver::new();
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();
        let solution = solver.solve(&rhs).unwrap();
        assert_relative_eq!(solution[0].im, -1e16, epsilon = 1e4);
    }

    #[test]
    fn sparse_lu_rejects_singular_matrix() {
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(2, 2);
        coo.push(0, 0, Complex::new(1.0, 0.0));
        coo.push(0, 1, Complex::new(1.0, 0.0));
        coo.push(1, 0, Complex::new(1.0, 0.0));
        coo.push(1, 1, Complex::new(1.0, 0.0));
        let matrix = CscMatrix::from(&coo);
        let mut solver = SparseLuSolver::new();
        solver.symbolic(&matrix).unwrap();
        assert!(matches!(
            solver.numeric(&matrix),
            Err(SolverError::SingularMatrix)
        ));
    }
}
