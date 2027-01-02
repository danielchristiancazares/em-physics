//! Preconditioners for sparse iterative circuit solvers.

#![cfg(feature = "sparse")]

use nalgebra::DVector;
use nalgebra_sparse::CscMatrix;
use nalgebra_sparse::csr::CsrMatrix;
use num_complex::Complex;

use super::solver::SolverError;
use crate::math::Scalar;

/// Applies M^{-1} to a residual vector.
pub trait Preconditioner {
    /// Solves M z = r for z.
    fn apply(&self, r: &DVector<Complex<Scalar>>) -> Result<DVector<Complex<Scalar>>, SolverError>;
}

/// Identity preconditioner: M = I.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityPreconditioner;

impl Preconditioner for IdentityPreconditioner {
    fn apply(&self, r: &DVector<Complex<Scalar>>) -> Result<DVector<Complex<Scalar>>, SolverError> {
        Ok(r.clone())
    }
}

/// Jacobi (diagonal) preconditioner.
#[derive(Debug, Clone)]
pub struct JacobiPreconditioner {
    inv_diag: DVector<Complex<Scalar>>,
}

impl JacobiPreconditioner {
    /// Builds M = diag(A), replacing near-zero diagonal entries with 1.
    pub fn factorize(matrix: &CscMatrix<Complex<Scalar>>) -> Result<Self, SolverError> {
        let n = matrix.nrows();
        if n != matrix.ncols() {
            return Err(SolverError::InvalidMatrix("Matrix must be square".into()));
        }
        let mut diag = DVector::from_element(n, Complex::new(0.0, 0.0));
        for (row, col, &value) in matrix.triplet_iter() {
            if row == col {
                diag[row] = value;
            }
        }
        let mut inv_diag = diag.clone();
        for i in 0..n {
            let d = diag[i];
            inv_diag[i] = if d.norm() < 1e-18 {
                Complex::new(1.0, 0.0)
            } else {
                Complex::new(1.0, 0.0) / d
            };
        }
        Ok(Self { inv_diag })
    }
}

impl Preconditioner for JacobiPreconditioner {
    fn apply(&self, r: &DVector<Complex<Scalar>>) -> Result<DVector<Complex<Scalar>>, SolverError> {
        if r.len() != self.inv_diag.len() {
            return Err(SolverError::InvalidMatrix(
                "preconditioner dimension mismatch".into(),
            ));
        }
        let mut z = r.clone();
        for i in 0..z.len() {
            z[i] *= self.inv_diag[i];
        }
        Ok(z)
    }
}

/// Incomplete LU factorization with zero fill-in: ILU(0).
///
/// Rows are permuted so the diagonal is structurally nonzero, which is required
/// for Modified Nodal Analysis matrices with voltage-source constraints. Near-zero
/// pivots are replaced by a small diagonal perturbation so factorization can finish.
///
/// # References
///
/// - Saad (2003). "Iterative Methods for Sparse Linear Systems", Section 10.3.
#[derive(Clone)]
pub struct Ilu0Preconditioner {
    /// Row permutation: `row_perm[new] = old`.
    row_perm: Vec<usize>,
    /// CSR factors. L is unit lower triangular; U includes the diagonal.
    l: Option<CsrMatrix<Complex<Scalar>>>,
    u: Option<CsrMatrix<Complex<Scalar>>>,
    n: usize,
}

impl Ilu0Preconditioner {
    /// Creates a new ILU(0) preconditioner (unfactored).
    pub const fn new() -> Self {
        Self {
            row_perm: Vec::new(),
            l: None,
            u: None,
            n: 0,
        }
    }

    /// Computes ILU(0) factorization of the given matrix.
    pub fn factorize(&mut self, matrix: &CscMatrix<Complex<Scalar>>) -> Result<(), SolverError> {
        let n = matrix.nrows();
        if n != matrix.ncols() {
            return Err(SolverError::InvalidMatrix("Matrix must be square".into()));
        }
        self.n = n;
        self.l = None;
        self.u = None;
        if n == 0 {
            self.row_perm.clear();
            self.l = Some(CsrMatrix::try_from_csr_data(0, 0, vec![0], vec![], vec![]).unwrap());
            self.u = Some(CsrMatrix::try_from_csr_data(0, 0, vec![0], vec![], vec![]).unwrap());
            return Ok(());
        }

        let row_perm = diagonal_matching(matrix).ok_or(SolverError::SingularMatrix)?;
        let csr = permute_rows_csr(matrix, &row_perm);
        let (l, u) = ilu0_csr(&csr)?;
        self.row_perm = row_perm;
        self.l = Some(l);
        self.u = Some(u);
        Ok(())
    }

    /// Applies preconditioner: solves Mz = r where M = P^T L U.
    pub fn apply(
        &self,
        r: &DVector<Complex<Scalar>>,
    ) -> Result<DVector<Complex<Scalar>>, SolverError> {
        <Self as Preconditioner>::apply(self, r)
    }

    /// Returns true if the preconditioner has been factored.
    pub const fn is_factored(&self) -> bool {
        self.l.is_some() && self.u.is_some()
    }
}

impl Default for Ilu0Preconditioner {
    fn default() -> Self {
        Self::new()
    }
}

impl Preconditioner for Ilu0Preconditioner {
    fn apply(&self, r: &DVector<Complex<Scalar>>) -> Result<DVector<Complex<Scalar>>, SolverError> {
        let l = self
            .l
            .as_ref()
            .ok_or_else(|| SolverError::Other("Must call factorize() first".into()))?;
        let u = self
            .u
            .as_ref()
            .ok_or_else(|| SolverError::Other("Must call factorize() first".into()))?;
        if r.len() != self.n {
            return Err(SolverError::InvalidMatrix(
                "preconditioner dimension mismatch".into(),
            ));
        }
        if self.n == 0 {
            return Ok(DVector::zeros(0));
        }

        let mut pr = DVector::zeros(self.n);
        for (new, &old) in self.row_perm.iter().enumerate() {
            pr[new] = r[old];
        }
        let y = csr_forward_solve(l, &pr)?;
        csr_backward_solve(u, &y)
    }
}

/// Finds a row permutation so the diagonal is structurally nonzero.
fn diagonal_matching(matrix: &CscMatrix<Complex<Scalar>>) -> Option<Vec<usize>> {
    let n = matrix.nrows();
    let mut col_rows = vec![Vec::new(); n];
    for (row, col, &value) in matrix.triplet_iter() {
        if value.norm() > 0.0 {
            col_rows[col].push(row);
        }
    }
    let mut match_row = vec![None; n];
    let mut match_col = vec![None; n];
    for col in 0..n {
        let mut seen = vec![false; n];
        if !dfs_match(col, &col_rows, &mut match_row, &mut match_col, &mut seen) {
            return None;
        }
    }
    Some(
        match_col
            .into_iter()
            .map(|row| row.expect("perfect matching"))
            .collect(),
    )
}

fn dfs_match(
    col: usize,
    col_rows: &[Vec<usize>],
    match_row: &mut [Option<usize>],
    match_col: &mut [Option<usize>],
    seen: &mut [bool],
) -> bool {
    for &row in &col_rows[col] {
        if seen[row] {
            continue;
        }
        seen[row] = true;
        if match_row[row].is_none()
            || dfs_match(
                match_row[row].unwrap(),
                col_rows,
                match_row,
                match_col,
                seen,
            )
        {
            match_row[row] = Some(col);
            match_col[col] = Some(row);
            return true;
        }
    }
    false
}

fn permute_rows_csr(
    matrix: &CscMatrix<Complex<Scalar>>,
    row_perm: &[usize],
) -> CsrMatrix<Complex<Scalar>> {
    let n = matrix.nrows();
    let mut inverse = vec![0; n];
    for (new, &old) in row_perm.iter().enumerate() {
        inverse[old] = new;
    }
    let mut rows: Vec<Vec<(usize, Complex<Scalar>)>> = vec![Vec::new(); n];
    for (row, col, &value) in matrix.triplet_iter() {
        rows[inverse[row]].push((col, value));
    }
    csr_from_rows(n, rows)
}

fn csr_from_rows(
    n: usize,
    mut rows: Vec<Vec<(usize, Complex<Scalar>)>>,
) -> CsrMatrix<Complex<Scalar>> {
    let mut row_offsets = Vec::with_capacity(n + 1);
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    row_offsets.push(0);
    for row in &mut rows {
        row.sort_by_key(|(col, _)| *col);
        row.dedup_by(|a, b| {
            if a.0 == b.0 {
                b.1 += a.1;
                true
            } else {
                false
            }
        });
        for &(col, value) in row.iter() {
            if value.norm() > 0.0 {
                col_indices.push(col);
                values.push(value);
            }
        }
        row_offsets.push(col_indices.len());
    }
    CsrMatrix::try_from_csr_data(n, n, row_offsets, col_indices, values)
        .expect("CSR data constructed from a square pattern")
}

type IluFactors = (CsrMatrix<Complex<Scalar>>, CsrMatrix<Complex<Scalar>>);

fn ilu0_csr(matrix: &CsrMatrix<Complex<Scalar>>) -> Result<IluFactors, SolverError> {
    let n = matrix.nrows();
    let mut rows: Vec<Vec<(usize, Complex<Scalar>)>> = (0..n)
        .map(|i| {
            matrix
                .row(i)
                .col_indices()
                .iter()
                .copied()
                .zip(matrix.row(i).values().iter().copied())
                .collect()
        })
        .collect();

    let row_norm: Vec<Scalar> = rows
        .iter()
        .map(|row| row.iter().map(|(_, v)| v.norm()).sum::<Scalar>().max(1e-30))
        .collect();

    for k in 0..n {
        let pivot = diagonal_entry(&rows[k], k).unwrap_or(Complex::new(0.0, 0.0));
        let pivot = if pivot.norm() < 1e-14 * row_norm[k] {
            let fill = Complex::new(1e-12 * row_norm[k], 0.0);
            set_entry(&mut rows[k], k, fill);
            fill
        } else {
            pivot
        };

        let lower: Vec<(usize, Complex<Scalar>)> = rows
            .iter()
            .enumerate()
            .skip(k + 1)
            .filter_map(|(i, row)| entry(row, k).map(|aik| (i, aik)))
            .collect();

        for (i, aik) in lower {
            let multiplier = aik / pivot;
            set_entry(&mut rows[i], k, multiplier);
            let upper: Vec<(usize, Complex<Scalar>)> =
                rows[k].iter().copied().filter(|(j, _)| *j > k).collect();
            for (j, ukj) in upper {
                if let Some(aij) = entry(&rows[i], j) {
                    set_entry(&mut rows[i], j, aij - multiplier * ukj);
                }
            }
        }
    }

    let mut l_rows = vec![Vec::new(); n];
    let mut u_rows = vec![Vec::new(); n];
    for i in 0..n {
        l_rows[i].push((i, Complex::new(1.0, 0.0)));
        for &(j, value) in &rows[i] {
            if j < i {
                l_rows[i].push((j, value));
            } else {
                u_rows[i].push((j, value));
            }
        }
        if diagonal_entry(&u_rows[i], i).is_none() {
            return Err(SolverError::SingularMatrix);
        }
    }
    Ok((csr_from_rows(n, l_rows), csr_from_rows(n, u_rows)))
}

fn entry(row: &[(usize, Complex<Scalar>)], col: usize) -> Option<Complex<Scalar>> {
    row.iter().find(|(j, _)| *j == col).map(|(_, v)| *v)
}

fn diagonal_entry(row: &[(usize, Complex<Scalar>)], i: usize) -> Option<Complex<Scalar>> {
    entry(row, i)
}

fn set_entry(row: &mut Vec<(usize, Complex<Scalar>)>, col: usize, value: Complex<Scalar>) {
    if let Some((_, slot)) = row.iter_mut().find(|(j, _)| *j == col) {
        *slot = value;
    } else {
        row.push((col, value));
        row.sort_by_key(|(j, _)| *j);
    }
}

fn csr_forward_solve(
    l: &CsrMatrix<Complex<Scalar>>,
    r: &DVector<Complex<Scalar>>,
) -> Result<DVector<Complex<Scalar>>, SolverError> {
    let n = l.nrows();
    let mut z = r.clone();
    for i in 0..n {
        let row = l.row(i);
        for (&col, &value) in row.col_indices().iter().zip(row.values()) {
            if col < i {
                let z_col = z[col];
                z[i] -= value * z_col;
            }
        }
    }
    Ok(z)
}

fn csr_backward_solve(
    u: &CsrMatrix<Complex<Scalar>>,
    r: &DVector<Complex<Scalar>>,
) -> Result<DVector<Complex<Scalar>>, SolverError> {
    let n = u.nrows();
    let mut z = r.clone();
    for i in (0..n).rev() {
        let row = u.row(i);
        let mut diag = Complex::new(0.0, 0.0);
        for (&col, &value) in row.col_indices().iter().zip(row.values()) {
            if col == i {
                diag = value;
            } else if col > i {
                let z_col = z[col];
                z[i] -= value * z_col;
            }
        }
        if diag.norm() < 1e-30 {
            return Err(SolverError::SingularMatrix);
        }
        z[i] /= diag;
    }
    Ok(z)
}

/// Builds the strongest available preconditioner, falling back to Jacobi.
pub fn default_preconditioner(
    matrix: &CscMatrix<Complex<Scalar>>,
) -> Result<Box<dyn Preconditioner + Send + Sync>, SolverError> {
    let mut ilu = Ilu0Preconditioner::new();
    match ilu.factorize(matrix) {
        Ok(()) => Ok(Box::new(ilu)),
        Err(_) => Ok(Box::new(JacobiPreconditioner::factorize(matrix)?)),
    }
}
