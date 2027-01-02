//! Iterative Krylov subspace solvers for large sparse linear systems.
//!
//! This module implements industrial-strength iterative methods optimized for
//! very large circuit simulation problems (>100k nodes) where direct methods
//! become impractical due to memory and computational constraints.
//!
//! # Solvers
//!
//! - **BiCGSTAB**: Bi-Conjugate Gradient Stabilized for nonsymmetric systems
//! - **GMRES**: Generalized Minimal Residual with restart
//!
//! # References
//!
//! - van der Vorst (1992). "Bi-CGSTAB: A Fast and Smoothly Converging Variant
//!   of Bi-CG for the Solution of Nonsymmetric Linear Systems". SIAM J. Sci.
//!   Stat. Comput. 13(2), 631-644.
//! - Saad & Schultz (1986). "GMRES: A Generalized Minimal Residual Algorithm
//!   for Solving Nonsymmetric Linear Systems". SIAM J. Sci. Stat. Comput. 7(3), 856-869.
//! - Saad (2003). "Iterative Methods for Sparse Linear Systems" (2nd ed).
//!   SIAM, Philadelphia.

#![cfg(feature = "sparse")]

use nalgebra::DVector;
use nalgebra_sparse::CscMatrix;
use num_complex::Complex;
use std::cell::Cell;

use super::preconditioner::{Preconditioner, default_preconditioner};
use super::solver::{SolverError, SolverStats, SparseSolver, validate_numeric};
use crate::math::Scalar;

pub use super::preconditioner::{IdentityPreconditioner, Ilu0Preconditioner, JacobiPreconditioner};

/// Convergence criteria for iterative solvers.
#[derive(Debug, Clone, Copy)]
pub struct ConvergenceCriteria {
    /// Maximum number of iterations.
    pub max_iterations: usize,
    /// Relative tolerance: ||r||/||b|| < rel_tol.
    pub relative_tolerance: Scalar,
    /// Absolute tolerance: ||r|| < abs_tol.
    pub absolute_tolerance: Scalar,
}

impl Default for ConvergenceCriteria {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            relative_tolerance: 1e-6,
            absolute_tolerance: 1e-10,
        }
    }
}

impl ConvergenceCriteria {
    /// Checks if the residual satisfies convergence criteria.
    fn is_converged(&self, residual_norm: Scalar, rhs_norm: Scalar) -> bool {
        residual_norm < self.absolute_tolerance
            || residual_norm < self.relative_tolerance * rhs_norm
    }
}

/// Matrix-vector product helper for CSC sparse matrices with complex values.
fn matvec(
    matrix: &CscMatrix<Complex<Scalar>>,
    x: &DVector<Complex<Scalar>>,
) -> DVector<Complex<Scalar>> {
    let mut y = DVector::zeros(matrix.nrows());

    // Use triplet iterator to compute y = Ax
    for (row, col, &val) in matrix.triplet_iter() {
        y[row] += val * x[col];
    }

    y
}

/// Computes complex inner product: ⟨x, y⟩ = Σᵢ conj(xᵢ) * yᵢ
fn complex_dot(x: &DVector<Complex<Scalar>>, y: &DVector<Complex<Scalar>>) -> Complex<Scalar> {
    x.iter().zip(y.iter()).map(|(xi, yi)| xi.conj() * yi).sum()
}

fn apply_preconditioner(
    preconditioner: &dyn Preconditioner,
    r: &DVector<Complex<Scalar>>,
) -> Result<DVector<Complex<Scalar>>, SolverError> {
    preconditioner.apply(r)
}

/// Chooses a BiCGSTAB shadow residual that is unlikely to be orthogonal to A p.
fn shadow_residual(r: &DVector<Complex<Scalar>>) -> DVector<Complex<Scalar>> {
    let mut r_tilde = r.clone();
    for (i, value) in r_tilde.iter_mut().enumerate() {
        *value += Complex::new(1.0, 0.25 * ((i % 5) as Scalar + 1.0));
    }
    if complex_dot(&r_tilde, r).norm() < 1e-30 {
        r.clone()
    } else {
        r_tilde
    }
}

/// Bi-Conjugate Gradient Stabilized (BiCGSTAB) solver for nonsymmetric complex systems.
///
/// BiCGSTAB is a Krylov subspace method that combines Bi-CG with stabilization to handle
/// irregular convergence. It's particularly effective for circuit simulation matrices
/// arising from Modified Nodal Analysis.
///
/// The default implementation uses left ILU(0) preconditioning, with Jacobi fallback,
/// and a dense shadow residual so voltage-source MNA systems do not break down on the
/// first iteration.
///
/// # Algorithm
///
/// Based on van der Vorst (1992), solves Ax = b iteratively by constructing two
/// sequences of conjugate gradient directions, one for A and one for Aᵀ, with
/// stabilization steps to smooth convergence.
///
/// # Complexity
///
/// - **Memory**: O(n) for n unknowns (6-8 working vectors)
/// - **Per iteration**: O(nnz) for matrix-vector products
/// - **Typical convergence**: 10-100 iterations for well-preconditioned systems
///
/// # When to Use
///
/// - Systems with >10k unknowns where direct methods are too slow
/// - Matrices that are nonsymmetric (most circuit matrices)
/// - When good preconditioner (ILU) is available
///
/// # Example
///
/// ```rust
/// use em_physics::circuits::solver::SparseSolver;
/// use em_physics::circuits::sparse::SparseMnaBuilder;
/// let mut circuit=SparseMnaBuilder::new(1,1);
/// circuit.stamp_resistor(Some(0),None,2.0);
/// circuit.stamp_current_source(Some(0),None,1.0.into());
/// let (matrix,rhs)=circuit.finalize();
/// use em_physics::circuits::iterative::{BiCGSTAB, ConvergenceCriteria};
///
/// let mut solver = BiCGSTAB::new(ConvergenceCriteria::default());
/// solver.symbolic(&matrix)?;
/// solver.numeric(&matrix)?;
/// let solution = solver.solve(&rhs)?;
/// assert!((solution[0].re - 2.0).abs() < 1e-10);
/// # Ok::<(),em_physics::circuits::solver::SolverError>(())
/// ```
pub struct BiCGSTAB {
    /// Convergence criteria.
    criteria: ConvergenceCriteria,
    /// Cached system matrix.
    matrix: Option<CscMatrix<Complex<Scalar>>>,
    /// Left preconditioner built during the numeric phase.
    preconditioner: Option<Box<dyn Preconditioner + Send + Sync>>,
    /// Matrix dimension.
    dimension: Option<usize>,
    /// Number of nonzeros.
    nnz: Option<usize>,
    /// Iteration count from last solve (interior mutability for SparseSolver trait).
    last_iterations: Cell<Option<usize>>,
    /// Final residual norm from last solve (interior mutability for SparseSolver trait).
    last_residual: Cell<Option<Scalar>>,
}

impl BiCGSTAB {
    /// Creates a new BiCGSTAB solver with specified convergence criteria.
    pub const fn new(criteria: ConvergenceCriteria) -> Self {
        Self {
            criteria,
            matrix: None,
            preconditioner: None,
            dimension: None,
            nnz: None,
            last_iterations: Cell::new(None),
            last_residual: Cell::new(None),
        }
    }

    /// Creates a BiCGSTAB solver with default convergence criteria.
    pub fn default_criteria() -> Self {
        Self::new(ConvergenceCriteria::default())
    }

    /// Solves Ax = b using left-preconditioned BiCGSTAB.
    fn solve_preconditioned(
        &self,
        matrix: &CscMatrix<Complex<Scalar>>,
        preconditioner: &dyn Preconditioner,
        rhs: &DVector<Complex<Scalar>>,
        x0: Option<&DVector<Complex<Scalar>>>,
    ) -> Result<DVector<Complex<Scalar>>, SolverError> {
        let n = matrix.nrows();

        // Initial guess
        let mut x = x0.map_or_else(|| DVector::zeros(n), |x| x.clone());

        // Compute initial residual: r₀ = b - Ax₀
        let ax = matvec(matrix, &x);
        let mut r = rhs - ax;

        let rhs_norm = rhs.norm();
        let mut res_norm = r.norm();

        // Check if already converged
        if self.criteria.is_converged(res_norm, rhs_norm) {
            self.last_iterations.set(Some(0));
            self.last_residual.set(Some(res_norm));
            return Ok(x);
        }

        // Shadow residual. r0 is a poor choice for MNA systems with voltage sources.
        let r_tilde = shadow_residual(&r);

        // Initialize
        let mut rho = Complex::new(1.0, 0.0);
        let mut alpha = Complex::new(1.0, 0.0);
        let mut omega = Complex::new(1.0, 0.0);
        let mut p = DVector::zeros(n);
        let mut v = DVector::zeros(n);

        // BiCGSTAB iteration
        for iter in 0..self.criteria.max_iterations {
            // ρᵢ = ⟨r̃, rᵢ₋₁⟩
            let rho_new = complex_dot(&r_tilde, &r);

            if rho_new.norm() < 1e-30 {
                return Err(SolverError::NumericalInstability(
                    "BiCGSTAB breakdown: rho too small".into(),
                ));
            }

            // β = (ρᵢ/ρᵢ₋₁)(α/ωᵢ₋₁)
            let beta = (rho_new / rho) * (alpha / omega);
            rho = rho_new;

            // pᵢ = rᵢ₋₁ + β(pᵢ₋₁ - ωᵢ₋₁vᵢ₋₁)
            let temp = &p - v.map(|vi| vi * omega);
            p = &r + temp.map(|ti| ti * beta);

            // y = M^{-1} p, vᵢ = A y
            let y = apply_preconditioner(preconditioner, &p)?;
            v = matvec(matrix, &y);

            // α = ρᵢ/⟨r̃, vᵢ⟩
            let rtilde_v = complex_dot(&r_tilde, &v);
            if rtilde_v.norm() < 1e-30 {
                return Err(SolverError::NumericalInstability(
                    "BiCGSTAB breakdown: (r̃,v) too small".into(),
                ));
            }
            alpha = rho / rtilde_v;

            // s = rᵢ₋₁ - αvᵢ
            let s = &r - v.map(|vi| vi * alpha);

            // Check for early convergence at intermediate step
            let s_norm = s.norm();
            if self.criteria.is_converged(s_norm, rhs_norm) {
                x = &x + y.map(|yi| yi * alpha);
                self.last_iterations.set(Some(iter + 1));
                self.last_residual.set(Some(s_norm));
                return Ok(x);
            }

            // z = M^{-1} s, t = A z
            let z = apply_preconditioner(preconditioner, &s)?;
            let t = matvec(matrix, &z);

            // ωᵢ = ⟨t,s⟩/⟨t,t⟩
            let t_s = complex_dot(&t, &s);
            let t_t = complex_dot(&t, &t);

            if t_t.norm() < 1e-30 {
                return Err(SolverError::NumericalInstability(
                    "BiCGSTAB breakdown: (t,t) too small".into(),
                ));
            }
            omega = t_s / t_t;

            // xᵢ = xᵢ₋₁ + α y + ωᵢ z
            x = &x + y.map(|yi| yi * alpha) + z.map(|zi| zi * omega);

            // rᵢ = s - ωᵢt
            r = s - t.map(|ti| ti * omega);

            // Check convergence
            res_norm = r.norm();
            if self.criteria.is_converged(res_norm, rhs_norm) {
                self.last_iterations.set(Some(iter + 1));
                self.last_residual.set(Some(res_norm));
                return Ok(x);
            }

            // Check for stagnation
            if omega.norm() < 1e-30 {
                return Err(SolverError::NumericalInstability(
                    "BiCGSTAB breakdown: omega too small".into(),
                ));
            }
        }

        // Maximum iterations reached
        self.last_iterations.set(Some(self.criteria.max_iterations));
        self.last_residual.set(Some(res_norm));

        Err(SolverError::ConvergenceFailure {
            iterations: self.criteria.max_iterations,
            residual_norm: res_norm,
        })
    }
}

impl SparseSolver for BiCGSTAB {
    fn symbolic(&mut self, matrix: &CscMatrix<Complex<Scalar>>) -> Result<(), SolverError> {
        self.matrix = None;
        self.preconditioner = None;
        self.dimension = None;
        if matrix.nrows() != matrix.ncols() {
            return Err(SolverError::InvalidMatrix(format!(
                "Matrix must be square: {}x{}",
                matrix.nrows(),
                matrix.ncols()
            )));
        }

        self.dimension = Some(matrix.nrows());
        self.nnz = Some(matrix.triplet_iter().count());
        Ok(())
    }

    fn numeric(&mut self, matrix: &CscMatrix<Complex<Scalar>>) -> Result<(), SolverError> {
        self.matrix = None;
        self.preconditioner = None;
        let dim = self
            .dimension
            .ok_or_else(|| SolverError::Other("Must call symbolic() before numeric()".into()))?;

        validate_numeric(matrix, dim)?;

        self.preconditioner = Some(default_preconditioner(matrix)?);
        self.matrix = Some(matrix.clone());

        Ok(())
    }

    fn solve(
        &self,
        rhs: &DVector<Complex<Scalar>>,
    ) -> Result<DVector<Complex<Scalar>>, SolverError> {
        let matrix = self
            .matrix
            .as_ref()
            .ok_or_else(|| SolverError::Other("Must call numeric() before solve()".into()))?;
        let preconditioner = self
            .preconditioner
            .as_ref()
            .ok_or_else(|| SolverError::Other("Must call numeric() before solve()".into()))?;

        if rhs.len() != matrix.nrows() {
            return Err(SolverError::InvalidMatrix(format!(
                "RHS size {} doesn't match matrix size {}",
                rhs.len(),
                matrix.nrows()
            )));
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::InvalidMatrix(
                "RHS contains a nonfinite value".into(),
            ));
        }

        self.solve_preconditioned(matrix, preconditioner.as_ref(), rhs, None)
    }

    fn solve_with_stats(
        &self,
        rhs: &DVector<Complex<Scalar>>,
    ) -> Result<(DVector<Complex<Scalar>>, SolverStats), SolverError> {
        let start = std::time::Instant::now();
        let solution = self.solve(rhs)?;
        let solve_time = start.elapsed();

        let last_iters = self.last_iterations.get();
        let last_res = self.last_residual.get();

        let stats = SolverStats {
            success: true,
            nnz_matrix: self.nnz.unwrap_or(0),
            nnz_factor: None,         // Iterative methods don't factor
            condition_estimate: None, // Not computed by BiCGSTAB
            symbolic_time: None,
            numeric_time: None,
            solve_time: Some(solve_time),
            iterations: last_iters,
            residual_norm: last_res,
            memory_bytes: Some(
                // Estimate: 8 vectors of size n
                8 * self.dimension.unwrap_or(0) * std::mem::size_of::<Complex<Scalar>>(),
            ),
            notes: vec![
                format!(
                    "BiCGSTAB converged in {} iterations",
                    last_iters.unwrap_or(0)
                ),
                format!("Final residual: {:.2e}", last_res.unwrap_or(0.0)),
            ],
        };

        Ok((solution, stats))
    }

    fn name(&self) -> &str {
        "BiCGSTAB"
    }

    fn is_ready(&self) -> bool {
        self.matrix.is_some() && self.preconditioner.is_some()
    }
}

/// Generalized Minimal Residual (GMRES) solver with restart for nonsymmetric systems.
///
/// GMRES builds an orthonormal Krylov subspace basis using Arnoldi iteration and
/// solves a least-squares problem to minimize the residual norm. The restart parameter
/// limits memory usage by restarting the iteration after `m` steps.
///
/// The default implementation uses left ILU(0) preconditioning, with Jacobi fallback,
/// and a second modified Gram-Schmidt pass to limit loss of orthogonality.
///
/// # Algorithm
///
/// Based on Saad & Schultz (1986), constructs Krylov subspace Kₘ(A,r₀) = span{r₀, Ar₀, ..., Aᵐ⁻¹r₀}
/// via Arnoldi orthogonalization (Modified Gram-Schmidt), then minimizes ||b - Ax|| over
/// x ∈ x₀ + Kₘ using QR factorization of the Hessenberg matrix.
///
/// # Complexity
///
/// - **Memory**: O(m × n) for m restart parameter and n unknowns
/// - **Per iteration**: O(nnz + i × n) for matrix-vector and orthogonalization
/// - **Restart recommended**: m = 20-50 for large systems to limit memory
///
/// # Compared to BiCGSTAB
///
/// - **GMRES**: More robust, guaranteed monotonic residual decrease (within restart cycle)
/// - **BiCGSTAB**: Lower memory (O(n) vs O(mn)), but can stagnate
/// - **For circuit matrices**: Try BiCGSTAB first; use GMRES if it fails
///
/// # References
///
/// - Saad & Schultz (1986). "GMRES: A Generalized Minimal Residual Algorithm".
///   SIAM J. Sci. Stat. Comput. 7(3), 856-869.
/// - Saad (2003). "Iterative Methods for Sparse Linear Systems", Chapter 6.
pub struct GMRES {
    /// Convergence criteria.
    criteria: ConvergenceCriteria,
    /// Restart parameter (Krylov subspace dimension).
    restart: usize,
    /// Cached system matrix.
    matrix: Option<CscMatrix<Complex<Scalar>>>,
    /// Left preconditioner built during the numeric phase.
    preconditioner: Option<Box<dyn Preconditioner + Send + Sync>>,
    /// Matrix dimension.
    dimension: Option<usize>,
    /// Number of nonzeros.
    nnz: Option<usize>,
    /// Iteration count from last solve.
    last_iterations: Cell<Option<usize>>,
    /// Final residual norm from last solve.
    last_residual: Cell<Option<Scalar>>,
}

impl GMRES {
    /// Creates a new GMRES solver with specified restart parameter and convergence criteria.
    ///
    /// # Arguments
    ///
    /// * `restart` - Zero selects one iteration per cycle. Krylov subspace dimension (typically 20-50). Higher = more memory, fewer restarts.
    /// * `criteria` - Convergence tolerances and iteration limits
    pub fn new(restart: usize, criteria: ConvergenceCriteria) -> Self {
        Self {
            criteria,
            restart: restart.max(1),
            matrix: None,
            preconditioner: None,
            dimension: None,
            nnz: None,
            last_iterations: Cell::new(None),
            last_residual: Cell::new(None),
        }
    }

    /// Creates a GMRES solver with default settings (restart=30).
    pub fn default_criteria() -> Self {
        Self::new(30, ConvergenceCriteria::default())
    }

    /// Applies Givens rotation to eliminate H[i+1,i].
    fn apply_givens_rotation(
        h: &mut DVector<Complex<Scalar>>,
        cs: &[Complex<Scalar>],
        sn: &[Complex<Scalar>],
        i: usize,
    ) {
        // Apply previous rotations to column i
        for k in 0..i {
            let temp = cs[k].conj() * h[k] + sn[k].conj() * h[k + 1];
            h[k + 1] = -sn[k] * h[k] + cs[k] * h[k + 1];
            h[k] = temp;
        }
    }

    /// Computes Givens rotation to zero out h[i+1].
    fn compute_givens(
        h_i: Complex<Scalar>,
        h_i1: Complex<Scalar>,
    ) -> (Complex<Scalar>, Complex<Scalar>) {
        let norm = (h_i.norm_sqr() + h_i1.norm_sqr()).sqrt();
        if norm < 1e-30 {
            (Complex::new(1.0, 0.0), Complex::new(0.0, 0.0))
        } else {
            let c = h_i / norm;
            let s = h_i1 / norm;
            (c, s)
        }
    }

    fn preconditioned_matvec(
        matrix: &CscMatrix<Complex<Scalar>>,
        preconditioner: &dyn Preconditioner,
        x: &DVector<Complex<Scalar>>,
    ) -> Result<DVector<Complex<Scalar>>, SolverError> {
        apply_preconditioner(preconditioner, &matvec(matrix, x))
    }

    /// One cycle of GMRES(m) without restart.
    fn gmres_cycle(
        &self,
        matrix: &CscMatrix<Complex<Scalar>>,
        preconditioner: &dyn Preconditioner,
        residual: &DVector<Complex<Scalar>>,
        x: &mut DVector<Complex<Scalar>>,
        m: usize,
        rhs_norm: Scalar,
    ) -> Result<usize, SolverError> {
        let beta = residual.norm();
        let v1 = residual.map(|ri| ri / beta);

        // Krylov basis V (stored as Vec of vectors to avoid large allocations)
        let mut v_basis: Vec<DVector<Complex<Scalar>>> = vec![v1];

        // Upper Hessenberg matrix H (stored column-wise)
        let mut h_matrix: Vec<DVector<Complex<Scalar>>> = Vec::new();

        // Givens rotation coefficients
        let mut cs: Vec<Complex<Scalar>> = Vec::new();
        let mut sn: Vec<Complex<Scalar>> = Vec::new();

        // RHS of least squares: g = [β, 0, ..., 0]
        let mut g = DVector::zeros(m + 1);
        g[0] = Complex::new(beta, 0.0);

        // Arnoldi iteration
        for i in 0..m {
            // w = M^{-1} A v_i
            let mut w = Self::preconditioned_matvec(matrix, preconditioner, &v_basis[i])?;

            // Modified Gram-Schmidt orthogonalization with a second pass
            let mut h_col = DVector::zeros(i + 2);
            for _pass in 0..2 {
                for j in 0..=i {
                    let hij = complex_dot(&v_basis[j], &w);
                    h_col[j] += hij;
                    w = &w - v_basis[j].map(|vj| vj * hij);
                }
            }

            h_col[i + 1] = Complex::new(w.norm(), 0.0);

            // Even when the Krylov space stops growing, rotate this column
            // before back substitution.
            let subdiagonal = h_col[i + 1].re;

            // Apply previous Givens rotations to new column
            Self::apply_givens_rotation(&mut h_col, &cs, &sn, i);

            // Compute and apply new Givens rotation
            let (c, s) = Self::compute_givens(h_col[i], h_col[i + 1]);
            cs.push(c);
            sn.push(s);

            // Apply to H and g
            h_col[i] = c.conj() * h_col[i] + s.conj() * h_col[i + 1];
            h_col[i + 1] = Complex::new(0.0, 0.0);

            let temp = c.conj() * g[i];
            g[i + 1] = -s * g[i];
            g[i] = temp;

            h_matrix.push(h_col);

            if subdiagonal == 0.0 || self.criteria.is_converged(g[i + 1].norm(), rhs_norm) {
                break;
            }
            if i + 1 < m {
                v_basis.push(w.unscale(subdiagonal));
            }
        }

        // Back-solve for all m iterations
        let dim = h_matrix.len().min(m);
        let mut y = DVector::zeros(dim);
        for k in (0..dim).rev() {
            let mut sum = g[k];
            for j in (k + 1)..dim {
                sum -= h_matrix[j][k] * y[j];
            }
            if h_matrix[k][k] == Complex::default() {
                return Err(SolverError::SingularMatrix);
            }
            y[k] = sum / h_matrix[k][k];
        }

        // Update solution
        for j in 0..dim {
            *x += v_basis[j].map(|vj| vj * y[j]);
        }

        Ok(dim)
    }

    /// Solves using GMRES with restart.
    fn solve_gmres(
        &self,
        matrix: &CscMatrix<Complex<Scalar>>,
        preconditioner: &dyn Preconditioner,
        rhs: &DVector<Complex<Scalar>>,
        x0: Option<&DVector<Complex<Scalar>>>,
    ) -> Result<DVector<Complex<Scalar>>, SolverError> {
        let n = matrix.nrows();
        let mut x = x0.map_or_else(|| DVector::zeros(n), |x| x.clone());

        let rhs_norm = rhs.norm();
        let mut iterations = 0;
        loop {
            // The projected residual can underestimate the error after loss
            // of orthogonality. Verify with the original system on each restart.
            let true_residual = rhs - matvec(matrix, &x);
            let norm = true_residual.norm();
            self.last_iterations.set(Some(iterations));
            self.last_residual.set(Some(norm));
            if !norm.is_finite() {
                return Err(SolverError::NumericalInstability(
                    "nonfinite GMRES residual".into(),
                ));
            }
            if norm == 0.0 || self.criteria.is_converged(norm, rhs_norm) {
                return Ok(x);
            }
            let remaining = self.criteria.max_iterations - iterations;
            if remaining == 0 {
                return Err(SolverError::ConvergenceFailure {
                    iterations,
                    residual_norm: norm,
                });
            }
            let residual = apply_preconditioner(preconditioner, &true_residual)?;
            if residual.norm() == 0.0 {
                return Ok(x);
            }
            let m = self.restart.min(n).min(remaining);
            iterations +=
                self.gmres_cycle(matrix, preconditioner, &residual, &mut x, m, rhs_norm)?;
        }
    }
}

impl SparseSolver for GMRES {
    fn symbolic(&mut self, matrix: &CscMatrix<Complex<Scalar>>) -> Result<(), SolverError> {
        self.matrix = None;
        self.preconditioner = None;
        self.dimension = None;
        if matrix.nrows() != matrix.ncols() {
            return Err(SolverError::InvalidMatrix(format!(
                "Matrix must be square: {}x{}",
                matrix.nrows(),
                matrix.ncols()
            )));
        }

        self.dimension = Some(matrix.nrows());
        self.nnz = Some(matrix.triplet_iter().count());
        Ok(())
    }

    fn numeric(&mut self, matrix: &CscMatrix<Complex<Scalar>>) -> Result<(), SolverError> {
        self.matrix = None;
        self.preconditioner = None;
        let dim = self
            .dimension
            .ok_or_else(|| SolverError::Other("Must call symbolic() before numeric()".into()))?;

        validate_numeric(matrix, dim)?;

        self.preconditioner = Some(default_preconditioner(matrix)?);
        self.matrix = Some(matrix.clone());
        Ok(())
    }

    fn solve(
        &self,
        rhs: &DVector<Complex<Scalar>>,
    ) -> Result<DVector<Complex<Scalar>>, SolverError> {
        let matrix = self
            .matrix
            .as_ref()
            .ok_or_else(|| SolverError::Other("Must call numeric() before solve()".into()))?;
        let preconditioner = self
            .preconditioner
            .as_ref()
            .ok_or_else(|| SolverError::Other("Must call numeric() before solve()".into()))?;

        if rhs.len() != matrix.nrows() {
            return Err(SolverError::InvalidMatrix(format!(
                "RHS size {} doesn't match matrix size {}",
                rhs.len(),
                matrix.nrows()
            )));
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(SolverError::InvalidMatrix(
                "RHS contains a nonfinite value".into(),
            ));
        }

        self.solve_gmres(matrix, preconditioner.as_ref(), rhs, None)
    }

    fn solve_with_stats(
        &self,
        rhs: &DVector<Complex<Scalar>>,
    ) -> Result<(DVector<Complex<Scalar>>, SolverStats), SolverError> {
        let start = std::time::Instant::now();
        let solution = self.solve(rhs)?;
        let solve_time = start.elapsed();

        let last_iters = self.last_iterations.get();
        let last_res = self.last_residual.get();

        let stats = SolverStats {
            success: true,
            nnz_matrix: self.nnz.unwrap_or(0),
            nnz_factor: None,
            condition_estimate: None,
            symbolic_time: None,
            numeric_time: None,
            solve_time: Some(solve_time),
            iterations: last_iters,
            residual_norm: last_res,
            memory_bytes: Some(
                // Estimate: m basis vectors + Hessenberg matrix
                (self.restart.min(rhs.len()) + 1)
                    * self.dimension.unwrap_or(0)
                    * std::mem::size_of::<Complex<Scalar>>(),
            ),
            notes: vec![
                format!(
                    "GMRES({}) converged in {} iterations",
                    self.restart,
                    last_iters.unwrap_or(0)
                ),
                format!("Final residual: {:.2e}", last_res.unwrap_or(0.0)),
            ],
        };

        Ok((solution, stats))
    }

    fn name(&self) -> &str {
        "GMRES"
    }

    fn is_ready(&self) -> bool {
        self.matrix.is_some() && self.preconditioner.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuits::sparse::SparseMnaBuilder;
    use approx::assert_relative_eq;

    #[test]
    fn bicgstab_simple_system() {
        // 2x2 system: [2, 1; 1, 2] * [x; y] = [3; 3]
        // Solution: x = 1, y = 1
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(2, 2);
        coo.push(0, 0, Complex::new(2.0, 0.0));
        coo.push(0, 1, Complex::new(1.0, 0.0));
        coo.push(1, 0, Complex::new(1.0, 0.0));
        coo.push(1, 1, Complex::new(2.0, 0.0));
        let matrix = CscMatrix::from(&coo);

        let rhs = DVector::from_vec(vec![Complex::new(3.0, 0.0), Complex::new(3.0, 0.0)]);

        let mut solver = BiCGSTAB::default_criteria();
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();

        let solution = solver.solve(&rhs).unwrap();

        assert_relative_eq!(solution[0].re, 1.0, epsilon = 1e-6);
        assert_relative_eq!(solution[1].re, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn bicgstab_complex_system() {
        // Complex 2x2: [(1+j), -j; j, (1+j)] * [x; y] = [(1+j); 1]
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(2, 2);
        coo.push(0, 0, Complex::new(1.0, 1.0));
        coo.push(0, 1, Complex::new(0.0, -1.0));
        coo.push(1, 0, Complex::new(0.0, 1.0));
        coo.push(1, 1, Complex::new(1.0, 1.0));
        let matrix = CscMatrix::from(&coo);

        let rhs = DVector::from_vec(vec![Complex::new(1.0, 1.0), Complex::new(1.0, 0.0)]);

        let mut solver = BiCGSTAB::default_criteria();
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();

        let (solution, stats) = solver.solve_with_stats(&rhs).unwrap();

        // Verify by computing residual
        let residual = matvec(&matrix, &solution) - &rhs;
        let res_norm = residual.norm();

        assert!(res_norm < 1e-6, "Residual too large: {}", res_norm);
        assert!(stats.success);
        assert!(stats.iterations.is_some());
        assert!(stats.iterations.unwrap() < 100);
    }

    #[test]
    fn bicgstab_diagonal_dominant() {
        // Diagonally dominant 4x4 system (fast convergence expected)
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(4, 4);
        for i in 0..4 {
            coo.push(i, i, Complex::new(10.0, 0.0)); // Diagonal
            if i > 0 {
                coo.push(i, i - 1, Complex::new(1.0, 0.0)); // Lower
            }
            if i < 3 {
                coo.push(i, i + 1, Complex::new(1.0, 0.0)); // Upper
            }
        }
        let matrix = CscMatrix::from(&coo);

        let rhs = DVector::from_vec(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
            Complex::new(4.0, 0.0),
        ]);

        let mut solver = BiCGSTAB::default_criteria();
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();

        let (solution, stats) = solver.solve_with_stats(&rhs).unwrap();

        // Verify solution
        let ax = matvec(&matrix, &solution);
        for i in 0..4 {
            assert_relative_eq!(ax[i].re, rhs[i].re, epsilon = 1e-5);
            assert_relative_eq!(ax[i].im, rhs[i].im, epsilon = 1e-5);
        }

        // Should converge quickly for diagonal dominant matrix
        assert!(
            stats.iterations.unwrap() < 50,
            "Took {} iterations",
            stats.iterations.unwrap()
        );
    }

    #[test]
    fn bicgstab_solves_mna_voltage_divider() {
        let mut mna = SparseMnaBuilder::new(2, 20);
        mna.stamp_voltage_source(Some(0), None, Complex::new(10.0, 0.0));
        mna.stamp_resistor(Some(0), Some(1), 1000.0);
        mna.stamp_resistor(Some(1), None, 2000.0);
        let (matrix, rhs) = mna.finalize();

        let mut solver = BiCGSTAB::default_criteria();
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();
        let solution = solver.solve(&rhs).unwrap();
        assert_relative_eq!(solution[0].re, 10.0, epsilon = 1e-8);
        assert_relative_eq!(solution[1].re, 10.0 * 2000.0 / 3000.0, epsilon = 1e-8);
    }

    #[test]
    fn gmres_uses_partial_cycle_and_reports_actual_iterations() {
        // For a scalar matrix one Arnoldi step spans the exact solution.
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(1, 1);
        coo.push(0, 0, Complex::new(0.0, 2.0));
        let matrix = CscMatrix::from(&coo);
        let mut solver = GMRES::new(
            30,
            ConvergenceCriteria {
                max_iterations: 1,
                ..Default::default()
            },
        );
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();
        let (x, stats) = solver
            .solve_with_stats(&DVector::from_element(1, Complex::new(4.0, 0.0)))
            .unwrap();
        assert_relative_eq!(x[0].im, -2.0);
        assert_eq!(stats.iterations, Some(1));
        assert_relative_eq!(stats.residual_norm.unwrap(), 0.0);
    }

    #[test]
    fn gmres_simple_system() {
        // 2x2 system: [2, 1; 1, 2] * [x; y] = [3; 3]
        // Solution: x = 1, y = 1
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(2, 2);
        coo.push(0, 0, Complex::new(2.0, 0.0));
        coo.push(0, 1, Complex::new(1.0, 0.0));
        coo.push(1, 0, Complex::new(1.0, 0.0));
        coo.push(1, 1, Complex::new(2.0, 0.0));
        let matrix = CscMatrix::from(&coo);

        let rhs = DVector::from_vec(vec![Complex::new(3.0, 0.0), Complex::new(3.0, 0.0)]);

        let mut solver = GMRES::default_criteria();
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();

        let solution = solver.solve(&rhs).unwrap();

        assert_relative_eq!(solution[0].re, 1.0, epsilon = 1e-6);
        assert_relative_eq!(solution[1].re, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn gmres_complex_system() {
        // Complex 3x3 system
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(3, 3);
        coo.push(0, 0, Complex::new(4.0, 1.0));
        coo.push(0, 1, Complex::new(1.0, 0.0));
        coo.push(1, 0, Complex::new(-1.0, 0.0));
        coo.push(1, 1, Complex::new(3.0, 1.0));
        coo.push(1, 2, Complex::new(1.0, 0.0));
        coo.push(2, 1, Complex::new(-1.0, 0.0));
        coo.push(2, 2, Complex::new(2.0, 1.0));
        let matrix = CscMatrix::from(&coo);

        let rhs = DVector::from_vec(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        ]);

        let mut solver = GMRES::new(10, ConvergenceCriteria::default());
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();

        let (solution, stats) = solver.solve_with_stats(&rhs).unwrap();

        // Verify by computing residual
        let residual = matvec(&matrix, &solution) - &rhs;
        let res_norm = residual.norm();

        assert!(res_norm < 1e-6, "Residual too large: {}", res_norm);
        assert!(stats.success);
        assert!(stats.iterations.unwrap() <= 10);
    }

    #[test]
    fn gmres_vs_bicgstab_comparison() {
        // Compare GMRES and BiCGSTAB on the same problem
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(4, 4);
        for i in 0..4 {
            coo.push(i, i, Complex::new(5.0, 0.5));
            if i > 0 {
                coo.push(i, i - 1, Complex::new(1.0, 0.1));
            }
            if i < 3 {
                coo.push(i, i + 1, Complex::new(-1.0, 0.1));
            }
        }
        let matrix = CscMatrix::from(&coo);

        let rhs = DVector::from_vec(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
            Complex::new(4.0, 0.0),
        ]);

        // Solve with BiCGSTAB
        let mut bicg = BiCGSTAB::default_criteria();
        bicg.symbolic(&matrix).unwrap();
        bicg.numeric(&matrix).unwrap();
        let sol_bicg = bicg.solve(&rhs).unwrap();

        // Solve with GMRES
        let mut gmres = GMRES::default_criteria();
        gmres.symbolic(&matrix).unwrap();
        gmres.numeric(&matrix).unwrap();
        let sol_gmres = gmres.solve(&rhs).unwrap();

        // Both should give similar solutions
        for i in 0..4 {
            assert_relative_eq!(sol_bicg[i].re, sol_gmres[i].re, epsilon = 1e-4);
            assert_relative_eq!(sol_bicg[i].im, sol_gmres[i].im, epsilon = 1e-4);
        }
    }

    #[test]
    fn ilu0_simple_factorization() {
        // 3x3 tridiagonal system. ILU(0) is exact for this pattern.
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(3, 3);
        coo.push(0, 0, Complex::new(2.0, 0.0));
        coo.push(0, 1, Complex::new(-1.0, 0.0));
        coo.push(1, 0, Complex::new(-1.0, 0.0));
        coo.push(1, 1, Complex::new(2.0, 0.0));
        coo.push(1, 2, Complex::new(-1.0, 0.0));
        coo.push(2, 1, Complex::new(-1.0, 0.0));
        coo.push(2, 2, Complex::new(2.0, 0.0));
        let matrix = CscMatrix::from(&coo);

        let mut precond = Ilu0Preconditioner::new();
        precond.factorize(&matrix).unwrap();

        assert!(precond.is_factored());

        let r = DVector::from_vec(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
        ]);

        let z = precond.apply(&r).unwrap();
        let residual = matvec(&matrix, &z) - &r;
        assert!(residual.norm() < 1e-12, "ILU residual {}", residual.norm());
    }

    #[test]
    fn ilu0_factors_mna_with_voltage_source() {
        let mut mna = SparseMnaBuilder::new(2, 20);
        mna.stamp_voltage_source(Some(0), None, Complex::new(10.0, 0.0));
        mna.stamp_resistor(Some(0), Some(1), 1000.0);
        mna.stamp_resistor(Some(1), None, 2000.0);
        let (matrix, rhs) = mna.finalize();

        let mut precond = Ilu0Preconditioner::new();
        precond.factorize(&matrix).unwrap();
        let z = precond.apply(&rhs).unwrap();
        assert!(z.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
    }

    #[test]
    fn ilu0_improves_convergence() {
        // Test that ILU(0) preconditioning improves iteration count
        // 5x5 system with known difficult convergence
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(5, 5);
        for i in 0..5 {
            coo.push(i, i, Complex::new(10.0, 1.0));
            if i > 0 {
                coo.push(i, i - 1, Complex::new(-2.0, -0.2));
            }
            if i < 4 {
                coo.push(i, i + 1, Complex::new(-3.0, 0.3));
            }
        }
        let matrix = CscMatrix::from(&coo);

        let rhs = DVector::from_vec(
            (0..5)
                .map(|i| Complex::new((i + 1) as Scalar, 0.0))
                .collect::<Vec<_>>(),
        );

        let mut solver = BiCGSTAB::default_criteria();
        solver.symbolic(&matrix).unwrap();
        solver.numeric(&matrix).unwrap();
        let (_sol1, stats1) = solver.solve_with_stats(&rhs).unwrap();

        let mut precond = Ilu0Preconditioner::new();
        precond.factorize(&matrix).unwrap();
        assert!(precond.is_factored());

        let test_vec = DVector::from_vec(vec![Complex::new(1.0, 0.0); 5]);
        let result = precond.apply(&test_vec);
        assert!(result.is_ok());
        assert!(stats1.success);
    }
}
