//! N-port network elements and Touchstone sNp import.
//!
//! Provides utilities to parse Touchstone files, stamp N-port admittance
//! models into MNA systems for AC analysis, and validate passivity.

use nalgebra::DMatrix;
use nalgebra::linalg::SymmetricEigen;
use num_complex::Complex;
use thiserror::Error;

use crate::math::Scalar;

use super::stamp::{AcContext, MnaBuilder, Node};

/// Default tolerance for passivity checks (accounts for numerical precision).
const PASSIVITY_TOLERANCE: Scalar = 1e-12;

/// Errors returned when constructing reference impedances.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum ReferenceImpedanceError {
    /// Raised when an empty impedance list is provided.
    #[error("reference impedance list is empty")]
    Empty,
    /// Raised when a reference impedance value is not finite.
    #[error("reference impedance at index {index} is not finite: {value}")]
    NonFinite {
        /// Zero based port index.
        index: usize,

        /// Supplied reference impedance in ohms.
        value: Scalar,
    },
    /// Raised when a reference impedance value is non-positive.
    #[error("reference impedance at index {index} must be positive, got {value}")]
    NonPositive {
        /// Zero based port index.
        index: usize,

        /// Supplied reference impedance in ohms.
        value: Scalar,
    },
}

/// Per-port reference impedances for multiport conversions.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceImpedance {
    values: Vec<Scalar>,
}

impl ReferenceImpedance {
    /// Constructs per-port reference impedances from explicit values.
    pub fn new(values: Vec<Scalar>) -> Result<Self, ReferenceImpedanceError> {
        if values.is_empty() {
            return Err(ReferenceImpedanceError::Empty);
        }
        for (index, value) in values.iter().copied().enumerate() {
            if !value.is_finite() {
                return Err(ReferenceImpedanceError::NonFinite { index, value });
            }
            if value <= 0.0 {
                return Err(ReferenceImpedanceError::NonPositive { index, value });
            }
        }
        Ok(Self { values })
    }

    /// Constructs a uniform reference impedance applied to all ports.
    pub fn uniform(z0: Scalar, ports: usize) -> Result<Self, ReferenceImpedanceError> {
        Self::new(vec![z0; ports])
    }

    /// Returns the number of ports covered by this reference impedance.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns true if there are no reference impedances.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns the per-port reference impedances.
    #[must_use]
    pub fn values(&self) -> &[Scalar] {
        &self.values
    }

    fn sqrt_values(&self) -> Vec<Scalar> {
        self.values.iter().map(|value| value.sqrt()).collect()
    }

    fn inv_sqrt_values(&self) -> Vec<Scalar> {
        self.values.iter().map(|value| 1.0 / value.sqrt()).collect()
    }
}

/// Errors returned by N-port conversions and operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum NPortError {
    /// Raised when attempting to operate on an empty network.
    #[error("N-port network has no frequency data")]
    EmptyNetwork,
    /// Raised when port counts do not match expectations.
    #[error("port count mismatch: expected {expected}, got {found}")]
    PortCountMismatch {
        /// Required number of ports.
        expected: usize,
        /// Supplied number of ports.
        found: usize,
    },
    /// Raised when a matrix is not square.
    #[error("matrix must be square, got {rows}x{cols}")]
    NonSquare {
        /// Matrix row count.
        rows: usize,
        /// Matrix column count.
        cols: usize,
    },
    /// Raised when a matrix dimension does not match the port count.
    #[error("matrix size {rows}x{cols} does not match port count {expected}")]
    DimensionMismatch {
        /// Required port count.
        expected: usize,
        /// Number of matrix rows.
        rows: usize,
        /// Number of matrix columns.
        cols: usize,
    },
    /// Raised when a matrix is singular or ill-conditioned.
    #[error("matrix is singular or ill-conditioned")]
    SingularMatrix,
    /// Raised when reference impedances are invalid.
    #[error(transparent)]
    ReferenceImpedance(#[from] ReferenceImpedanceError),
    /// Raised when a port terminal refers to a node outside the MNA system.
    #[error("port node {node} is outside the allocated MNA nodes")]
    InvalidPortNode {
        /// Out-of-range node index.
        node: usize,
    },
    /// Raised when a frequency index is outside the stored samples.
    #[error("frequency index {index} is outside 0..{len}")]
    FrequencyIndexOutOfRange {
        /// Requested sample index.
        index: usize,
        /// Number of stored frequency samples.
        len: usize,
    },
}

/// Result of passivity validation at a single frequency point.
///
/// A network is passive at a frequency if all singular values of its
/// S-parameter matrix are <= 1, meaning it cannot generate energy.
#[derive(Debug, Clone, PartialEq)]
pub struct PassivityResult {
    /// Frequency in Hz where this check was performed.
    pub frequency_hz: Scalar,
    /// True if the network is passive at this frequency.
    pub is_passive: bool,
    /// Maximum singular value of the S-parameter matrix.
    pub max_singular_value: Scalar,
    /// Passivity margin: 1.0 - max_singular_value.
    /// Positive means passive, negative means active (energy-generating).
    pub margin: Scalar,
}

/// Summary of passivity validation across all frequencies.
///
/// # References
///
/// - Gustavsen, B., & Semlyen, A. (1999). "Enforcing Passivity for Admittance
///   Matrices Approximated by Rational Functions". IEEE Trans. Power Systems.
#[derive(Debug, Clone)]
pub struct PassivityReport {
    /// True if the network is passive at all frequencies.
    pub all_passive: bool,
    /// List of frequency points where passivity is violated.
    pub violations: Vec<PassivityResult>,
    /// Worst (most negative) passivity margin across all frequencies.
    pub worst_margin: Scalar,
    /// Frequency (Hz) where the worst margin occurs, if any data exists.
    pub worst_frequency_hz: Option<Scalar>,
}

/// Result of passivity validation on the Hermitian part of Y or Z.
#[derive(Debug, Clone, PartialEq)]
pub struct HermitianPassivityResult {
    /// Frequency in Hz where this check was performed.
    pub frequency_hz: Scalar,
    /// True if the network is passive at this frequency.
    pub is_passive: bool,
    /// Minimum eigenvalue of the Hermitian part.
    pub min_eigenvalue: Scalar,
    /// Passivity margin: min_eigenvalue (>= 0 means passive).
    pub margin: Scalar,
}

/// Summary of Hermitian passivity validation across all frequencies.
#[derive(Debug, Clone)]
pub struct HermitianPassivityReport {
    /// True if the network is passive at all frequencies.
    pub all_passive: bool,
    /// List of frequency points where passivity is violated.
    pub violations: Vec<HermitianPassivityResult>,
    /// Worst (most negative) passivity margin across all frequencies.
    pub worst_margin: Scalar,
    /// Frequency (Hz) where the worst margin occurs, if any data exists.
    pub worst_frequency_hz: Option<Scalar>,
}

/// Representation of an N-port network as frequency-dependent S-parameters.
#[derive(Debug, Clone)]
pub struct NPortNetwork {
    /// Number of ports in each scattering matrix.
    pub port_count: usize,
    /// Reference impedance per port (real, power-wave normalization).
    pub z0: ReferenceImpedance,
    /// Frequencies in Hz.
    pub frequencies: Vec<Scalar>,
    /// For each frequency index f, an (n x n) matrix of S-parameters.
    pub sparams: Vec<DMatrix<Complex<Scalar>>>,
}

impl NPortNetwork {
    /// Returns the S-parameter matrix interpolated (nearest neighbor) at `freq_hz`.
    pub fn s_at(&self, freq_hz: Scalar) -> Result<&DMatrix<Complex<Scalar>>, NPortError> {
        if self.frequencies.is_empty() {
            return Err(NPortError::EmptyNetwork);
        }
        // Nearest neighbor selection
        let mut best_idx = 0usize;
        let mut best_err = (self.frequencies[0] - freq_hz).abs();
        for (i, f) in self.frequencies.iter().enumerate() {
            let err = (f - freq_hz).abs();
            if err < best_err {
                best_err = err;
                best_idx = i;
            }
        }
        self.sparams.get(best_idx).ok_or(NPortError::EmptyNetwork)
    }

    /// Converts S-parameters to Y-parameters using power-wave normalization.
    ///
    /// Y = K^{-1} * (I - S) * (I + S)^{-1} * K^{-1}, K = diag(sqrt(z0)).
    pub fn s_to_y(
        &self,
        s: &DMatrix<Complex<Scalar>>,
    ) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        self.ensure_matrix(s)?;
        let n = self.port_count;
        let i = DMatrix::<Complex<Scalar>>::identity(n, n);
        let denom = &i + s;
        let inv = Self::invert(&denom)?;
        let middle = (&i - s) * inv;
        let inv_sqrt = self.z0.inv_sqrt_values();
        Self::scale_rows_cols(&middle, &inv_sqrt, &inv_sqrt)
    }

    /// Converts S-parameters to Z-parameters using power-wave normalization.
    ///
    /// Z = K * (I + S) * (I - S)^{-1} * K, K = diag(sqrt(z0)).
    pub fn s_to_z(
        &self,
        s: &DMatrix<Complex<Scalar>>,
    ) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        self.ensure_matrix(s)?;
        let n = self.port_count;
        let i = DMatrix::<Complex<Scalar>>::identity(n, n);
        let denom = &i - s;
        let inv = Self::invert(&denom)?;
        let middle = (&i + s) * inv;
        let sqrt = self.z0.sqrt_values();
        Self::scale_rows_cols(&middle, &sqrt, &sqrt)
    }

    /// Converts Z-parameters to S-parameters using power-wave normalization.
    pub fn z_to_s(
        &self,
        z: &DMatrix<Complex<Scalar>>,
    ) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        self.ensure_matrix(z)?;
        let n = self.port_count;
        let inv_sqrt = self.z0.inv_sqrt_values();
        let normalized = Self::scale_rows_cols(z, &inv_sqrt, &inv_sqrt)?;
        let i = DMatrix::<Complex<Scalar>>::identity(n, n);
        let denom = &normalized + &i;
        let inv = Self::invert(&denom)?;
        let num = &normalized - &i;
        Ok(num * inv)
    }

    /// Converts Y-parameters to S-parameters using power-wave normalization.
    pub fn y_to_s(
        &self,
        y: &DMatrix<Complex<Scalar>>,
    ) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        self.ensure_matrix(y)?;
        let n = self.port_count;
        let sqrt = self.z0.sqrt_values();
        let normalized = Self::scale_rows_cols(y, &sqrt, &sqrt)?;
        let i = DMatrix::<Complex<Scalar>>::identity(n, n);
        let denom = &normalized + &i;
        let inv = Self::invert(&denom)?;
        let num = &i - &normalized;
        Ok(num * inv)
    }

    /// Converts Z-parameters to Y-parameters.
    pub fn z_to_y(
        &self,
        z: &DMatrix<Complex<Scalar>>,
    ) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        self.ensure_matrix(z)?;
        Self::invert(z)
    }

    /// Converts Y-parameters to Z-parameters.
    pub fn y_to_z(
        &self,
        y: &DMatrix<Complex<Scalar>>,
    ) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        self.ensure_matrix(y)?;
        Self::invert(y)
    }

    /// Returns the Y-parameter matrix interpolated (nearest neighbor) at `freq_hz`.
    pub fn y_at(&self, freq_hz: Scalar) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        let s = self.s_at(freq_hz)?;
        self.s_to_y(s)
    }

    /// Returns the Z-parameter matrix interpolated (nearest neighbor) at `freq_hz`.
    pub fn z_at(&self, freq_hz: Scalar) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        let s = self.s_at(freq_hz)?;
        self.s_to_z(s)
    }

    fn ensure_matrix(&self, matrix: &DMatrix<Complex<Scalar>>) -> Result<(), NPortError> {
        if matrix.nrows() != matrix.ncols() {
            return Err(NPortError::NonSquare {
                rows: matrix.nrows(),
                cols: matrix.ncols(),
            });
        }
        if matrix.nrows() != self.port_count {
            return Err(NPortError::DimensionMismatch {
                expected: self.port_count,
                rows: matrix.nrows(),
                cols: matrix.ncols(),
            });
        }
        if self.z0.len() != self.port_count {
            return Err(NPortError::PortCountMismatch {
                expected: self.port_count,
                found: self.z0.len(),
            });
        }
        Ok(())
    }

    fn scale_rows_cols(
        matrix: &DMatrix<Complex<Scalar>>,
        left: &[Scalar],
        right: &[Scalar],
    ) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        if matrix.nrows() != left.len() || matrix.ncols() != right.len() {
            return Err(NPortError::DimensionMismatch {
                expected: matrix.nrows(),
                rows: left.len(),
                cols: right.len(),
            });
        }
        let mut out = matrix.clone();
        for i in 0..out.nrows() {
            let row_scale = left[i];
            for j in 0..out.ncols() {
                out[(i, j)] *= Complex::new(row_scale * right[j], 0.0);
            }
        }
        Ok(out)
    }

    fn invert(matrix: &DMatrix<Complex<Scalar>>) -> Result<DMatrix<Complex<Scalar>>, NPortError> {
        matrix
            .clone()
            .try_inverse()
            .ok_or(NPortError::SingularMatrix)
    }

    fn sample_at(
        &self,
        freq_idx: usize,
    ) -> Result<(&DMatrix<Complex<Scalar>>, Scalar), NPortError> {
        let len = self.frequencies.len().min(self.sparams.len());
        if freq_idx >= len {
            return Err(NPortError::FrequencyIndexOutOfRange {
                index: freq_idx,
                len,
            });
        }
        Ok((&self.sparams[freq_idx], self.frequencies[freq_idx]))
    }

    /// Check passivity at a single frequency index.
    ///
    /// Uses SVD to compute singular values of the S-parameter matrix. A network is
    /// passive if all singular values are <= 1 (within numerical tolerance).
    pub fn check_passivity_at(&self, freq_idx: usize) -> Result<PassivityResult, NPortError> {
        let (s, freq_hz) = self.sample_at(freq_idx)?;

        // Compute singular values via SVD
        // For complex matrices, singular values are the square roots of eigenvalues of S^H * S
        let svd = s.clone().svd(false, false);
        let max_sv = svd.singular_values.iter().cloned().fold(0.0_f64, f64::max);
        let margin = 1.0 - max_sv;

        Ok(PassivityResult {
            frequency_hz: freq_hz,
            is_passive: max_sv <= 1.0 + PASSIVITY_TOLERANCE,
            max_singular_value: max_sv,
            margin,
        })
    }

    /// Check passivity across all frequency points.
    ///
    /// Returns a comprehensive report including all violations and the worst-case margin.
    #[must_use]
    pub fn check_passivity(&self) -> PassivityReport {
        if self.frequencies.is_empty() {
            return PassivityReport {
                all_passive: true,
                violations: Vec::new(),
                worst_margin: Scalar::INFINITY,
                worst_frequency_hz: None,
            };
        }

        let mut violations = Vec::new();
        let mut worst_margin = Scalar::INFINITY;
        let mut worst_freq = None;
        let mut missing_sample = self.frequencies.len() != self.sparams.len();

        for idx in 0..self.frequencies.len() {
            let Ok(result) = self.check_passivity_at(idx) else {
                missing_sample = true;
                continue;
            };

            if result.margin < worst_margin {
                worst_margin = result.margin;
                worst_freq = Some(result.frequency_hz);
            }

            if !result.is_passive {
                violations.push(result);
            }
        }

        PassivityReport {
            all_passive: !missing_sample && violations.is_empty(),
            violations,
            worst_margin,
            worst_frequency_hz: worst_freq,
        }
    }

    /// Check passivity from the Hermitian part of Y-parameters at a single frequency index.
    pub fn check_passivity_y_at(
        &self,
        freq_idx: usize,
    ) -> Result<HermitianPassivityResult, NPortError> {
        let (s, freq_hz) = self.sample_at(freq_idx)?;
        let y = self.s_to_y(s)?;
        let min_eigenvalue = Self::hermitian_min_eigenvalue(&y);
        let margin = min_eigenvalue;
        Ok(HermitianPassivityResult {
            frequency_hz: freq_hz,
            is_passive: min_eigenvalue >= -PASSIVITY_TOLERANCE,
            min_eigenvalue,
            margin,
        })
    }

    /// Check passivity from the Hermitian part of Z-parameters at a single frequency index.
    pub fn check_passivity_z_at(
        &self,
        freq_idx: usize,
    ) -> Result<HermitianPassivityResult, NPortError> {
        let (s, freq_hz) = self.sample_at(freq_idx)?;
        let z = self.s_to_z(s)?;
        let min_eigenvalue = Self::hermitian_min_eigenvalue(&z);
        let margin = min_eigenvalue;
        Ok(HermitianPassivityResult {
            frequency_hz: freq_hz,
            is_passive: min_eigenvalue >= -PASSIVITY_TOLERANCE,
            min_eigenvalue,
            margin,
        })
    }

    /// Check passivity from the Hermitian part of Y-parameters across all frequencies.
    pub fn check_passivity_y(&self) -> Result<HermitianPassivityReport, NPortError> {
        if self.frequencies.is_empty() {
            return Ok(HermitianPassivityReport {
                all_passive: true,
                violations: Vec::new(),
                worst_margin: Scalar::INFINITY,
                worst_frequency_hz: None,
            });
        }

        let mut violations = Vec::new();
        let mut worst_margin = Scalar::INFINITY;
        let mut worst_freq = None;

        for idx in 0..self.frequencies.len() {
            let result = self.check_passivity_y_at(idx)?;

            if result.margin < worst_margin {
                worst_margin = result.margin;
                worst_freq = Some(result.frequency_hz);
            }

            if !result.is_passive {
                violations.push(result);
            }
        }

        Ok(HermitianPassivityReport {
            all_passive: violations.is_empty(),
            violations,
            worst_margin,
            worst_frequency_hz: worst_freq,
        })
    }

    /// Check passivity from the Hermitian part of Z-parameters across all frequencies.
    pub fn check_passivity_z(&self) -> Result<HermitianPassivityReport, NPortError> {
        if self.frequencies.is_empty() {
            return Ok(HermitianPassivityReport {
                all_passive: true,
                violations: Vec::new(),
                worst_margin: Scalar::INFINITY,
                worst_frequency_hz: None,
            });
        }

        let mut violations = Vec::new();
        let mut worst_margin = Scalar::INFINITY;
        let mut worst_freq = None;

        for idx in 0..self.frequencies.len() {
            let result = self.check_passivity_z_at(idx)?;

            if result.margin < worst_margin {
                worst_margin = result.margin;
                worst_freq = Some(result.frequency_hz);
            }

            if !result.is_passive {
                violations.push(result);
            }
        }

        Ok(HermitianPassivityReport {
            all_passive: violations.is_empty(),
            violations,
            worst_margin,
            worst_frequency_hz: worst_freq,
        })
    }

    /// Returns true if the network is passive at all frequencies.
    ///
    /// This is a convenience method equivalent to `check_passivity().all_passive`.
    #[must_use]
    pub fn is_passive(&self) -> bool {
        self.frequencies.iter().enumerate().all(|(idx, _)| {
            self.check_passivity_at(idx)
                .map(|result| result.is_passive)
                .unwrap_or(false)
        })
    }

    fn hermitian_min_eigenvalue(matrix: &DMatrix<Complex<Scalar>>) -> Scalar {
        let hermitian = (matrix.clone() + matrix.adjoint()) * Complex::new(0.5, 0.0);
        let eigen = SymmetricEigen::new(hermitian);
        let mut min_value = Scalar::INFINITY;
        for value in eigen.eigenvalues.iter() {
            if *value < min_value {
                min_value = *value;
            }
        }
        min_value
    }

    /// Stamps the N-port as a frequency-domain port admittance matrix between `ports`.
    ///
    /// Each port i is described by a pair of nodes (p_i, n_i) for positive and negative terminals.
    ///
    /// For Y-port matrix Y (n x n), contributions are applied for each Y_ij as a 2x2 block
    /// between the node pairs of port i and port j.
    pub fn stamp_into_mna(
        &self,
        ctx: AcContext,
        ports: &[(Node, Node)],
        mna: &mut MnaBuilder,
    ) -> Result<(), NPortError> {
        if ports.len() != self.port_count {
            return Err(NPortError::PortCountMismatch {
                expected: self.port_count,
                found: ports.len(),
            });
        }
        let node_count = mna.dimensions().0;
        for &(positive, negative) in ports {
            if let Some(node) = positive
                && node >= node_count
            {
                return Err(NPortError::InvalidPortNode { node });
            }
            if let Some(node) = negative
                && node >= node_count
            {
                return Err(NPortError::InvalidPortNode { node });
            }
        }
        let freq_hz = ctx.omega / (2.0 * std::f64::consts::PI);
        let s = self.s_at(freq_hz)?;
        let y = self.s_to_y(s)?;

        // For each Y_ij, stamp 4 entries coupling port voltages V_i and V_j.
        // V_i = V(p_i) - V(n_i). Current defined into the network.
        for i in 0..self.port_count {
            let (pi, ni) = ports[i];
            let pi_idx = pi;
            let ni_idx = ni;
            for j in 0..self.port_count {
                let (pj, nj) = ports[j];
                let yij = y[(i, j)];
                if yij == Complex::new(0.0, 0.0) {
                    continue;
                }

                // Stamp 2x2 block:
                // [ +yij  -yij; -yij  +yij ] between (pi,ni) rows and (pj,nj) cols
                if let Some(pi_) = pi_idx
                    && let Some(pj_) = pj
                {
                    mna.add_matrix_entry(pi_, pj_, yij);
                }
                if let Some(pi_) = pi_idx
                    && let Some(nj_) = nj
                {
                    mna.add_matrix_entry(pi_, nj_, -yij);
                }
                if let Some(ni_) = ni_idx
                    && let Some(pj_) = pj
                {
                    mna.add_matrix_entry(ni_, pj_, -yij);
                }
                if let Some(ni_) = ni_idx
                    && let Some(nj_) = nj
                {
                    mna.add_matrix_entry(ni_, nj_, yij);
                }
            }
        }
        Ok(())
    }
}

/// Reads full Touchstone S matrices, one frequency per line (RI, MA or DB).
///
/// An option line uses Touchstone defaults for omitted tokens. Headerless
/// input uses Hz and rectangular coordinates for compatibility.
pub fn read_touchstone(contents: &str) -> Result<NPortNetwork, String> {
    enum Format {
        Rectangular,
        Polar,
        Decibels,
    }
    let mut z0 = 50.0;
    let mut format = Format::Rectangular;
    let mut scale = 1.0;
    let mut freqs = Vec::new();
    let mut mats: Vec<DMatrix<Complex<Scalar>>> = Vec::new();
    let mut lines = contents
        .lines()
        .map(|line| line.split('!').next().unwrap_or_default().trim())
        .filter(|line| !line.is_empty())
        .peekable();
    if let Some(header) = lines.peek().and_then(|l| l.strip_prefix('#')) {
        let header = header.to_ascii_uppercase();
        let mut options = header.split_whitespace();
        scale = 1e9;
        format = Format::Polar;
        while let Some(token) = options.next() {
            match token {
                "HZ" => scale = 1.0,
                "KHZ" => scale = 1e3,
                "MHZ" => scale = 1e6,
                "GHZ" => scale = 1e9,
                "S" => {}
                "RI" => format = Format::Rectangular,
                "MA" => format = Format::Polar,
                "DB" => format = Format::Decibels,
                "R" => {
                    z0 = options
                        .next()
                        .ok_or("missing reference impedance")?
                        .parse()
                        .map_err(|_| "invalid reference impedance")?
                }
                _ => return Err(format!("unsupported Touchstone option {token}")),
            }
        }
        lines.next();
    }
    for line in lines {
        let mut tokens = line.split_whitespace();
        let frequency = tokens
            .next()
            .ok_or("missing frequency")?
            .parse::<Scalar>()
            .map_err(|_| "invalid frequency")?
            * scale;
        if !frequency.is_finite() || frequency < 0.0 {
            return Err("invalid frequency".into());
        }
        let mut values = Vec::new();
        while let Some(first) = tokens.next() {
            let a = first.parse::<Scalar>().map_err(|_| "invalid parameter")?;
            let b = tokens
                .next()
                .ok_or("missing parameter")?
                .parse::<Scalar>()
                .map_err(|_| "invalid parameter")?;
            let value = match format {
                Format::Rectangular => Complex::new(a, b),
                Format::Polar => Complex::from_polar(a, b.to_radians()),
                Format::Decibels => Complex::from_polar(10f64.powf(a / 20.0), b.to_radians()),
            };
            if !a.is_finite() || !value.is_finite() {
                return Err("nonfinite parameter".into());
            }
            values.push(value);
        }
        let n = values.len().isqrt();
        if n == 0 || n * n != values.len() || mats.first().is_some_and(|m| m.nrows() != n) {
            return Err("malformed or inconsistent sNp row".into());
        }
        // Only two-port files use the legacy S11 S21 S12 S22 order.
        mats.push(if n == 2 {
            DMatrix::from_column_slice(n, n, &values)
        } else {
            DMatrix::from_row_slice(n, n, &values)
        });
        freqs.push(frequency);
    }
    let n = mats.first().ok_or("missing data")?.nrows();
    let z0 = ReferenceImpedance::uniform(z0, n).map_err(|err| err.to_string())?;
    Ok(NPortNetwork {
        port_count: n,
        z0,
        frequencies: freqs,
        sparams: mats,
    })
}

/// Parse a Touchstone file and validate passivity.
///
/// Returns both the parsed network and a passivity report. This is useful when
/// importing S-parameter data that should represent a passive device (e.g., a
/// connector, filter, or transmission line).
///
/// # Errors
///
/// Returns an error if the Touchstone file is malformed.
pub fn read_touchstone_checked(contents: &str) -> Result<(NPortNetwork, PassivityReport), String> {
    let network = read_touchstone(contents)?;
    let report = network.check_passivity();
    Ok((network, report))
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;

    fn uniform_z0(ports: usize) -> ReferenceImpedance {
        ReferenceImpedance::uniform(50.0, ports).unwrap()
    }

    /// Create a matched load (perfect absorber): S = 0 matrix.
    /// This is maximally passive with margin = 1.0.
    #[test]
    fn test_passivity_matched_load() {
        let network = NPortNetwork {
            port_count: 2,
            z0: uniform_z0(2),
            frequencies: vec![1e9],
            sparams: vec![DMatrix::zeros(2, 2)],
        };

        let result = network.check_passivity_at(0).unwrap();
        assert!(result.is_passive);
        assert!((result.max_singular_value - 0.0).abs() < 1e-10);
        assert!((result.margin - 1.0).abs() < 1e-10);
        assert!(network.is_passive());
    }

    /// Create a lossless network (unitary S-matrix): S^H * S = I.
    /// Singular values are all 1.0, margin = 0.0.
    #[test]
    fn test_passivity_lossless() {
        // Simple lossless 2-port: ideal coupler-like behavior
        // S = [[0, 1], [1, 0]] is unitary (swap ports)
        let mut s = DMatrix::zeros(2, 2);
        s[(0, 1)] = Complex::new(1.0, 0.0);
        s[(1, 0)] = Complex::new(1.0, 0.0);

        let network = NPortNetwork {
            port_count: 2,
            z0: uniform_z0(2),
            frequencies: vec![1e9],
            sparams: vec![s],
        };

        let result = network.check_passivity_at(0).unwrap();
        assert!(result.is_passive);
        assert!((result.max_singular_value - 1.0).abs() < 1e-10);
        assert!(result.margin.abs() < 1e-10);
    }

    /// Create an active (non-passive) network with gain.
    /// S has singular value > 1, should fail passivity check.
    #[test]
    fn test_passivity_active_network() {
        // S = [[2, 0], [0, 0]] has singular value 2.0 (amplifier-like)
        let mut s = DMatrix::zeros(2, 2);
        s[(0, 0)] = Complex::new(2.0, 0.0);

        let network = NPortNetwork {
            port_count: 2,
            z0: uniform_z0(2),
            frequencies: vec![1e9],
            sparams: vec![s],
        };

        let result = network.check_passivity_at(0).unwrap();
        assert!(!result.is_passive);
        assert!((result.max_singular_value - 2.0).abs() < 1e-10);
        assert!((result.margin - (-1.0)).abs() < 1e-10);
        assert!(!network.is_passive());
    }

    /// Test passivity report across multiple frequencies with one violation.
    #[test]
    fn test_passivity_report_mixed() {
        let passive_s = DMatrix::zeros(2, 2);
        let mut active_s = DMatrix::zeros(2, 2);
        active_s[(0, 0)] = Complex::new(1.5, 0.0);

        let network = NPortNetwork {
            port_count: 2,
            z0: uniform_z0(2),
            frequencies: vec![1e9, 2e9, 3e9],
            sparams: vec![passive_s.clone(), active_s, passive_s],
        };

        let report = network.check_passivity();
        assert!(!report.all_passive);
        assert_eq!(report.violations.len(), 1);
        assert!((report.violations[0].frequency_hz - 2e9).abs() < 1e-6);
        assert!((report.worst_margin - (-0.5)).abs() < 1e-10);
        assert!((report.worst_frequency_hz.unwrap() - 2e9).abs() < 1e-6);
    }

    #[test]
    fn directional_two_port_preserves_forward_gain() {
        let net = read_touchstone("# mhz s ri r 75\n1 0 0 2 0 0.1 0 0 0 ! gain").unwrap();
        approx::assert_relative_eq!(net.frequencies[0], 1e6);
        approx::assert_relative_eq!(net.sparams[0][(1, 0)].re, 2.0);
        approx::assert_relative_eq!(net.sparams[0][(0, 1)].re, 0.1);
        for bad in ["# Hz Z RI\n1 0 0", "1 NaN 0", "1", "1 0 0\n2 0"] {
            assert!(read_touchstone(bad).is_err());
        }
        let wrapped =
            "# GHZ S RI R 50\n1 0.1 0 0.2 0 0.3 0\n0.4 0 0.5 0 0.6 0\n0.7 0 0.8 0 0.9 0\n";
        assert!(read_touchstone(wrapped).is_err());
    }

    #[test]
    fn three_port_touchstone_uses_row_major_order() {
        let net = read_touchstone(
            "# Hz S RI R 50\n1  11 0  12 0  13 0  21 0  22 0  23 0  31 0  32 0  33 0\n",
        )
        .unwrap();
        let s = net.s_at(1.0).unwrap();
        assert_eq!(net.port_count, 3);
        assert_relative_eq!(s[(0, 1)].re, 12.0);
        assert_relative_eq!(s[(1, 0)].re, 21.0);
        assert_relative_eq!(s[(2, 0)].re, 31.0);
        assert_relative_eq!(s[(0, 2)].re, 13.0);
    }

    #[test]
    fn stamp_rejects_out_of_range_port_nodes() {
        let net = read_touchstone("# Hz S RI R 50\n1 0 0").unwrap();
        let mut mna = MnaBuilder::new(1);
        mna.stamp_resistor(Some(0), None, 50.0);
        let err = net
            .stamp_into_mna(
                AcContext {
                    omega: 2.0 * std::f64::consts::PI,
                },
                &[(Some(3), None)],
                &mut mna,
            )
            .unwrap_err();
        assert!(matches!(err, NPortError::InvalidPortNode { node: 3 }));
    }

    #[test]
    fn passivity_checks_reject_out_of_range_frequency_index() {
        let net = read_touchstone("# Hz S RI R 50\n1 0 0").unwrap();
        assert!(matches!(
            net.check_passivity_at(3),
            Err(NPortError::FrequencyIndexOutOfRange { index: 3, len: 1 })
        ));
        assert!(matches!(
            net.check_passivity_y_at(3),
            Err(NPortError::FrequencyIndexOutOfRange { index: 3, len: 1 })
        ));
        assert!(matches!(
            net.check_passivity_z_at(3),
            Err(NPortError::FrequencyIndexOutOfRange { index: 3, len: 1 })
        ));
    }

    #[test]
    fn s_at_rejects_missing_s_matrices() {
        let network = NPortNetwork {
            port_count: 1,
            z0: uniform_z0(1),
            frequencies: vec![1e9],
            sparams: Vec::new(),
        };
        assert!(matches!(network.s_at(1e9), Err(NPortError::EmptyNetwork)));
    }

    #[test]
    fn check_passivity_rejects_missing_s_matrices_without_panicking() {
        let network = NPortNetwork {
            port_count: 1,
            z0: uniform_z0(1),
            frequencies: vec![1e9, 2e9],
            sparams: Vec::new(),
        };
        let report = network.check_passivity();
        assert!(!report.all_passive);
        assert!(!network.is_passive());
    }

    /// Test Touchstone parsing with passivity check.
    #[test]
    fn test_read_touchstone_checked() {
        let touchstone = r#"
! 2-port matched load
# GHz S RI R 50
1.0  0.0 0.0  0.0 0.0  0.0 0.0  0.0 0.0
2.0  0.0 0.0  0.0 0.0  0.0 0.0  0.0 0.0
"#;
        let (network, report) = read_touchstone_checked(touchstone).unwrap();
        assert_eq!(network.port_count, 2);
        assert_eq!(network.frequencies.len(), 2);
        assert!(report.all_passive);
        assert!(report.violations.is_empty());
    }

    #[test]
    fn test_s_to_z_and_y_for_matched_load() {
        let z0 = ReferenceImpedance::new(vec![50.0, 75.0]).unwrap();
        let network = NPortNetwork {
            port_count: 2,
            z0,
            frequencies: vec![1e9],
            sparams: vec![DMatrix::zeros(2, 2)],
        };
        let s = &network.sparams[0];
        let z = network.s_to_z(s).unwrap();
        assert_relative_eq!(z[(0, 0)].re, 50.0, epsilon = 1e-12);
        assert_relative_eq!(z[(1, 1)].re, 75.0, epsilon = 1e-12);
        assert_relative_eq!(z[(0, 1)].norm(), 0.0, epsilon = 1e-12);
        assert_relative_eq!(z[(1, 0)].norm(), 0.0, epsilon = 1e-12);

        let y = network.s_to_y(s).unwrap();
        assert_relative_eq!(y[(0, 0)].re, 1.0 / 50.0, epsilon = 1e-12);
        assert_relative_eq!(y[(1, 1)].re, 1.0 / 75.0, epsilon = 1e-12);
        assert_relative_eq!(y[(0, 1)].norm(), 0.0, epsilon = 1e-12);
        assert_relative_eq!(y[(1, 0)].norm(), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_z_to_s_roundtrip_for_reference_diagonal() {
        let z0 = ReferenceImpedance::new(vec![50.0, 75.0]).unwrap();
        let network = NPortNetwork {
            port_count: 2,
            z0,
            frequencies: vec![1e9],
            sparams: vec![DMatrix::zeros(2, 2)],
        };
        let mut z = DMatrix::zeros(2, 2);
        z[(0, 0)] = Complex::new(50.0, 0.0);
        z[(1, 1)] = Complex::new(75.0, 0.0);
        let s = network.z_to_s(&z).unwrap();
        assert_relative_eq!(s[(0, 0)].norm(), 0.0, epsilon = 1e-12);
        assert_relative_eq!(s[(1, 1)].norm(), 0.0, epsilon = 1e-12);
        assert_relative_eq!(s[(0, 1)].norm(), 0.0, epsilon = 1e-12);
        assert_relative_eq!(s[(1, 0)].norm(), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn test_passivity_y_for_matched_load() {
        let network = NPortNetwork {
            port_count: 2,
            z0: uniform_z0(2),
            frequencies: vec![1e9],
            sparams: vec![DMatrix::zeros(2, 2)],
        };
        let report = network.check_passivity_y().unwrap();
        assert!(report.all_passive);
        assert!(report.violations.is_empty());
    }

    /// Test empty network edge case.
    #[test]
    fn dc_stamp_uses_nearest_s_parameters() {
        let network = NPortNetwork {
            port_count: 1,
            z0: uniform_z0(1),
            frequencies: vec![1e9],
            sparams: vec![DMatrix::zeros(1, 1)],
        };
        let mut mna = crate::circuits::stamp::MnaBuilder::new(1);
        network
            .stamp_into_mna(
                crate::circuits::stamp::AcContext::dc(),
                &[(Some(0), None)],
                &mut mna,
            )
            .unwrap();
        mna.stamp_current_source(Some(0), None, Complex::new(1.0, 0.0));
        // Matched 50 ohm load: 1 A produces 50 V.
        let x = mna.solve().expect("DC n-port stamp");
        assert_relative_eq!(x[0].re, 50.0, epsilon = 1e-9);
    }

    #[test]
    fn test_passivity_empty_network() {
        let network = NPortNetwork {
            port_count: 2,
            z0: uniform_z0(2),
            frequencies: vec![],
            sparams: vec![],
        };

        let report = network.check_passivity();
        assert!(report.all_passive);
        assert!(report.violations.is_empty());
        assert!(report.worst_frequency_hz.is_none());
    }
}
