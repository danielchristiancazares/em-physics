//! Nodal stamping helpers for DC/AC analysis (dense prototype).

use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

use crate::math::Scalar;

use super::analysis::{AdmittanceMatrix, CurrentVector, NodalAnalysis};

/// Node index (0-based). The ground node is represented by `None`.
pub type Node = Option<usize>;

/// AC frequency context for stamping reactive elements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcContext {
    /// Angular frequency ω (rad/s).
    pub omega: Scalar,
}

impl AcContext {
    /// DC context (ω = 0).
    #[must_use]
    pub const fn dc() -> Self {
        Self { omega: 0.0 }
    }
}

/// Finite conductance used for ideal shorts, matching the DC inductor model.
pub(crate) const SHORT_CONDUCTANCE: Scalar = 1.0e12;

pub(crate) const fn node_in_range(node: Node, node_count: usize) -> bool {
    match node {
        Some(index) => index < node_count,
        None => true,
    }
}

pub(crate) fn resistance_conductance(resistance: Scalar) -> Option<Scalar> {
    if !resistance.is_finite() || resistance < 0.0 {
        None
    } else if resistance == 0.0 {
        Some(SHORT_CONDUCTANCE)
    } else {
        Some(resistance.recip())
    }
}

pub(crate) fn capacitor_admittance(capacitance: Scalar, ctx: AcContext) -> Option<Complex<Scalar>> {
    if !capacitance.is_finite() || capacitance < 0.0 || !ctx.omega.is_finite() {
        return None;
    }
    if ctx.omega == 0.0 || capacitance == 0.0 {
        Some(Complex::new(0.0, 0.0))
    } else {
        Some(Complex::new(0.0, ctx.omega * capacitance))
    }
}

pub(crate) fn inductor_admittance(inductance: Scalar, ctx: AcContext) -> Option<Complex<Scalar>> {
    if !inductance.is_finite() || inductance < 0.0 || !ctx.omega.is_finite() {
        return None;
    }
    if ctx.omega == 0.0 || inductance == 0.0 {
        Some(Complex::new(SHORT_CONDUCTANCE, 0.0))
    } else {
        Some(Complex::new(0.0, -1.0 / (ctx.omega * inductance)))
    }
}

/// Builder for nodal analysis systems using element stamping.
pub struct NodalBuilder {
    y: AdmittanceMatrix,
    i: CurrentVector,
    invalid: bool,
}

impl NodalBuilder {
    /// Creates a stamping context with `node_count` non-ground nodes.
    #[must_use]
    pub fn new(node_count: usize) -> Self {
        Self {
            y: DMatrix::zeros(node_count, node_count),
            i: DVector::zeros(node_count),
            invalid: false,
        }
    }

    fn node_count(&self) -> usize {
        self.y.nrows()
    }

    fn reject_nodes(&mut self, nodes: &[Node]) -> bool {
        if nodes
            .iter()
            .copied()
            .all(|node| node_in_range(node, self.node_count()))
        {
            false
        } else {
            self.invalid = true;
            true
        }
    }

    const fn idx(n: Node) -> Option<usize> {
        n
    }

    /// Stamps a resistor of resistance `r` between nodes `a` and `b`.
    ///
    /// Zero resistance is stamped as a finite short. Negative or nonfinite
    /// values, and node indices outside the allocated range, mark the system
    /// invalid so a later solve returns `None`.
    pub fn stamp_resistor(&mut self, a: Node, b: Node, r: Scalar) {
        if self.reject_nodes(&[a, b]) {
            return;
        }
        let Some(g) = resistance_conductance(r) else {
            self.invalid = true;
            return;
        };
        self.stamp_admittance(a, b, Complex::new(g, 0.0));
    }

    /// Stamps a capacitor between nodes `a` and `b` for AC with `omega`.
    ///
    /// Zero capacitance is an open circuit. Negative or nonfinite values mark
    /// the system invalid.
    pub fn stamp_capacitor(&mut self, a: Node, b: Node, c: Scalar, ctx: AcContext) {
        if self.reject_nodes(&[a, b]) {
            return;
        }
        let Some(y) = capacitor_admittance(c, ctx) else {
            self.invalid = true;
            return;
        };
        if y != Complex::new(0.0, 0.0) {
            self.stamp_admittance(a, b, y);
        }
    }

    /// Stamps an inductor between nodes `a` and `b` for AC with `omega`.
    ///
    /// Zero inductance is stamped as a finite short at every frequency.
    /// Negative or nonfinite values mark the system invalid.
    pub fn stamp_inductor(&mut self, a: Node, b: Node, l: Scalar, ctx: AcContext) {
        if self.reject_nodes(&[a, b]) {
            return;
        }
        let Some(y) = inductor_admittance(l, ctx) else {
            self.invalid = true;
            return;
        };
        self.stamp_admittance(a, b, y);
    }

    /// Stamps a current source `i` injected at `pos` and withdrawn at `neg`.
    pub fn stamp_current_source(&mut self, pos: Node, neg: Node, i: Complex<Scalar>) {
        if self.reject_nodes(&[pos, neg]) || !i.is_finite() {
            self.invalid = true;
            return;
        }
        if let Some(p) = Self::idx(pos) {
            self.i[p] += i;
        }
        if let Some(n) = Self::idx(neg) {
            self.i[n] -= i;
        }
    }

    /// Internal: stamp an admittance `y` between nodes.
    fn stamp_admittance(&mut self, a: Node, b: Node, y: Complex<Scalar>) {
        match (Self::idx(a), Self::idx(b)) {
            (Some(i), Some(j)) => {
                self.y[(i, i)] += y;
                self.y[(j, j)] += y;
                self.y[(i, j)] -= y;
                self.y[(j, i)] -= y;
            }
            (Some(i), None) => {
                self.y[(i, i)] += y;
            }
            (None, Some(j)) => {
                self.y[(j, j)] += y;
            }
            (None, None) => {}
        }
    }

    /// Finalizes the builder into a `NodalAnalysis` system.
    #[must_use]
    pub fn build(self) -> NodalAnalysis {
        let mut admittance = self.y;
        if self.invalid && !admittance.is_empty() {
            admittance[(0, 0)] = Complex::new(Scalar::NAN, 0.0);
        }
        NodalAnalysis {
            admittance,
            current: self.i,
        }
    }
}

/// Report with diagnostics from solving an MNA system.
#[derive(Debug, Clone, Default)]
pub struct SolveReport {
    /// True if the linear solve succeeded.
    pub success: bool,
    /// Rough condition estimate from LU diagonal ratio (larger is worse).
    pub cond_estimate: Option<Scalar>,
    /// Indices of floating (disconnected) nodes detected before solve.
    pub floating_nodes: Vec<usize>,
    /// Any overload conditions detected (placeholder for now).
    pub overloads: Vec<String>,
    /// Additional human-readable notes.
    pub notes: Vec<String>,
}

type MnaSystemRef<'a> = (&'a DMatrix<Complex<Scalar>>, &'a DVector<Complex<Scalar>>);

#[derive(Debug)]
pub(crate) struct InvalidStamp;

/// Modified Nodal Analysis (MNA) builder supporting voltage sources and VCVS/VCCS.
pub struct MnaBuilder {
    n: usize,
    a: DMatrix<Complex<Scalar>>, // system matrix (n+m) x (n+m)
    b: DVector<Complex<Scalar>>, // rhs
    m: usize,                    // number of extra variables (currents)
    invalid: bool,
}

impl MnaBuilder {
    /// Creates an MNA system with `node_count` non-ground nodes.
    #[must_use]
    pub fn new(node_count: usize) -> Self {
        Self {
            n: node_count,
            a: DMatrix::zeros(node_count, node_count),
            b: DVector::zeros(node_count),
            m: 0,
            invalid: false,
        }
    }

    fn reject_nodes(&mut self, nodes: &[Node]) -> bool {
        if nodes
            .iter()
            .copied()
            .all(|node| node_in_range(node, self.n))
        {
            false
        } else {
            self.invalid = true;
            true
        }
    }

    fn stamp_admittance(&mut self, a: Node, b: Node, y: Complex<Scalar>) {
        match (Self::node_index(a), Self::node_index(b)) {
            (Some(i), Some(j)) => {
                self.a[(i, i)] += y;
                self.a[(j, j)] += y;
                self.a[(i, j)] -= y;
                self.a[(j, i)] -= y;
            }
            (Some(i), None) => self.a[(i, i)] += y,
            (None, Some(j)) => self.a[(j, j)] += y,
            (None, None) => {}
        }
    }

    fn ensure_capacity(&mut self, new_m: usize) {
        if new_m <= self.m {
            return;
        }
        let old_n = self.n + self.m;
        self.m = new_m;
        let new_n = self.n + self.m;
        let mut na = DMatrix::zeros(new_n, new_n);
        let mut nb = DVector::zeros(new_n);
        for r in 0..old_n {
            for c in 0..old_n {
                na[(r, c)] = self.a[(r, c)];
            }
        }
        nb.rows_mut(0, old_n).copy_from(&self.b);
        self.a = na;
        self.b = nb;
    }

    const fn node_index(n: Node) -> Option<usize> {
        n
    }

    const fn k_idx(&self, k: usize) -> usize {
        self.n + k
    }

    /// Stamps a resistor `r` between nodes `a` and `b`.
    ///
    /// Zero resistance is stamped as a finite short. Negative or nonfinite
    /// values, and node indices outside the allocated range, mark the system
    /// invalid so [`Self::solve`] returns `None`.
    pub fn stamp_resistor(&mut self, a: Node, b: Node, r: Scalar) {
        if self.reject_nodes(&[a, b]) {
            return;
        }
        let Some(g) = resistance_conductance(r) else {
            self.invalid = true;
            return;
        };
        self.stamp_admittance(a, b, Complex::new(g, 0.0));
    }

    /// Stamps a current source `i` injected at `pos` and withdrawn at `neg`.
    pub fn stamp_current_source(&mut self, pos: Node, neg: Node, i: Complex<Scalar>) {
        if self.reject_nodes(&[pos, neg]) || !i.is_finite() {
            self.invalid = true;
            return;
        }
        if let Some(p) = Self::node_index(pos) {
            self.b[p] += i;
        }
        if let Some(n) = Self::node_index(neg) {
            self.b[n] -= i;
        }
    }

    /// Adds an independent voltage source between `pos` and `neg` with voltage `v` (complex for AC).
    /// Returns the index of the source current variable.
    pub fn stamp_voltage_source(&mut self, pos: Node, neg: Node, v: Complex<Scalar>) -> usize {
        let k = self.m; // new source index
        self.ensure_capacity(k + 1);
        let row = self.k_idx(k);
        if self.reject_nodes(&[pos, neg]) || !v.is_finite() {
            self.invalid = true;
            return k;
        }

        // KCL coupling columns
        if let Some(p) = Self::node_index(pos) {
            self.a[(p, row)] += Complex::new(1.0, 0.0);
            self.a[(row, p)] += Complex::new(1.0, 0.0);
        }
        if let Some(n) = Self::node_index(neg) {
            self.a[(n, row)] -= Complex::new(1.0, 0.0);
            self.a[(row, n)] -= Complex::new(1.0, 0.0);
        }

        // Voltage constraint RHS
        self.b[row] += v;
        k
    }

    /// Voltage-controlled current source (VCCS). Injects `g*(v_cp - v_cn)` from `op` to `on`.
    pub fn stamp_vccs(&mut self, op: Node, on: Node, cp: Node, cn: Node, g: Scalar) {
        if self.reject_nodes(&[op, on, cp, cn]) || !g.is_finite() {
            self.invalid = true;
            return;
        }
        let g = Complex::new(g, 0.0);
        // Row for op: move injection g*(vcp - vcn) to LHS: -g*vcp + g*vcn
        if let Some(o) = Self::node_index(op) {
            if let Some(c) = Self::node_index(cp) {
                self.a[(o, c)] -= g;
            }
            if let Some(c) = Self::node_index(cn) {
                self.a[(o, c)] += g;
            }
        }
        // Row for on: opposite current, move to LHS: +g*vcp - g*vcn
        if let Some(o) = Self::node_index(on) {
            if let Some(c) = Self::node_index(cp) {
                self.a[(o, c)] += g;
            }
            if let Some(c) = Self::node_index(cn) {
                self.a[(o, c)] -= g;
            }
        }
    }

    /// Voltage-controlled voltage source (VCVS). Enforces `v(op)-v(on) = mu*(v(cp)-v(cn))`.
    /// Adds a source current variable, similar to an independent voltage source.
    pub fn stamp_vcvs(&mut self, op: Node, on: Node, cp: Node, cn: Node, mu: Scalar) -> usize {
        let k = self.m;
        self.ensure_capacity(k + 1);
        let row = self.k_idx(k);
        if self.reject_nodes(&[op, on, cp, cn]) || !mu.is_finite() {
            self.invalid = true;
            return k;
        }
        let mu = Complex::new(mu, 0.0);

        if let Some(p) = Self::node_index(op) {
            self.a[(p, row)] += Complex::new(1.0, 0.0);
            self.a[(row, p)] += Complex::new(1.0, 0.0);
        }
        if let Some(n) = Self::node_index(on) {
            self.a[(n, row)] -= Complex::new(1.0, 0.0);
            self.a[(row, n)] -= Complex::new(1.0, 0.0);
        }
        // Control: v(op)-v(on) - mu*(v(cp)-v(cn)) = 0
        if let Some(c) = Self::node_index(cp) {
            self.a[(row, c)] -= mu;
        }
        if let Some(c) = Self::node_index(cn) {
            self.a[(row, c)] += mu;
        }
        k
    }

    /// Stamps a capacitor between nodes for AC.
    ///
    /// Zero capacitance is an open circuit. Negative or nonfinite values mark
    /// the system invalid.
    pub fn stamp_capacitor(&mut self, a: Node, b: Node, cval: Scalar, ctx: AcContext) {
        if self.reject_nodes(&[a, b]) {
            return;
        }
        let Some(y) = capacitor_admittance(cval, ctx) else {
            self.invalid = true;
            return;
        };
        if y != Complex::new(0.0, 0.0) {
            self.stamp_admittance(a, b, y);
        }
    }

    /// Stamps an inductor between nodes for AC.
    ///
    /// Zero inductance is stamped as a finite short at every frequency.
    /// Negative or nonfinite values mark the system invalid.
    pub fn stamp_inductor(&mut self, a: Node, b: Node, lval: Scalar, ctx: AcContext) {
        if self.reject_nodes(&[a, b]) {
            return;
        }
        let Some(y) = inductor_admittance(lval, ctx) else {
            self.invalid = true;
            return;
        };
        self.stamp_admittance(a, b, y);
    }

    /// Solves the MNA system and returns diagnostics.
    #[must_use]
    pub fn solve_with_report(&self) -> (Option<DVector<Complex<Scalar>>>, SolveReport) {
        let mut report = SolveReport::default();
        let Ok((matrix, rhs)) = self.checked_system() else {
            report
                .notes
                .push("invalid stamp: out-of-range node, source index, or passive value".into());
            return (None, report);
        };
        // Detect floating nodes: rows in the node block with near-zero coefficients.
        let n = self.n;
        for i in 0..n {
            let mut row_norm = 0.0;
            for j in 0..(self.n + self.m) {
                row_norm += matrix[(i, j)].norm();
            }
            if row_norm == 0.0 {
                report.floating_nodes.push(i);
            }
        }

        let solved = crate::circuits::linsolve::solve_dense_lu(matrix, rhs);
        if let Some((_, cond)) = &solved {
            report.cond_estimate = *cond;
        }
        let sol = solved.map(|(solution, _)| solution);
        report.success = sol.is_some();
        if sol.is_none() {
            report.notes.push("linear solve failed".into());
        }
        if !report.floating_nodes.is_empty() {
            report
                .notes
                .push("floating nodes detected; results may be invalid".into());
        }
        if let Some(cond) = report.cond_estimate
            && cond > 1e12
        {
            report.notes.push(format!(
                "Warning: ill-conditioned matrix (cond ≈ {cond:.2e})"
            ));
        }
        (sol, report)
    }

    /// Solves the MNA system.
    #[must_use]
    pub fn solve(&self) -> Option<DVector<Complex<Scalar>>> {
        let (x, _report) = self.solve_with_report();
        x
    }

    /// Directly adds a value to the system matrix at (i, j).
    /// Useful for advanced stamps (e.g., N-port coupling) that go beyond
    /// simple two-node admittance patterns.
    pub fn add_matrix_entry(&mut self, i: usize, j: usize, value: Complex<Scalar>) {
        let dim = self.n + self.m;
        if i < dim && j < dim && value.is_finite() {
            self.a[(i, j)] += value;
        } else {
            self.invalid = true;
        }
    }

    /// Returns (node_count, source_count).
    #[must_use]
    pub const fn dimensions(&self) -> (usize, usize) {
        (self.n, self.m)
    }

    /// Splits a raw solution vector into (node voltages, source currents).
    #[must_use]
    pub fn split_solution(
        &self,
        x: DVector<Complex<Scalar>>,
    ) -> (DVector<Complex<Scalar>>, DVector<Complex<Scalar>>) {
        let (n, m) = (self.n, self.m);
        let v = x.rows(0, n).into_owned();
        let i = if m > 0 {
            x.rows(n, m).into_owned()
        } else {
            DVector::zeros(0)
        };
        (v, i)
    }

    /// Returns a clone of the system matrix and RHS without validating stamps.
    pub fn system_matrix_and_rhs(&self) -> (DMatrix<Complex<Scalar>>, DVector<Complex<Scalar>>) {
        (self.a.clone(), self.b.clone())
    }

    /// Borrows the assembled system for a direct solve or a reused factorization.
    pub(crate) const fn checked_system(&self) -> Result<MnaSystemRef<'_>, InvalidStamp> {
        if self.invalid {
            return Err(InvalidStamp);
        }
        Ok((&self.a, &self.b))
    }

    /// Current-controlled current source (CCCS). Output from `op` to `on` equals `alpha * i_k`.
    /// `ctrl_k` is the index returned by stamping a (dependent or independent) voltage source.
    pub fn stamp_cccs(&mut self, op: Node, on: Node, ctrl_k: usize, alpha: Scalar) {
        if self.reject_nodes(&[op, on]) || ctrl_k >= self.m || !alpha.is_finite() {
            self.invalid = true;
            return;
        }
        let a = Complex::new(alpha, 0.0);
        let col = self.k_idx(ctrl_k);
        if let Some(o) = Self::node_index(op) {
            self.a[(o, col)] += a;
        }
        if let Some(o) = Self::node_index(on) {
            self.a[(o, col)] -= a;
        }
    }

    /// Current-controlled voltage source (CCVS). Enforces `v(op)-v(on) = mu * i_k`.
    /// Returns the index of the new source current variable.
    pub fn stamp_ccvs(&mut self, op: Node, on: Node, ctrl_k: usize, mu: Scalar) -> usize {
        let k = self.m;
        self.ensure_capacity(k + 1);
        let row = self.k_idx(k);
        if self.reject_nodes(&[op, on]) || ctrl_k >= k || !mu.is_finite() {
            self.invalid = true;
            return k;
        }

        // KCL coupling for the new source current
        if let Some(p) = Self::node_index(op) {
            self.a[(p, row)] += Complex::new(1.0, 0.0);
            self.a[(row, p)] += Complex::new(1.0, 0.0);
        }
        if let Some(n) = Self::node_index(on) {
            self.a[(n, row)] -= Complex::new(1.0, 0.0);
            self.a[(row, n)] -= Complex::new(1.0, 0.0);
        }

        // Control by existing source current i_k
        let mu = Complex::new(mu, 0.0);
        let col_ctrl = self.k_idx(ctrl_k);
        self.a[(row, col_ctrl)] -= mu;
        k
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn zero_ohm_branch_clamps_injected_current() {
        let mut circuit = MnaBuilder::new(1);
        circuit.stamp_resistor(Some(0), None, 0.0);
        circuit.stamp_current_source(Some(0), None, 1.0.into());
        approx::assert_relative_eq!(circuit.solve().unwrap()[0].re, 0.0, epsilon = 2e-12);
    }

    #[test]
    fn dc_resistor_with_current_source() {
        // 1Ω from node 0 to ground, 1A source into node 0 => 1V at node 0.
        let mut b = NodalBuilder::new(1);
        b.stamp_resistor(Some(0), None, 1.0);
        b.stamp_current_source(Some(0), None, Complex::new(1.0, 0.0));
        let na = b.build();
        let v = na.solve().unwrap();
        assert_relative_eq!(v[0].re, 1.0, epsilon = 1e-12);
    }

    #[test]
    fn nodal_zero_inductance_and_invalid_stamps() {
        let mut short = NodalBuilder::new(1);
        short.stamp_inductor(Some(0), None, 0.0, AcContext { omega: 1.0 });
        short.stamp_current_source(Some(0), None, Complex::new(1.0, 0.0));
        let v = short.build().solve().expect("L=0 nodal short");
        assert_relative_eq!(v[0].re, 0.0, epsilon = 1e-9);

        let mut invalid = NodalBuilder::new(1);
        invalid.stamp_capacitor(Some(4), None, 1e-6, AcContext { omega: 1.0 });
        invalid.stamp_current_source(Some(0), None, Complex::new(1.0, 0.0));
        assert!(invalid.build().solve().is_none());
    }
}

#[cfg(test)]
mod tests_mna {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dc_voltage_divider_with_vsource() {
        // Nodes: n1 (source+), n0 (midpoint)
        // Vsrc 10V between n1 and GND; R1 between n1-n0 (1k), R2 n0-GND (2k)
        // Expect V(n0) = 10 * 2k/(1k+2k) = 6.666666...
        let mut mna = MnaBuilder::new(2);
        mna.stamp_voltage_source(Some(0), None, Complex::new(10.0, 0.0)); // n1 = node 0
        mna.stamp_resistor(Some(0), Some(1), 1_000.0);
        mna.stamp_resistor(Some(1), None, 2_000.0);
        let (x, _r) = mna.solve_with_report();
        let x = x.expect("solution");
        let v_n0 = x[1].re;
        assert_relative_eq!(v_n0, 10.0 * 2000.0 / 3000.0, epsilon = 1e-9);
    }

    #[test]
    fn vccs_biases_node_as_expected() {
        // 1V at control port produces g*1 A into output node across 1k => 1V.
        let mut mna = MnaBuilder::new(2);
        // Control: v(cp)=1V relative to ground => use voltage source at node 0
        mna.stamp_voltage_source(Some(0), None, Complex::new(1.0, 0.0));
        // Output node is node 1 with 1k to ground
        mna.stamp_resistor(Some(1), None, 1_000.0);
        // VCCS from op=node1 to on=GND, controlled by cp=node0 to cn=GND, g=1e-3 S
        mna.stamp_vccs(Some(1), None, Some(0), None, 1e-3);
        let (x, _r) = mna.solve_with_report();
        let x = x.expect("solution");
        assert_relative_eq!(x[1].re, 1.0, epsilon = 1e-9);
    }

    #[test]
    fn floating_pair_is_rejected_as_singular() {
        let mut mna = MnaBuilder::new(2);
        mna.stamp_resistor(Some(0), Some(1), 1000.0);
        mna.stamp_current_source(Some(0), Some(1), Complex::new(1.0, 0.0));
        let (sol, report) = mna.solve_with_report();
        assert!(sol.is_none());
        assert!(!report.success);
    }

    #[test]
    fn small_admittance_still_solves() {
        let mut mna = MnaBuilder::new(1);
        mna.stamp_capacitor(Some(0), None, 1e-12, AcContext { omega: 1e-4 });
        mna.stamp_current_source(Some(0), None, Complex::new(1.0, 0.0));
        let x = mna.solve().expect("small but nonsingular system");
        assert_relative_eq!(x[0].im, -1e16, epsilon = 1e4);
    }

    #[test]
    fn cccs_tracks_controlling_source_current() {
        // Sense current through a 1V source feeding 1k => 1mA.
        // CCCS mirrors that current into node1. With 1k to ground => 1V at node1.
        let mut mna = MnaBuilder::new(2);
        let k = mna.stamp_voltage_source(Some(0), None, Complex::new(1.0, 0.0));
        mna.stamp_resistor(Some(0), None, 1_000.0);
        mna.stamp_resistor(Some(1), None, 1_000.0);
        mna.stamp_cccs(Some(1), None, k, 1.0);
        let (x, _r) = mna.solve_with_report();
        let x = x.expect("solution");
        assert_relative_eq!(x[1].re, 1.0, epsilon = 1e-9);
    }

    #[test]
    fn zero_inductance_is_a_short_at_ac() {
        let mut mna = MnaBuilder::new(2);
        mna.stamp_voltage_source(Some(0), None, Complex::new(1.0, 0.0));
        mna.stamp_inductor(Some(0), Some(1), 0.0, AcContext { omega: 1.0e3 });
        mna.stamp_resistor(Some(1), None, 10.0);
        let x = mna.solve().expect("L=0 AC short");
        assert_relative_eq!(x[0].re, 1.0, epsilon = 1e-9);
        assert_relative_eq!(x[1].re, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn negative_passives_and_out_of_range_nodes_fail_without_panic() {
        let mut negative = MnaBuilder::new(1);
        negative.stamp_resistor(Some(0), None, -10.0);
        negative.stamp_current_source(Some(0), None, Complex::new(1.0, 0.0));
        assert!(negative.solve().is_none());

        let mut oob = MnaBuilder::new(1);
        oob.stamp_resistor(Some(3), None, 10.0);
        oob.stamp_current_source(Some(0), None, Complex::new(1.0, 0.0));
        let (sol, report) = oob.solve_with_report();
        assert!(sol.is_none());
        assert!(!report.success);
    }
}
