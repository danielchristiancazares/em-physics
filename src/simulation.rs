//! High-level orchestration for time and frequency-domain experiments.

use std::time::Duration;

use crate::math::Scalar;

/// Supported simulation domains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulationDomain {
    /// Frequency-domain / phasor analysis.
    Frequency,
    /// Time-domain transient analysis.
    Time,
}

/// Metadata describing a simulation experiment.
#[derive(Debug, Clone)]
pub struct SimulationConfig {
    /// Human-readable identifier.
    pub name: String,
    /// Domain of operation.
    pub domain: SimulationDomain,
    /// Target angular frequency for single-tone analysis.
    pub angular_frequency: Option<Scalar>,
    /// Total runtime for time-domain simulations.
    pub duration: Option<Duration>,
    /// Time step for integration (when applicable).
    pub time_step: Option<Duration>,
}

impl SimulationConfig {
    /// Creates a default frequency-domain configuration.
    #[must_use]
    pub fn frequency(name: impl Into<String>, angular_frequency: Scalar) -> Self {
        Self {
            name: name.into(),
            domain: SimulationDomain::Frequency,
            angular_frequency: Some(angular_frequency),
            duration: None,
            time_step: None,
        }
    }

    /// Creates a time-domain configuration.
    #[must_use]
    pub fn time(name: impl Into<String>, duration: Duration, time_step: Duration) -> Self {
        Self {
            name: name.into(),
            domain: SimulationDomain::Time,
            angular_frequency: None,
            duration: Some(duration),
            time_step: Some(time_step),
        }
    }
}

/// Trait for simulation engines.
pub trait SimulationEngine {
    /// Executes the simulation using the provided configuration.
    fn run(&mut self, config: &SimulationConfig) -> Result<(), SimulationError>;
}

/// Errors that can occur while configuring or executing simulations.
#[derive(Debug, thiserror::Error)]
pub enum SimulationError {
    /// Raised when a required parameter is missing.
    #[error("missing parameter: {0}")]
    MissingParameter(&'static str),
    /// Raised when the configuration is internally inconsistent.
    #[error("configuration error: {0}")]
    InvalidConfig(String),
}

use nalgebra::DVector;
use num_complex::Complex;

use crate::circuits::stamp::{MnaBuilder, Node};

/// Time integrators for transient MNA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeIntegrator {
    /// Second-order trapezoidal rule (Gear(2) trapezoidal).
    Trapezoidal,
    /// Second-order backward differentiation formula.
    Bdf2,
    /// First-order backward Euler (for robustness on stiff starts).
    Bdf1,
}

/// Captured waveforms from a transient simulation (node voltages and source currents).
#[derive(Debug, Clone, Default)]
pub struct TransientWaveform {
    /// Sample times in seconds, starting at zero.
    pub times: Vec<Scalar>,
    /// Node voltages per sample (real scalars). Each entry has length = `node_count`.
    pub node_voltages: Vec<DVector<Scalar>>,
    /// Source currents per sample (real scalars). Each entry has length = number of stamped v-sources.
    pub source_currents: Vec<DVector<Scalar>>,
}

impl TransientWaveform {
    /// Total captured samples.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.times.len()
    }

    /// True if no samples recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.times.is_empty()
    }
}

#[derive(Debug, Clone)]
struct ResistorElem {
    a: Node,
    b: Node,
    resistance: Scalar,
}

#[derive(Debug, Clone)]
struct CapacitorElem {
    a: Node,
    b: Node,
    capacitance: Scalar,
    // history
    v_prev: Scalar,
    v_prev2: Scalar,
    i_prev: Scalar,
}

#[derive(Debug, Clone)]
struct InductorElem {
    a: Node,
    b: Node,
    inductance: Scalar,
    // history
    v_prev: Scalar,
    i_prev: Scalar,
    i_prev2: Scalar,
}

type SourceFn = Box<dyn Fn(Scalar) -> Scalar + Send + Sync + 'static>;

struct CurrentSourceElem {
    pos: Node,
    neg: Node,
    value_fn: SourceFn,
}

struct VoltageSourceElem {
    pos: Node,
    neg: Node,
    value_fn: SourceFn,
}

type InitialTransientState = (
    DVector<Complex<Scalar>>,
    DVector<Complex<Scalar>>,
    Vec<Scalar>,
    bool,
);

/// Turnkey transient engine built on the dense MNA builder with implicit integrators.
pub struct MnaTransientEngine {
    node_count: usize,
    integrator: TimeIntegrator,
    // elements
    resistors: Vec<ResistorElem>,
    capacitors: Vec<CapacitorElem>,
    inductors: Vec<InductorElem>,
    current_sources: Vec<CurrentSourceElem>,
    voltage_sources: Vec<VoltageSourceElem>,
    // capture
    waveform: TransientWaveform,
}

impl MnaTransientEngine {
    /// Creates a transient engine for a circuit with `node_count` non-ground nodes.
    #[must_use]
    pub fn new(node_count: usize, integrator: TimeIntegrator) -> Self {
        Self {
            node_count,
            integrator,
            resistors: Vec::new(),
            capacitors: Vec::new(),
            inductors: Vec::new(),
            current_sources: Vec::new(),
            voltage_sources: Vec::new(),
            waveform: TransientWaveform::default(),
        }
    }

    /// Adds a resistor.
    pub fn add_resistor(&mut self, a: Node, b: Node, resistance: Scalar) {
        self.resistors.push(ResistorElem { a, b, resistance });
    }

    /// Adds a capacitor with optional initial voltage across (a - b).
    pub fn add_capacitor(
        &mut self,
        a: Node,
        b: Node,
        capacitance: Scalar,
        initial_voltage: Scalar,
    ) {
        self.capacitors.push(CapacitorElem {
            a,
            b,
            capacitance,
            v_prev: initial_voltage,
            v_prev2: initial_voltage,
            i_prev: 0.0,
        });
    }

    /// Adds an inductor with optional initial current from a -> b.
    pub fn add_inductor(&mut self, a: Node, b: Node, inductance: Scalar, initial_current: Scalar) {
        self.inductors.push(InductorElem {
            a,
            b,
            inductance,
            v_prev: 0.0,
            i_prev: initial_current,
            i_prev2: initial_current,
        });
    }

    /// Adds a time-varying current source i(t) injected into pos and withdrawn from neg.
    pub fn add_current_source<F>(&mut self, pos: Node, neg: Node, value_fn: F)
    where
        F: Fn(Scalar) -> Scalar + Send + Sync + 'static,
    {
        self.current_sources.push(CurrentSourceElem {
            pos,
            neg,
            value_fn: Box::new(value_fn),
        });
    }

    /// Adds a time-varying voltage source v(t) between pos and neg.
    pub fn add_voltage_source<F>(&mut self, pos: Node, neg: Node, value_fn: F)
    where
        F: Fn(Scalar) -> Scalar + Send + Sync + 'static,
    {
        self.voltage_sources.push(VoltageSourceElem {
            pos,
            neg,
            value_fn: Box::new(value_fn),
        });
    }

    /// Returns a reference to the captured waveform (populated after `run`).
    #[must_use]
    pub const fn waveform(&self) -> &TransientWaveform {
        &self.waveform
    }

    /// Consumes and returns the waveform.
    #[must_use]
    pub fn into_waveform(self) -> TransientWaveform {
        self.waveform
    }

    fn system_at(&self, time: Scalar) -> MnaBuilder {
        let mut mna = MnaBuilder::new(self.node_count);
        for r in &self.resistors {
            mna.stamp_resistor(r.a, r.b, r.resistance);
        }
        for s in &self.current_sources {
            mna.stamp_current_source(s.pos, s.neg, (s.value_fn)(time).into());
        }
        for s in &self.voltage_sources {
            mna.stamp_voltage_source(s.pos, s.neg, (s.value_fn)(time).into());
        }
        mna
    }

    fn capacitor_voltage(voltages: &DVector<Complex<Scalar>>, capacitor: &CapacitorElem) -> Scalar {
        let potential = |node: Node| node.map_or(0.0, |i| voltages[i].re);
        potential(capacitor.a) - potential(capacitor.b)
    }

    fn ic_matches(voltage: Scalar, target: Scalar) -> bool {
        (voltage - target).abs() <= 1e-9 * (1.0 + target.abs())
    }

    fn solve_with_cap_stamps(
        &self,
        capacitors: &[CapacitorElem],
        inductors: &[InductorElem],
        stamped: &[bool],
    ) -> Option<InitialTransientState> {
        let mut initial = self.system_at(0.0);
        let mut stamp_order = Vec::new();
        for (idx, capacitor) in capacitors.iter().enumerate() {
            if stamped[idx] {
                initial.stamp_voltage_source(capacitor.a, capacitor.b, capacitor.v_prev.into());
                stamp_order.push(idx);
            }
        }
        for inductor in inductors {
            initial.stamp_current_source(inductor.a, inductor.b, (-inductor.i_prev).into());
        }
        let solution = initial.solve()?;
        let (voltages, currents) = initial.split_solution(solution);
        let sources = self.voltage_sources.len();
        let mut cap_currents = vec![0.0; capacitors.len()];
        for (offset, &idx) in stamp_order.iter().enumerate() {
            cap_currents[idx] = currents[sources + offset].re;
        }
        let currents_complete = stamped.iter().all(|stamp| *stamp);
        Some((voltages, currents, cap_currents, currents_complete))
    }

    fn solve_initial(
        &self,
        capacitors: &[CapacitorElem],
        inductors: &[InductorElem],
    ) -> Result<InitialTransientState, SimulationError> {
        let incompatible = || {
            SimulationError::InvalidConfig(
                "singular initial circuit or incompatible initial conditions".into(),
            )
        };
        let matches_initial_voltages = |voltages: &DVector<Complex<Scalar>>| {
            capacitors.iter().all(|capacitor| {
                Self::ic_matches(
                    Self::capacitor_voltage(voltages, capacitor),
                    capacitor.v_prev,
                )
            })
        };
        // Independent capacitor voltages need only one factorization.
        let mut stamped = vec![true; capacitors.len()];
        if let Some(state) = self.solve_with_cap_stamps(capacitors, inductors, &stamped)
            && matches_initial_voltages(&state.0)
        {
            return Ok(state);
        }

        // Parallel capacitors, loops and voltage sources can make constraints
        // redundant. Search for an independent subset in those cases.
        stamped.fill(false);
        loop {
            if let Some(state) = self.solve_with_cap_stamps(capacitors, inductors, &stamped) {
                let (voltages, currents, cap_currents, currents_complete) = state;
                if let Some(idx) = capacitors.iter().enumerate().find_map(|(idx, capacitor)| {
                    (!stamped[idx]
                        && !Self::ic_matches(
                            Self::capacitor_voltage(&voltages, capacitor),
                            capacitor.v_prev,
                        ))
                    .then_some(idx)
                }) {
                    stamped[idx] = true;
                    continue;
                }
                if matches_initial_voltages(&voltages) {
                    if !currents_complete
                        && !capacitors.is_empty()
                        && let Some((recovered_currents, recovered_caps)) =
                            self.recover_initial_currents(&voltages, capacitors, inductors)
                    {
                        return Ok((voltages, recovered_currents, recovered_caps, true));
                    }
                    return Ok((voltages, currents, cap_currents, currents_complete));
                }
                return Err(incompatible());
            }

            if let Some(idx) = stamped.iter().position(|stamp| !*stamp) {
                stamped[idx] = true;
                continue;
            }
            return Err(incompatible());
        }
    }

    fn initial_source_derivative(source: &VoltageSourceElem) -> Scalar {
        // Second-order forward difference at t = 0. Subtract the initial
        // voltage first so a constant source gives exactly zero slope.
        let initial = (source.value_fn)(0.0);
        let estimate = |eps: Scalar| {
            let first = (source.value_fn)(eps) - initial;
            let second = (source.value_fn)(2.0 * eps) - initial;
            4.0f64.mul_add(first, -second) / (2.0 * eps)
        };
        // Start from a step small enough for 100 GHz sources, then grow while
        // the estimate stays consistent. Growing reduces cancellation on large
        // DC offsets without aliasing a fast sinusoid.
        let mut eps = 1.0e-14;
        let mut best = estimate(eps);
        if !best.is_finite() {
            return best;
        }
        for _ in 0..28 {
            let larger_eps = eps * 2.0;
            if larger_eps > 1.0e-6 {
                break;
            }
            let larger = estimate(larger_eps);
            if !larger.is_finite() {
                break;
            }
            if (larger - best).abs() <= 1.0e-6 * (1.0 + best.abs()) {
                best = larger;
                eps = larger_eps;
            } else {
                break;
            }
        }
        best
    }

    fn recover_initial_currents(
        &self,
        voltages: &DVector<Complex<Scalar>>,
        capacitors: &[CapacitorElem],
        inductors: &[InductorElem],
    ) -> Option<(DVector<Complex<Scalar>>, Vec<Scalar>)> {
        let potential =
            |node: Node, values: &DVector<Complex<Scalar>>| node.map_or(0.0, |i| values[i].re);
        let mut deriv = MnaBuilder::new(self.node_count);
        for resistor in &self.resistors {
            if resistor.resistance == 0.0 {
                deriv.stamp_resistor(resistor.a, resistor.b, 0.0);
            } else if resistor.resistance.is_finite() && resistor.resistance > 0.0 {
                let voltage = potential(resistor.a, voltages) - potential(resistor.b, voltages);
                let current = voltage / resistor.resistance;
                deriv.stamp_current_source(resistor.a, resistor.b, (-current).into());
            } else {
                return None;
            }
        }
        for inductor in inductors {
            deriv.stamp_current_source(inductor.a, inductor.b, (-inductor.i_prev).into());
        }
        for source in &self.current_sources {
            deriv.stamp_current_source(source.pos, source.neg, (source.value_fn)(0.0).into());
        }
        for capacitor in capacitors {
            deriv.stamp_resistor(capacitor.a, capacitor.b, capacitor.capacitance.recip());
        }
        for source in &self.voltage_sources {
            let slope = Self::initial_source_derivative(source);
            if !slope.is_finite() {
                return None;
            }
            deriv.stamp_voltage_source(source.pos, source.neg, slope.into());
        }
        let derivative_solution = deriv.solve()?;
        let (voltage_derivatives, _) = deriv.split_solution(derivative_solution);
        let cap_currents: Vec<Scalar> = capacitors
            .iter()
            .map(|capacitor| {
                let dv = potential(capacitor.a, &voltage_derivatives)
                    - potential(capacitor.b, &voltage_derivatives);
                capacitor.capacitance * dv
            })
            .collect();
        if cap_currents.iter().any(|current| !current.is_finite()) {
            return None;
        }

        let mut algebraic = self.system_at(0.0);
        for inductor in inductors {
            algebraic.stamp_current_source(inductor.a, inductor.b, (-inductor.i_prev).into());
        }
        for (capacitor, current) in capacitors.iter().zip(&cap_currents) {
            algebraic.stamp_current_source(capacitor.a, capacitor.b, (-*current).into());
        }
        let solution = algebraic.solve()?;
        let (_, currents) = algebraic.split_solution(solution);
        Some((currents, cap_currents))
    }
}

// Branch current from a to b is G * (Va - Vb) + history.
// MNA puts injected current on the right hand side, hence the minus sign.
struct Companion {
    conductance: Scalar,
    history: Scalar,
}

impl Companion {
    fn stamp(&self, mna: &mut MnaBuilder, a: Node, b: Node) {
        mna.stamp_resistor(a, b, self.conductance.recip());
        mna.stamp_current_source(a, b, (-self.history).into());
    }

    const fn current(&self, voltage: Scalar) -> Scalar {
        self.conductance.mul_add(voltage, self.history)
    }
}

impl CapacitorElem {
    fn companion(&self, method: TimeIntegrator, dt: Scalar) -> Companion {
        let g = self.capacitance / dt;
        match method {
            TimeIntegrator::Trapezoidal => Companion {
                conductance: 2.0 * g,
                history: (-2.0 * g).mul_add(self.v_prev, -self.i_prev),
            },
            TimeIntegrator::Bdf1 => Companion {
                conductance: g,
                history: -g * self.v_prev,
            },
            TimeIntegrator::Bdf2 => Companion {
                conductance: 1.5 * g,
                history: g * 0.5f64.mul_add(self.v_prev2, -2.0 * self.v_prev),
            },
        }
    }
}

impl InductorElem {
    fn companion(&self, method: TimeIntegrator, dt: Scalar) -> Companion {
        let g = dt / self.inductance;
        match method {
            TimeIntegrator::Trapezoidal => Companion {
                conductance: 0.5 * g,
                history: (0.5 * g).mul_add(self.v_prev, self.i_prev),
            },
            TimeIntegrator::Bdf1 => Companion {
                conductance: g,
                history: self.i_prev,
            },
            TimeIntegrator::Bdf2 => Companion {
                conductance: 2.0 * g / 3.0,
                history: 4.0f64.mul_add(self.i_prev, -self.i_prev2) / 3.0,
            },
        }
    }
}

impl SimulationEngine for MnaTransientEngine {
    fn run(&mut self, config: &SimulationConfig) -> Result<(), SimulationError> {
        if config.domain != SimulationDomain::Time {
            return Err(SimulationError::InvalidConfig(
                "MnaTransientEngine requires Time domain".into(),
            ));
        }
        let duration = config
            .duration
            .ok_or(SimulationError::MissingParameter("duration"))?;
        let time_step = config
            .time_step
            .ok_or(SimulationError::MissingParameter("time_step"))?;
        let node_ok = |node: Node| node.is_none_or(|index| index < self.node_count);
        if time_step.is_zero()
            || self
                .resistors
                .iter()
                .any(|r| !r.resistance.is_finite() || r.resistance < 0.0)
            || self
                .capacitors
                .iter()
                .any(|c| !c.capacitance.is_finite() || c.capacitance <= 0.0)
            || self
                .inductors
                .iter()
                .any(|l| !l.inductance.is_finite() || l.inductance <= 0.0)
            || self
                .resistors
                .iter()
                .any(|r| !node_ok(r.a) || !node_ok(r.b))
            || self
                .capacitors
                .iter()
                .any(|c| !node_ok(c.a) || !node_ok(c.b))
            || self
                .inductors
                .iter()
                .any(|l| !node_ok(l.a) || !node_ok(l.b))
            || self
                .current_sources
                .iter()
                .any(|s| !node_ok(s.pos) || !node_ok(s.neg))
            || self
                .voltage_sources
                .iter()
                .any(|s| !node_ok(s.pos) || !node_ok(s.neg))
        {
            return Err(SimulationError::InvalidConfig(
                "time step, passive values and node indices must be finite and in range".into(),
            ));
        }
        let dt = time_step.as_secs_f64();
        let steps = usize::try_from(duration.as_nanos() / time_step.as_nanos())
            .map_err(|_| SimulationError::InvalidConfig("too many time steps".into()))?;
        let mut waveform = TransientWaveform::default();
        let mut capacitors = self.capacitors.clone();
        let mut inductors = self.inductors.clone();

        let (initial_voltages, initial_currents, initial_cap_currents, cap_currents_complete) =
            self.solve_initial(&capacitors, &inductors)?;
        let mut factorization = None;
        for step in 0..=steps {
            let time = step as Scalar * dt;
            // BDF2 needs two distinct samples. Trapezoidal also starts with
            // backward Euler when redundant capacitor constraints left the
            // initial capacitor currents incomplete.
            let method = match (step, self.integrator) {
                (1, TimeIntegrator::Bdf2) => TimeIntegrator::Bdf1,
                (1, TimeIntegrator::Trapezoidal) if !cap_currents_complete => TimeIntegrator::Bdf1,
                (_, method) => method,
            };
            let (voltages, currents) = if step == 0 {
                (initial_voltages.clone(), initial_currents.clone())
            } else {
                let mut mna = self.system_at(time);
                for c in &capacitors {
                    c.companion(method, dt).stamp(&mut mna, c.a, c.b);
                }
                for l in &inductors {
                    l.companion(method, dt).stamp(&mut mna, l.a, l.b);
                }
                let (a, b) = mna.checked_system().map_err(|_| {
                    SimulationError::InvalidConfig(format!("invalid stamp at step {step}"))
                })?;
                if step == 2
                    && (matches!(self.integrator, TimeIntegrator::Bdf2)
                        || (matches!(self.integrator, TimeIntegrator::Trapezoidal)
                            && !cap_currents_complete))
                {
                    factorization = None;
                }
                let lu = factorization.get_or_insert_with(|| a.clone().lu());
                if crate::circuits::linsolve::dense_lu_pivots_are_singular(&lu.u()) {
                    return Err(SimulationError::InvalidConfig(format!(
                        "singular circuit at step {step}"
                    )));
                }
                let x = lu.solve(b).ok_or_else(|| {
                    SimulationError::InvalidConfig(format!("singular circuit at step {step}"))
                })?;
                let residual = a * &x - b;
                if residual.norm() > 1e-8 * b.norm().max(1.0) {
                    return Err(SimulationError::InvalidConfig(format!(
                        "inconsistent circuit solve at step {step}"
                    )));
                }
                mna.split_solution(x)
            };
            if voltages
                .iter()
                .chain(currents.iter())
                .any(|x| !x.is_finite())
            {
                return Err(SimulationError::InvalidConfig(format!(
                    "nonfinite solution at step {step}"
                )));
            }
            let potential = |node: Node| node.map_or(0.0, |i| voltages[i].re);
            let sources = self.voltage_sources.len();
            for (idx, c) in capacitors.iter_mut().enumerate() {
                let v = potential(c.a) - potential(c.b);
                c.i_prev = if step == 0 {
                    initial_cap_currents[idx]
                } else {
                    c.companion(method, dt).current(v)
                };
                c.v_prev2 = c.v_prev;
                c.v_prev = v;
            }
            for l in &mut inductors {
                let v = potential(l.a) - potential(l.b);
                if step > 0 {
                    let current = l.companion(method, dt).current(v);
                    l.i_prev2 = l.i_prev;
                    l.i_prev = current;
                }
                l.v_prev = v;
            }
            waveform.times.push(time);
            waveform.node_voltages.push(voltages.map(|v| v.re));
            waveform
                .source_currents
                .push(currents.rows(0, sources).map(|i| i.re));
        }
        self.waveform = waveform;
        Ok(())
    }
}

use std::io;
use std::io::Write;

/// Writes a CSV of a node's voltage over time from a transient waveform.
pub fn write_transient_node_csv<W: Write>(
    mut w: W,
    waveform: &TransientWaveform,
    node_index: usize,
) -> io::Result<()> {
    write_series(
        &mut w,
        &waveform.times,
        &waveform.node_voltages,
        node_index,
        "voltage",
    )
}

/// Writes a CSV of a voltage-source current over time (index follows stamping order per step).
pub fn write_transient_vsource_current_csv<W: Write>(
    mut w: W,
    waveform: &TransientWaveform,
    source_index: usize,
) -> io::Result<()> {
    write_series(
        &mut w,
        &waveform.times,
        &waveform.source_currents,
        source_index,
        "current",
    )
}

fn write_series(
    w: &mut impl Write,
    times: &[Scalar],
    samples: &[DVector<Scalar>],
    index: usize,
    label: &str,
) -> io::Result<()> {
    if times.len() != samples.len() || samples.iter().any(|row| index >= row.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("missing {label} samples for index {index}"),
        ));
    }
    writeln!(w, "time,{label}")?;
    for (time, row) in times.iter().zip(samples) {
        writeln!(w, "{time:.16e},{:.16e}", row[index])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_rejects_missing_measurements_before_writing() {
        let w = TransientWaveform {
            times: vec![0.0],
            node_voltages: vec![DVector::zeros(1)],
            source_currents: vec![],
        };
        let mut output = Vec::new();
        assert!(write_transient_node_csv(&mut output, &w, 1).is_err());
        assert!(write_transient_vsource_current_csv(&mut output, &w, 0).is_err());
        assert!(output.is_empty());
    }

    #[test]
    fn vsource_current_csv_writes_stamp_order_samples() {
        let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Bdf1);
        engine.add_voltage_source(Some(0), None, |_| 1.0);
        engine.add_resistor(Some(0), None, 1000.0);
        engine
            .run(&SimulationConfig::time(
                "csv",
                Duration::from_micros(20),
                Duration::from_micros(10),
            ))
            .unwrap();
        let mut output = Vec::new();
        write_transient_vsource_current_csv(&mut output, engine.waveform(), 0).unwrap();
        let text = String::from_utf8(output).unwrap();
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some("time,current"));
        let first = lines.next().unwrap();
        let current: f64 = first.split(',').nth(1).unwrap().parse().unwrap();
        assert!((current + 1.0e-3).abs() < 1e-12);
        assert!(
            write_transient_vsource_current_csv(&mut Vec::new(), engine.waveform(), 9).is_err()
        );
    }

    struct DummyEngine;

    impl SimulationEngine for DummyEngine {
        fn run(&mut self, config: &SimulationConfig) -> Result<(), SimulationError> {
            if config.domain == SimulationDomain::Frequency && config.angular_frequency.is_none() {
                return Err(SimulationError::MissingParameter("angular_frequency"));
            }
            Ok(())
        }
    }

    #[test]
    fn dummy_engine_validates_frequency_configs() {
        let mut engine = DummyEngine;
        let config = SimulationConfig::frequency("freq", 1.0);
        engine.run(&config).expect("valid config");
    }

    #[test]
    fn natural_responses_start_at_the_given_state_and_decay() {
        // Separate parallel RC and RL branches, both with a 1 ms time constant.
        let config =
            SimulationConfig::time("decay", Duration::from_millis(1), Duration::from_micros(10));
        for method in [
            TimeIntegrator::Trapezoidal,
            TimeIntegrator::Bdf1,
            TimeIntegrator::Bdf2,
        ] {
            let mut engine = MnaTransientEngine::new(2, method);
            engine.add_resistor(Some(0), None, 1000.0);
            engine.add_capacitor(Some(0), None, 1e-6, 2.0);
            engine.add_resistor(Some(1), None, 10.0);
            engine.add_inductor(Some(1), None, 0.01, 0.1);
            for _ in 0..2 {
                engine.run(&config).unwrap();
                let w = engine.waveform();
                assert_eq!(w.len(), 101);
                for (k, v) in w.node_voltages.iter().enumerate() {
                    let decay = (-0.01 * k as f64).exp();
                    approx::assert_relative_eq!(v[0], 2.0 * decay, epsilon = 0.004);
                    approx::assert_relative_eq!(v[1], -decay, epsilon = 0.002);
                    assert!(w.source_currents[k].is_empty());
                }
            }
        }
    }

    #[test]
    fn capacitor_in_parallel_with_matching_source_starts() {
        let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Trapezoidal);
        engine.add_voltage_source(Some(0), None, |_| 5.0);
        engine.add_capacitor(Some(0), None, 1e-6, 5.0);
        let config =
            SimulationConfig::time("hold", Duration::from_micros(20), Duration::from_micros(10));
        engine.run(&config).expect("matching capacitor IC");
        let waveform = engine.waveform();
        assert_eq!(waveform.len(), 3);
        for voltage in &waveform.node_voltages {
            approx::assert_relative_eq!(voltage[0], 5.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn parallel_capacitors_with_matching_ics_discharge() {
        let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Bdf1);
        engine.add_resistor(Some(0), None, 1000.0);
        engine.add_capacitor(Some(0), None, 1e-6, 1.0);
        engine.add_capacitor(Some(0), None, 1e-6, 1.0);
        let config = SimulationConfig::time(
            "parallel",
            Duration::from_millis(1),
            Duration::from_micros(10),
        );
        engine
            .run(&config)
            .expect("matching parallel capacitor ICs");
        let waveform = engine.waveform();
        approx::assert_relative_eq!(waveform.node_voltages[0][0], 1.0, epsilon = 1e-12);
        // Two 1 µF capacitors in parallel with 1 kΩ give a 2 ms time constant.
        approx::assert_relative_eq!(
            waveform.node_voltages.last().unwrap()[0],
            (-0.5f64).exp(),
            epsilon = 0.002
        );
    }

    #[test]
    fn trapezoidal_source_with_parallel_capacitor_keeps_steady_current() {
        let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Trapezoidal);
        engine.add_voltage_source(Some(0), None, |t| 1000.0f64.mul_add(t, 5.0));
        engine.add_capacitor(Some(0), None, 1e-6, 5.0);
        let config =
            SimulationConfig::time("ramp", Duration::from_micros(50), Duration::from_micros(10));
        engine.run(&config).expect("ramp source");
        let waveform = engine.waveform();
        for current in &waveform.source_currents {
            approx::assert_relative_eq!(current[0], -1e-3, epsilon = 1e-9);
        }
    }

    #[test]
    fn sine_source_reports_capacitor_current_at_t0() {
        let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Bdf1);
        engine.add_voltage_source(Some(0), None, |t| {
            (2.0 * std::f64::consts::PI * 1.0e3 * t).sin()
        });
        engine.add_capacitor(Some(0), None, 1e-6, 0.0);
        let config =
            SimulationConfig::time("sine", Duration::from_micros(20), Duration::from_micros(10));
        engine.run(&config).expect("sine source");
        let waveform = engine.waveform();
        let expected = -1e-6 * 2.0 * std::f64::consts::PI * 1.0e3;
        approx::assert_relative_eq!(waveform.source_currents[0][0], expected, epsilon = 1e-8);
    }

    #[test]
    fn fast_sine_source_keeps_t0_capacitor_current() {
        let freq = 1.0e11;
        let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Bdf1);
        engine.add_voltage_source(Some(0), None, move |t| {
            (2.0 * std::f64::consts::PI * freq * t).sin()
        });
        engine.add_capacitor(Some(0), None, 1e-12, 0.0);
        let config =
            SimulationConfig::time("fast", Duration::from_nanos(2), Duration::from_nanos(1));
        engine.run(&config).expect("100 GHz source");
        let expected = -1e-12 * 2.0 * std::f64::consts::PI * freq;
        approx::assert_relative_eq!(
            engine.waveform().source_currents[0][0],
            expected,
            max_relative = 1e-4
        );
    }

    #[test]
    fn mixed_redundant_and_independent_capacitor_ics_start() {
        let mut engine = MnaTransientEngine::new(2, TimeIntegrator::Bdf1);
        engine.add_voltage_source(Some(0), None, |_| 5.0);
        engine.add_capacitor(Some(0), None, 1e-6, 5.0);
        engine.add_resistor(Some(1), None, 1000.0);
        engine.add_capacitor(Some(1), None, 1e-6, 2.0);
        let config =
            SimulationConfig::time("mixed", Duration::from_millis(1), Duration::from_micros(10));
        engine.run(&config).expect("mixed capacitor ICs");
        let waveform = engine.waveform();
        approx::assert_relative_eq!(waveform.node_voltages[0][0], 5.0, epsilon = 1e-9);
        approx::assert_relative_eq!(waveform.node_voltages[0][1], 2.0, epsilon = 1e-9);
        approx::assert_relative_eq!(
            waveform.node_voltages.last().unwrap()[1],
            2.0 * (-1.0f64).exp(),
            epsilon = 0.004
        );
    }

    #[test]
    fn capacitor_in_parallel_with_mismatched_source_is_rejected() {
        let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Bdf1);
        engine.add_voltage_source(Some(0), None, |_| 5.0);
        engine.add_capacitor(Some(0), None, 1e-6, 0.0);
        let config = SimulationConfig::time(
            "clash",
            Duration::from_micros(10),
            Duration::from_micros(10),
        );
        assert!(engine.run(&config).is_err());
    }

    #[test]
    fn constant_source_draws_no_capacitor_current_from_start() {
        // For a held voltage, i = C dV/dt = 0, including at t = 0+.
        const VOLTAGE: f64 = 0.7;
        let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Trapezoidal);
        engine.add_voltage_source(Some(0), None, |t| {
            assert!(t >= 0.0, "source sampled before the simulation started");
            VOLTAGE
        });
        engine.add_capacitor(Some(0), None, 1e-6, VOLTAGE);
        let config =
            SimulationConfig::time("step", Duration::from_micros(50), Duration::from_micros(10));
        engine.run(&config).expect("held step source");
        let waveform = engine.waveform();
        for (voltage, current) in waveform.node_voltages.iter().zip(&waveform.source_currents) {
            approx::assert_relative_eq!(voltage[0], VOLTAGE, epsilon = 1e-12);
            approx::assert_relative_eq!(current[0], 0.0, epsilon = 1e-9);
        }
    }

    #[test]
    fn independent_capacitors_sample_the_initial_current_once() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let n = 8;
        let calls = Arc::new(AtomicUsize::new(0));
        let mut engine = MnaTransientEngine::new(n, TimeIntegrator::Trapezoidal);
        for node in 0..n {
            engine.add_resistor(Some(node), None, 1000.0);
            engine.add_capacitor(Some(node), None, 1e-6, (node + 1) as f64);
        }
        let source_calls = Arc::clone(&calls);
        engine.add_current_source(Some(0), None, move |_| {
            source_calls.fetch_add(1, Ordering::Relaxed);
            0.0
        });
        let config = SimulationConfig::time("init", Duration::ZERO, Duration::from_micros(10));
        engine.run(&config).expect("independent capacitor ICs");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let waveform = engine.waveform();
        assert_eq!(waveform.len(), 1);
        for node in 0..n {
            approx::assert_relative_eq!(
                waveform.node_voltages[0][node],
                (node + 1) as f64,
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn nonfinite_current_source_after_start_is_rejected() {
        // Exercise both the first step and a later step that reuses the LU factors.
        for (last_valid_time, bad) in [(0.0, f64::NAN), (15e-6, f64::INFINITY)] {
            let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Trapezoidal);
            engine.add_resistor(Some(0), None, 1000.0);
            engine.add_current_source(
                Some(0),
                None,
                move |t| {
                    if t <= last_valid_time { 0.0 } else { bad }
                },
            );
            let config = SimulationConfig::time(
                "nonfinite",
                Duration::from_micros(30),
                Duration::from_micros(10),
            );
            assert!(matches!(
                engine.run(&config),
                Err(SimulationError::InvalidConfig(_))
            ));
            assert!(engine.waveform().is_empty());
        }
    }
}
