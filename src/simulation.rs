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

    fn solve_initial(
        &self,
        capacitors: &[CapacitorElem],
        inductors: &[InductorElem],
    ) -> Result<InitialTransientState, SimulationError> {
        // Enforce initial conditions without advancing time. The extra voltage
        // sources give the capacitor currents needed for trapezoidal integration.
        let mut initial = self.system_at(0.0);
        for c in capacitors {
            initial.stamp_voltage_source(c.a, c.b, c.v_prev.into());
        }
        for l in inductors {
            initial.stamp_current_source(l.a, l.b, (-l.i_prev).into());
        }
        if let Some(x) = initial.solve() {
            let (voltages, currents) = initial.split_solution(x);
            let sources = self.voltage_sources.len();
            let cap_currents = (0..capacitors.len())
                .map(|idx| currents[sources + idx].re)
                .collect();
            return Ok((voltages, currents, cap_currents));
        }

        // Capacitor IC stamps are redundant when a voltage source already fixes
        // the same branch. Retry with capacitors open and verify the ICs.
        let mut relaxed = self.system_at(0.0);
        for l in inductors {
            relaxed.stamp_current_source(l.a, l.b, (-l.i_prev).into());
        }
        let x = relaxed.solve().ok_or_else(|| {
            SimulationError::InvalidConfig(
                "singular initial circuit or incompatible initial conditions".into(),
            )
        })?;
        let (voltages, currents) = relaxed.split_solution(x);
        let potential = |node: Node| node.map_or(0.0, |i| voltages[i].re);
        for c in capacitors {
            let voltage = potential(c.a) - potential(c.b);
            if (voltage - c.v_prev).abs() > 1e-9 * (1.0 + c.v_prev.abs()) {
                return Err(SimulationError::InvalidConfig(
                    "singular initial circuit or incompatible initial conditions".into(),
                ));
            }
        }
        Ok((voltages, currents, vec![0.0; capacitors.len()]))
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
        if time_step.is_zero()
            || self
                .capacitors
                .iter()
                .any(|c| !c.capacitance.is_finite() || c.capacitance <= 0.0)
            || self
                .inductors
                .iter()
                .any(|l| !l.inductance.is_finite() || l.inductance <= 0.0)
        {
            return Err(SimulationError::InvalidConfig(
                "time step, capacitances and inductances must be finite and positive".into(),
            ));
        }
        let dt = time_step.as_secs_f64();
        let steps = usize::try_from(duration.as_nanos() / time_step.as_nanos())
            .map_err(|_| SimulationError::InvalidConfig("too many time steps".into()))?;
        let mut waveform = TransientWaveform::default();
        let mut capacitors = self.capacitors.clone();
        let mut inductors = self.inductors.clone();

        let (initial_voltages, initial_currents, initial_cap_currents) =
            self.solve_initial(&capacitors, &inductors)?;
        let mut factorization = None;
        for step in 0..=steps {
            let time = step as Scalar * dt;
            // BDF2 needs two distinct samples. Start with backward Euler.
            let method = match (step, self.integrator) {
                (1, TimeIntegrator::Bdf2) => TimeIntegrator::Bdf1,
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
                let (a, b) = mna.system_matrix_and_rhs();
                if step == 2 && matches!(self.integrator, TimeIntegrator::Bdf2) {
                    factorization = None;
                }
                let lu = factorization.get_or_insert_with(|| a.clone().lu());
                if crate::circuits::linsolve::dense_lu_pivots_are_singular(&lu.u()) {
                    return Err(SimulationError::InvalidConfig(format!(
                        "singular circuit at step {step}"
                    )));
                }
                let x = lu.solve(&b).ok_or_else(|| {
                    SimulationError::InvalidConfig(format!("singular circuit at step {step}"))
                })?;
                let residual = &a * &x - &b;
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
}
