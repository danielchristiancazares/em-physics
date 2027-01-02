# em-physics

Solve linear circuits and calculate electromagnetic fields in Rust. Use a
`Network` for series or parallel impedances, `MnaBuilder` for individual node
voltages and source currents, or `MnaTransientEngine` for waveforms.

```sh
cargo add em-physics
```

## Find the impedance at resonance

At angular frequency ω = 1/√(LC), the reactances of a series inductor and
capacitor cancel. The input impedance equals the resistance.

```rust
use em_physics::prelude::*;

let mut circuit = Network::new("filter", ConnectionKind::Series);
let (l, c) = (1e-6_f64, 1e-9_f64);
circuit.add_component(Resistor::new("R1", 50.0));
circuit.add_component(Inductor::new("L1", l));
circuit.add_component(Capacitor::new("C1", c));

let z = circuit.impedance(1.0 / (l * c).sqrt());
assert!((z.re - 50.0).abs() < 1e-12);
assert!(z.im.abs() < 1e-12);
```

## Solve an AC voltage divider

This example applies 3 V across two resistors. The parser assigns node
indices in order of first appearance, so `input` is 0 and `out` is 1.

```rust
use em_physics::prelude::*;

fn main() -> Result<(), String> {
    let circuit = SpiceCircuit::parse(
        "V1 input 0 AC 3\nR1 input out 1k\nR2 out 0 2k"
    )?;
    let mut mna = MnaBuilder::new(circuit.node_count());
    circuit.stamp_ac(AcContext { omega: angular_frequency(1000.0) }, &mut mna);
    let solution = mna.solve().ok_or("circuit has no unique solution")?;
    let (voltages, _) = mna.split_solution(solution);
    assert!((voltages[1].re - 2.0).abs() < 1e-12);
    Ok(())
}
```

## Simulate a capacitor discharge

A 1 μF capacitor discharging through 1 kΩ retains about 36.8% of its
initial voltage after 1 ms.

```rust
use em_physics::prelude::*;
use std::time::Duration;

fn main() -> Result<(), SimulationError> {
    let mut engine = MnaTransientEngine::new(1, TimeIntegrator::Trapezoidal);
    engine.add_resistor(Some(0), None, 1000.0);
    engine.add_capacitor(Some(0), None, 1e-6, 1.0);
    engine.run(&SimulationConfig::time(
        "discharge", Duration::from_millis(1), Duration::from_micros(10),
    ))?;
    let waveform = engine.waveform();
    assert_eq!(waveform.len(), 101);
    assert!((waveform.node_voltages[100][0] - (-1.0_f64).exp()).abs() < 1e-5);
    Ok(())
}
```

## Conventions and limits

- Use SI units. Functions that accept `omega` take radians per second.
  Touchstone and vector fitting use hertz. AC quantities use complex phasors.
- In Rust, `Some(0)` is the first node and `None` is ground. Allocate enough
  nodes before stamping. Out-of-range nodes mark the system invalid and the
  solve returns `None` instead of panicking. A positive current source injects
  current into its first node. The SPICE importer converts the opposite SPICE
  convention. Switch on and off resistances must be finite and non-negative.
- The nodal builders approximate zero ohms, zero inductance, and DC inductors
  with 10¹² S. Merge nodes for an ideal wire. Passive R, L and C values must
  be finite and non-negative. Check `report.success` before using an AC
  sweep point. Failed solves have zero placeholders.
- Each transient run starts at the supplied capacitor voltages and inductor
  currents. These constraints must give a unique initial solution. When a
  capacitor initial-condition stamp is omitted, t=0 capacitor and source
  currents are recovered from the consistent voltage derivatives. The solver
  uses fixed steps through the last sample at or before the duration.
  BDF2 starts with backward Euler. Trapezoidal does the same when a
  capacitor initial current still cannot be recovered.
- SPICE input accepts linear R, L, C, V and I cards, optional `.end`, and
  AC phases in degrees. Omit title lines and simulator directives. AC stamping
  uses only the AC part of each source. Negative R, L or C values are rejected.
- Touchstone input accepts one full S matrix per line in RI, MA or DB format
  with a common real reference impedance. Frequency lookup uses the nearest
  sample. The parser does not support continuation lines or Touchstone 2 blocks.
  A wrapped Touchstone file is rejected rather than assembled into a matrix.
- Boundary-element matrices use centroid collocation and a regularized
  self-term. Far-field Laplace potentials follow `1/(4 π r)`. Charge vectors
  must match the panel count.
- Logarithmic sweeps need finite positive frequency bounds. A nonpositive
  bound yields an empty sweep. Transmission-line length and RLGC parameters
  must be finite and nonnegative; otherwise `to_twoport` and `input_impedance`
  return `None`.

## Features

| Feature | Effect |
| --- | --- |
| `std` | Enabled by default. The crate requires the Rust standard library in every configuration. |
| `serde` | Serialize and deserialize data types including components, transmission lines, materials and wire segments. Current functions are runtime callbacks. |
| `sparse` | Build sparse matrices and use BiCGSTAB or GMRES. The default LU solver converts the matrix to dense storage. |

The `fields` module includes point charges, wire currents, retarded potentials
and electrostatic boundary elements. The `circuits` module also provides
transmission lines, multiport conversions, passivity checks and vector fitting.
Results depend on matrix conditioning, geometry and discretization.

## Run from the repository

```sh
cargo run --example rlc_sweep
cargo run --example bevy_circuit
cargo test --all-features
cargo bench --bench network_impedance
```

The Bevy example needs a graphical display. Cargo also compiles Bevy as a
development dependency when running tests.

## License

Choose MIT or Apache 2.0.

## References

Physical constants follow [NIST CODATA 2022](https://physics.nist.gov/cuu/Constants/).

### Circuit analysis
- Two-port network ABCD parameters and conversions: Pozar, D. M. (2011). *Microwave Engineering* (4th ed.). Wiley. Chapter 4.
- Modified Nodal Analysis (MNA): Ho, C. W., Ruehli, A. E., & Brennan, P. A. (1975). The modified nodal approach to network analysis. *IEEE Transactions on Circuits and Systems*, 22(6), 504-509.
- Transmission line theory (RLGC parameters): Paul, C. R. (2007). *Analysis of Multiconductor Transmission Lines* (2nd ed.). Wiley-IEEE Press.

### Electromagnetic field theory
- Biot-Savart law for line currents: Jackson, J. D. (1998). *Classical Electrodynamics* (3rd ed.). Wiley. Section 5.4.
- Vector potential and quasi-static approximation: Griffiths, D. J. (2017). *Introduction to Electrodynamics* (4th ed.). Cambridge University Press. Chapter 10.

## Contributing

The contribution workflow and coding guidelines will be documented as the API solidifies. For now, contributions are limited to the core team while the architecture stabilizes.
