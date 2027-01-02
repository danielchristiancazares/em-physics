# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Sparse LU with partial pivoting for the `sparse` feature. Sparse MNA solves and AC sweeps use this direct solver instead of converting every matrix to dense storage.
- ILU(0) preconditioning with structural diagonal matching, used by BiCGSTAB, GMRES, and `BiCgStabSolver`.
- Baseline dense LU now rejects nonfinite right-hand sides and residual-inconsistent solutions, matching the sparse LU checks.

### Fixed

- The transient solver samples voltage sources only at or after t=0. A constant voltage now gives zero initial capacitor current.
- The solver initializes independent capacitor voltages in one solve and checks for redundant constraints when needed.
- Transient runs reject nonfinite source values and other invalid stamps at every step, including when the solver reuses a factorization.
- Drude permittivity now uses the crate `e^{+jwt}` convention, so conductivity is positive and the DC limit is `eps0 * wp^2 / gamma`.
- Transient starts accept redundant capacitor constraints such as parallel capacitors, consistent capacitor loops, and mixed independent branches.
- Trapezoidal integration takes a backward Euler first step so a capacitor held by a voltage source does not ring.
- A zero electric-field direction stays finite instead of normalizing to NaN.
- AC inductor stamps treat `L=0` as a finite short instead of a nonfinite admittance.
- Stamp helpers reject negative or nonfinite R/L/C values and out-of-range nodes without panicking; a later solve returns `None`.
- Transient t=0 source and capacitor currents are recovered from the consistent initial derivatives when a capacitor IC stamp is omitted.
- N-port stamps reject port nodes outside the allocated MNA system.
- `logspace_hz` returns an empty sweep instead of panicking when a bound is not positive.
- Passivity helpers return an error for an out-of-range frequency index instead of panicking.
- A negative transmission-line length no longer produces the inverse-line ABCD matrix.
- Negative or nonfinite transmission-line lengths return `None` from `to_twoport` and `input_impedance`, and nonfinite ABCD matrices no longer convert to Z or Y parameters.
- `check_passivity` no longer panics when frequency samples have no matching S matrices.
- Sparse ordering helpers reject invalid permutations and non-square matrices instead of panicking.
- Switch impedance rejects negative or nonfinite on/off resistances, matching the resistor model.
- Transmission-line `to_twoport` and `input_impedance` reject negative or nonfinite RLGC parameters.
- The transient solver adapts the step it uses to estimate initial currents for fast voltage sources.
- Single-layer BEM potential and field evaluation reject a charge vector whose length does not match the panel list.
- N-port `s_at` returns an error when frequency samples have no matching S matrix.
- Dense and sparse LU now treat singularity with a relative pivot test, so small but nonsingular admittances still solve and floating node pairs are rejected.
- Iterative solvers no longer break down on MNA systems with voltage sources.
- Transient starts accept a capacitor whose initial voltage already matches a parallel voltage source, and later steps reject singular or residual-inconsistent factorizations.
- Reverse Cuthill-McKee continues BFS on disconnected components.
- Biot-Savart quadrature with `samples = 0` uses one midpoint sample. Lossless material response at DC stays finite. N-port DC stamps use the nearest S-parameter sample. Vector fitting matches poles by nearest unused eigenvalue.

## [0.3.0] - 2026-12-28

### Added

- Import Touchstone S matrices and linear SPICE circuits. Convert multiport parameters, check passivity and fit rational functions.
- Use BiCGSTAB and GMRES with the `sparse` feature. This release uses nalgebra-sparse 0.10 with nalgebra 0.33.

### Changed

- Transient runs now start at the specified initial conditions. The initial circuit must have a unique solution. BDF2 uses backward Euler for the first step.
- CSV writers return an error for missing measurements. The SPICE reader rejects unsupported cards.
- Vector fitting stops when either relative RMS error or relative pole movement reaches tolerance.

### Fixed

- Corrected transient history currents, parallel shorts and opens, and the DC limit for lines with shunt leakage.
- Corrected unequal reference impedances and directional Touchstone transmission. Converting an ideal shunt to a finite Y matrix now returns `None`.
- Bounded vector fitting decompositions and corrected GMRES iteration limits, residual checks and matrix bandwidth calculations.
- Fixed builds with `serde`. Data types with callable current functions do not derive serialization traits.

## [0.2.0] - 2025-10-31
### Added
- **Sparse MNA solver** (`sparse` feature): High-performance sparse Modified Nodal Analysis with automatic symbolic factorization reuse for AC sweeps, reducing computation time by 2-10× for frequency sweeps.
- **Transient circuit simulation**: New `MnaTransientEngine` with multiple implicit integrators (trapezoidal, BDF1, BDF2) for time-domain analysis of dynamic circuits.
- **Field computation modules**:
  - **Boundary Element Method (BEM)**: Single/double layer potential operators for electrostatic problems with Dirichlet boundary conditions.
  - **Electrostatics**: Point charge systems, uniform charge patches, and analytical field computations.
  - **Retarded potentials**: Time-domain electromagnetic field calculations for moving charges and time-varying currents.
- **AC sweep optimization**: `ac_sweep_sparse_mna()` function with symbolic factorization reuse, dramatically improving performance for multi-frequency circuit analysis.
- `SolveReport` diagnostics for MNA, including condition estimates and floating-node warnings, surfaced through `MnaBuilder::solve_with_report` and AC sweep results.
- Closed-form Biot–Savart evaluator for finite wire segments with automatic fallback to numerical quadrature.
- `Switch` component with on/off resistances, and interactive Bevy example now driven by switch states.
- Complex material response support via `MaterialResponse` and `MaterialResponseProvider` for frequency-dependent ε(ω)/μ(ω).
- CSV helpers for `FrequencyPoint` and AC MNA sweeps to streamline plotting and regression capture.
- Transient waveform capture and CSV export functions for time-domain results.

### Removed
- Deprecated `CLAUDE.md` contributor instructions file.

## [0.1.1] - 2025-10-31
### Changed
- Refined `VACUUM_PERMITTIVITY`, `VACUUM_PERMEABILITY`, and `FREE_SPACE_IMPEDANCE` to CODATA 2022 values with higher precision.
- Tightened vacuum impedance regression test tolerance to reflect CODATA 2022 data.
- Updated documentation to reference CODATA 2022 constants and list free-space impedance.

## [0.1.0] - 2025-10-30
### Added
- Initial release with dense Modified Nodal Analysis (MNA) circuit solver.
- AC frequency-domain analysis with complex frequency support.
- Passive component library (resistors, capacitors, inductors, voltage/current sources).
- Controlled sources (VCCS, VCVS, CCCS, CCVS) for dependent elements.
- Material properties and dispersive media support.
- Magnetic field computation using Biot-Savart law.
- Bevy-based interactive visualization examples.
- CSV export utilities for analysis results.
