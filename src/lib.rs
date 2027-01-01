#![warn(clippy::all, clippy::cargo, clippy::nursery, missing_docs)]
#![allow(
    clippy::cargo_common_metadata,
    reason = "The package intentionally omits the maintainer's personal repository URL"
)]
#![doc = include_str!("../README.md")]

/// Circuit components, networks, and solvers.
pub mod circuits;
/// Fundamental physical constants used throughout the library.
pub mod constants;
/// Error types shared between sub-crates.
pub mod errors;
/// Electromagnetic field representations and utilities.
pub mod fields;
/// Material property models (permittivity, conductivity, etc.).
pub mod materials;
/// Shared mathematical utilities (vectors, matrices, transforms).
pub mod math;
/// High-level simulation orchestrators and experiment builders.
pub mod simulation;
/// Frequency sweep builders and post-processing helpers.
pub mod sweep;
/// Strongly typed unit helpers and quantity abstractions.
pub mod units;

/// Common exports for downstream crates.
pub mod prelude;
