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

#[cfg(all(test, feature = "serde"))]
mod serde_roundtrip_tests {
    use crate::circuits::component::{Resistor, Switch};
    use crate::prelude::*;

    fn assert_roundtrip<T>(value: &T)
    where
        T: serde::Serialize + serde::de::DeserializeOwned + std::fmt::Debug,
    {
        let json = serde_json::to_string(value).expect("serialize");
        let back: T = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(format!("{value:?}"), format!("{back:?}"));
    }

    #[test]
    fn serde_roundtrips_public_models() {
        assert_roundtrip(&Voltage::new(5.0));
        assert_roundtrip(&Resistor::new("R1", 50.0));
        assert_roundtrip(&Switch::new("S1", 0.1, 1e12, true));
        assert_roundtrip(&TwoPort::identity());
        assert_roundtrip(&TransmissionLine::lossless(0.1, 250e-9, 100e-12));
        assert_roundtrip(&MaterialProperties::vacuum());
        assert_roundtrip(&DrudeModel {
            plasma_frequency: 1e16,
            collision_frequency: 1e14,
            epsilon_infinity: 1.0,
        });
        assert_roundtrip(&ElectricField::static_field(1.0, R3::new(0.0, 0.0, 1.0)));
        assert_roundtrip(&MagneticField::from_vector(R3::new(0.0, 0.0, 1.0)));
        assert_roundtrip(&PointCharge {
            position: R3::zeros(),
            charge_c: 1e-9,
        });
        assert_roundtrip(&FlatPanel::new(R3::zeros(), R3::new(0.0, 0.0, 1.0), 1.0));
        assert_roundtrip(&WireSegment3D {
            start: R3::zeros(),
            end: R3::new(0.0, 0.0, 1.0),
        });
        assert_roundtrip(&LineCurrent {
            segment: WireSegment3D {
                start: R3::zeros(),
                end: R3::new(0.0, 0.0, 1.0),
            },
            current: num_complex::Complex::new(1.0, 0.0),
        });
    }
}
