//! Material property models and abstractions.

use crate::constants::{VACUUM_PERMEABILITY, VACUUM_PERMITTIVITY};
use crate::math::Scalar;
use crate::units::Impedance;
use num_complex::Complex;

/// Fundamental linear isotropic material parameters expressed in SI units.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialProperties {
    /// Electric permittivity ε in F/m.
    pub permittivity: Scalar,
    /// Magnetic permeability μ in H/m.
    pub permeability: Scalar,
    /// Electrical conductivity σ in S/m.
    pub conductivity: Scalar,
}

impl MaterialProperties {
    /// Creates material properties for free space.
    #[must_use]
    pub const fn vacuum() -> Self {
        Self {
            permittivity: VACUUM_PERMITTIVITY,
            permeability: VACUUM_PERMEABILITY,
            conductivity: 0.0,
        }
    }

    /// Computes the intrinsic impedance √(μ / ε).
    #[must_use]
    pub fn intrinsic_impedance(&self) -> Impedance<Scalar> {
        let value = (self.permeability / self.permittivity).sqrt();
        Impedance::new(value)
    }

    /// Complex response using ε_c(ω) = ε - jσ/ω and μ_c = μ (non-magnetic lossless).
    #[must_use]
    pub fn response(&self, omega: Scalar) -> MaterialResponse {
        let mu_c = Complex::new(self.permeability, 0.0);
        let eps_c = if omega.abs() < Scalar::EPSILON {
            if self.conductivity == 0.0 {
                Complex::new(self.permittivity, 0.0)
            } else {
                Complex::new(
                    self.permittivity,
                    -self.conductivity.signum() * Scalar::INFINITY,
                )
            }
        } else {
            let j = Complex::new(0.0, 1.0);
            Complex::new(self.permittivity, 0.0) - j * (self.conductivity / omega)
        };
        MaterialResponse {
            epsilon: eps_c,
            mu: mu_c,
            sigma: self.conductivity,
        }
    }
}

/// Frequency-dependent complex material response.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaterialResponse {
    /// Complex permittivity ε(ω) in F/m.
    pub epsilon: Complex<Scalar>,
    /// Complex permeability μ(ω) in H/m.
    pub mu: Complex<Scalar>,
    /// Conduction σ in S/m (real), included separately for convenience.
    pub sigma: Scalar,
}

/// Trait for frequency-dependent material models.
pub trait DispersiveMaterial {
    /// Returns effective properties at the angular frequency `omega` (rad/s).
    fn properties(&self, omega: Scalar) -> MaterialProperties;
}

/// Trait for frequency-dependent complex response providers.
pub trait MaterialResponseProvider {
    /// Complex ε(ω), μ(ω), and σ at `omega`.
    fn response(&self, omega: Scalar) -> MaterialResponse;
}

/// Simple Drude dispersive material approximation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug)]
pub struct DrudeModel {
    /// Angular plasma frequency ωₚ (rad/s).
    pub plasma_frequency: Scalar,
    /// Collision frequency γ (rad/s).
    pub collision_frequency: Scalar,
    /// High-frequency permittivity limit ε∞.
    pub epsilon_infinity: Scalar,
}

impl DrudeModel {
    /// Relative permittivity for the `e^{+jωt}` convention used by the crate.
    fn epsilon_rel(&self, omega: Scalar) -> Complex<Scalar> {
        let j = Complex::new(0.0, 1.0);
        let omega_c = Complex::new(omega, 0.0);
        let numerator = Complex::new(self.plasma_frequency.powi(2), 0.0);
        let denominator = omega_c * (omega_c - j * self.collision_frequency);
        Complex::new(self.epsilon_infinity, 0.0) - numerator / denominator
    }

    fn dc_conductivity(&self) -> Scalar {
        if self.collision_frequency == 0.0 {
            if self.plasma_frequency == 0.0 {
                0.0
            } else {
                Scalar::INFINITY
            }
        } else {
            VACUUM_PERMITTIVITY * self.plasma_frequency.powi(2) / self.collision_frequency
        }
    }

    fn dc_permittivity(&self) -> Scalar {
        if self.collision_frequency == 0.0 {
            self.epsilon_infinity * VACUUM_PERMITTIVITY
        } else {
            (self.epsilon_infinity
                - self.plasma_frequency.powi(2) / self.collision_frequency.powi(2))
                * VACUUM_PERMITTIVITY
        }
    }
}

impl DispersiveMaterial for DrudeModel {
    fn properties(&self, omega: Scalar) -> MaterialProperties {
        if omega.abs() < Scalar::EPSILON {
            return MaterialProperties {
                permittivity: self.dc_permittivity(),
                permeability: VACUUM_PERMEABILITY,
                conductivity: self.dc_conductivity(),
            };
        }

        let epsilon_rel = self.epsilon_rel(omega);
        let epsilon = epsilon_rel.re * VACUUM_PERMITTIVITY;
        let sigma = -omega * epsilon_rel.im * VACUUM_PERMITTIVITY;

        MaterialProperties {
            permittivity: epsilon,
            permeability: VACUUM_PERMEABILITY,
            conductivity: sigma,
        }
    }
}

impl MaterialResponseProvider for MaterialProperties {
    fn response(&self, omega: Scalar) -> MaterialResponse {
        self.response(omega)
    }
}

impl MaterialResponseProvider for DrudeModel {
    fn response(&self, omega: Scalar) -> MaterialResponse {
        if omega.abs() < Scalar::EPSILON {
            let sigma = self.dc_conductivity();
            let imag = if sigma == 0.0 {
                0.0
            } else {
                -sigma.signum() * Scalar::INFINITY
            };
            return MaterialResponse {
                epsilon: Complex::new(self.dc_permittivity(), imag),
                mu: Complex::new(VACUUM_PERMEABILITY, 0.0),
                sigma,
            };
        }
        let epsilon = self.epsilon_rel(omega) * Complex::new(VACUUM_PERMITTIVITY, 0.0);
        // e^{+jωt}: ε = ε' - jσ/ω, so the conduction reported beside ε is σ = -ω Im(ε).
        let sigma = -omega * epsilon.im;
        MaterialResponse {
            epsilon,
            mu: Complex::new(VACUUM_PERMEABILITY, 0.0),
            sigma,
        }
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn vacuum_impedance_matches_reference() {
        let z0 = MaterialProperties::vacuum().intrinsic_impedance();
        // Z₀ = √(μ₀/ε₀) using CODATA 2022 values = 376.730313412 Ω
        assert_relative_eq!(z0.value(), 376.730_313_412, epsilon = 1.0e-9);
        let printed = format!("{z0}");
        assert!(
            printed.ends_with('Ω'),
            "expected impedance string to include ohm symbol, got {printed}"
        );
    }

    #[test]
    fn dc_response_of_lossless_material_is_finite() {
        let response = MaterialProperties::vacuum().response(0.0);
        assert_relative_eq!(response.epsilon.re, crate::constants::VACUUM_PERMITTIVITY);
        assert_relative_eq!(response.epsilon.im, 0.0);
    }

    #[test]
    fn dc_response_of_lossy_material_is_not_nan() {
        let material = MaterialProperties {
            permittivity: crate::constants::VACUUM_PERMITTIVITY,
            permeability: crate::constants::VACUUM_PERMEABILITY,
            conductivity: 1.0,
        };
        let response = material.response(0.0);
        assert!(!response.epsilon.re.is_nan());
        assert!(!response.epsilon.im.is_nan());
    }

    #[test]
    fn drude_conductivity_is_positive_and_matches_dc_limit() {
        let model = DrudeModel {
            plasma_frequency: 1.0e16,
            collision_frequency: 1.0e14,
            epsilon_infinity: 1.0,
        };
        let expected = crate::constants::VACUUM_PERMITTIVITY * 1.0e16 * 1.0e16 / 1.0e14;
        let dc = model.properties(0.0);
        assert_relative_eq!(dc.conductivity, expected, max_relative = 1.0e-12);
        let near = model.properties(1.0e10);
        assert!(near.conductivity > 0.0);
        assert_relative_eq!(near.conductivity, expected, max_relative = 1.0e-3);
        let response = model.response(1.0e14);
        assert!(response.epsilon.im < 0.0);
    }

    #[test]
    fn drude_ac_response_sigma_matches_conductivity() {
        let model = DrudeModel {
            plasma_frequency: 1.0e16,
            collision_frequency: 1.0e14,
            epsilon_infinity: 1.0,
        };
        let omega = 1.0e12;
        let props = model.properties(omega);
        let response = model.response(omega);
        // Independent e^{+jωt} extraction: σ = -ω Im(ε). At 1e12 rad/s this is 8.853302488551145e6 S/m.
        let expected = -omega * response.epsilon.im;
        assert!(response.sigma > 0.0);
        assert_relative_eq!(response.sigma, expected, max_relative = 1.0e-12);
        assert_relative_eq!(response.sigma, props.conductivity, max_relative = 1.0e-12);
        assert_relative_eq!(
            response.sigma,
            8.853_302_488_551_145e6,
            max_relative = 1.0e-12
        );
    }
}
