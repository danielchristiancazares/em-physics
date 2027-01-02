//! Minimal SPICE netlist importer for linear elements (R, C, L, V, I).
//!
//! Supports a practical subset sufficient for AC stamping.

use std::collections::HashMap;

use num_complex::Complex;

use crate::math::Scalar;

use super::stamp::{AcContext, MnaBuilder, Node};

/// A linear element with named terminals.
#[derive(Debug, Clone)]
pub enum Element {
    /// Resistor.
    R {
        /// First node name.
        n1: String,
        /// Second node name.
        n2: String,
        /// Resistance in ohms.
        value: Scalar,
    },
    /// Capacitor.
    C {
        /// First node name.
        n1: String,
        /// Second node name.
        n2: String,
        /// Capacitance in farads.
        value: Scalar,
    },
    /// Inductor.
    L {
        /// First node name.
        n1: String,
        /// Second node name.
        n2: String,
        /// Inductance in henries.
        value: Scalar,
    },
    /// Independent voltage source.
    V {
        /// First node name.
        n1: String,
        /// Second node name.
        n2: String,
        /// Constant source value in SI units.
        dc: Option<Scalar>,
        /// AC phasor in SI units.
        ac: Option<Complex<Scalar>>,
    },
    /// Independent current source from n1 to n2.
    I {
        /// First node name.
        n1: String,
        /// Second node name.
        n2: String,
        /// Constant source value in SI units.
        dc: Option<Scalar>,
        /// AC phasor in SI units.
        ac: Option<Complex<Scalar>>,
    },
}

/// Linear SPICE circuit. Nodes are numbered in order of first appearance.
#[derive(Debug, Clone)]
pub struct SpiceCircuit {
    /// Components and sources in input order.
    pub elements: Vec<Element>,
}

impl SpiceCircuit {
    /// Parses R, C, L, V and I cards without a title line. Source syntax accepts
    /// a bare DC value, `DC value` and `AC magnitude [phase_degrees]`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut elements = Vec::new();
        for (line_number, line) in text.lines().enumerate() {
            let mut tokens = line
                .split(';')
                .next()
                .unwrap_or_default()
                .split_whitespace();
            let Some(name) = tokens.next() else { continue };
            if name.starts_with('*') {
                continue;
            }
            if name.eq_ignore_ascii_case(".end") {
                break;
            }
            let parse_card = || -> Result<Element, String> {
                let mut fields = tokens;
                let n1 = fields.next().ok_or("missing first node")?.to_string();
                let n2 = fields.next().ok_or("missing second node")?.to_string();
                let kind = name.as_bytes()[0].to_ascii_uppercase();
                match kind {
                    b'R' | b'C' | b'L' => {
                        let value = parse_scalar(fields.next().ok_or("missing value")?)?;
                        if fields.next().is_some() {
                            return Err("unexpected component parameter".into());
                        }
                        if value < 0.0 {
                            return Err("passive value must be non-negative".into());
                        }
                        match kind {
                            b'R' => Ok(Element::R { n1, n2, value }),
                            b'C' => Ok(Element::C { n1, n2, value }),
                            _ => Ok(Element::L { n1, n2, value }),
                        }
                    }
                    b'V' | b'I' => {
                        let mut fields = fields.peekable();
                        let mut dc = None;
                        let mut ac = None;
                        while let Some(token) = fields.next() {
                            match token.to_ascii_uppercase().as_str() {
                                "DC" if dc.is_none() => {
                                    dc = Some(parse_scalar(
                                        fields.next().ok_or("missing DC value")?,
                                    )?)
                                }
                                "AC" if ac.is_none() => {
                                    let mag =
                                        parse_scalar(fields.next().ok_or("missing AC magnitude")?)?;
                                    let phase = fields
                                        .next_if(|v| !v.eq_ignore_ascii_case("DC"))
                                        .map(parse_scalar)
                                        .transpose()?
                                        .unwrap_or(0.0);
                                    ac = Some(Complex::from_polar(mag, phase.to_radians()));
                                }
                                _ if dc.is_none() && ac.is_none() => {
                                    dc = Some(parse_scalar(token)?)
                                }
                                _ => return Err(format!("unexpected source parameter {token}")),
                            }
                        }
                        if dc.is_none() && ac.is_none() {
                            return Err("missing source value".into());
                        }
                        if kind == b'V' {
                            Ok(Element::V { n1, n2, dc, ac })
                        } else {
                            Ok(Element::I { n1, n2, dc, ac })
                        }
                    }
                    _ => Err(format!("unsupported card {name}")),
                }
            };
            elements.push(
                parse_card().map_err(|err| format!("line {} ({name}): {err}", line_number + 1))?,
            );
        }
        Ok(Self { elements })
    }

    /// Counts distinct nodes excluding 0 and GND for use with `MnaBuilder::new`.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.elements
            .iter()
            .flat_map(|e| match e {
                Element::R { n1, n2, .. }
                | Element::C { n1, n2, .. }
                | Element::L { n1, n2, .. }
                | Element::V { n1, n2, .. }
                | Element::I { n1, n2, .. } => [n1, n2],
            })
            .map(|n| n.to_ascii_lowercase())
            .filter(|n| n != "0" && n != "gnd")
            .collect::<std::collections::HashSet<_>>()
            .len()
    }

    /// Stamps the circuit for AC analysis at the given angular frequency.
    pub fn stamp_ac(&self, ctx: AcContext, mna: &mut MnaBuilder) {
        // Map SPICE node names to node indices
        let mut node_map: HashMap<String, Node> = HashMap::new();
        let mut get_node = |name: &str| -> Node {
            if name == "0" || name.eq_ignore_ascii_case("gnd") {
                return None;
            }
            let name = name.to_ascii_lowercase();
            if let Some(n) = node_map.get(&name) {
                return *n;
            }
            let idx = Some(node_map.len());
            node_map.insert(name, idx);
            idx
        };

        for e in &self.elements {
            match e {
                Element::R { n1, n2, value } => {
                    mna.stamp_resistor(get_node(n1), get_node(n2), *value);
                }
                Element::C { n1, n2, value } => {
                    mna.stamp_capacitor(get_node(n1), get_node(n2), *value, ctx);
                }
                Element::L { n1, n2, value } => {
                    mna.stamp_inductor(get_node(n1), get_node(n2), *value, ctx);
                }
                Element::V { n1, n2, dc: _, ac } => {
                    let val = ac.unwrap_or(Complex::new(0.0, 0.0));
                    mna.stamp_voltage_source(get_node(n1), get_node(n2), val);
                }
                Element::I { n1, n2, dc: _, ac } => {
                    let val = ac.unwrap_or(Complex::new(0.0, 0.0));
                    mna.stamp_current_source(get_node(n1), get_node(n2), -val);
                }
            }
        }
    }
}

fn parse_scalar(tok: &str) -> Result<Scalar, String> {
    let token = tok.to_ascii_lowercase();
    let (base, multiplier) = ["meg", "t", "g", "k", "m", "u", "n", "p", "f"]
        .into_iter()
        .zip([1e6, 1e12, 1e9, 1e3, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15])
        .find_map(|(suffix, mult)| token.strip_suffix(suffix).map(|base| (base, mult)))
        .unwrap_or((&token, 1.0));
    let value = base
        .parse::<Scalar>()
        .map_err(|_| format!("invalid number {tok}"))?
        * multiplier;
    if !value.is_finite() {
        return Err(format!("nonfinite value {tok}"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_source_draws_current_from_first_terminal() {
        let circuit =
            SpiceCircuit::parse("I1 OUT 0 2m AC 1u\nR1 out GND 1Meg ; load\n.end").unwrap();
        assert_eq!(circuit.node_count(), 1);
        let mut mna = MnaBuilder::new(circuit.node_count());
        circuit.stamp_ac(AcContext { omega: 1e3 }, &mut mna);
        // V = -IR with the current flowing from OUT to ground.
        approx::assert_relative_eq!(mna.solve().unwrap()[0].re, -1.0);
    }

    #[test]
    fn rejects_incomplete_and_unsupported_cards() {
        for card in [
            "V1 n 0 AC",
            "R1 a b NaN",
            "D1 a b diode",
            "I1 a b DC 1 AC bad",
            "R1 a 0 -10",
            "C1 a 0 -1n",
            "L1 a 0 -1u",
        ] {
            assert!(SpiceCircuit::parse(card).is_err());
        }
    }
}
