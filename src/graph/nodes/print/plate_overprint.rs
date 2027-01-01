//! `PlateOverprint`: one object's plates printed over the plates below it.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::plates::{Plate, PlatesValue};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// What an ink the object names, but holds none of, does to the plate below.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ZeroInk {
    /// It clears it (PDF's overprint mode 0).
    Clears,
    /// It leaves it (PDF's nonzero overprint mode, 1).
    Leaves,
}

/// How an object's plates meet those below it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum PlateMeeting {
    /// Every plate becomes the object's: what is below is knocked out.
    Knockout,
    /// Only the plates named in `inks` (`C`, `M`, `Y`, `K` or a spot's name)
    /// take the object's ink; the others keep what is below, so both print.
    Overprint {
        /// Names of the object's plates that print.
        inks: Vec<String>,
        /// What a named ink with no coverage does.
        zero: ZeroInk,
    },
}

/// The plates `over` (an object, separated on the whole canvas) printed over
/// the plates `under` as `meeting` states, where the `mask` plane covers;
/// everywhere without one. Per plate, with `c` the coverage:
///
/// ```text
/// out = under + c · (over − under)      where the object's ink applies
/// out = under                           elsewhere
/// ```
///
/// rounded once to the plate's 8 bits. The output holds `under`'s plates, then
/// those only `over` has; a plate one side lacks is no ink there. Refused by
/// `inputs` when the rectangles differ, and by `meeting` when a named ink is no
/// plate of `over`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlateOverprint {
    /// Which plates of the object print.
    pub meeting: PlateMeeting,
}

impl PlateOverprint {
    fn meet(&self, under: &PlatesValue, over: &PlatesValue, mask: Option<&[f32]>) -> Vec<Plate> {
        let extra = over
            .plates
            .iter()
            .filter(|p| !under.plates.iter().any(|u| u.ink.name() == p.ink.name()));
        let find =
            |of: &PlatesValue, name: &str| of.plates.iter().position(|p| p.ink.name() == name);
        under
            .plates
            .iter()
            .chain(extra)
            .map(|plate| {
                let name = plate.ink.name();
                let below = find(under, name).map(|i| &under.plates[i].samples);
                let own = find(over, name).map(|i| &over.plates[i].samples);
                let (prints, zero) = match &self.meeting {
                    PlateMeeting::Knockout => (true, ZeroInk::Clears),
                    PlateMeeting::Overprint { inks, zero } => {
                        (inks.iter().any(|i| i == name), *zero)
                    }
                };
                let samples = (0..under.rect.pixels()).map(|i| {
                    let u = below.map_or(0, |s| s[i]);
                    let o = own.map_or(0, |s| s[i]);
                    if !prints || (o == 0 && zero == ZeroInk::Leaves) {
                        return u;
                    }
                    let c = mask.map_or(1.0, |m| m[i].clamp(0.0, 1.0));
                    (f32::from(u) + c * (f32::from(o) - f32::from(u))).round() as u8
                });
                Plate {
                    ink: plate.ink.clone(),
                    samples: samples.collect(),
                }
            })
            .collect()
    }
}

impl Op for PlateOverprint {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("under", ValueType::Plates, Arity::Required),
            PortSpec::new("over", ValueType::Plates, Arity::Required),
            PortSpec::new("mask", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Plates
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(under), Some(over)) = (inputs.plates(0), inputs.plates(1)) else {
            return Err(PixlError::invariant(&cx.field, "no plates"));
        };
        let mask = inputs.plane(2);
        if over.rect != under.rect || mask.is_some_and(|m| m.rect != under.rect) {
            return Err(PixlError::invalid(
                "inputs",
                format!(
                    "the plates below cover {:?}: the object's plates and its mask must cover the same",
                    under.rect
                ),
            ));
        }
        if let PlateMeeting::Overprint { inks, .. } = &self.meeting {
            let missing = |i: &&String| !over.plates.iter().any(|p| p.ink.name() == i.as_str());
            if let Some(name) = inks.iter().find(missing) {
                return Err(PixlError::invalid(
                    "meeting",
                    format!("the object has no plate {name:?}"),
                ));
            }
        }
        cx.cancel.check(&cx.field)?;
        Ok(Value::Plates(Arc::new(PlatesValue {
            rect: under.rect,
            plates: self.meet(under, over, mask.map(|m| m.data.as_slice())),
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::super::plates::{PlateInk, ProcessInk};
    use super::*;

    fn plates(cyan: [u8; 2], magenta: [u8; 2]) -> PlatesValue {
        let plate = |ink, s: [u8; 2]| Plate {
            ink: PlateInk::Process(ink),
            samples: s.to_vec(),
        };
        PlatesValue {
            rect: Rect::new(0, 0, 2, 1),
            plates: vec![
                plate(ProcessInk::Cyan, cyan),
                plate(ProcessInk::Magenta, magenta),
            ],
        }
    }

    /// Magenta over cyan: knocked out it stands alone, overprinted with a zero
    /// that leaves both are there, and half covered it is half way.
    #[test]
    fn an_object_knocks_out_or_overprints() {
        let (under, over) = (plates([200, 200], [0, 0]), plates([0, 0], [100, 100]));
        let of = |meeting, mask: Option<&[f32]>| {
            let out = PlateOverprint { meeting }.meet(&under, &over, mask);
            [out[0].samples.clone(), out[1].samples.clone()]
        };
        assert_eq!(
            of(PlateMeeting::Knockout, None),
            [vec![0, 0], vec![100, 100]]
        );
        let both = |zero| PlateMeeting::Overprint {
            inks: vec!["C".into(), "M".into()],
            zero,
        };
        assert_eq!(
            of(both(ZeroInk::Leaves), Some(&[1.0, 0.5])),
            [vec![200, 200], vec![100, 50]]
        );
        assert_eq!(
            of(both(ZeroInk::Clears), Some(&[1.0, 0.5])),
            [vec![0, 100], vec![100, 50]]
        );
    }
}
