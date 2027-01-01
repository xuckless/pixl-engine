//! `Transform3`: translate, rotate, scale about an anchor, in 3D, under an
//! optional parent → a 4×4 Transform value (column-major). A 2D layer is
//! the `z = 0` case. Also the 4×4 and 3×3 maths the warps share.

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// The 4×4 identity: nothing moved.
pub const IDENTITY: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// `a · b` (column-major 4×4: `b` applies first).
pub fn mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut m = [0f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            m[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
        }
    }
    m
}

/// The inverse of a row-major 3×3, `None` when singular.
pub fn inv3(m: &[f64; 9]) -> Option<[f64; 9]> {
    let c = [
        m[4] * m[8] - m[5] * m[7],
        m[5] * m[6] - m[3] * m[8],
        m[3] * m[7] - m[4] * m[6],
    ];
    let det = m[0] * c[0] + m[1] * c[1] + m[2] * c[2];
    if det.abs() < 1e-300 || !det.is_finite() {
        return None;
    }
    let d = 1.0 / det;
    Some([
        c[0] * d,
        (m[2] * m[7] - m[1] * m[8]) * d,
        (m[1] * m[5] - m[2] * m[4]) * d,
        c[1] * d,
        (m[0] * m[8] - m[2] * m[6]) * d,
        (m[2] * m[3] - m[0] * m[5]) * d,
        c[2] * d,
        (m[1] * m[6] - m[0] * m[7]) * d,
        (m[0] * m[4] - m[1] * m[3]) * d,
    ])
}

/// The inverse of an affine 4×4 (last row `0 0 0 1`), `None` when its
/// linear part is singular.
pub fn inv_affine(m: &[f64; 16]) -> Option<[f64; 16]> {
    let l = inv3(&[m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]])?;
    let t = [m[12], m[13], m[14]];
    let mut o = IDENTITY;
    for r in 0..3 {
        for c in 0..3 {
            o[c * 4 + r] = l[r * 3 + c];
        }
        o[12 + r] = -(0..3).map(|k| l[r * 3 + k] * t[k]).sum::<f64>();
    }
    Some(o)
}

/// Translate, rotate and scale about an anchor, in 3D, under an optional parent: what `Place` moves a picture by.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Transform3 {
    /// `[x, y, z]` movement in the parent's units (canvas pixels for a layer).
    pub translate: [f64; 3],
    /// Degrees about X, then Y, then Z.
    pub rotate: [f64; 3],
    /// `[x, y, z]` factors about the anchor; 1 keeps the size, negative mirrors.
    pub scale: [f64; 3],
    /// The local point that rotation and scale hold still.
    pub anchor: [f64; 3],
}

impl Transform3 {
    /// `T(translate) · Rz · Ry · Rx · S(scale) · T(−anchor)`.
    pub(crate) fn local(&self) -> [f64; 16] {
        let at = |t: [f64; 3]| {
            let mut m = IDENTITY;
            m[12..15].copy_from_slice(&t);
            m
        };
        let rot = |axis: usize, deg: f64| {
            let (s, c) = deg.to_radians().sin_cos();
            let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut m = IDENTITY;
            m[i * 4 + i] = c;
            m[j * 4 + j] = c;
            m[i * 4 + j] = s;
            m[j * 4 + i] = -s;
            m
        };
        let mut s = IDENTITY;
        for k in 0..3 {
            s[k * 4 + k] = self.scale[k];
        }
        let a = self.anchor;
        [
            rot(2, self.rotate[2]),
            rot(1, self.rotate[1]),
            rot(0, self.rotate[0]),
            s,
            at([-a[0], -a[1], -a[2]]),
        ]
        .iter()
        .fold(at(self.translate), |m, n| mul(&m, n))
    }
}

impl Op for Transform3 {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new(
            "parent",
            ValueType::Transform,
            Arity::Optional,
        )]
    }

    fn output(&self) -> ValueType {
        ValueType::Transform
    }

    fn validate(&self) -> Result<(), PixlError> {
        let all = [
            ("translate", self.translate),
            ("rotate", self.rotate),
            ("scale", self.scale),
            ("anchor", self.anchor),
        ];
        for (name, v) in all {
            if let Some(i) = v.iter().position(|x| !x.is_finite()) {
                return Err(PixlError::invalid(
                    &format!("{name}[{i}]"),
                    "must be finite",
                ));
            }
        }
        Ok(())
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.local() == IDENTITY).then_some(0)
    }

    fn eval(&self, _cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let local = self.local();
        Ok(Value::Transform(match inputs.transform(0) {
            Some(parent) => mul(&parent, &local),
            None => local,
        }))
    }
}
