//! A comp's cameras as one `Camera` node and its pose: the camera of the
//! options, then each cut's from its time on.
//!
//! Every number of the node is a formula of a camera's own numbers, written as
//! an expression. Where all the cameras give one formula of constants it is
//! stated as the number; else the leaf is driven by
//! `time < t₁ ? (first) : time < t₂ ? (second) : (last)`.

use super::{LowerBuilder, curve_from_track, leaf};
use crate::comp::{Camera, CameraCut};
use crate::error::PixlError;
use crate::graph::curve::{Curve, ParamCurve};
use crate::graph::nodes::{
    constant::Constant, scene::camera::Camera as CameraNode, transform3::Transform3,
};
use crate::graph::value::{DepthOfField, FarPlane, FieldOfView, Projection};
use crate::graph::{NodeKind, Rect, Uid};
use crate::video::Track;

/// The most cameras one comp is switched between.
const MAX_CAMERAS: usize = 16;

/// A camera's numbers, in this order wherever they are listed.
const NAMES: [&str; 9] = [
    "focal", "px", "py", "pz", "rx", "ry", "rz", "aperture", "focus",
];

/// One number of the camera's pose or of the camera itself.
struct Leaf {
    path: &'static str,
    /// Its value for one camera's numbers on a `w × h` canvas.
    value: fn([f64; 9], f64, f64) -> f64,
    /// The same formula over one camera's terms.
    expr: fn(&[String; 9], f64, f64) -> String,
}

/// Canvas frame → world: `(x, y, z) → (x, −y, −z)`, so a turn about Y or Z is
/// the other way round.
const POSE: [Leaf; 6] = [
    Leaf {
        path: "/translate/0",
        value: |n, w, _| w / 2.0 + n[1],
        expr: |t, w, _| format!("{} + {}", w / 2.0, t[1]),
    },
    Leaf {
        path: "/translate/1",
        value: |n, _, h| -(h / 2.0 + n[2]),
        expr: |t, _, h| format!("-({} + {})", h / 2.0, t[2]),
    },
    Leaf {
        path: "/translate/2",
        value: |n, _, _| -(n[3] - n[0]),
        expr: |t, _, _| format!("-({} - {})", t[3], t[0]),
    },
    Leaf {
        path: "/rotate/0",
        value: |n, _, _| n[4],
        expr: |t, _, _| t[4].clone(),
    },
    Leaf {
        path: "/rotate/1",
        value: |n, _, _| -n[5],
        expr: |t, _, _| format!("-{}", t[5]),
    },
    Leaf {
        path: "/rotate/2",
        value: |n, _, _| -n[6],
        expr: |t, _, _| format!("-{}", t[6]),
    },
];

const VIEW: [Leaf; 2] = [
    Leaf {
        path: "/projection/Perspective/field_of_view/VerticalDegrees/degrees",
        value: |n, _, h| 2.0 * (h / (2.0 * n[0])).atan().to_degrees(),
        expr: |t, _, h| format!("2 * atan({h} / (2 * {})) * 180 / pi", t[0]),
    },
    Leaf {
        path: "/projection/Perspective/near",
        value: |n, _, _| n[0] / 1000.0,
        expr: |t, _, _| format!("{} / 1000", t[0]),
    },
];

const LENS: [Leaf; 2] = [
    Leaf {
        path: "/depth_of_field/ThinLens/aperture_diameter",
        value: |n, _, _| n[7],
        expr: |t, _, _| t[7].clone(),
    },
    Leaf {
        path: "/depth_of_field/ThinLens/focus_distance",
        value: |n, _, _| n[8],
        expr: |t, _, _| t[8].clone(),
    },
];

/// A camera's numbers at rest; the lens's are 0 where it has none (their
/// leaves are then not made).
fn at_rest(c: &Camera) -> [f64; 9] {
    let p = c.position.map(f64::from);
    let r = c.rotation_degrees.unwrap_or([0.0; 3]).map(f64::from);
    let (aperture, focus) = match c.depth_of_field {
        Some(DepthOfField::ThinLens {
            aperture_diameter,
            focus_distance,
            ..
        }) => (aperture_diameter, focus_distance),
        Some(DepthOfField::Off) | None => (0.0, 0.0),
    };
    let focal = f64::from(c.focal_px);
    [focal, p[0], p[1], p[2], r[0], r[1], r[2], aperture, focus]
}

/// The curve of each of a camera's numbers that moves.
fn moving(c: &Camera, field: &str) -> Result<[Option<Curve>; 9], PixlError> {
    let mut out: [Option<Curve>; 9] = std::array::from_fn(|_| None);
    let Some(a) = &c.animation else {
        return Ok(out);
    };
    let one = |t: &Track<f32>, name: &str| {
        curve_from_track(t, |v: &f32| f64::from(*v), &format!("{field}.{name}"))
    };
    out[0] = a
        .focal_px
        .as_ref()
        .map(|t| one(t, "focal_px"))
        .transpose()?;
    for k in 0..3 {
        let part = |t: &Track<[f32; 3]>, name: &str| {
            curve_from_track(
                t,
                |v: &[f32; 3]| f64::from(v[k]),
                &format!("{field}.{name}"),
            )
        };
        out[1 + k] = a
            .position
            .as_ref()
            .map(|t| part(t, "position"))
            .transpose()?;
        out[4 + k] = a
            .rotation_degrees
            .as_ref()
            .map(|t| part(t, "rotation_degrees"))
            .transpose()?;
    }
    out[7] = a
        .aperture_diameter
        .as_ref()
        .map(|t| one(t, "aperture_diameter"))
        .transpose()?;
    out[8] = a
        .focus_distance
        .as_ref()
        .map(|t| one(t, "focus_distance"))
        .transpose()?;
    Ok(out)
}

/// The `Camera` node that looks for `first` until the first of `cuts`, then
/// for each cut's camera from its time, filling `canvas`: near at a
/// thousandth of the focal length, no far plane.
pub(super) fn camera_nodes(
    b: &mut LowerBuilder,
    first: &Camera,
    cuts: &[CameraCut],
    canvas: (u32, u32),
) -> Result<Uid, PixlError> {
    if cuts.len() >= MAX_CAMERAS {
        return Err(PixlError::invalid(
            "options.cuts",
            format!("at most {} cuts", MAX_CAMERAS - 1),
        ));
    }
    for (i, cut) in cuts.iter().enumerate() {
        let f = format!("options.cuts[{i}]");
        cut.at.validate(&format!("{f}.at"))?;
        if i > 0 && cut.at <= cuts[i - 1].at {
            return Err(PixlError::invalid(
                &format!("{f}.at"),
                "cut times must be strictly increasing",
            ));
        }
    }
    let (w, h) = (f64::from(canvas.0), f64::from(canvas.1));
    let cameras: Vec<(String, &Camera)> = std::iter::once(("options.camera".to_string(), first))
        .chain(
            cuts.iter()
                .enumerate()
                .map(|(i, c)| (format!("options.cuts[{i}].camera"), &c.camera)),
        )
        .collect();
    // What cannot move between two values: whether there is a lens, and how
    // many views it averages.
    let lens = |c: &Camera| match c.depth_of_field {
        Some(DepthOfField::ThinLens { samples, .. }) => Some(samples),
        Some(DepthOfField::Off) | None => None,
    };
    let mut terms: Vec<[String; 9]> = Vec::with_capacity(cameras.len());
    let mut inputs = Vec::new();
    for (k, (field, camera)) in cameras.iter().enumerate() {
        camera.check(field)?;
        if lens(camera) != lens(first) {
            return Err(PixlError::invalid(
                &format!("{field}.depth_of_field"),
                "every camera of a comp has a lens of the same samples, or none has one",
            ));
        }
        let rest = at_rest(camera);
        let mut curves = moving(camera, &format!("{field}.animation"))?;
        terms.push(std::array::from_fn(|n| match curves[n].take() {
            None => format!("({})", rest[n]),
            Some(curve) => {
                let name = format!("c{k}_{}", NAMES[n]);
                let node = b.add(
                    &format!("camera/{k}/{}", NAMES[n]),
                    NodeKind::Constant(Constant { value: rest[n] }),
                    &[],
                    vec![leaf("/value", curve)],
                );
                inputs.push((name.clone(), node));
                name
            }
        }));
    }
    let rest = at_rest(first);
    let curves = |leaves: &[Leaf]| -> Vec<ParamCurve> {
        leaves
            .iter()
            .filter_map(|l| {
                let of: Vec<String> = terms.iter().map(|t| (l.expr)(t, w, h)).collect();
                let still = of.iter().all(|e| *e == of[0])
                    && !inputs.iter().any(|(name, _)| of[0].contains(name.as_str()));
                if still {
                    return None;
                }
                let mut source = String::new();
                for (cut, e) in cuts.iter().zip(&of) {
                    source += &format!("time < {} ? ({e}) : ", cut.at.to_f64());
                }
                source += &format!("({})", of[cuts.len()]);
                Some(leaf(
                    l.path,
                    Curve::Expr {
                        source,
                        seed: 0,
                        inputs: inputs.clone(),
                    },
                ))
            })
            .collect()
    };
    let [x, y, z, rx, ry, rz] = std::array::from_fn(|i| (POSE[i].value)(rest, w, h));
    let pose = b.add(
        "camera/pose",
        NodeKind::Transform3(Transform3 {
            translate: [x, y, z],
            rotate: [rx, ry, rz],
            scale: [1.0; 3],
            anchor: [0.0; 3],
        }),
        &[],
        curves(&POSE),
    );
    let mut driven = curves(&VIEW);
    let depth_of_field = first.depth_of_field.unwrap_or(DepthOfField::Off);
    if lens(first).is_some() {
        driven.extend(curves(&LENS));
    }
    let [degrees, near] = std::array::from_fn(|i| (VIEW[i].value)(rest, w, h));
    Ok(b.add(
        "camera",
        NodeKind::Camera(CameraNode {
            projection: Projection::Perspective {
                field_of_view: FieldOfView::VerticalDegrees { degrees },
                near,
                far: FarPlane::Infinite,
            },
            depth_of_field,
            frame: Rect::new(0, 0, canvas.0, canvas.1),
        }),
        &[("transform", pose)],
        driven,
    ))
}
