//! The built-in meshes, centred on the origin, counter-clockwise from the
//! front, unit normals, glTF's texture coordinates (`(0, 0)` top-left).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::value::MeshGeometry;

/// A built-in shape with its tessellation stated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Primitive {
    /// In the XY plane facing +Z, `width × height`.
    Plane {
        /// Along X, in scene units, above 0.
        width: f64,
        /// Along Y, in scene units, above 0.
        height: f64,
    },
    /// An axis-aligned box of `size` (x, y, z), each face its own four
    /// vertices (flat normals).
    Box {
        /// Edge lengths along x, y and z, in scene units, each above 0.
        size: [f64; 3],
    },
    /// A UV sphere: `segments` around Y (at least 3), `rings` from pole to
    /// pole (at least 2).
    Sphere {
        /// In scene units, above 0.
        radius: f64,
        /// Steps around the Y axis, `3..=4096`.
        segments: u32,
        /// Steps from pole to pole, `2..=4096`.
        rings: u32,
    },
    /// Along Y, `height` tall, capped: `segments` around (at least 3).
    Cylinder {
        /// In scene units, above 0.
        radius: f64,
        /// Length along Y, in scene units, above 0.
        height: f64,
        /// Steps around the axis, `3..=4096`.
        segments: u32,
    },
}

/// The most vertices a built-in shape may make.
const MAX_SEGMENTS: u32 = 4096;

#[derive(Default)]
struct Build {
    g: Vec<([f32; 3], [f32; 3], [f32; 2])>,
    indices: Vec<u32>,
}

impl Build {
    fn vertex(&mut self, p: [f64; 3], n: [f64; 3], uv: [f64; 2]) -> u32 {
        self.g.push((
            p.map(|v| v as f32),
            n.map(|v| v as f32),
            uv.map(|v| v as f32),
        ));
        (self.g.len() - 1) as u32
    }

    /// A quad `a b c d` counter-clockwise from its front.
    fn quad(&mut self, [a, b, c, d]: [u32; 4]) {
        self.indices.extend_from_slice(&[a, b, c, a, c, d]);
    }

    fn finish(self) -> MeshGeometry {
        MeshGeometry {
            positions: self.g.iter().map(|v| v.0).collect(),
            normals: self.g.iter().map(|v| v.1).collect(),
            uvs: self.g.iter().map(|v| v.2).collect(),
            second_uvs: Vec::new(),
            indices: self.indices,
            skin: Vec::new(),
            targets: Vec::new(),
        }
    }
}

fn positive(v: f64, field: &str) -> Result<(), PixlError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(PixlError::invalid(field, "must be finite and above 0"))
    }
}

fn segments(v: u32, least: u32, field: &str) -> Result<(), PixlError> {
    if (least..=MAX_SEGMENTS).contains(&v) {
        Ok(())
    } else {
        Err(PixlError::invalid(
            field,
            format!("must be in {least}..={MAX_SEGMENTS}"),
        ))
    }
}

impl Primitive {
    /// Refuse the numbers, by field under `field`.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        let f = |leaf: &str| format!("{field}.{leaf}");
        match *self {
            Primitive::Plane { width, height } => {
                positive(width, &f("width"))?;
                positive(height, &f("height"))
            }
            Primitive::Box { size } => {
                for (i, s) in size.iter().enumerate() {
                    positive(*s, &f(&format!("size[{i}]")))?;
                }
                Ok(())
            }
            Primitive::Sphere {
                radius,
                segments: s,
                rings,
            } => {
                positive(radius, &f("radius"))?;
                segments(s, 3, &f("segments"))?;
                segments(rings, 2, &f("rings"))
            }
            Primitive::Cylinder {
                radius,
                height,
                segments: s,
            } => {
                positive(radius, &f("radius"))?;
                positive(height, &f("height"))?;
                segments(s, 3, &f("segments"))
            }
        }
    }

    pub(crate) fn mesh(&self) -> MeshGeometry {
        let mut b = Build::default();
        match *self {
            Primitive::Plane { width, height } => {
                let (x, y) = (width / 2.0, height / 2.0);
                let n = [0.0, 0.0, 1.0];
                let v = [
                    b.vertex([-x, -y, 0.0], n, [0.0, 1.0]),
                    b.vertex([x, -y, 0.0], n, [1.0, 1.0]),
                    b.vertex([x, y, 0.0], n, [1.0, 0.0]),
                    b.vertex([-x, y, 0.0], n, [0.0, 0.0]),
                ];
                b.quad(v);
            }
            Primitive::Box { size } => {
                let h = size.map(|s| s / 2.0);
                // Each face: its normal axis and sign, and the two in-plane
                // axes (u right, v up) seen from outside.
                for (axis, sign) in [
                    (0, 1.0),
                    (0, -1.0),
                    (1, 1.0),
                    (1, -1.0),
                    (2, 1.0),
                    (2, -1.0),
                ] {
                    let (u_axis, v_axis) = match axis {
                        0 => (2, 1),
                        1 => (0, 2),
                        _ => (0, 1),
                    };
                    // Right-handed: u × v must point along the normal.
                    let flip = match axis {
                        0 | 1 => -sign,
                        _ => sign,
                    };
                    let mut n = [0.0; 3];
                    n[axis] = sign;
                    let corner = |su: f64, sv: f64| {
                        let mut p = [0.0; 3];
                        p[axis] = sign * h[axis];
                        p[u_axis] = su * flip * h[u_axis];
                        p[v_axis] = sv * h[v_axis];
                        p
                    };
                    let v = [
                        b.vertex(corner(-1.0, -1.0), n, [0.0, 1.0]),
                        b.vertex(corner(1.0, -1.0), n, [1.0, 1.0]),
                        b.vertex(corner(1.0, 1.0), n, [1.0, 0.0]),
                        b.vertex(corner(-1.0, 1.0), n, [0.0, 0.0]),
                    ];
                    b.quad(v);
                }
            }
            Primitive::Sphere {
                radius,
                segments,
                rings,
            } => {
                let row = segments + 1;
                for r in 0..=rings {
                    let theta = PI * f64::from(r) / f64::from(rings);
                    let (st, ct) = theta.sin_cos();
                    for s in 0..=segments {
                        let phi = 2.0 * PI * f64::from(s) / f64::from(segments);
                        let (sp, cp) = phi.sin_cos();
                        let n = [st * sp, ct, st * cp];
                        b.vertex(
                            n.map(|c| c * radius),
                            n,
                            [
                                f64::from(s) / f64::from(segments),
                                f64::from(r) / f64::from(rings),
                            ],
                        );
                    }
                }
                for r in 0..rings {
                    for s in 0..segments {
                        let a = r * row + s;
                        b.quad([a, a + row, a + row + 1, a + 1]);
                    }
                }
            }
            Primitive::Cylinder {
                radius,
                height,
                segments,
            } => {
                let y = height / 2.0;
                let row = segments + 1;
                for (yy, v) in [(y, 0.0), (-y, 1.0)] {
                    for s in 0..=segments {
                        let phi = 2.0 * PI * f64::from(s) / f64::from(segments);
                        let (sp, cp) = phi.sin_cos();
                        b.vertex(
                            [radius * sp, yy, radius * cp],
                            [sp, 0.0, cp],
                            [f64::from(s) / f64::from(segments), v],
                        );
                    }
                }
                for s in 0..segments {
                    b.quad([s, s + row, s + row + 1, s + 1]);
                }
                for (yy, sign) in [(y, 1.0), (-y, -1.0)] {
                    let n = [0.0, sign, 0.0];
                    let centre = b.vertex([0.0, yy, 0.0], n, [0.5, 0.5]);
                    let first = centre + 1;
                    for s in 0..=segments {
                        let phi = 2.0 * PI * f64::from(s) / f64::from(segments);
                        let (sp, cp) = phi.sin_cos();
                        b.vertex(
                            [radius * sp, yy, radius * cp],
                            n,
                            [0.5 + 0.5 * sp, 0.5 - 0.5 * cp * sign],
                        );
                    }
                    for s in 0..segments {
                        let (p, q) = (first + s, first + s + 1);
                        if sign > 0.0 {
                            b.indices.extend_from_slice(&[centre, p, q]);
                        } else {
                            b.indices.extend_from_slice(&[centre, q, p]);
                        }
                    }
                }
            }
        }
        b.finish()
    }
}

impl MeshGeometry {
    /// Equal per-vertex lengths, indices in range and in threes, every
    /// number finite; refused by `field`.
    pub(crate) fn check(&self, field: &str) -> Result<(), PixlError> {
        let n = self.positions.len();
        if self.normals.len() != n || self.uvs.len() != n {
            return Err(PixlError::invalid(
                field,
                "positions, normals and uvs must have one entry per vertex",
            ));
        }
        if !self.second_uvs.is_empty() && self.second_uvs.len() != n {
            return Err(PixlError::invalid(
                field,
                "second_uvs must have one entry per vertex, or none",
            ));
        }
        if !self.skin.is_empty() && self.skin.len() != n {
            return Err(PixlError::invalid(
                field,
                "skin must have one entry per vertex, or none",
            ));
        }
        if self
            .targets
            .iter()
            .any(|t| t.positions.len() != n || t.normals.len() != n)
        {
            return Err(PixlError::invalid(
                field,
                "a morph target must have one position and normal per vertex",
            ));
        }
        if !self.indices.len().is_multiple_of(3) {
            return Err(PixlError::invalid(field, "indices come in threes"));
        }
        if let Some(i) = self.indices.iter().position(|&i| i as usize >= n) {
            return Err(PixlError::invalid(
                field,
                format!("index {i} names vertex {} of {n}", self.indices[i]),
            ));
        }
        let finite = self.positions.iter().flatten().all(|v| v.is_finite())
            && self.normals.iter().flatten().all(|v| v.is_finite())
            && self.uvs.iter().flatten().all(|v| v.is_finite())
            && self.second_uvs.iter().flatten().all(|v| v.is_finite())
            && self
                .skin
                .iter()
                .all(|s| s.weights.iter().all(|w| w.is_finite()))
            && self.targets.iter().all(|t| {
                t.positions
                    .iter()
                    .chain(&t.normals)
                    .flatten()
                    .all(|v| v.is_finite())
            });
        if !finite {
            return Err(PixlError::invalid(
                field,
                "every position, normal and uv must be finite",
            ));
        }
        Ok(())
    }
}
