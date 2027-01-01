//! `Camera`: a projection, its depth of field and the frame it fills, posed
//! by a Transform → a Camera value (the one camera type: `Place` projects
//! a 2D layer through it, `SceneRender` draws a scene through it). Also the
//! camera's maths: its view, its projection of a point and of a plane.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::transform3::{inv_affine, mul};
use crate::error::PixlError;
use crate::graph::value::{
    CameraValue, DepthOfField, FarPlane, FieldOfView, OrthographicDepth, Projection,
};
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// A camera posed by its `transform` input (camera → world: it looks down
/// its local −Z with +Y up).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Camera {
    /// How view space lands on the frame.
    pub projection: Projection,
    /// Whether, and how, the view is defocused.
    pub depth_of_field: DepthOfField,
    /// The output pixels the view fills (not empty).
    pub frame: Rect,
}

fn positive(v: f64, field: &str) -> Result<(), PixlError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(PixlError::invalid(field, "must be finite and above 0"))
    }
}

impl Camera {
    /// Refuse the payload by field (also what the value is held to).
    pub(crate) fn check(
        projection: &Projection,
        depth_of_field: &DepthOfField,
        frame: Rect,
    ) -> Result<(), PixlError> {
        if frame.is_empty() {
            return Err(PixlError::invalid("frame", "must not be empty"));
        }
        match *projection {
            Projection::Orthographic { height, depth } => {
                positive(height, "projection.height")?;
                match depth {
                    OrthographicDepth::Unclipped => {}
                    OrthographicDepth::Clipped { near, far } => {
                        if !(near.is_finite() && far.is_finite() && near < far) {
                            return Err(PixlError::invalid(
                                "projection.depth",
                                "near and far finite, near below far",
                            ));
                        }
                    }
                }
                match depth_of_field {
                    DepthOfField::Off => {}
                    DepthOfField::ThinLens { .. } => {
                        return Err(PixlError::invalid(
                            "depth_of_field",
                            "an orthographic view has no lens; state Off",
                        ));
                    }
                }
            }
            Projection::Perspective {
                field_of_view,
                near,
                far,
            } => {
                match field_of_view {
                    FieldOfView::VerticalDegrees { degrees } => {
                        if !(degrees.is_finite() && degrees > 0.0 && degrees < 180.0) {
                            return Err(PixlError::invalid(
                                "projection.field_of_view.degrees",
                                "must be above 0 and below 180",
                            ));
                        }
                    }
                    FieldOfView::Lens {
                        focal_length_mm,
                        sensor_height_mm,
                    } => {
                        positive(focal_length_mm, "projection.field_of_view.focal_length_mm")?;
                        positive(
                            sensor_height_mm,
                            "projection.field_of_view.sensor_height_mm",
                        )?;
                    }
                }
                positive(near, "projection.near")?;
                match far {
                    FarPlane::Infinite => {}
                    FarPlane::At { distance } => {
                        if !(distance.is_finite() && distance > near) {
                            return Err(PixlError::invalid(
                                "projection.far.distance",
                                "must be finite and beyond near",
                            ));
                        }
                    }
                }
                match *depth_of_field {
                    DepthOfField::Off => {}
                    DepthOfField::ThinLens {
                        aperture_diameter,
                        focus_distance,
                        samples,
                    } => {
                        positive(aperture_diameter, "depth_of_field.aperture_diameter")?;
                        positive(focus_distance, "depth_of_field.focus_distance")?;
                        if !(1..=256).contains(&samples) {
                            return Err(PixlError::invalid(
                                "depth_of_field.samples",
                                "must be in 1..=256",
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Where view space lands on the frame for one lens position: the view
/// (world → camera, shifted by the lens offset), and the projection's
/// numbers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Projector {
    /// World → view (the lens offset applied).
    pub view: [f64; 16],
    pub perspective: bool,
    /// Pixels per view unit at depth 1 (perspective: the focal length in
    /// pixels) or everywhere (orthographic).
    pub k: f64,
    /// The frame's centre plus the lens's shear, in pixels.
    pub centre: [f64; 2],
    /// The eye in the world (the lens point); for orthographic views the
    /// direction the camera looks from (its +Z).
    pub eye: [f64; 3],
    /// Camera → world.
    pub world: [f64; 16],
    pub near: f64,
    pub far: f64,
}

impl Projector {
    /// The way through the pixel point `q`, in view space, not unit.
    pub(crate) fn through(&self, q: [f64; 2]) -> [f64; 3] {
        if self.perspective {
            [
                (q[0] - self.centre[0]) / self.k,
                -(q[1] - self.centre[1]) / self.k,
                -1.0,
            ]
        } else {
            [0.0, 0.0, -1.0]
        }
    }

    /// A view-space point → `(x, y)` in output pixels, `w` (the depth for a
    /// perspective view, 1 otherwise) and the depth along −Z.
    pub(crate) fn project(&self, v: [f64; 3]) -> ([f64; 2], f64, f64) {
        let d = -v[2];
        if self.perspective {
            (
                [
                    self.centre[0] + self.k * v[0] / d,
                    self.centre[1] - self.k * v[1] / d,
                ],
                d,
                d,
            )
        } else {
            (
                [
                    self.centre[0] + self.k * v[0],
                    self.centre[1] - self.k * v[1],
                ],
                1.0,
                d,
            )
        }
    }
}

impl CameraValue {
    /// World → camera.
    pub(crate) fn view(&self) -> Result<[f64; 16], PixlError> {
        inv_affine(&self.world)
            .ok_or_else(|| PixlError::invalid("inputs", "the camera's transform is singular"))
    }

    /// The depths drawn along −Z: `(near, far)`.
    pub(crate) fn depth_range(&self) -> (f64, f64) {
        match self.projection {
            Projection::Orthographic { depth, .. } => match depth {
                OrthographicDepth::Unclipped => (f64::NEG_INFINITY, f64::INFINITY),
                OrthographicDepth::Clipped { near, far } => (near, far),
            },
            Projection::Perspective { near, far, .. } => match far {
                FarPlane::Infinite => (near, f64::INFINITY),
                FarPlane::At { distance } => (near, distance),
            },
        }
    }

    /// Pixels per view unit (at depth 1 for a perspective view).
    fn k(&self) -> f64 {
        let h = f64::from(self.frame.height);
        match self.projection {
            Projection::Orthographic { height, .. } => h / height,
            Projection::Perspective { field_of_view, .. } => match field_of_view {
                FieldOfView::VerticalDegrees { degrees } => {
                    h / (2.0 * (degrees.to_radians() / 2.0).tan())
                }
                FieldOfView::Lens {
                    focal_length_mm,
                    sensor_height_mm,
                } => h * focal_length_mm / sensor_height_mm,
            },
        }
    }

    fn perspective(&self) -> bool {
        match self.projection {
            Projection::Orthographic { .. } => false,
            Projection::Perspective { .. } => true,
        }
    }

    /// The lens points the view is averaged over: the centre for a pinhole,
    /// else a golden-angle spiral filling the aperture (view units).
    pub(crate) fn lens_points(&self) -> Vec<[f64; 2]> {
        match self.depth_of_field {
            DepthOfField::Off => vec![[0.0, 0.0]],
            DepthOfField::ThinLens {
                aperture_diameter,
                samples,
                ..
            } => {
                let n = f64::from(samples);
                let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
                (0..samples)
                    .map(|k| {
                        let k = f64::from(k);
                        let r = aperture_diameter / 2.0 * ((k + 0.5) / n).sqrt();
                        let (s, c) = (k * golden).sin_cos();
                        [r * c, r * s]
                    })
                    .collect()
            }
        }
    }

    /// The projection seen from lens point `lens` (view units), sheared so
    /// the focus plane stays where the pinhole puts it.
    pub(crate) fn projector(&self, lens: [f64; 2]) -> Result<Projector, PixlError> {
        let mut shift = IDENTITY_SHIFT;
        shift[12] = -lens[0];
        shift[13] = -lens[1];
        let view = mul(&shift, &self.view()?);
        let k = self.k();
        let shear = match self.depth_of_field {
            DepthOfField::Off => [0.0, 0.0],
            DepthOfField::ThinLens { focus_distance, .. } => {
                [k * lens[0] / focus_distance, -k * lens[1] / focus_distance]
            }
        };
        let w = &self.world;
        let perspective = self.perspective();
        let eye = if perspective {
            let p = [lens[0], lens[1], 0.0];
            [
                w[0] * p[0] + w[4] * p[1] + w[8] * p[2] + w[12],
                w[1] * p[0] + w[5] * p[1] + w[9] * p[2] + w[13],
                w[2] * p[0] + w[6] * p[1] + w[10] * p[2] + w[14],
            ]
        } else {
            [w[8], w[9], w[10]]
        };
        let (near, far) = self.depth_range();
        Ok(Projector {
            view,
            perspective,
            k,
            centre: [
                self.frame.x as f64 + f64::from(self.frame.width) / 2.0 + shear[0],
                self.frame.y as f64 + f64::from(self.frame.height) / 2.0 + shear[1],
            ],
            eye,
            world: self.world,
            near,
            far,
        })
    }

    /// For a plane whose canvas `(u, v, 0, 1)` maps to the world by
    /// `plane_to_world`: the homography `H` (row-major 3×3) from `(u, v, 1)`
    /// to output pixels and the view depth as a row over `(u, v, 1)`.
    pub(crate) fn plane_homography(
        &self,
        plane_to_world: &[f64; 16],
        lens: [f64; 2],
    ) -> Result<([f64; 9], [f64; 3]), PixlError> {
        let p = self.projector(lens)?;
        let a = mul(&p.view, plane_to_world);
        let row = |r: usize| [a[r], a[4 + r], a[12 + r]];
        let (x, y, z) = (row(0), row(1), row(2));
        let d = [-z[0], -z[1], -z[2]];
        let [cx, cy] = p.centre;
        let k = p.k;
        let h = if p.perspective {
            [
                k * x[0] + cx * d[0],
                k * x[1] + cx * d[1],
                k * x[2] + cx * d[2],
                -k * y[0] + cy * d[0],
                -k * y[1] + cy * d[1],
                -k * y[2] + cy * d[2],
                d[0],
                d[1],
                d[2],
            ]
        } else {
            [
                k * x[0],
                k * x[1],
                k * x[2] + cx,
                -k * y[0],
                -k * y[1],
                -k * y[2] + cy,
                0.0,
                0.0,
                1.0,
            ]
        };
        Ok((h, d))
    }
}

const IDENTITY_SHIFT: [f64; 16] = super::super::transform3::IDENTITY;

const TRANSFORM: usize = 0;

impl Op for Camera {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new(
            "transform",
            ValueType::Transform,
            Arity::Required,
        )]
    }

    fn output(&self) -> ValueType {
        ValueType::Camera
    }

    fn validate(&self) -> Result<(), PixlError> {
        Camera::check(&self.projection, &self.depth_of_field, self.frame)
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let world = inputs
            .transform(TRANSFORM)
            .ok_or_else(|| PixlError::invariant(&cx.field, "no camera transform"))?;
        let camera = CameraValue {
            world,
            projection: self.projection,
            depth_of_field: self.depth_of_field,
            frame: self.frame,
        };
        camera.view()?;
        Ok(Value::Camera(Arc::new(camera)))
    }
}
