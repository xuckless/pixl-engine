//! Animators evaluated at the render's time (their parameters are payload
//! leaves, so a curve animates them): trim and morph a path, repeat a thing
//! with a per-copy transform, ride a path, move a text outline's characters.
//! They replace the ahead-of-time expansions in `crate::anim`.

pub mod morph_path;
pub mod path_point;
pub mod repeater_transform;
pub mod text_animator;
pub mod text_animator_opacity;
pub mod trim_path;

use crate::graph::{PlanCx, Rect};

/// Geometry and Transform nodes have no raster extent.
pub(crate) fn no_extent(_cx: &PlanCx) -> Option<Rect> {
    None
}
