//! What a grade node's ops measure of its whole input (Dehaze's light,
//! Denoise's noise), looked for before the input is asked for: where the cache
//! keeps all of it, the node reads the part grown by its ops' windows; where
//! any is missing it reads the whole, measures, and the run keeps what it made.

use std::sync::{Arc, Mutex};

use crate::color::grade_run::{self, Measuring};
use crate::error::PixlError;
use crate::graph::{NodeKey, NodeKind, Rect, RenderCache, RenderSpan};
use crate::held::{Held, HeldEntry, HeldMeasurements, Measured};
use crate::time::Rational;

/// A node as its measurements are keyed: where it runs and what names it.
pub(super) struct Of<'a> {
    /// `nodes[<uid>]`, which the CPU's paths begin with.
    pub field: &'a str,
    pub on_gpu: bool,
    /// The device that makes it and what its payload names outside itself.
    pub device_id: u64,
    pub outside: &'a [u8],
    /// The render's proxy scale.
    pub scale: Rational,
    /// The node's extent, which is its input's.
    pub frame: Rect,
    /// The key of the whole input: its still key, the same whatever part of
    /// it is asked for.
    pub under: NodeKey,
}

/// `kind`'s measurements, as `cache` keeps them; `None` for a node whose ops
/// measure nothing, or that measures what nothing kept stands for.
pub(super) fn find(
    cache: &RenderCache,
    kind: &NodeKind,
    of: &Of,
) -> Result<Option<Measured>, PixlError> {
    // A grade node's grade, and where its paths begin on the device (on the
    // CPU every one begins at the node's own field).
    let (grade, device_root) = if let NodeKind::GradeOps(g) = kind {
        (g.grade(), "grade.layers[0].")
    } else if let NodeKind::Adjustment(a) = kind {
        (a.grade(), "layer.")
    } else if let NodeKind::GradeProbe(p) = kind {
        (p.grade(), "")
    } else {
        return Ok(None);
    };
    let found = grade_run::measuring(&grade)
        .map_err(|e| PixlError::invariant(of.field, format!("the grade as JSON: {e}")))?;
    let Some(ops) = found.filter(|ops| !ops.is_empty()) else {
        return Ok(None);
    };
    let root = match of.on_gpu {
        true => device_root.to_string(),
        false => format!("{}.layers[0].", of.field),
    };
    let keys: Vec<(String, NodeKey)> = ops
        .into_iter()
        .map(|Measuring { path, made_of }| {
            let key = NodeKey::of(
                "Grade.measured",
                &made_of,
                of.outside,
                &[(0, of.under)],
                Some(of.frame),
                of.scale,
                RenderSpan::Instant,
                None,
                of.device_id,
                None,
            );
            (format!("{root}{path}"), key)
        })
        .collect();
    let frame = (of.frame.width, of.frame.height);
    let entries: Option<Vec<HeldEntry>> = keys
        .iter()
        .map(|(path, key)| {
            let value = cache.state(key)?.downcast::<Held>().ok()?;
            Some(HeldEntry {
                path: path.clone(),
                frame,
                value: Held::clone(&value),
            })
        })
        .collect();
    let given = entries.and_then(|entries| {
        let held = HeldMeasurements { entries };
        let reach =
            grade_run::grade_reach_held(&grade, "grade", frame.0, frame.1, Some(&held)).pixels;
        (reach < usize::MAX).then_some((held, reach))
    });
    Ok(Some(Measured {
        keys,
        given,
        made: Arc::new(Mutex::new(Vec::new())),
    }))
}
