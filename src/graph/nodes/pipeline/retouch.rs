//! `Retouch`: clone, heal, patch, move, content-aware fill, a model's
//! remove, red eye, pet eye and catchlights — `crate::retouch`'s steps, in
//! order, in a stated grade space, on the frame as the lens left it. Its
//! reach is exact: working back from the last step, every step whose
//! support touches what is wanted runs and adds what it reads, so a
//! region decodes only its context. A `Remove` step's model comes from
//! `Resources::model_sessions`, and its `ModelSpace` is `Srgb` (the graph
//! has no source encoding). The convert lowering builds this node from
//! `ConvertRequest::retouch`. With a `RenderCache`, the picture before the
//! first step that changed since the last render is kept, and a render
//! starts from it (geometry.md, Retouch).

use std::any::Any;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::image_in;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::Written;
use crate::graph::nodes::grade_ops::hdr_scale;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, NodeKey, Op, Pixels, PlanCx, PortSpec, Reach, Rect,
    RenderCache, Value, ValueType,
};
use crate::limits::Cap;
use crate::retouch::{RetouchGeometry, RetouchStage, plan_geometry};

/// Clone, heal, patch, fill, remove and red-eye steps, in order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Retouch {
    /// The space and the steps, as `ConvertRequest::retouch` states them.
    pub retouch: crate::retouch::Retouch,
    /// The image's colour channels: 1 or 3.
    pub channels: u8,
}

pub(crate) fn bounds(r: Rect) -> MaskBounds {
    MaskBounds {
        x: r.x.max(0) as u32,
        y: r.y.max(0) as u32,
        width: r.width,
        height: r.height,
    }
}

/// What a retouch takes from the caller's cache and gives it: pictures as
/// they stood after its first steps, `T` where the node runs (an
/// [`ImageValue`] without alpha on the CPU, a resident buffer on a device).
pub(crate) struct Resume<T> {
    /// The steps a kept picture has had, and the picture.
    pub from: Option<(usize, Arc<T>)>,
    /// The step count whose picture this render keeps, and its key.
    pub keep: Option<(usize, NodeKey)>,
}

impl Retouch {
    /// The kept picture to start from and the one to keep, for a render that
    /// works over `need` with `live` steps. A picture after `k` steps is keyed
    /// by the input's key (`under`) and those steps. It is used only where it
    /// covers `need`, and kept only when every step that writes inside `need`
    /// ran, so it is exact all over. The one to keep is before the first step
    /// that changed since this node's last render. Without a cache, neither.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn resume<T: Any + Send + Sync>(
        &self,
        cache: Option<(&RenderCache, NodeKey)>,
        cx: &PlanCx,
        field: &str,
        device: u64,
        geometry: &RetouchGeometry,
        need: Rect,
        live: &[bool],
        rect_of: fn(&T) -> Rect,
    ) -> Result<Resume<T>, PixlError> {
        let Some((cache, under)) = cache else {
            return Ok(Resume {
                from: None,
                keep: None,
            });
        };
        let key = |kind: &str,
                   payload: &[u8],
                   names: &[(Option<String>, String)],
                   under: &[(usize, NodeKey)]| {
            let outside = cache.outside(names, cx.resources);
            NodeKey::of(
                kind, payload, &outside, under, None, cx.scale, cx.span, None, device, None,
            )
        };
        let named =
            |v: serde_json::Result<Written>| v.map_err(|e| PixlError::invalid("retouch", e));
        let space = named(Written::of(&(&self.retouch.space, self.channels)))?;
        let mut last = key("Retouch.space", &space.digest, &space.names, &[(0, under)]);
        let mut keys = Vec::with_capacity(self.retouch.steps.len());
        for step in &self.retouch.steps {
            let step = named(Written::of(step))?;
            last = key("Retouch.step", &step.digest, &step.names, &[(0, last)]);
            keys.push(last);
        }
        let asked = key("Retouch.asked", field.as_bytes(), &[], &[]);
        let before = cache
            .state(&asked)
            .and_then(|s| s.downcast::<Vec<NodeKey>>().ok());
        let same = before.map_or(0, |b| {
            b.iter().zip(&keys).take_while(|(a, b)| a == b).count()
        });
        let from = (1..=keys.len()).rev().find_map(|n| {
            let kept = cache.state(&keys[n - 1])?.downcast::<T>().ok()?;
            (need.intersect(rect_of(&kept)) == need).then_some((n, kept))
        });
        let done = from.as_ref().map_or(0, |(n, _)| *n);
        let exact = (0..same).all(|k| live[k] || !geometry.touches(k, bounds(need)));
        let keep = (same > done && exact).then(|| (same, keys[same - 1]));
        let bytes = std::mem::size_of_val(keys.as_slice());
        cache.put_state(asked, Arc::new(keys), bytes);
        Ok(Resume { from, keep })
    }

    pub(crate) fn geometry(
        &self,
        frame: Rect,
        limits: Option<&crate::limits::Limits>,
    ) -> Result<RetouchGeometry, PixlError> {
        if (frame.x, frame.y) != (0, 0) {
            return Err(PixlError::invalid(
                "inputs",
                "a retouch works on a frame at the canvas origin — Place it after",
            ));
        }
        plan_geometry(
            &self.retouch,
            "retouch",
            (frame.width, frame.height),
            self.channels,
            Cap::new(limits, "retouch"),
        )
    }
}

impl Op for Retouch {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !matches!(self.channels, 1 | 3) {
            return Err(PixlError::invalid("channels", "1 or 3"));
        }
        self.retouch.validate("retouch")
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        let Some(frame) = cx.input_extent(0) else {
            return Reach::Whole;
        };
        match self.geometry(frame, cx.limits) {
            Ok(g) if out.x >= 0 && out.y >= 0 => {
                let (need, _) = g.needs(bounds(out));
                Reach::Rect(Rect::new(
                    need.x as i64,
                    need.y as i64,
                    need.width,
                    need.height,
                ))
            }
            Ok(_) | Err(_) => Reach::Whole,
        }
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        self.retouch.steps.is_empty().then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        if img.channels != self.channels {
            return Err(PixlError::invalid(
                "channels",
                format!("the image has {} colour channel(s)", img.channels),
            ));
        }
        let frame = cx
            .plan
            .input_extent(0)
            .ok_or_else(|| PixlError::invariant(&cx.field, "the input has no extent"))?;
        let out = cx.rect.unwrap_or(frame);
        let geometry = self.geometry(frame, cx.plan.limits)?;
        let (need, live) = geometry.needs(bounds(out));
        // The input may cover more: another reader of the same source
        // widens it. The steps run on exactly their own rectangle.
        let needed = Rect::new(need.x as i64, need.y as i64, need.width, need.height);
        if needed.intersect(img.rect) != needed {
            return Err(PixlError::invariant(
                &cx.field,
                format!("the steps need {need:?}, the input covers {:?}", img.rect),
            ));
        }
        let img = ImageValue::cut_on(img, needed, &cx.threads)?;
        let Resume { from, keep } = self.resume::<ImageValue>(
            cx.cache.zip(cx.under),
            &cx.plan,
            &cx.field,
            0,
            &geometry,
            needed,
            &live,
            |kept| kept.rect,
        )?;
        let plan = geometry.with_space(
            &self.retouch.space,
            "retouch",
            self.channels == 1,
            hdr_scale(&img.colour),
        )?;
        let stage = RetouchStage {
            plan: &plan,
            window: Window {
                frame_width: frame.width,
                frame_height: frame.height,
                x: need.x,
                y: need.y,
                width: need.width,
                height: need.height,
            },
            live,
            done: from.as_ref().map_or(0, |(n, _)| *n),
            keep: keep.map(|(n, _)| n),
        };
        let mut rgb = match &from {
            Some((_, kept)) => ImageValue::cut(kept, needed)?.rgb.cpu()?.to_vec(),
            None => img.rgb.cpu()?.to_vec(),
        };
        let (report, kept) = crate::retouch::run(
            &mut rgb,
            self.channels as usize,
            &stage,
            cx.threads.workers(),
            cx.cancel,
            crate::ai::session::Sessions::of(&cx.plan.resources.model_sessions),
            cx.cache,
        )?;
        cx.detail = Some(
            report
                .steps
                .iter()
                .map(|s| s.line.as_str())
                .collect::<Vec<_>>()
                .join("; "),
        );
        if let (Some(cache), Some((_, key)), Some(kept)) = (cx.cache, keep, kept) {
            let size = (needed.width, needed.height);
            let ch = self.channels as usize;
            cx.checks
                .pixels(&cx.field, None, &kept, ch, None, size, &cx.threads)?;
            let bytes = std::mem::size_of_val(kept.as_slice());
            let pixels = Pixels::Cpu(kept);
            let kept = ImageValue::new(needed, img.channels, pixels, None, img.colour);
            cache.put_state(key, Arc::new(kept), bytes);
        }
        let whole = Arc::new(ImageValue::new(
            img.rect,
            img.channels,
            Pixels::Cpu(rgb),
            img.alpha.as_ref().map(|a| a.copied(&cx.threads)),
            img.colour,
        ));
        Ok(Value::Image(ImageValue::cut(&whole, out)?))
    }
}
