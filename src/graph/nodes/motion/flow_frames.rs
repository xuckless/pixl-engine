//! `FlowFrames`: a moving source at any time, not only at its own frames. On
//! a frame it is that frame. Between two it is made from both: each block's
//! motion from the earlier to the later (`clipfx::block_flow`), bilinear
//! between the blocks' centres, takes a pixel back along the way it came and
//! on along the way it goes, and the two colours met there are mixed by the
//! time between them, premultiplied. What the motion does not explain (an
//! uncovered background, a cut) shows as that mix. Past an edge the edge's
//! pixel is read.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{Flows, Luma, images, proxy_px, rgb3_of, same_size};
use crate::clipfx::block_flow;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, NodeKind, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value,
    ValueType,
};
use crate::par;
use crate::time::{FrameRate, Rational, Time};

/// New frames between a source's own, by the motion from one to the next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FlowFrames {
    /// The source's frame rate: frame `k` is at `k / rate`.
    pub rate: FrameRate,
    /// When its last frame is, in seconds, at least 0. Later times show it,
    /// times before 0 the first.
    pub last: Time,
    /// The side of the blocks matched, in pixels, `1..=256`.
    pub block: u32,
    /// The farthest a block may have moved, in pixels, `0..=256`. The cost
    /// grows with its square.
    pub search: u32,
}

impl FlowFrames {
    /// The last frame at or before `at`, the next one's time, and how far
    /// between them `at` is, `0.0..1.0`.
    pub(crate) fn around(&self, at: Time) -> (Time, Time, f64) {
        let at = at.clamped(Time::ZERO, self.last);
        let frame = at.to_rational() * self.rate.fps;
        let k = frame.num.div_euclid(frame.den.max(1));
        let time_of = |k: i64| Time::seconds(Rational { num: k, den: 1 } / self.rate.fps);
        let between = frame - Rational { num: k, den: 1 };
        (time_of(k), time_of(k + 1), between.to_f64())
    }
}

impl Op for FlowFrames {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("source", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        Some(NodeKind::FlowFrames(FlowFrames {
            block: proxy_px(self.block, scale).max(1.0) as u32,
            search: proxy_px(self.search, scale) as u32,
            ..self.clone()
        }))
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.rate.fps.validate("rate.fps")?;
        self.last.validate("last")?;
        let refused = |field: &str, why: &str| Err(PixlError::invalid(field, why));
        if self.rate.fps.num <= 0 {
            return refused("rate.fps", "must be above 0");
        }
        if self.last < Time::ZERO {
            return refused("last", "must be at least 0");
        }
        if !(1..=256).contains(&self.block) {
            return refused("block", "must be in 1..=256");
        }
        if self.search > 256 {
            return refused("search", "must be in 0..=256");
        }
        Ok(())
    }

    fn times(&self, at: Time, _port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        let (earlier, later, between) = self.around(at);
        Some(if between > 0.0 {
            vec![earlier, later]
        } else {
            vec![earlier]
        })
    }

    fn time_varying(&self) -> bool {
        true
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }

    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        if self.around(cx.at).2 > 0.0 {
            Reach::Whole
        } else {
            Reach::Rect(out)
        }
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(rect) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle to make"));
        };
        let frames = images(inputs, 0);
        let (a, b) = match frames[..] {
            [only] => return Ok(Value::Image(ImageValue::cut(only, rect)?)),
            [a, b] => (a, b),
            _ => return Err(PixlError::invariant(&cx.field, "neither one frame nor two")),
        };
        same_size(&frames, "source")?;
        if (a.channels, a.colour) != (b.channels, b.colour) {
            return Err(PixlError::invalid(
                "source",
                "two frames differ in channel count or colour state",
            ));
        }
        let (w, h) = (a.rect.width, a.rect.height);
        let search = self.search as i32;
        let mut flows = Flows::new(Luma::Mean, 0, [w, h], self.block, search);
        let flow = flows.between(cx.cache, cx.read, [0, 1], || {
            block_flow(
                &rgb3_of(a)?,
                &rgb3_of(b)?,
                w,
                h,
                self.block,
                search,
                cx.threads.workers(),
                cx.cancel,
            )
        })?;
        cx.detail = flows.line();
        let between = self.around(cx.plan.at).2;
        let centres = |size: u32| (size.saturating_sub(self.block / 2)).div_ceil(self.block);
        let (cols, rows) = (centres(w) as usize, centres(h) as usize);
        // The two entries a bilinear read at `at` meets among `n`, the ends
        // held, and the second's weight.
        let pair = |at: f64, n: usize| {
            let at = at.clamp(0.0, n.saturating_sub(1) as f64);
            let i = at as usize;
            (i, (i + 1).min(n.saturating_sub(1)), at - i as f64)
        };
        let block = f64::from(self.block);
        let half = block / 2.0;
        // The motion at a point of the frame, in pixels; none where the frame
        // is too small to hold a block's centre.
        let motion = |x: f64, y: f64| -> [f64; 2] {
            let (x0, x1, fx) = pair((x - half) / block, cols);
            let (y0, y1, fy) = pair((y - half) / block, rows);
            [0, 1].map(|c| {
                let of = |x: usize, y: usize| {
                    let shift = flow.get(y * cols + x).map_or(0, |f| f[c]);
                    f64::from(shift)
                };
                let top = of(x0, y0) * (1.0 - fx) + of(x1, y0) * fx;
                let low = of(x0, y1) * (1.0 - fx) + of(x1, y1) * fx;
                top * (1.0 - fy) + low * fy
            })
        };
        let ch = a.channels as usize;
        let read = [
            (
                a.rgb.cpu()?,
                a.alpha.as_ref().map(Pixels::cpu).transpose()?,
                1.0 - between,
            ),
            (
                b.rgb.cpu()?,
                b.alpha.as_ref().map(Pixels::cpu).transpose()?,
                between,
            ),
        ];
        let mut rgb = vec![0f32; rect.pixels() * ch];
        let width = rect.width as usize;
        let made: Vec<f32> = par::map_runs_min(
            &mut rgb,
            ch,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                let pixels = run.chunks_exact_mut(ch).enumerate();
                pixels
                    .map(|(i, px)| {
                        let x = (rect.x - a.rect.x) as f64 + ((first + i) % width) as f64 + 0.5;
                        let y = (rect.y - a.rect.y) as f64 + ((first + i) / width) as f64 + 0.5;
                        let [dx, dy] = motion(x, y);
                        let mut sum = [0f64; 4];
                        for ((rgb, alpha, weight), way) in
                            read.iter().zip([-between, 1.0 - between])
                        {
                            let (x0, x1, fx) = pair(x + dx * way - 0.5, w as usize);
                            let (y0, y1, fy) = pair(y + dy * way - 0.5, h as usize);
                            for (sx, sy, part) in [
                                (x0, y0, (1.0 - fx) * (1.0 - fy)),
                                (x1, y0, fx * (1.0 - fy)),
                                (x0, y1, (1.0 - fx) * fy),
                                (x1, y1, fx * fy),
                            ] {
                                let at = sy * w as usize + sx;
                                let cover = alpha.map_or(1.0, |a| f64::from(a[at]));
                                let part = part * weight * cover;
                                for (s, v) in sum.iter_mut().zip(&rgb[at * ch..][..ch]) {
                                    *s += part * f64::from(*v);
                                }
                                sum[3] += part;
                            }
                        }
                        if sum[3] > 0.0 {
                            for (p, s) in px.iter_mut().zip(sum) {
                                *p = (s / sum[3]) as f32;
                            }
                        }
                        sum[3] as f32
                    })
                    .collect::<Vec<f32>>()
            },
        )
        .into_iter()
        .flatten()
        .collect();
        let alpha = (a.alpha.is_some() || b.alpha.is_some()).then_some(Pixels::Cpu(made));
        Ok(Value::Image(Arc::new(ImageValue::new(
            rect,
            a.channels,
            Pixels::Cpu(rgb),
            alpha,
            a.colour,
        ))))
    }
}
