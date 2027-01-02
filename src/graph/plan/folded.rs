//! A chain of layers as one evaluation on the CPU.
//!
//! A `Composite` or a `Shapes` lays on its chain's one canvas: what lies under
//! is taken from its maker where this is its last reader, and copied where it
//! is not (the cache, an output or a pin holds it). An `over` that is a fill, a
//! stroke or a ramp nothing else reads is not made: it is laid from its
//! payload. A run of layers made from payloads alone, each the next one's
//! `under` and no value to keep, is laid by its last, with `Shapes`' own rows
//! of tiles. Sample for sample what the nodes make one at a time: the same
//! coverage, paint, blend and source-over, `opacity × alpha × mask` in that
//! order.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use super::{Run, Seen, node_field, sane, wired};
use crate::color::grade::{Blend, BlendMode};
use crate::color::grade_run;
use crate::document::ResolvedPaint;
use crate::error::PixlError;
use crate::graph::nodes::composite::{self, check_coverage, joined_colour, unlike_channels};
use crate::graph::nodes::document::{DOCUMENT_COLOUR, Proxy, run_ctx};
use crate::graph::nodes::grade_ops::hdr_scale;
use crate::graph::nodes::shapes::{Layer, Paint, Traced, file, lay, planes};
use crate::graph::{
    EvalCx, Few, Geometry, ImageValue, NodeKind, Pixels, PlaneValue, Rect, Value, under as named,
};
use crate::par;

/// What of the plan a folded chain is read from, by place.
pub(super) struct Fold<'f, 'a, 'g> {
    pub(super) seen: &'f [Seen<'a, 'g>],
    pub(super) rect: &'f [Option<Rect>],
    pub(super) ext: &'f [Option<Rect>],
    /// The outline each path node that is laid or clips reads.
    pub(super) traced: &'f [Option<Arc<Geometry>>],
    /// The rows of each `RampFill` that is laid.
    pub(super) ramps: &'f [Option<[[f64; 3]; 2]>],
    /// The paths a coverage plane multiplies, in order.
    pub(super) outlines: &'f [Few<usize>],
    /// The composites that lay their `over` from its payload.
    pub(super) drawn: &'f [bool],
    /// Of those, the ones whose mask is laid from its paths.
    pub(super) clipped: &'f [bool],
    /// The layers laid by their reader.
    pub(super) joined: &'f [bool],
}

/// The planes of `out` that a chain is laid on: `base`'s own where nothing
/// else holds it and nothing of it is cut away, else a copy of what of it lies
/// `within`, or clear.
fn ground(
    base: Option<Arc<ImageValue>>,
    within: Rect,
    out: Rect,
    threads: &par::Threads,
    field: &str,
) -> Result<(Vec<f32>, Vec<f32>), PixlError> {
    let shared = match base {
        Some(b) if b.rect == out && within == out => match Arc::try_unwrap(b) {
            Ok(own) => {
                let host = |p: Pixels| match p {
                    Pixels::Cpu(v) => Ok(v),
                    Pixels::Gpu(_) => Err(PixlError::invariant(field, "a canvas on a device")),
                };
                let alpha = own.alpha.map(host).transpose()?;
                let alpha = alpha.unwrap_or_else(|| vec![1.0; out.pixels()]);
                return Ok((host(own.rgb)?, alpha));
            }
            Err(shared) => Some(shared),
        },
        other => other,
    };
    // What is cut away is clear, whatever `base` holds there.
    let cut = shared
        .map(|b| ImageValue::cut_on(&b, within, threads))
        .transpose()?;
    planes(cut.as_ref(), out, threads)
}

impl<'g> Fold<'_, '_, 'g> {
    /// The place node `n` reads on `port`.
    pub(super) fn from(&self, n: usize, port: usize) -> Option<usize> {
        let Seen { i, of, .. } = &self.seen[n];
        wired(i, of).find(|(s, _)| s.port == port).map(|r| r.1)
    }

    /// The layers laid as one with `top`, the first laid first.
    pub(super) fn chain(&self, top: usize) -> Vec<usize> {
        let mut chain = vec![top];
        let mut bottom = top;
        while let Some(link) = self
            .from(bottom, composite::UNDER)
            .filter(|&u| self.joined[u])
        {
            chain.push(link);
            bottom = link;
        }
        chain.reverse();
        chain
    }

    /// The picture of `chain` ([`Fold::chain`]), whose `under` value is `base`
    /// where its first layer has one; `pinned`: that is a caller's value no
    /// check has seen. `over` and `mask` are the last layer's values, read
    /// where it does not lay them from their payloads; every layer before it
    /// is laid so.
    pub(super) fn draw(
        &self,
        run: &Run<'g>,
        chain: &[usize],
        base: Option<Arc<ImageValue>>,
        pinned: bool,
        (over, mask): (Option<&ImageValue>, Option<&PlaneValue>),
        ecx: &EvalCx,
    ) -> Result<Value, PixlError> {
        let missing = |what: &'static str| PixlError::invariant(&ecx.field, what);
        let (bottom, top) = (chain[0], chain[chain.len() - 1]);
        let base = base.filter(|_| self.from(bottom, composite::UNDER).is_some());
        let uid = |k: usize| self.seen[k].i.at.0;
        let fields: Vec<String> = chain.iter().map(|&n| node_field(uid(n))).collect();
        if base.as_ref().is_some_and(|b| b.channels != 3) {
            let refused = if let NodeKind::Shapes(_) = run.kind(&self.seen[bottom].i) {
                PixlError::invalid(
                    "inputs",
                    "the picture under the shapes is grey; give an RGB one",
                )
            } else {
                unlike_channels()
            };
            return Err(named(refused, &fields[0]));
        }
        let Some(out) = self.rect[top] else {
            return Err(missing("no rectangle to draw"));
        };
        // Each layer's rectangle cuts what lies below it: a layer shows only
        // within all of those over it, and so does what lies under.
        let mut within = vec![out; chain.len()];
        let mut left = out;
        for (k, &n) in chain.iter().enumerate().rev() {
            left = self.rect[n].map_or(left, |r| left.intersect(r));
            within[k] = left;
        }
        let scale = ecx.plan.scale;

        // The colour each step joins, and the blend it is laid by.
        let mut colour = base.as_ref().map(|b| b.colour);
        let mut plans = Vec::with_capacity(chain.len());
        for (&n, field) in chain.iter().zip(&fields) {
            let composite = if let NodeKind::Composite(c) = run.kind(&self.seen[n].i) {
                Some(c)
            } else {
                None
            };
            let of_over = match over.filter(|_| composite.is_some() && !self.drawn[n]) {
                Some(over) => over.colour,
                None => DOCUMENT_COLOUR,
            };
            let joined = joined_colour(colour, of_over).map_err(|e| named(e, field))?;
            colour = Some(joined);
            let blend = composite.map(|c| &c.blend).filter(|b| **b != Blend::NORMAL);
            let plan = blend
                .map(|b| grade_run::plan_blend(b, "blend", false, hdr_scale(&joined)))
                .transpose()
                .map_err(|e| named(e, field))?;
            plans.push(plan);
        }
        let Some(colour) = colour else {
            return Err(missing("an empty chain"));
        };

        // Each path node once, whether laid, clipping or both.
        let mut places: HashMap<usize, usize> = HashMap::new();
        let mut nodes: Vec<usize> = Vec::new();
        let mut path = |p: usize| {
            *places.entry(p).or_insert_with(|| {
                nodes.push(p);
                nodes.len() - 1
            })
        };
        // Of each step: the path it lays, where it lays one, and its clips.
        let lays: Vec<(Option<usize>, Vec<usize>)> = chain
            .iter()
            .map(|&n| {
                let laid = self.from(n, composite::OVER).filter(|&o| {
                    let kind = run.kind(&self.seen[o].i);
                    self.drawn[n] && !matches!(kind, NodeKind::RampFill(_))
                });
                let clips = self
                    .from(n, composite::MASK)
                    .filter(|_| self.clipped[n])
                    .map_or_else(Vec::new, |m| {
                        self.outlines[m].iter().map(|&p| path(p)).collect()
                    });
                (laid.map(&mut path), clips)
            })
            .collect();
        let path_fields: Vec<String> = nodes.iter().map(|&p| node_field(uid(p))).collect();
        let outlined: Vec<_> = chain
            .iter()
            .zip(&within)
            .map(|(&n, &within)| {
                if let NodeKind::Shapes(s) = run.kind(&self.seen[n].i) {
                    Some((s, s.outlined(within, scale, &ecx.threads)))
                } else {
                    None
                }
            })
            .collect();

        let mut paths = Vec::with_capacity(nodes.len());
        let mut paints = Vec::with_capacity(nodes.len());
        for (&p, field) in nodes.iter().zip(&path_fields) {
            let kind = run.kind(&self.seen[p].i);
            let (canvas, paint, leaf, stroke) = if let NodeKind::VectorFill(f) = kind {
                (f.canvas, &f.paint, "paint", None)
            } else if let NodeKind::VectorStroke(s) = kind {
                (s.canvas, &s.stroke.paint, "stroke.paint", Some(&s.stroke))
            } else {
                return Err(PixlError::invariant(
                    field,
                    format!("a {} is folded as a path", kind.name()),
                ));
            };
            let (Some(geometry), Some(view)) = (&self.traced[p], self.rect[p]) else {
                return Err(missing("a path with no outline"));
            };
            paints.push((canvas, paint, leaf));
            paths.push(Traced {
                flats: geometry.outline(),
                rule: geometry.fill_rule,
                inverted: geometry.inverted,
                stroke,
                proxy: Proxy::of(canvas, scale),
                view,
                field,
                cover: OnceLock::new(),
            });
        }

        let mut layers = Vec::with_capacity(chain.len());
        for (k, (&n, (at, clips))) in chain.iter().zip(lays).enumerate() {
            let within = within[k];
            if let Some((shapes, seen)) = &outlined[k] {
                let canvas = [shapes.width, shapes.height];
                shapes.layers(
                    seen,
                    within,
                    scale,
                    &run_ctx(ecx, canvas),
                    (k, &fields[k]),
                    &mut paths,
                    &mut layers,
                )?;
                continue;
            }
            let NodeKind::Composite(c) = run.kind(&self.seen[n].i) else {
                return Err(missing("a chain of no layers"));
            };
            let from = self.from(n, composite::OVER);
            let own = from.filter(|_| self.drawn[n]);
            let (paint, area) = match (at, own) {
                (Some(at), Some(o)) => {
                    let (canvas, paint, leaf) = paints[at];
                    let paint = ResolvedPaint::resolve(paint, leaf, &run_ctx(ecx, canvas))
                        .map_err(|e| named(e, &node_field(uid(o))))?;
                    (Paint::Path { path: at, paint }, paths[at].view)
                }
                (None, Some(o)) => {
                    let kind = run.kind(&self.seen[o].i);
                    let (NodeKind::RampFill(ramp), Some(rows), Some(rect)) =
                        (kind, self.ramps[o], self.rect[o])
                    else {
                        return Err(missing("a ramp with no rows"));
                    };
                    let proxy = Proxy::of(ramp.canvas, scale);
                    (Paint::Ramp { ramp, rows, proxy }, rect)
                }
                (_, None) => {
                    let Some(over) = over else {
                        return Err(missing("no picture to lay"));
                    };
                    let paint = Paint::Picture {
                        rgb: over.rgb.cpu()?,
                        alpha: over.alpha.as_ref().map(Pixels::cpu).transpose()?,
                        rect: over.rect,
                        channels: over.channels,
                    };
                    (paint, over.rect)
                }
            };
            let mask = match mask.filter(|_| !self.clipped[n]) {
                Some(m) if self.from(n, composite::MASK).is_some() => {
                    check_coverage(m).map_err(|e| named(e, &fields[k]))?;
                    Some(m)
                }
                Some(_) | None => None,
            };
            let area = area.intersect(within);
            let dissolve = match c.blend.mode == BlendMode::Dissolve {
                true => Some(self.ext[n].ok_or_else(|| missing("no frame to dissolve in"))?),
                false => None,
            };
            layers.push(Layer {
                paint,
                clips,
                mask,
                opacity: c.opacity,
                area: mask.map_or(area, |m| area.intersect(m.rect)),
                blend: plans[k].as_ref(),
                dissolve,
                step: k,
                own,
            });
        }
        file(&paths, &ecx.threads, ecx.cancel)?;

        // A pinned picture no node made: what of it the first layer takes is
        // looked at, and that layer named.
        if pinned && let Some(b) = &base {
            let taken = Value::Image(ImageValue::cut_on(b, within[0], &ecx.threads)?);
            let part = Some(within[0]);
            sane(&run.checks, &fields[0], &taken, part, &ecx.threads)?;
        }
        let (mut rgb, mut alpha) = ground(base, within[0], out, &ecx.threads, &ecx.field)?;
        let saw = lay(
            &paths,
            &layers,
            out,
            (&mut rgb, &mut alpha),
            &ecx.threads,
            ecx.cancel,
            &ecx.field,
        )?;
        // What was written was looked at as it was; the rest is what `base`'s
        // maker looked at, or clear.
        if let Some(o) = saw.own {
            return Err(PixlError::invariant(
                &node_field(uid(o)),
                "a sample of it is not a number, or its alpha lies outside 0..=1",
            ));
        }
        if let Some(k) = saw.made {
            return Err(PixlError::invariant(
                &fields[k],
                "a sample laid is not a number, or its alpha lies outside 0..=1",
            ));
        }
        run.checks
            .record(&ecx.field, None, saw.samples, Duration::ZERO);
        let (rgb, alpha) = (Pixels::Cpu(rgb), Some(Pixels::Cpu(alpha)));
        Ok(Value::Image(Arc::new(ImageValue::new(
            out, 3, rgb, alpha, colour,
        ))))
    }
}
