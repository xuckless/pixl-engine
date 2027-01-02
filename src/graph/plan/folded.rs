//! A chain of composites of paths as one evaluation on the CPU.
//!
//! A `Composite` (Normal in linear light) whose `over` is a fill or a stroke
//! nothing else reads does not make that picture and copy the canvas to lay
//! it: it lays the path's coverage where it lies. A run of such composites,
//! each the next one's `under` and no value to keep, is laid on one copy of
//! what lies under the first, by `Shapes`' own rows of tiles. Sample for sample
//! what the nodes make one at a time: the same coverage, paint and source-over,
//! `opacity × alpha × mask` in that order.

use std::collections::HashMap;
use std::slice;
use std::sync::{Arc, OnceLock};

use super::{Run, Seen, node_field, sane, wired};
use crate::document::ResolvedPaint;
use crate::error::PixlError;
use crate::graph::nodes::composite::{self, joined_colour, unlike_channels};
use crate::graph::nodes::document::{DOCUMENT_COLOUR, Proxy, run_ctx};
use crate::graph::nodes::shapes::{Layer, Traced, file, lay, planes};
use crate::graph::{
    EvalCx, Few, Geometry, ImageValue, NodeKind, Pixels, Rect, Value, under as named,
};

/// What of the plan a folded chain is read from, by place.
pub(super) struct Fold<'f, 'a, 'g> {
    pub(super) seen: &'f [Seen<'a, 'g>],
    pub(super) rect: &'f [Option<Rect>],
    /// The outline each path node that is laid or clips reads.
    pub(super) traced: &'f [Option<Arc<Geometry>>],
    /// The paths a coverage plane multiplies, in order.
    pub(super) outlines: &'f [Few<usize>],
    /// The composites laid by their reader.
    pub(super) joined: &'f [bool],
}

impl<'g> Fold<'_, '_, 'g> {
    /// The place node `n` reads on `port`.
    pub(super) fn from(&self, n: usize, port: usize) -> Option<usize> {
        let Seen { i, of, .. } = &self.seen[n];
        wired(i, of).find(|(s, _)| s.port == port).map(|r| r.1)
    }

    /// The composites laid as one with `top`, the first laid first.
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
    /// where its first composite has one; `pinned`: that is a caller's value no
    /// check has seen.
    pub(super) fn draw(
        &self,
        run: &Run<'g>,
        chain: &[usize],
        base: Option<&Arc<ImageValue>>,
        pinned: bool,
        ecx: &EvalCx,
    ) -> Result<Value, PixlError> {
        let missing = |what: &'static str| PixlError::invariant(&ecx.field, what);
        let (bottom, top) = (chain[0], chain[chain.len() - 1]);
        let base = base.filter(|_| self.from(bottom, composite::UNDER).is_some());
        let uid = |k: usize| self.seen[k].i.at.0;
        let first = node_field(uid(bottom));
        if base.is_some_and(|b| b.channels != 3) {
            return Err(named(unlike_channels(), &first));
        }
        let colour = joined_colour(base.map(|b| b.colour), DOCUMENT_COLOUR)
            .map_err(|e| named(e, &first))?;
        let Some(out) = self.rect[top] else {
            return Err(missing("no rectangle to draw"));
        };
        // Each composite's rectangle cuts what lies below it: a layer shows
        // only within all of those over it, and so does what lies under.
        let mut within = vec![out; chain.len()];
        let mut left = out;
        for (k, &n) in chain.iter().enumerate().rev() {
            left = self.rect[n].map_or(left, |r| left.intersect(r));
            within[k] = left;
        }

        // Each path once, whether laid, clipping or both.
        let mut places: HashMap<usize, usize> = HashMap::new();
        let mut nodes: Vec<usize> = Vec::new();
        let mut path = |p: usize| {
            *places.entry(p).or_insert_with(|| {
                nodes.push(p);
                nodes.len() - 1
            })
        };
        let lays: Vec<(usize, Vec<usize>, usize)> = chain
            .iter()
            .map(|&n| {
                let over = self
                    .from(n, composite::OVER)
                    .ok_or_else(|| missing("no path to lay"))?;
                let clips = self.from(n, composite::MASK).map_or_else(Vec::new, |m| {
                    self.outlines[m].iter().map(|&p| path(p)).collect()
                });
                Ok::<_, PixlError>((path(over), clips, over))
            })
            .collect::<Result<_, PixlError>>()?;
        let fields: Vec<String> = nodes.iter().map(|&p| node_field(uid(p))).collect();
        let scale = ecx.plan.scale;
        let mut paths = Vec::with_capacity(nodes.len());
        let mut paints = Vec::with_capacity(nodes.len());
        for (&p, field) in nodes.iter().zip(&fields) {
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
        for ((&n, (at, clips, over)), &within) in chain.iter().zip(lays).zip(&within) {
            let NodeKind::Composite(c) = run.kind(&self.seen[n].i) else {
                return Err(missing("a chain of no composites"));
            };
            let (canvas, paint, leaf) = paints[at];
            let paint = ResolvedPaint::resolve(paint, leaf, &run_ctx(ecx, canvas))
                .map_err(|e| named(e, &node_field(uid(over))))?;
            layers.push(Layer {
                path: at,
                clips,
                paint,
                opacity: c.opacity,
                area: paths[at].view.intersect(within),
            });
        }
        file(&paths, &ecx.threads, ecx.cancel)?;

        // What the first composite cuts away is clear, whatever `base` holds
        // there.
        let cut = base
            .map(|b| ImageValue::cut_on(b, within[0], &ecx.threads))
            .transpose()?;
        let (mut rgb, mut alpha) = planes(cut.as_ref(), out, &ecx.threads)?;
        let saw = lay(
            &paths,
            &layers,
            out,
            (&mut rgb, &mut alpha),
            &ecx.threads,
            ecx.cancel,
            &ecx.field,
        )?;
        if let Some(p) = saw.path {
            return Err(PixlError::invariant(
                paths[p].field,
                "a sample of it is not a number, or its alpha lies outside 0..=1",
            ));
        }
        let image = |rgb: Vec<f32>, alpha: Vec<f32>| {
            let (rgb, alpha) = (Pixels::Cpu(rgb), Some(Pixels::Cpu(alpha)));
            Value::Image(Arc::new(ImageValue::new(out, 3, rgb, alpha, colour)))
        };
        // What was laid is looked at; the rest is a copy of `base`, whose maker
        // looked at it, or clear. A pinned one nobody made: all of it is looked
        // at.
        let picture = image(rgb, alpha);
        let seen = match pinned {
            true => sane(&run.checks, &ecx.field, &picture, Some(out), &ecx.threads).is_ok(),
            false => true,
        };
        if seen && !saw.bad {
            if !pinned {
                run.checks
                    .record(&ecx.field, None, saw.samples, saw.took);
            }
            return Ok(picture);
        }
        // Which composite made it: lay one at a time and look after each.
        drop(picture);
        let (mut rgb, mut alpha) = planes(cut.as_ref(), out, &ecx.threads)?;
        for (k, (&n, layer)) in chain.iter().zip(&layers).enumerate() {
            let saw = lay(
                &paths,
                slice::from_ref(layer),
                out,
                (&mut rgb, &mut alpha),
                &ecx.threads,
                ecx.cancel,
                &ecx.field,
            )?;
            if saw.bad || pinned && k == 0 {
                let Value::Image(all) = image(rgb.clone(), alpha.clone()) else {
                    return Err(missing("no picture to look at"));
                };
                let part = self.rect[n].unwrap_or(out);
                let made = Value::Image(ImageValue::cut(&all, part)?);
                let field = node_field(uid(n));
                sane(&run.checks, &field, &made, Some(part), &ecx.threads)?;
            }
        }
        Err(missing(
            "a sample laid is not a number, and no layer alone makes it",
        ))
    }
}
