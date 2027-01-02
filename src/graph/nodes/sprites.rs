//! `Sprites`: pictures laid at many places by one node, what `Place` then
//! `Composite` (Normal, the sprite's opacity) of each sprite in turn makes,
//! sample for sample. `Place`'s map and sampler and `Composite`'s source-over
//! are used, not copied.
//!
//! The processor works a row of tiles as one unit of `par` work: the sprites
//! are binned to those rows once, and each row lays its own in order, so a
//! row stays in the cache and no pixel sees them out of order.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use super::composite::{joined_colour, lay_over};
use super::place::{Bordered, Inverse, Place, PlaneMap};
use super::transform3::inv3;
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Ink, Inputs, NodeKind, Op, Pixels, PlanCx, PortSpec,
    Reach, Rect, Value, ValueType, unlike,
};
use crate::par;
use crate::request::Resampler;
use crate::time::Rational;
use crate::warp::{PointSampler, Sample};

/// One picture laid at one place.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Sprite {
    /// Which edge of the port `pictures` is drawn, from 0.
    pub picture: u32,
    /// The part of the picture's canvas drawn (an atlas cell), in canvas
    /// pixels; outside it the picture is clear. Its top left is the point
    /// `(0, 0)` that `transform` maps. `null`: the whole picture.
    pub part: Option<Rect>,
    /// `[a, b, c, d, e, f]`: the point `(x, y)` of the picture's canvas lies at
    /// `(a x + c y + e, b x + d y + f)` of the output's, both in canvas pixels.
    /// Finite and invertible.
    pub transform: [f64; 6],
    /// `0..=1`; at 0 the sprite is not drawn.
    pub opacity: f32,
}

/// Pictures laid at many places, first to last, each source-over.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Sprites {
    /// The output's width in canvas pixels; what falls outside is not drawn.
    pub width: u32,
    /// The output's height in canvas pixels.
    pub height: u32,
    /// Nearest, Bilinear, CatmullRom or Lanczos3.
    pub resampler: Resampler,
    /// In the order they are laid.
    pub sprites: Vec<Sprite>,
}

pub(crate) const UNDER: usize = 0;
pub(crate) const PICTURES: usize = 1;

/// The rows of a tile: the unit of the processor's work.
const TILE: usize = 32;

/// A sprite that shows.
pub(crate) struct Shown {
    /// Its edge of `pictures`.
    pub picture: usize,
    pub opacity: f32,
    /// What of the picture is drawn, in the picture's own canvas pixels.
    pub window: Rect,
    /// The picture's canvas pixel `p` is the point `p - shift` of the plane
    /// `map` maps: the part's top left, or none.
    pub shift: (i64, i64),
    /// From that plane to the output, at the render's scale.
    pub map: PlaneMap,
    /// The pixels of the rectangle made that it may touch; never empty.
    pub area: Rect,
}

/// Where a shown sprite's colour and alpha are read.
enum Reads<'a> {
    /// At the identity, the picture's own samples.
    Copy {
        colour: &'a [f32],
        cover: Option<&'a [f32]>,
        rect: Rect,
    },
    /// Sampled as `Place` samples: `origin` is the plane point of the source's
    /// first sample.
    Sample {
        source: &'a Bordered,
        back: Inverse,
        origin: (f64, f64),
    },
}

impl Sprite {
    /// Its plane's map onto the output at `scale`: `Place`'s, of the same
    /// matrix.
    fn map(&self, scale: Rational) -> PlaneMap {
        let [a, b, c, d, e, f] = self.transform;
        PlaneMap::canvas(&[
            a, b, 0.0, 0.0, c, d, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, e, f, 0.0, 1.0,
        ])
        .scaled(scale)
    }
}

impl Sprites {
    /// The node's own rectangle at `scale`.
    fn canvas(&self, scale: Rational) -> Rect {
        Rect::new(0, 0, self.width, self.height).scaled(scale)
    }

    /// The output's channels and colour state, from those of `under` and of
    /// the pictures: `under`'s channels, else the first drawn sprite's; the
    /// colour states joined as `Composite` joins them, in order. A colour
    /// picture on grey is refused; grey on colour is three equal channels.
    pub(crate) fn state(
        &self,
        under: Option<(u8, ColourState)>,
        pictures: &[(u8, ColourState)],
    ) -> Result<(u8, ColourState), PixlError> {
        let drawn = || {
            self.sprites
                .iter()
                .enumerate()
                .filter(|(_, s)| s.opacity > 0.0)
        };
        let (channels, lead) = under
            .or_else(|| drawn().next().map(|(_, s)| pictures[s.picture as usize]))
            .or_else(|| pictures.first().copied())
            .ok_or_else(|| {
                PixlError::invalid("inputs", "nothing to draw: connect `under` or `pictures`")
            })?;
        let mut colour = under.map(|u| u.1);
        for (i, s) in drawn() {
            let (ch, of) = pictures[s.picture as usize];
            if ch != channels && !(ch == 1 && channels == 3) {
                return Err(PixlError::invalid(
                    &format!("sprites[{i}].picture"),
                    "it has another channel count than what it is laid on; make both grey or both RGB",
                ));
            }
            colour = Some(joined_colour(colour, of)?);
        }
        Ok((channels, colour.unwrap_or(lead)))
    }

    /// The sprites that show inside `out`, in order, `pictures` being the
    /// rectangles the pictures lie on, at `scale`.
    pub(crate) fn shown(
        &self,
        scale: Rational,
        out: Rect,
        pictures: &[Rect],
    ) -> Result<Vec<Shown>, PixlError> {
        let mut shown = Vec::new();
        for s in &self.sprites {
            shown.extend(s.shown(scale, out, pictures)?);
        }
        Ok(shown)
    }
}

impl Sprite {
    /// What of it shows inside `out`, as [`Sprites::shown`] asks.
    fn shown(
        &self,
        scale: Rational,
        out: Rect,
        pictures: &[Rect],
    ) -> Result<Option<Shown>, PixlError> {
        if self.opacity <= 0.0 {
            return Ok(None);
        }
        let picture = self.picture as usize;
        let rect = pictures[picture];
        let part = self.part.map(|p| p.scaled(scale));
        // The part as a cut of the picture.
        let window = part.map_or(rect, |p| rect.intersect(p));
        if window.is_empty() {
            return Ok(None);
        }
        let shift = part.map_or((0, 0), |p| (p.x, p.y));
        let plane = Rect::new(
            window.x - shift.0,
            window.y - shift.1,
            window.width,
            window.height,
        );
        let map = self.map(scale);
        // `Place`'s extent: nothing is drawn past it.
        let area = map.extent(plane)?.intersect(out);
        Ok((!area.is_empty()).then_some(Shown {
            picture,
            opacity: self.opacity,
            window,
            shift,
            map,
            area,
        }))
    }
}

impl Op for Sprites {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("under", ValueType::Image, Arity::Optional),
            PortSpec::new("pictures", ValueType::Image, Arity::Variadic),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        Place {
            resampler: self.resampler,
        }
        .validate()?;
        for (i, s) in self.sprites.iter().enumerate() {
            let refuse = |leaf: &str, why: &str| {
                Err(PixlError::invalid(&format!("sprites[{i}].{leaf}"), why))
            };
            if !s.transform.iter().all(|v| v.is_finite()) {
                return refuse("transform", "must be finite");
            }
            if inv3(&s.map(Rational::raw(1, 1)).h).is_none() {
                return refuse("transform", "cannot be inverted");
            }
            if !(0.0..=1.0).contains(&s.opacity) {
                return refuse("opacity", "must be in 0..=1");
            }
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let count = cx.inputs.iter().filter(|i| i.port == PICTURES).count();
        if let Some(i) = self
            .sprites
            .iter()
            .position(|s| s.picture as usize >= count)
        {
            return Err(PixlError::invalid(
                &format!("sprites[{i}].picture"),
                format!("the port `pictures` has {count}"),
            ));
        }
        Ok(Some(self.canvas(cx.scale)))
    }

    /// A picture is asked whole: its sprites are anywhere on it.
    fn reach(&self, out: Rect, port: usize, _cx: &PlanCx) -> Reach {
        if port == UNDER {
            Reach::Rect(out)
        } else {
            Reach::Whole
        }
    }

    fn differs(&self, earlier: &NodeKind, cx: &PlanCx) -> Option<Rect> {
        let NodeKind::Sprites(e) = earlier else {
            return None;
        };
        let alike = (self.width, self.height, self.resampler) == (e.width, e.height, e.resampler);
        // With no `under` the first drawn sprite gives the output its
        // channels, everywhere.
        let lead = |n: &Sprites| {
            n.sprites
                .iter()
                .find(|s| s.opacity > 0.0)
                .map(|s| s.picture)
        };
        if !alike || cx.input_extent(UNDER).is_none() && lead(self) != lead(e) {
            return None;
        }
        let pictures = cx
            .inputs
            .iter()
            .filter(|i| i.port == PICTURES)
            .map(|i| i.extent)
            .collect::<Option<Vec<_>>>()?;
        let canvas = self.canvas(cx.scale);
        let mut known = true;
        let rect = unlike(&self.sprites, &e.sprites, |s| {
            let shown = s.shown(cx.scale, canvas, &pictures);
            known &= shown.is_ok();
            let area = shown.ok().flatten().map(|s| s.area);
            area.unwrap_or(Rect::new(0, 0, 0, 0))
        });
        known.then_some(rect)
    }

    fn ink(&self) -> Option<Ink> {
        Some(Ink::Moved(PICTURES))
    }

    /// Where `under` lies and the sprites do.
    fn moved(&self, _from: Rect, cx: &PlanCx) -> Option<Rect> {
        let pictures = cx
            .inputs
            .iter()
            .filter(|i| i.port == PICTURES)
            .map(|i| i.extent)
            .collect::<Option<Vec<_>>>()?;
        let shown = self
            .shown(cx.scale, self.canvas(cx.scale), &pictures)
            .ok()?;
        let marked = shown.iter().map(|s| s.area).chain(cx.input_extent(UNDER));
        Some(marked.reduce(Rect::union).unwrap_or(Rect::new(0, 0, 0, 0)))
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(out) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle to lay on"));
        };
        let under = inputs.image(UNDER);
        let pictures: Vec<&Arc<ImageValue>> = inputs.images(PICTURES).collect();
        let states: Vec<_> = pictures.iter().map(|p| (p.channels, p.colour)).collect();
        let (channels, colour) = self.state(under.map(|u| (u.channels, u.colour)), &states)?;
        let rects: Vec<Rect> = pictures.iter().map(|p| p.rect).collect();
        let shown = self.shown(cx.plan.scale, out, &rects)?;
        let ch = channels as usize;
        let n = out.pixels();
        let (mut rgb, mut alpha) = match under {
            Some(u) => {
                let u = ImageValue::cut_on(u, out, &cx.threads)?;
                let alpha = match &u.alpha {
                    Some(a) => copy_on(a.cpu()?, &cx.threads),
                    None => vec![1.0; n],
                };
                (copy_on(u.rgb.cpu()?, &cx.threads), alpha)
            }
            None => (vec![0.0; n * ch], vec![0.0; n]),
        };

        // One prepared source for each picture and part that is sampled.
        let mut sources: HashMap<(usize, Rect), Bordered> = HashMap::new();
        for s in shown.iter().filter(|s| !s.map.is_identity()) {
            if let Entry::Vacant(e) = sources.entry((s.picture, s.window)) {
                e.insert(Bordered::new(pictures[s.picture], s.window, &cx.threads)?);
            }
        }
        let mut draws = Vec::with_capacity(shown.len());
        for s in &shown {
            let picture = pictures[s.picture];
            let reads = match sources.get(&(s.picture, s.window)) {
                Some(source) if !s.map.is_identity() => Reads::Sample {
                    source,
                    back: s.map.inverse()?,
                    // The border is one pixel left of and above the window.
                    origin: (
                        (s.window.x - s.shift.0 - 1) as f64,
                        (s.window.y - s.shift.1 - 1) as f64,
                    ),
                },
                Some(_) | None => Reads::Copy {
                    colour: picture.rgb.cpu()?,
                    cover: picture.alpha.as_ref().map(Pixels::cpu).transpose()?,
                    rect: picture.rect,
                },
            };
            draws.push((s, picture.channels as usize, reads));
        }

        let width = out.width as usize;
        let mut bins: Vec<Vec<usize>> = vec![Vec::new(); (out.height as usize).div_ceil(TILE)];
        for (k, s) in shown.iter().enumerate() {
            let (y0, y1) = (s.area.y - out.y, s.area.bottom() - out.y);
            for bin in &mut bins[y0 as usize / TILE..(y1 as usize).div_ceil(TILE)] {
                bin.push(k);
            }
        }
        let rows: Vec<_> = rgb
            .chunks_mut((width * TILE * ch).max(1))
            .zip(alpha.chunks_mut((width * TILE).max(1)))
            .map(Mutex::new)
            .enumerate()
            .collect();
        let work = shown.iter().map(|s| s.area.pixels()).sum();
        let (cancel, field) = (cx.cancel, &cx.field);
        let laid = par::map_shared(
            &rows,
            work,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |(band, held), _: &mut (), _| {
                cancel.check(field)?;
                let mut held = held.lock().unwrap_or_else(|e| e.into_inner());
                let (rgb, alpha) = &mut *held;
                let row = Rect::new(
                    out.x,
                    out.y + (band * TILE) as i64,
                    out.width,
                    (alpha.len() / width) as u32,
                );
                let mut point = PointSampler::new(self.resampler);
                for &k in &bins[*band] {
                    let (s, of, reads) = &draws[k];
                    let at = s.area.intersect(row);
                    for y in at.y..at.bottom() {
                        let line = (y - row.y) as usize * width;
                        for x in at.x..at.right() {
                            // The picture's colour, then its alpha.
                            let mut px = [0f32; 4];
                            let a = match reads {
                                Reads::Copy {
                                    colour,
                                    cover,
                                    rect,
                                } => {
                                    let from = (y + s.shift.1 - rect.y) as usize
                                        * rect.width as usize
                                        + (x + s.shift.0 - rect.x) as usize;
                                    px[..*of].copy_from_slice(&colour[from * of..(from + 1) * of]);
                                    cover.map_or(1.0, |a| a[from])
                                }
                                Reads::Sample {
                                    source,
                                    back,
                                    origin,
                                } => {
                                    let ((u, v), scale) = back.at(x as f64 + 0.5, y as f64 + 0.5);
                                    let sample = Sample {
                                        at: [(u - origin.0, v - origin.1); 3],
                                        scale: [scale; 3],
                                    };
                                    point.sample(&source.source(), &sample, &mut px[..of + 1]);
                                    px[*of]
                                }
                            };
                            if *of == 1 {
                                px = [px[0]; 4];
                            }
                            let i = line + (x - row.x) as usize;
                            alpha[i] = lay_over(
                                &mut rgb[i * ch..(i + 1) * ch],
                                &px[..ch],
                                &px[..ch],
                                s.opacity * a,
                                alpha[i],
                            );
                        }
                    }
                }
                Ok::<(), PixlError>(())
            },
        );
        laid.into_iter().collect::<Result<(), _>>()?;
        drop(rows);
        Ok(Value::Image(Arc::new(ImageValue::new(
            out,
            channels,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            colour,
        ))))
    }
}
