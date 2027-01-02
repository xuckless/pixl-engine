//! How a PSD layer looks, as nodes: its masks as planes, Blend If, its layer
//! effects as PIXL's [layer styles](super::styles) and its fill paints.
//!
//! Photoshop publishes no formula for its blur sizes. PIXL reads a size or a
//! feather of `s` pixels as a Gaussian of sigma `s / 2`, CSS Backgrounds 3's
//! definition of a blur radius.

use super::LowerBuilder;
use super::layered_files::no_meta;
use super::styles::{Laid, reach_of};
use crate::color::cms::{self, SpaceMove};
use crate::color::mask::{MaskMode, RasterMask, RasterRef};
use crate::color::{ColourSpaceRef, RenderingIntent};
use crate::decode::psd::{
    PsdColour, PsdEffect, PsdGradient, PsdMasks, PsdPaint, PsdRamp, PsdRange,
};
use crate::document::{GradientStopPaint, LayerStyle, VectorPaint};
use crate::error::PixlError;
use crate::graph::nodes::comp::alpha_to_plane::AlphaToPlane;
use crate::graph::nodes::comp::blend_range::BlendRange;
use crate::graph::nodes::document::paint_fill::PaintFill;
use crate::graph::nodes::document::path_literal::PathLiteral;
use crate::graph::nodes::document::plane_blur::PlaneBlur;
use crate::graph::nodes::document::vector_fill::VectorFill;
use crate::graph::nodes::document::{DOCUMENT_COLOUR, canvas_rect};
use crate::graph::nodes::pipeline::SourceColour;
use crate::graph::nodes::planes::mask_raster::MaskRaster;
use crate::graph::nodes::planes::plane_combine::PlaneCombine;
use crate::graph::nodes::planes::plane_curve::PlaneCurve;
use crate::graph::nodes::solid::Solid;
use crate::graph::{NodeKind, Rect, Uid};
use crate::image::Image;
use crate::request::{PngCompression, PngFilter, Resampler};

/// What every part of a PSD's lowering reads.
pub(super) struct PsdCx<'a> {
    pub canvas: [u32; 2],
    /// What tags the layers' pictures.
    pub colour: &'a SourceColour,
    pub blend_space: &'a ColourSpaceRef,
}

/// A layer's mask planes: those its effects follow, and those that cut the
/// effects too.
pub(super) struct Cover {
    pub shaping: Vec<Uid>,
    pub hiding: Vec<Uid>,
}

/// A coverage plane feathered and then thinned to `density`.
fn refined(plane: Uid, density: f32, feather: f32, path: &str, b: &mut LowerBuilder) -> Uid {
    let mut at = plane;
    if feather > 0.0 {
        at = b.add(
            &format!("{path}/feather"),
            NodeKind::PlaneBlur(PlaneBlur {
                sigma: feather / 2.0,
            }),
            &[("plane", at)],
            Vec::new(),
        );
    }
    if density < 1.0 {
        at = b.add(
            &format!("{path}/density"),
            NodeKind::PlaneCurve(PlaneCurve {
                values: vec![1.0 - density, 1.0],
            }),
            &[("plane", at)],
            Vec::new(),
        );
    }
    at
}

/// The masks as Coverage planes over the canvas (`frame` gives its geometry).
pub(super) fn mask_planes(
    masks: PsdMasks,
    cx: &PsdCx<'_>,
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
) -> Result<Cover, PixlError> {
    let mut cover = Cover {
        shaping: Vec::new(),
        hiding: Vec::new(),
    };
    let mut put = |plane: Uid, hides: bool| {
        if hides {
            cover.hiding.push(plane);
        } else {
            cover.shaping.push(plane);
        }
    };
    if let Some(mask) = masks.raster {
        let at = format!("{path}/mask");
        let png = crate::encode::png::encode(
            &mask.plane,
            PngCompression::Fast,
            PngFilter::Adaptive,
            &no_meta(),
        )?;
        let raster = b.add(
            &at,
            NodeKind::MaskRaster(MaskRaster {
                raster: RasterMask {
                    source: RasterRef::PngBytes(png),
                    resampler: Resampler::Nearest,
                },
            }),
            &[("frame", frame)],
            Vec::new(),
        );
        put(
            refined(raster, mask.density, mask.feather, &at, b),
            mask.hides_effects,
        );
    }
    if let Some(mask) = masks.vector {
        let at = format!("{path}/vector");
        let shape = b.add(
            &format!("{at}/path"),
            NodeKind::PathLiteral(PathLiteral { path: mask.path }),
            &[],
            Vec::new(),
        );
        let filled = b.add(
            &format!("{at}/fill"),
            NodeKind::VectorFill(VectorFill {
                canvas: cx.canvas,
                paint: VectorPaint::Solid([1.0; 3]),
            }),
            &[("geometry", shape)],
            Vec::new(),
        );
        let plane = alpha_of(filled, &at, b);
        put(
            refined(plane, mask.density, mask.feather, &at, b),
            mask.hides_effects,
        );
    }
    Ok(cover)
}

/// A picture's alpha as a plane.
pub(super) fn alpha_of(picture: Uid, path: &str, b: &mut LowerBuilder) -> Uid {
    b.add(
        &format!("{path}/alpha"),
        NodeKind::AlphaToPlane(AlphaToPlane {}),
        &[("image", picture)],
        Vec::new(),
    )
}

/// Where every plane covers; `None` for no plane.
pub(super) fn intersect(planes: &[Uid], path: &str, b: &mut LowerBuilder) -> Option<Uid> {
    let (&first, rest) = planes.split_first()?;
    Some(rest.iter().enumerate().fold(first, |under, (i, &plane)| {
        b.add(
            &format!("{path}/and[{i}]"),
            NodeKind::PlaneCombine(PlaneCombine {
                mode: MaskMode::Intersect,
            }),
            &[("base", under), ("layer", plane)],
            Vec::new(),
        )
    }))
}

/// One plane per Blend If range, measured on `picture` in the blend space.
pub(super) fn range_planes(
    ranges: &[PsdRange],
    picture: Uid,
    cx: &PsdCx<'_>,
    path: &str,
    b: &mut LowerBuilder,
) -> Vec<Uid> {
    ranges
        .iter()
        .enumerate()
        .map(|(i, r)| {
            b.add(
                &format!("{path}[{i}]"),
                NodeKind::BlendRange(BlendRange {
                    space: cx.blend_space.clone(),
                    weights: r.weights,
                    range: r.range,
                }),
                &[("image", picture)],
                Vec::new(),
            )
        })
        .collect()
}

/// `paint` over the whole canvas: a fill layer's picture.
pub(super) fn fill_picture(
    paint: VectorPaint,
    cx: &PsdCx<'_>,
    path: &str,
    b: &mut LowerBuilder,
) -> Uid {
    let opaque = b.add(
        &format!("{path}/whole"),
        NodeKind::Solid(Solid {
            rect: canvas_rect(cx.canvas),
            rgb: [0.0; 3],
            alpha: 1.0,
            colour: DOCUMENT_COLOUR,
        }),
        &[],
        Vec::new(),
    );
    let coverage = alpha_of(opaque, path, b);
    b.add(
        &format!("{path}/paint"),
        NodeKind::PaintFill(PaintFill {
            canvas: cx.canvas,
            paint,
        }),
        &[("coverage", coverage)],
        Vec::new(),
    )
}

impl PsdCx<'_> {
    /// A file's colour as linear PixlRGB; `None` for an RGB colour in a grey
    /// blend space.
    fn linear(&self, colour: PsdColour) -> Result<Option<[f32; 3]>, PixlError> {
        let grey = self.blend_space.is_grey();
        let mut values = match colour {
            PsdColour::Lab(lab) => {
                let rgb = crate::print::lab_to_linear(&lab)?;
                return Ok(Some([rgb[0], rgb[1], rgb[2]]));
            }
            PsdColour::Rgb(_) if grey => return Ok(None),
            PsdColour::Rgb(v) => v.to_vec(),
            PsdColour::Grey(v) => vec![v; if grey { 1 } else { 3 }],
        };
        let channels = values.len() as u8;
        SpaceMove::out_of_named(
            self.blend_space,
            channels,
            RenderingIntent::RelativeColorimetric,
            false,
        )?
        .apply(&mut values, 1)?;
        let last = values.len() - 1;
        Ok(Some([0, 1, 2].map(|i| values[i.min(last)])))
    }

    /// A file's paint as a document's, for a layer covering `covers`.
    pub(super) fn paint(
        &self,
        paint: PsdPaint,
        covers: Rect,
    ) -> Result<Option<VectorPaint>, PixlError> {
        Ok(match paint {
            PsdPaint::Colour(c) => self.linear(c)?.map(VectorPaint::Solid),
            PsdPaint::Gradient(g) => self.gradient(&g, covers)?,
            PsdPaint::Pattern { tile, scale } => {
                self.pattern(tile)?.map(|source| VectorPaint::Pattern {
                    source,
                    scale: [scale; 2],
                })
            }
        })
    }

    /// The gradient laid over its box: a line through the box's centre at the
    /// angle, as long as CSS Images 3's gradient line; a radial one reaches
    /// half that length. Colours mix in light.
    fn gradient(&self, g: &PsdGradient, covers: Rect) -> Result<Option<VectorPaint>, PixlError> {
        let mut stops = Vec::with_capacity(g.stops.len());
        for &(position, colour) in &g.stops {
            let Some(colour) = self.linear(colour)? else {
                return Ok(None);
            };
            let position = if g.reverse { 1.0 - position } else { position };
            stops.push(GradientStopPaint { position, colour });
        }
        if g.reverse {
            stops.reverse();
        }
        stops.dedup_by(|next, kept| next.position <= kept.position);
        let on = if g.align {
            covers
        } else {
            canvas_rect(self.canvas)
        };
        let (w, h) = (on.width as f32, on.height as f32);
        let centre = [
            on.x as f32 + w * (0.5 + g.offset[0]),
            on.y as f32 + h * (0.5 + g.offset[1]),
        ];
        let (sin, cos) = g.angle_degrees.to_radians().sin_cos();
        let half = (cos.abs() * w + sin.abs() * h) / 2.0 * g.scale;
        if !(half > 0.0 && half <= 1_000_000.0) {
            return Ok(None);
        }
        Ok(Some(match g.ramp {
            PsdRamp::Linear => VectorPaint::LinearGradient {
                stops,
                start: [centre[0] - cos * half, centre[1] + sin * half],
                end: [centre[0] + cos * half, centre[1] - sin * half],
            },
            PsdRamp::Radial => VectorPaint::RadialGradient {
                stops,
                centre,
                radius: half,
            },
        }))
    }

    /// A pattern tile as a picture in the blend space: a grey tile under an
    /// RGB space is three equal channels; `None` for an RGB tile under a grey
    /// one.
    fn pattern(&self, mut tile: Image) -> Result<Option<RasterRef>, PixlError> {
        match (tile.channels, self.blend_space.is_grey()) {
            (1, false) => {
                tile.data = tile.data.iter().flat_map(|&v| [v; 3]).collect();
                tile.channels = 3;
            }
            (3, true) => return Ok(None),
            _ => {}
        }
        tile.meta.icc = Some(cms::icc_bytes(&cms::profile_for(self.blend_space)?)?);
        let png = crate::encode::png::encode(
            &tile,
            PngCompression::Fast,
            PngFilter::Adaptive,
            &tile.meta,
        )?;
        Ok(Some(RasterRef::PngBytes(png)))
    }

    /// The effects as layer styles, bottom first, for a layer covering
    /// `covers`. One PIXL cannot paint or bound is noted under `path`.
    pub(super) fn styles(
        &self,
        effects: Vec<PsdEffect>,
        covers: Rect,
        path: &str,
        notes: &mut Vec<String>,
    ) -> Result<Vec<Laid>, PixlError> {
        let mut out = Vec::new();
        for effect in effects {
            let (style, strength) = match effect {
                PsdEffect::DropShadow {
                    colour,
                    opacity,
                    angle_degrees,
                    distance,
                    size,
                } => {
                    // The shadow falls away from the light; y is down here.
                    let (sin, cos) = angle_degrees.to_radians().sin_cos();
                    let style = self.linear(colour)?.map(|colour| LayerStyle::DropShadow {
                        colour,
                        opacity,
                        offset: [-cos * distance, sin * distance],
                        radius: size / 2.0,
                    });
                    (style, [1.0; 2])
                }
                PsdEffect::OuterGlow {
                    colour,
                    opacity,
                    size,
                } => {
                    let style = self.linear(colour)?.map(|colour| LayerStyle::OuterGlow {
                        colour,
                        opacity,
                        radius: size / 2.0,
                    });
                    (style, [1.0; 2])
                }
                PsdEffect::InnerGlow {
                    colour,
                    opacity,
                    size,
                } => {
                    let style = self.linear(colour)?.map(|colour| LayerStyle::InnerGlow {
                        colour,
                        opacity,
                        radius: size / 2.0,
                    });
                    (style, [1.0; 2])
                }
                PsdEffect::Stroke {
                    paint,
                    opacity,
                    width,
                    align,
                } => {
                    let style = self.paint(paint, covers)?.map(|paint| LayerStyle::Stroke {
                        width,
                        paint,
                        align,
                    });
                    (style, [opacity; 2])
                }
                PsdEffect::Overlay { paint, opacity } => {
                    let style = self
                        .paint(paint, covers)?
                        .map(|paint| LayerStyle::OverlayFill { paint });
                    (style, [opacity; 2])
                }
                PsdEffect::Bevel {
                    size,
                    highlight,
                    shadow,
                    angle_degrees,
                } => {
                    let colours = self.linear(highlight.0)?.zip(self.linear(shadow.0)?);
                    let style =
                        colours
                            .filter(|_| size > 0.0)
                            .map(|(high, low)| LayerStyle::Bevel {
                                size: size / 2.0,
                                highlight: high,
                                shadow: low,
                                angle_degrees: (360.0 - angle_degrees).rem_euclid(360.0),
                            });
                    (style, [highlight.1, shadow.1])
                }
            };
            match style {
                Some(style) if reach_of(&style, "effect").is_ok() => {
                    out.push(Laid { style, strength });
                }
                Some(_) | None => notes.push(format!(
                    "{path}: not applied: an effect PIXL cannot paint (its colour or its size)"
                )),
            }
        }
        Ok(out)
    }
}
