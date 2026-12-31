//! A live stroke's state on a device (`graph::live`): the canvas in square
//! pages, each a buffer made when a dab first reaches it. A stamp is one short
//! list of dispatches, submitted and not waited for: per page, its first fill
//! from the finished strokes, then the new dabs laid onto it and shown.
//! Nothing is read back.

use std::collections::HashMap;
use std::sync::Arc;

use super::exec::{Direct, Resident, Run};
use super::kernels::{Layout, Shape, Upload, words};
use super::paint::{PICTURE, canvas_of, erased_layout};
use super::spec::LIVE;
use super::{GpuBuffer, GpuSession};
use crate::color::mask_stroke::StrokePlan;
use crate::error::PixlError;
use crate::graph::nodes::planes::window_of;
use crate::graph::{ImageValue, PlaneValue, Rect};

/// A page's side, in canvas pixels.
const PAGE: i64 = 256;

/// What the state makes of its dabs.
pub(crate) enum Shows {
    Paint {
        colour: [f32; 3],
    },
    Erase {
        opacity: f32,
        backdrop: Arc<ImageValue>,
        mask: Option<Arc<PlaneValue>>,
    },
    /// Each segment in a colour of its own.
    Drag,
}

/// Segments and, for [`Shows::Drag`], each one's colour.
pub(crate) type Dabs<'a> = (&'a StrokePlan, &'a [[f32; 3]]);

/// [`Dabs`] on the device.
struct Laid {
    table: Resident,
    colours: Option<Resident>,
}

/// [`Shows`], its pictures on the device.
#[allow(clippy::large_enum_variant)]
enum Shown {
    Paint {
        colour: [f32; 3],
    },
    Erase {
        opacity: f32,
        backdrop: Resident,
        mask: Option<Resident>,
    },
    Drag,
}

pub(crate) struct DeviceInk {
    session: Arc<GpuSession>,
    canvas: Rect,
    shown: Shown,
    /// The finished strokes.
    earlier: Laid,
    pages: HashMap<(i64, i64), Arc<GpuBuffer>>,
}

/// The segments that reach `on` (not empty) and their colours, uploaded.
fn laid(
    direct: &mut Direct,
    (plan, colours): Dabs<'_>,
    canvas: Rect,
    on: Rect,
) -> Result<Laid, PixlError> {
    let table = plan.table(&window_of(canvas, on), [0, 0]).ok_or_else(|| {
        PixlError::invalid("brush", "the strokes hold more than a GPU word counts")
    })?;
    let mut list = |list: Vec<u32>| {
        direct.upload(&Upload {
            shape: words(list.len(), 1),
            words: list,
        })
    };
    Ok(Laid {
        table: list(table)?,
        colours: match colours.is_empty() {
            true => None,
            false => Some(list(
                colours.iter().flatten().map(|v| v.to_bits()).collect(),
            )?),
        },
    })
}

impl DeviceInk {
    pub(crate) fn new(
        session: &Arc<GpuSession>,
        canvas: [u32; 2],
        shows: Shows,
        earlier: Dabs<'_>,
    ) -> Result<DeviceInk, PixlError> {
        let canvas = canvas_of(canvas);
        let mut direct = Direct::new(session)?;
        let earlier = laid(&mut direct, earlier, canvas, canvas)?;
        let shown = match shows {
            Shows::Paint { colour } => Shown::Paint { colour },
            Shows::Erase {
                opacity,
                backdrop,
                mask,
            } => Shown::Erase {
                opacity,
                backdrop: direct.picture(&backdrop)?,
                mask: mask
                    .map(|m| {
                        direct.upload(&Upload {
                            shape: Shape {
                                rect: m.rect,
                                layout: Layout::Plane { role: m.role },
                            },
                            words: m.data.iter().map(|v| v.to_bits()).collect(),
                        })
                    })
                    .transpose()?,
            },
            Shows::Drag => Shown::Drag,
        };
        direct.submit()?;
        Ok(DeviceInk {
            session: session.clone(),
            canvas,
            shown,
            earlier,
            pages: HashMap::new(),
        })
    }

    /// `new` laid onto the state when `kept`, or only shown over it; the
    /// node's picture on `dirty`, which is not empty and lies on the canvas.
    pub(crate) fn lay(
        &mut self,
        new: Dabs<'_>,
        flow: f32,
        kept: bool,
        dirty: Rect,
    ) -> Result<ImageValue, PixlError> {
        const FILL_COVER: u32 = 0;
        const FILL_DRAG: u32 = 1;
        let mut direct = Direct::new(&self.session)?;
        let new = laid(&mut direct, new, self.canvas, dirty)?;
        let (what, fill, held, layout) = match &self.shown {
            Shown::Paint { .. } => (2, FILL_COVER, 2, PICTURE),
            Shown::Erase { backdrop, .. } => {
                (3, FILL_COVER, 2, erased_layout(backdrop.shape, dirty))
            }
            Shown::Drag => (4, FILL_DRAG, 4, PICTURE),
        };
        let (colour, opacity, backdrop, mask) = match &self.shown {
            Shown::Paint { colour } => (*colour, 1.0, None, None),
            Shown::Erase {
                opacity,
                backdrop,
                mask,
            } => ([0.0; 3], *opacity, Some(backdrop), mask.as_ref()),
            Shown::Drag => ([0.0; 3], 1.0, None, None),
        };
        let out = direct.value(
            Shape {
                rect: dirty,
                layout,
            },
            "a live stroke",
        )?;
        let mut filled = Vec::new();
        for py in dirty.y / PAGE..=(dirty.bottom() - 1) / PAGE {
            for px in dirty.x / PAGE..=(dirty.right() - 1) / PAGE {
                let area = Rect::new(px * PAGE, py * PAGE, PAGE as u32, PAGE as u32)
                    .intersect(self.canvas);
                let over = |what: u32, part: Rect| {
                    LIVE.pack()
                        .u("what", what)
                        .u("keep", u32::from(kept))
                        .i("part_x", part.x as i32)
                        .i("part_y", part.y as i32)
                        .u("part_w", part.width)
                        .i("page_x", area.x as i32)
                        .i("page_y", area.y as i32)
                        .u("page_w", area.width)
                        .f("flow", flow)
                        .v3("colour", colour)
                        .f("opacity", opacity)
                };
                let page = match self.pages.get(&(px, py)) {
                    Some(page) => page.clone(),
                    None => {
                        let page = direct.value(words(area.pixels() * held, 1), "a live stroke")?;
                        direct.run(Run {
                            spec: &LIVE,
                            threads: area.pixels() as u32,
                            dst: &out,
                            sources: [
                                Some(&self.earlier.table),
                                self.earlier.colours.as_ref(),
                                None,
                            ],
                            tmp: Some(&page.buffer),
                            flags: None,
                            fields: over(fill, area),
                        })?;
                        filled.push(((px, py), page.buffer.clone()));
                        page.buffer
                    }
                };
                let part = area.intersect(dirty);
                direct.run(Run {
                    spec: &LIVE,
                    threads: part.pixels() as u32,
                    dst: &out,
                    sources: [Some(&new.table), new.colours.as_ref().or(backdrop), mask],
                    tmp: Some(&page),
                    flags: None,
                    fields: over(what, part),
                })?;
            }
        }
        direct.submit()?;
        self.pages.extend(filled);
        out.as_image()
            .ok_or_else(|| PixlError::invariant("stroke", "a stroke's picture is no image"))
    }
}
