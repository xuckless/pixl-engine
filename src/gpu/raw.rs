//! The RAW develop on the device: `RawDevelop`'s packer. The scene develop is
//! decided where the CPU decides it (`raw_scene::decide`) and its steps are
//! `raw::bands`'s and `demosaic`'s, transcribed (`ops/raw_*.wgsl`) over the
//! whole area instead of band by band:
//!
//! scale → (the opposed chroma, or Diffused's field) → repair and white
//! balance → (the opposed rebuild) → PPG, AHD, Markesteijn or cell means →
//! the finish: highlights, camera → linear PixlRGB, a DCP's tables, upright.
//!
//! The mosaic is uploaded as it is stored; nothing comes back but three
//! counts for the report's line. Every kernel works at a pixel's own place in
//! the area, so a region is the whole develop, cut, and only its pixels are
//! demosaiced.
//!
//! **A learned demosaic** runs where the caller put it, on its ONNX Runtime
//! provider, with the mosaic steps before it on the CPU (`raw_scene::
//! learned_demosaic`, one arithmetic with the CPU's develop). Its camera RGB
//! is uploaded and the finish runs here, so the edits after it chain on the
//! device.

use super::kernels::{Basis, Threads, Upload, Words, words};
use super::kernels::{Buf, Count, GpuCx, GpuKernel, GpuWork, KernelStep, Layout, Shape, Step};
use super::spec::{
    MOSAIC_TILE_WORDS, OpSpec, Pack, RAW_AHD, RAW_BALANCE, RAW_CELLS, RAW_DIFFERENCE, RAW_DIFFUSED,
    RAW_FINISH, RAW_MARKESTEIJN, RAW_MEDIAN, RAW_OPPOSED, RAW_PPG, RAW_SCALE,
};
use crate::color::mask::MaskBounds;
use crate::color::{ColourSpaceRef, hdr, pixlrgb};
use crate::demosaic::{self, Bayer, ahd::LabFrom};
use crate::error::PixlError;
use crate::framing::Orientation;
use crate::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode, line, orientation};
use crate::graph::nodes::pipeline::{SourceColour, renamed};
use crate::graph::{ColourState, ImagePlanes, Rect, Referred, Value};
use crate::raw::bands::{Counts, MosaicStep, Rebuild};
use crate::raw::sensor::{Area, Levels, SampleData};
use crate::raw_scene::{self, SceneDevelop, SceneSteps};
use crate::request::Highlights;

/// Photosites, or sums, one thread of the opposed chroma's tree adds.
const SPAN: u32 = 256;
/// Rows an AHD window keeps, and the photosites it reads beyond them
/// (`raw_ahd.wgsl`'s margin).
const AHD_ROWS: usize = 256;
const AHD_MARGIN: usize = 3;
/// The scratch of an AHD window, in its own size.
const AHD_PLANES: u64 = 16;
/// The median's passes, each reading one photosite further.
const MEDIANS: usize = demosaic::ahd::REACH - 5;
/// A Markesteijn tile's photosites, and its scratch in tiles.
const TILE: u32 = 512 * 512;
const TILE_PLANES: u64 = 32;
/// The band at the area's edge no Markesteijn tile reaches.
const BORDER: usize = 8;
/// The Diffused field's blocks, a side.
const BLOCK: usize = 6;

/// Camera RGB over `rect`.
fn camera(rect: Rect) -> Shape {
    Shape {
        rect,
        layout: Layout::Image {
            channels: 3,
            alpha: false,
            colour: SCENE,
            basis: Basis::WORKING,
        },
    }
}

/// What a scene develop's pixels are, as the CPU's node states it.
const SCENE: ColourState = ColourState {
    headroom_nits: None,
    referred: Referred::Scene,
    unbounded: true,
};

/// The node's work as it is laid out: the scene it develops, and the steps so
/// far.
struct Develop<'a> {
    scene: &'a SceneDevelop<'a, 'a>,
    tile: [u32; MOSAIC_TILE_WORDS as usize],
    work: GpuWork,
}

impl Develop<'_> {
    fn area(&self) -> (usize, usize) {
        (self.scene.plan.area.width, self.scene.plan.area.height)
    }

    fn buffer(&mut self, shape: Shape) -> Buf {
        self.work.buffers.push(shape);
        Buf::Work(self.work.buffers.len() - 1)
    }

    fn upload(&mut self, shape: Shape, words: Vec<u32>) -> Buf {
        self.work.uploads.push(Upload {
            shape,
            words: Words::Made(words),
        });
        Buf::Upload(self.work.uploads.len() - 1)
    }

    /// `spec`'s fields with the template's own packed.
    fn pack(&self, spec: &'static OpSpec) -> Pack {
        let (tw, th) = self.scene.cfa.size();
        let (w, h) = self.area();
        let gains = self.scene.plan.multipliers.as_deref();
        spec.pack()
            .u("tile_w", tw as u32)
            .u("tile_h", th as u32)
            .bits("tile", &self.tile)
            .u("w", w as u32)
            .u("h", h as u32)
            .v3(
                "gains",
                std::array::from_fn(|c| gains.and_then(|g| g.get(c)).copied().unwrap_or(1.0)),
            )
    }

    fn step<const N: usize>(
        &mut self,
        spec: &'static OpSpec,
        dst: &Buf,
        threads: Threads,
        sources: [&Buf; N],
        fields: Pack,
    ) -> Result<(), PixlError> {
        let mut bound = sources.into_iter().cloned();
        self.work.steps.push(Step::Kernel(KernelStep {
            spec,
            entry: "main",
            threads,
            dst: dst.clone(),
            sources: [bound.next(), bound.next(), bound.next()],
            fields: fields.done()?,
        }));
        Ok(())
    }

    /// The stored samples between their levels, into a plane of the area.
    fn scaled(&mut self) -> Result<Buf, PixlError> {
        let sensor = self.scene.plan.sensor;
        let (samples, is_float) = match &sensor.samples.data {
            SampleData::U16(d) => {
                let mut packed = vec![0u32; d.len().div_ceil(2)];
                bytemuck::cast_slice_mut::<u32, u16>(&mut packed)[..d.len()].copy_from_slice(d);
                (packed, 0)
            }
            SampleData::F32(d) => (bytemuck::cast_slice::<f32, u32>(d).to_vec(), 1),
        };
        let samples = self.upload(words(samples.len(), 1), samples);
        let levels = level_words(&sensor.black, &sensor.white);
        let levels = self.upload(words(levels.len(), 1), levels);
        let (w, h) = self.area();
        let dst = self.buffer(words(w, h));
        let fields = self
            .pack(&RAW_SCALE)
            .u("x0", self.scene.plan.area.x as u32)
            .u("y0", self.scene.plan.area.y as u32)
            .u("stride", sensor.samples.stride as u32)
            .u("per_pixel", sensor.samples.per_pixel as u32)
            .u("is_float", is_float);
        self.step(
            &RAW_SCALE,
            &dst,
            Threads::Destination,
            [&samples, &levels],
            fields,
        )?;
        Ok(dst)
    }

    /// The opposed chroma: each colour's sum and count over the area, as a
    /// tree of [`SPAN`].
    fn chroma(&mut self, scaled: &Buf) -> Result<Buf, PixlError> {
        let (w, h) = self.area();
        let (mut from, mut items, mut pass) = (scaled.clone(), (w * h) as u32, 0);
        loop {
            let threads = items.div_ceil(SPAN);
            let sums = self.buffer(words(6 * threads as usize, 1));
            let fields = self
                .pack(&RAW_OPPOSED)
                .u("pass", pass)
                .u("items", items)
                .u("span", SPAN);
            self.step(
                &RAW_OPPOSED,
                &sums,
                Threads::Count(threads),
                [&from],
                fields,
            )?;
            if threads <= 1 {
                return Ok(sums);
            }
            (from, items, pass) = (sums, threads, 1);
        }
    }

    /// The Diffused step's field, and where the finish reads it.
    fn field(&mut self, scaled: &Buf) -> Result<Option<Field>, PixlError> {
        let Some(cell) = crate::raw::bands::cell_grid(self.scene.plan.sensor) else {
            return Ok(None);
        };
        let area = self.scene.plan.area;
        // The blocks lie on the cell grid, the first at or before the area.
        let before = |a: usize, o: usize| (a as i64 - o as i64).rem_euclid(BLOCK as i64);
        let (dx, dy) = (before(area.x, cell.ox), before(area.y, cell.oy));
        let blocks = |len: usize, d: i64| ((len as i64 + d) as u32).div_ceil(BLOCK as u32);
        let (bw, bh) = (blocks(area.width, dx), blocks(area.height, dy));
        // Each level's place and size, down to one cell.
        let mut levels = vec![(0u32, bw, bh)];
        let mut end = 4 * bw * bh;
        while let Some(&(_, w, h)) = levels.last().filter(|(_, w, h)| w * h > 1) {
            let (w, h) = (w.div_ceil(2), h.div_ceil(2));
            levels.push((end, w, h));
            end += 4 * w * h;
        }
        let clip_at = end;
        let dst = self.buffer(words((clip_at + 3 * bw * bh) as usize, 1));
        let last = levels.len() - 1;
        // The blocks; every level from the finer; the last from neutral;
        // every level back from the coarser.
        let passes = std::iter::once((0, 0))
            .chain((0..last).map(|k| (1, k)))
            .chain([(3, last)])
            .chain((0..last).rev().map(|k| (2, k)));
        for (pass, k) in passes {
            let (at, w, h) = levels[k];
            let to = levels.get(k + 1).map_or(0, |l| l.0);
            let threads = match pass {
                1 => w.div_ceil(2) * h.div_ceil(2),
                _ => w * h,
            };
            let fields = self
                .pack(&RAW_DIFFUSED)
                .u("pass", pass)
                .i("x0", -dx as i32)
                .i("y0", -dy as i32)
                .u("level_w", w)
                .u("level_h", h)
                .u("at", at)
                .u("to", to)
                .u("clip_at", clip_at);
            self.step(
                &RAW_DIFFUSED,
                &dst,
                Threads::Count(threads),
                [scaled],
                fields,
            )?;
        }
        let ((x, y), pitch) = self.scene.centres();
        let half = pitch as f32 / 2.0;
        Ok(Some(Field {
            buf: dst,
            centre: [
                ((x - area.x) as i64 + dx) as f32 + half,
                ((y - area.y) as i64 + dy) as f32 + half,
            ],
            pitch: pitch as f32,
            blocks: (bw, bh),
            clip_at,
        }))
    }

    /// The scaled mosaic with its defects repaired (`bands::repair_defects`),
    /// on the sensor's own scale: what every later step reads.
    fn repaired(&mut self, scaled: &Buf) -> Result<Buf, PixlError> {
        let (w, h) = self.area();
        let dst = self.buffer(words(w, h));
        let fields = self
            .pack(&RAW_BALANCE)
            .i("radius", self.scene.plan.repair_radius() as i32)
            .u("then", 0);
        self.step(&RAW_BALANCE, &dst, Threads::Destination, [scaled], fields)?;
        Ok(dst)
    }

    /// The repaired mosaic balanced and through its highlight step, written
    /// over `free`; the repaired plane is free after it.
    fn balanced(
        &mut self,
        repaired: Buf,
        free: Buf,
        chroma: Option<Buf>,
    ) -> Result<(Buf, Buf), PixlError> {
        let then = match self.scene.plan.step {
            MosaicStep::Count { clamp: false } => Some(1),
            MosaicStep::Count { clamp: true } => Some(2),
            MosaicStep::Opposed => None,
            MosaicStep::None => {
                return Err(PixlError::invariant(
                    "raw",
                    "a scene develop always states its highlight step",
                ));
            }
        };
        match (then, chroma) {
            (Some(then), None) => {
                // Radius 0: the repair has run.
                let fields = self.pack(&RAW_BALANCE).i("radius", 0).u("then", then);
                self.step(
                    &RAW_BALANCE,
                    &free,
                    Threads::Destination,
                    [&repaired],
                    fields,
                )?;
            }
            (None, Some(chroma)) => {
                let fields = self
                    .pack(&RAW_OPPOSED)
                    .u("pass", 2)
                    .u("items", 0)
                    .u("span", 0);
                self.step(
                    &RAW_OPPOSED,
                    &free,
                    Threads::Destination,
                    [&repaired, &chroma],
                    fields,
                )?;
            }
            (Some(_), Some(_)) | (None, None) => {
                return Err(PixlError::invariant(
                    "raw",
                    "the opposed chroma belongs to the opposed step alone",
                ));
            }
        }
        Ok((free, repaired))
    }

    /// PPG of the area's `rect`.
    fn ppg(&mut self, mosaic: &Buf, spare: &Buf, rect: Rect) -> Result<Buf, PixlError> {
        let dst = self.buffer(camera(rect));
        let green = self.pack(&RAW_PPG).u("pass", 0);
        self.step(&RAW_PPG, spare, Threads::Destination, [mosaic], green)?;
        let rest = self.pack(&RAW_PPG).u("pass", 1);
        self.step(&RAW_PPG, &dst, Threads::Destination, [mosaic, spare], rest)?;
        Ok(dst)
    }

    /// AHD of the area's `rect`, in windows of rows, then its medians, whose
    /// planes take the mosaic's place.
    fn ahd(
        &mut self,
        mosaic: &Buf,
        spare: &Buf,
        rect: Rect,
        lab: LabFrom,
    ) -> Result<Buf, PixlError> {
        let (w, h) = self.area();
        // The medians read one photosite further each: what they get wrong
        // at this rectangle's edge stays outside `rect`.
        let m = MEDIANS as i64;
        let rect = Rect::new(
            rect.x - m,
            rect.y - m,
            rect.width + 2 * MEDIANS as u32,
            rect.height + 2 * MEDIANS as u32,
        )
        .intersect(Rect::new(0, 0, w as u32, h as u32));
        let dst = self.buffer(camera(rect));
        let bw = rect.width + 2 * AHD_MARGIN as u32;
        for y in (0..rect.height).step_by(AHD_ROWS) {
            let bh = (rect.height - y).min(AHD_ROWS as u32) + 2 * AHD_MARGIN as u32;
            self.work.scratch = self
                .work
                .scratch
                .max(AHD_PLANES * u64::from(bw) * u64::from(bh));
            for pass in 0..4 {
                let fields = self
                    .pack(&RAW_AHD)
                    .u("pass", pass)
                    .i("x0", (rect.x - AHD_MARGIN as i64) as i32)
                    .i("y0", (rect.y + i64::from(y) - AHD_MARGIN as i64) as i32)
                    .u("bw", bw)
                    .u("bh", bh)
                    .m3("to_xyz", lab.m)
                    .v3("white", lab.white);
                self.step(&RAW_AHD, &dst, Threads::Count(bw * bh), [mosaic], fields)?;
            }
        }
        for _ in 0..MEDIANS {
            for (channel, plane) in [(0, spare), (2, mosaic)] {
                let fields = self.pack(&RAW_DIFFERENCE).u("channel", channel);
                let threads = Threads::Count(rect.pixels() as u32);
                self.step(&RAW_DIFFERENCE, plane, threads, [&dst], fields)?;
            }
            let fields = self.pack(&RAW_MEDIAN);
            self.step(
                &RAW_MEDIAN,
                &dst,
                Threads::Destination,
                [spare, mosaic],
                fields,
            )?;
        }
        Ok(dst)
    }

    /// Markesteijn's demosaic of the area's `rect`: the CPU's own tiles that
    /// write into it, then the band at the area's edge.
    fn markesteijn(
        &mut self,
        mosaic: &Buf,
        rect: Rect,
        to_xyz: [[f32; 3]; 3],
    ) -> Result<Buf, PixlError> {
        let (hex, solitary) = demosaic::xtrans_hexagons(&self.scene.cfa).ok_or_else(|| {
            PixlError::unsupported(
                "raw scene develop",
                "the colour filter array is not X-Trans",
            )
        })?;
        let hex: Vec<u32> = hex
            .iter()
            .flatten()
            .flatten()
            .map(|&(v, h)| ((v + 128) as u32) << 8 | (h + 128) as u32)
            .collect();
        let (w, h) = self.area();
        let dst = self.buffer(camera(rect));
        let over = |len: usize, from: i64, n: u32| -> Vec<usize> {
            demosaic::xtrans_tile_rows(len)
                .into_iter()
                .filter(|(_, out)| {
                    (out.start as i64) < from + i64::from(n) && from < out.end as i64
                })
                .map(|(start, _)| start)
                .collect()
        };
        // Below three borders a side the area is all border, as on the CPU.
        let whole = w < 3 * BORDER || h < 3 * BORDER;
        let tiles: Vec<(usize, usize)> = match whole {
            true => Vec::new(),
            false => {
                let lefts = over(w, rect.x, rect.width);
                over(h, rect.y, rect.height)
                    .into_iter()
                    .flat_map(|top| lefts.iter().map(move |&left| (top, left)))
                    .collect()
            }
        };
        let band = if whole { w.max(h) } else { BORDER };
        if !tiles.is_empty() {
            self.work.scratch = TILE_PLANES * u64::from(TILE);
        }
        let steps = tiles
            .into_iter()
            .flat_map(|at| (0..8).map(move |pass| (pass, at, Threads::Count(TILE))))
            .chain([(8, (0, 0), Threads::Destination)]);
        for (pass, (top, left), threads) in steps {
            let fields = self
                .pack(&RAW_MARKESTEIJN)
                .u("pass", pass)
                .u("top", top as u32)
                .u("left", left as u32)
                .u("solitary_row", solitary.0 as u32)
                .u("solitary_col", solitary.1 as u32)
                .bits("hex", &hex)
                .m3("to_xyz", to_xyz)
                .u("band", band as u32);
            self.step(&RAW_MARKESTEIJN, &dst, threads, [mosaic], fields)?;
        }
        Ok(dst)
    }

    /// The finish into the output: `camera` holds the kept frame's column 0
    /// and row 0 at `offset`.
    fn finish(
        &mut self,
        camera: &Buf,
        offset: (usize, usize),
        orientation: Orientation,
        field: Option<Field>,
    ) -> Result<(), PixlError> {
        let keep = self.scene.plan.keep;
        // An area with no field is one nothing clipped in.
        let after = match (self.scene.highlights, &field) {
            (Highlights::Clip, _) => 1,
            (Highlights::Blend, _) => 2,
            (Highlights::Diffused, Some(_)) => 3,
            (Highlights::Diffused, None)
            | (Highlights::Unclipped | Highlights::InpaintOpposed, _) => 0,
        };
        let (tables, (to_prophoto, from_prophoto)) = match &self.scene.tables {
            Some(t) => {
                let (n, entries) = table_words(t);
                (Some((n, entries)), t.matrices())
            }
            None => (None, ([[0.0; 3]; 3], [[0.0; 3]; 3])),
        };
        let count = tables.as_ref().map_or(0, |(n, _)| *n);
        let tables = tables.map(|(_, w)| self.upload(words(w.len(), 1), w));
        let (centre, pitch, blocks, clip_at) =
            field.as_ref().map_or(([0.0; 2], 1.0, (1, 1), 0), |f| {
                (f.centre, f.pitch, f.blocks, f.clip_at)
            });
        let fields = self
            .pack(&RAW_FINISH)
            .u("orientation", u32::from(orientation.exif()))
            .u("kept_w", keep.width as u32)
            .u("kept_h", keep.height as u32)
            .i("off_x", offset.0 as i32)
            .i("off_y", offset.1 as i32)
            .u("after", after)
            .m3("to_working", self.scene.to_working)
            .u("tables", count)
            .m3("to_prophoto", to_prophoto)
            .m3("from_prophoto", from_prophoto)
            .v2("centre", centre)
            .f("pitch", pitch)
            .u("blocks_w", blocks.0)
            .u("blocks_h", blocks.1)
            .u("clip_at", clip_at)
            .done()?;
        self.work.steps.push(Step::Kernel(KernelStep {
            spec: &RAW_FINISH,
            entry: "main",
            threads: Threads::Destination,
            dst: Buf::Output,
            sources: [Some(camera.clone()), tables, field.map(|f| f.buf)],
            fields,
        }));
        Ok(())
    }
}

/// The Diffused field on the device, and how a kept pixel finds its place in
/// it: the first pixel's centre from the first block's corner, and the step
/// to the next, in photosites.
struct Field {
    buf: Buf,
    centre: [f32; 2],
    pitch: f32,
    blocks: (u32, u32),
    clip_at: u32,
}

/// Both levels as `raw_scale.wgsl` reads them: two headers of seven words,
/// then each tile's first sample a photosite and the per-row and per-column
/// deltas.
fn level_words(black: &Levels, white: &Levels) -> Vec<u32> {
    let mut head = Vec::with_capacity(14);
    let mut body: Vec<u32> = Vec::new();
    for l in [black, white] {
        let mut put = |v: &mut dyn Iterator<Item = f32>| -> [u32; 2] {
            let at = body.len();
            body.extend(v.map(f32::to_bits));
            [(body.len() - at) as u32, 14 + at as u32]
        };
        let tile = put(&mut l.values.iter().step_by(l.samples.max(1)).copied());
        let rows = put(&mut l.rows.iter().flatten().copied());
        let cols = put(&mut l.cols.iter().flatten().copied());
        head.extend([l.width as u32, l.height as u32, tile[1]]);
        head.extend(rows.into_iter().chain(cols));
    }
    head.extend(body);
    head
}

/// A DCP's tables as `raw_finish.wgsl` reads them, and how many.
fn table_words(tables: &crate::raw::look::ProfileTables) -> (u32, Vec<u32>) {
    let list: Vec<_> = tables.tables().collect();
    let mut head = Vec::with_capacity(5 * list.len());
    let mut body = Vec::new();
    for (t, srgb) in &list {
        head.extend([
            t.hue_divisions as u32,
            t.sat_divisions as u32,
            t.val_divisions as u32,
            u32::from(*srgb),
            (5 * list.len() + body.len()) as u32,
        ]);
        body.extend(t.entries.iter().flatten().map(|v| v.to_bits()));
    }
    head.extend(body);
    (list.len() as u32, head)
}

/// The filter array's tile, two bits a photosite, or `None` when it is
/// larger than any sensor PIXL demosaics has.
fn tile_words(cfa: &demosaic::Cfa) -> Option<[u32; MOSAIC_TILE_WORDS as usize]> {
    let (w, h) = cfa.size();
    let mut out = [0u32; MOSAIC_TILE_WORDS as usize];
    for k in 0..w * h {
        *out.get_mut(k / 16)? |= (cfa.colour(k / w, k % w) as u32) << (2 * (k % 16));
    }
    Some(out)
}

pub(crate) fn raw_develop(r: &RawDevelop, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (white_balance, highlights, colour, demosaic) = match &r.mode {
        RawDevelopMode::Clamped { .. } => {
            return Ok(GpuKernel::none(
                "RawDevelopMode::Clamped makes 16-bit samples; use RawDevelopMode::Scene",
            ));
        }
        RawDevelopMode::Scene {
            denoise: Some(_), ..
        } => {
            return Ok(GpuKernel::none(
                "the wavelet denoise measures the whole developed frame; use a MosaicDenoise node before the develop, or none",
            ));
        }
        RawDevelopMode::Scene {
            white_balance,
            highlights,
            denoise: None,
            colour,
            demosaic,
        } => (*white_balance, *highlights, colour, demosaic),
    };
    match &r.colour {
        SourceColour::Embedded
        | SourceColour::Stated {
            space: ColourSpaceRef::LinearPixlRgb,
        } => {}
        SourceColour::Stated { .. } | SourceColour::Hlg { .. } => {
            return Ok(GpuKernel::none(
                "a scene develop is linear PixlRGB; another stated colour is converted on the CPU",
            ));
        }
    }
    let Some(Value::Mosaic(m)) = cx.plan.value(0) else {
        return Err(PixlError::invariant(cx.field, "no mosaic to develop"));
    };
    let steps = SceneSteps {
        white_balance,
        highlights,
        crop: m.frame.crop,
        denoise: None,
        resolution: m.frame.resolution,
        mosaic_denoise: None,
        demosaic,
        cut: None,
    };
    let old = |e| renamed(e, "raw", "mode");
    let scene = raw_scene::decide(&m.sensor, &steps, colour).map_err(old)?;
    let Some(tile) = tile_words(&scene.cfa) else {
        return Ok(GpuKernel::none(
            "the filter array's tile is past 48 photosites",
        ));
    };
    let turn = orientation(m);
    let keep = scene.plan.keep;
    // The kept pixels under the node's rectangle, before they are turned.
    let made = turn
        .rect_before(
            MaskBounds {
                x: cx.out.x.max(0) as u32,
                y: cx.out.y.max(0) as u32,
                width: cx.out.width,
                height: cx.out.height,
            },
            (keep.width as u32, keep.height as u32),
        )
        .ok_or_else(|| PixlError::invariant(cx.field, "a develop of no pixel"))?;
    let kept = Rect::new(made.x.into(), made.y.into(), made.width, made.height);
    let in_area = Rect::new(
        kept.x + keep.x as i64,
        kept.y + keep.y as i64,
        kept.width,
        kept.height,
    );
    let planes = match (
        scene.camera_planes(),
        hdr::primaries_of_space(&ColourSpaceRef::LinearPixlRgb),
    ) {
        (Some(c), Some(p)) => ImagePlanes::Camera(crate::metadata::CameraPlanes {
            to_frame: c
                .to_working(pixlrgb::from_primaries(p))
                .map(|r| r.map(|v| v as f32)),
            clipped_pixels: c.clipped_pixels,
        }),
        (Some(_), None) | (None, _) => ImagePlanes::Frame,
    };
    let mut d = Develop {
        scene: &scene,
        tile,
        work: GpuWork::of(Layout::Image {
            channels: 3,
            alpha: false,
            colour: SCENE,
            basis: Basis {
                planes,
                ..Basis::WORKING
            },
        }),
    };
    // What the host counted, when the mosaic steps ran there.
    let mut host = Counts::default();
    let diffused = highlights == Highlights::Diffused;
    let (camera, offset, field) = match scene.learned {
        Some(dm) => {
            let mut px: Vec<u32> = Vec::with_capacity(3 * kept.pixels());
            let whole = Rect::new(0, 0, keep.width as u32, keep.height as u32);
            let cut = (kept != whole).then_some(Area {
                x: made.x as usize,
                y: made.y as usize,
                width: made.width as usize,
                height: made.height as usize,
            });
            (host, _) = raw_scene::learned_demosaic(
                dm,
                &scene.plan,
                &scene.cfa,
                cut,
                cx.threads,
                cx.cancel,
                crate::ai::session::Sessions::of(&cx.plan.resources.model_sessions),
                &mut |_, _, band| {
                    for row in band.chunks_exact(3 * keep.width) {
                        let row = &row[3 * made.x as usize..3 * (made.x + made.width) as usize];
                        px.extend(row.iter().map(|v| v.to_bits()));
                    }
                    Ok(())
                },
            )
            .map_err(old)?;
            let camera = d.upload(camera(kept), px);
            let field = match diffused {
                true => {
                    let scaled = d.scaled()?;
                    let repaired = d.repaired(&scaled)?;
                    d.field(&repaired)?
                }
                false => None,
            };
            (camera, (0, 0), field)
        }
        None => {
            let scaled = d.scaled()?;
            let repaired = d.repaired(&scaled)?;
            let field = match diffused {
                true => d.field(&repaired)?,
                false => None,
            };
            let chroma = match scene.plan.step {
                MosaicStep::Opposed => Some(d.chroma(&repaired)?),
                MosaicStep::None | MosaicStep::Count { .. } => None,
            };
            let (mosaic, spare) = d.balanced(repaired, scaled, chroma)?;
            let at = (keep.x, keep.y);
            match (scene.plan.rebuild, scene.cfa.layout()) {
                (Rebuild::Cells { grid }, _) => {
                    let ((x, y), _) = scene.centres();
                    let dst = d.buffer(camera(kept));
                    let fields = d
                        .pack(&RAW_CELLS)
                        .u("k", grid.k as u32)
                        .u("x0", (x - scene.plan.area.x) as u32)
                        .u("y0", (y - scene.plan.area.y) as u32);
                    d.step(&RAW_CELLS, &dst, Threads::Destination, [&mosaic], fields)?;
                    (dst, (0, 0), field)
                }
                (Rebuild::Demosaic { to_xyz, .. }, Some(demosaic::Layout::XTrans)) => {
                    (d.markesteijn(&mosaic, in_area, to_xyz)?, at, field)
                }
                (Rebuild::Demosaic { bayer, .. }, Some(demosaic::Layout::Bayer)) => {
                    let camera = match bayer {
                        Bayer::Ppg => d.ppg(&mosaic, &spare, in_area)?,
                        Bayer::Ahd(lab) => d.ahd(&mosaic, &spare, in_area, lab)?,
                    };
                    (camera, at, field)
                }
                (Rebuild::Demosaic { .. }, None)
                | (Rebuild::Bilinear { .. } | Rebuild::AsIs, _) => {
                    return Err(PixlError::invariant(
                        cx.field,
                        "a scene develop decided no demosaic for its filter array",
                    ));
                }
            }
        }
    };
    // A learned demosaic's repairs are the host's, already counted: the
    // field's own repair pass on the device adds nothing to them.
    let device_repairs = scene.learned.is_none();
    d.finish(&camera, offset, turn, field)?;
    let mut work = d.work;
    let mut report = scene.report;
    // A region's highlight changes after the demosaic are its own pixels'.
    work.count = Some(Count {
        len: 3,
        line: Box::new(move |w: &[u32]| {
            let n = |k: usize| u64::from(w.get(k).copied().unwrap_or(0));
            report.clipped_photosites = host.at_clip + n(0);
            report.highlight_changes = host.changed + n(1);
            report.defective_photosites = host.repaired + if device_repairs { n(2) } else { 0 };
            Ok(line(&report))
        }),
    });
    Ok(GpuKernel::Work(work))
}
