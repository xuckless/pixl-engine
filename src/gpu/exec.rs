//! The GPU executor's runtime: values resident on a session's device,
//! the explicit transfers between the CPU and the device (each one
//! reported), a node's [`GpuWork`] recorded as dispatches, and Pass 98's
//! check, on the device.
//!
//! **Recorded, not run.** A node's work joins the render's one recording
//! (`device::Recorder`), submitted when something must come back: a wanted
//! output, a CPU node's input, a measurement that plans what follows. A grade
//! whose input nothing else reads is made on that input's own buffer, so the
//! edits of consecutive nodes are one pass over one picture.
//!
//! **A value on the device** is one storage buffer of f32 words (buffers,
//! not textures: f32 RGB has no WebGPU texture format, and an RGBA16F
//! texture would round): an image's colour, `channels` samples a pixel,
//! then its alpha as its own plane when it has one; a plane's samples
//! alone. Samples are the CPU's, bit for bit, on the way in and out.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use super::kernels::{
    Base, Basis, Buf, GpuWork, Layer, Layout, Shape, Step, Threads, Upload, Words,
    frame_pack_fields,
};
use super::spec::{
    CHECK, CHECK_RUN, FRAME_EGRESS, FRAME_PACK, MOVED, PATCH, PATHS, ParityClass, Template,
};
use super::{GpuBuffer, GpuSession, Graded};
use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::frame::FrameLayout;
use crate::graph::nodes::pipeline::encode_file::OutputSignal;
use crate::graph::{
    ImageValue, NodeKey, Pixels, PlaneRole, PlaneValue, Rect, RenderCache, Uid, Value, ValueType,
    under,
};
use crate::par;
use crate::request::Dither;

#[cfg(feature = "gpu")]
use super::device as dev;

/// Without the `gpu` feature no session opens and no buffer exists, so
/// none of these is ever reached; each refuses or is uninhabited.
#[cfg(not(feature = "gpu"))]
#[allow(dead_code)] // the stand-ins are never reached without a device
mod dev {
    use super::super::kernels::{Base, Edges, Layer, PathStep};
    use super::super::spec::OpSpec;
    use super::super::{GpuBuffer, GpuFrame, GpuSession, Graded, Program};
    use crate::error::PixlError;
    use crate::graph::{Rect, RenderCache};
    use crate::par;
    use std::sync::Arc;

    pub(crate) const HEADER: usize = super::super::spec::GRAPH_HEADER as usize;

    pub(crate) fn validation_on() -> bool {
        false
    }

    pub(crate) enum Bound<'a> {
        Value(&'a Arc<GpuBuffer>),
        Frame(&'a GpuFrame),
    }

    pub(crate) struct Dispatch<'a> {
        pub spec: &'static OpSpec,
        pub entry: &'static str,
        pub words: Vec<u32>,
        pub dst: Bound<'a>,
        pub sources: [Option<Bound<'a>>; 3],
        pub tmp: &'a Arc<GpuBuffer>,
        pub flags: &'a Arc<GpuBuffer>,
    }

    pub(crate) struct Draw<'a> {
        pub words: &'a [u32],
        pub view: &'a Arc<GpuBuffer>,
        pub size: [u32; 2],
        pub edges: Edges,
        pub vertices: u32,
        pub into: &'a Arc<GpuBuffer>,
        pub at: u64,
        pub stride: u32,
    }

    fn off() -> PixlError {
        PixlError::NotImplemented {
            feature: "the GPU executor (this build lacks the `gpu` feature)".into(),
        }
    }

    pub(crate) fn read(b: &GpuBuffer, _: u64, _: u64) -> Result<Vec<u32>, PixlError> {
        match b.never {}
    }

    #[derive(Debug)]
    pub(crate) struct Coming {
        never: std::convert::Infallible,
    }

    pub(crate) fn ready(_: &GpuSession, coming: &mut Coming) -> bool {
        match coming.never {}
    }

    pub(crate) fn arrive(_: &GpuSession, coming: Coming) -> Result<Vec<u32>, PixlError> {
        match coming.never {}
    }

    pub(crate) struct Recorder {
        never: std::convert::Infallible,
    }

    impl Recorder {
        pub(crate) fn new(
            _: &Arc<GpuSession>,
            _: par::Threads,
            _: crate::cancel::Cancel,
        ) -> Result<Recorder, PixlError> {
            Err(off())
        }

        pub(crate) fn alloc(&mut self, _: u64, _: &str) -> Result<Arc<GpuBuffer>, PixlError> {
            match self.never {}
        }

        pub(crate) fn for_writing(&mut self, _: u64, _: &str) -> Result<Arc<GpuBuffer>, PixlError> {
            match self.never {}
        }

        pub(crate) fn spent(&self, _: &Arc<GpuBuffer>) -> bool {
            match self.never {}
        }

        pub(crate) fn write(&mut self, _: &GpuBuffer, _: u64, _: &[u8]) -> Result<(), PixlError> {
            match self.never {}
        }

        pub(crate) fn dispatch(&mut self, _: &Dispatch<'_>) -> Result<(), PixlError> {
            match self.never {}
        }

        pub(crate) fn draw(&mut self, _: &Draw<'_>) -> Result<(), PixlError> {
            match self.never {}
        }

        pub(crate) fn copy(
            &mut self,
            _: &Arc<GpuBuffer>,
            _: &Arc<GpuBuffer>,
            _: u64,
        ) -> Result<(), PixlError> {
            match self.never {}
        }

        pub(crate) fn stamp(&mut self, _: Layer<'_>) -> Result<(), PixlError> {
            match self.never {}
        }

        pub(crate) fn path(
            &mut self,
            _: (&Arc<GpuBuffer>, Base),
            _: [u32; 7],
            _: PathStep,
            _: impl Fn(Rect) -> [u32; 4],
            _: Option<&RenderCache>,
        ) -> Result<u64, PixlError> {
            match self.never {}
        }

        pub(crate) fn grade(
            &mut self,
            _: &Arc<GpuBuffer>,
            _: Option<(&Arc<GpuBuffer>, bool)>,
            _: u32,
            _: Program,
            _: crate::color::grade::GradeReport,
            _: crate::cancel::Cancel,
        ) -> Result<Graded, PixlError> {
            match self.never {}
        }

        pub(crate) fn zeroed(&mut self, _: u64) -> Result<Arc<GpuBuffer>, PixlError> {
            match self.never {}
        }

        pub(crate) fn submit(&mut self) -> Result<(), PixlError> {
            match self.never {}
        }

        pub(crate) fn waited(&self) -> bool {
            match self.never {}
        }

        pub(crate) fn mirrored(&self) -> bool {
            match self.never {}
        }

        pub(crate) fn send_off(&mut self, _: &GpuBuffer, _: u64) -> Result<Coming, PixlError> {
            match self.never {}
        }

        pub(crate) fn read<T: bytemuck::Pod + Send>(
            &mut self,
            _: &[(&GpuBuffer, u64, u64)],
            _: &par::Threads,
        ) -> Result<Vec<Vec<T>>, PixlError> {
            match self.never {}
        }
    }
}

/// Whether wgpu validation scopes wrap GPU work (device's single gate;
/// always false where no session can open).
pub(crate) fn validation_on() -> bool {
    dev::validation_on()
}

/// An image's samples on the device: `len` words of `buffer` from word
/// `offset` (`graph::Pixels::Gpu`). A render's output left on the device
/// (`GpuTarget::device_outputs`) holds its colour and its alpha in one
/// buffer, the alpha after the colour.
#[derive(Debug, Clone)]
pub struct GpuPixels {
    pub(crate) buffer: Arc<GpuBuffer>,
    pub(crate) offset: u64,
    pub(crate) len: usize,
    /// The check of the late render that made them (`FastPath::CheckLate`),
    /// which may still be out.
    pub(crate) late: Option<Arc<Late>>,
}

impl GpuPixels {
    /// How many `f32` samples there are (not bytes).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no samples.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The device buffer that holds them.
    pub fn buffer(&self) -> &Arc<GpuBuffer> {
        &self.buffer
    }

    /// Where the samples start in the buffer, in words.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// The samples, read back (a transfer the caller asked for). Those of a
    /// render that was checked late wait for its check, and are refused by
    /// it.
    pub fn read_back(&self) -> Result<Vec<f32>, PixlError> {
        if let Some(late) = &self.late {
            late.wait(&self.buffer.session)?;
        }
        Ok(dev::read(&self.buffer, self.offset, self.len as u64)?
            .into_iter()
            .map(f32::from_bits)
            .collect())
    }
}

/// A raster value on the device: its buffer and shape.
#[derive(Debug, Clone)]
pub(crate) struct Resident {
    pub(crate) buffer: Arc<GpuBuffer>,
    pub(crate) shape: Shape,
}

impl Resident {
    pub(crate) fn bytes(&self) -> usize {
        self.buffer.held_bytes() as usize
    }

    pub(crate) fn pixels(&self) -> u64 {
        self.shape.rect.pixels() as u64
    }

    /// An image's value with its samples left on the device; a plane has
    /// no such value (`PlaneValue` holds CPU samples) and is `None`.
    pub(crate) fn as_value(&self) -> Option<Value> {
        self.as_image().map(|image| Value::Image(Arc::new(image)))
    }

    /// [`Resident::as_value`]'s image.
    pub(crate) fn as_image(&self) -> Option<ImageValue> {
        let Layout::Image {
            channels,
            alpha,
            colour,
            basis,
        } = self.shape.layout
        else {
            return None;
        };
        let colour_len = self.pixels() * u64::from(channels);
        let px = |offset: u64, len: u64| {
            Pixels::Gpu(GpuPixels {
                buffer: self.buffer.clone(),
                offset,
                len: len as usize,
                late: None,
            })
        };
        Some(
            ImageValue::new(
                self.shape.rect,
                channels,
                px(0, colour_len),
                alpha.then(|| px(colour_len, self.pixels())),
                colour,
            )
            .on_planes(basis.planes)
            .on_primaries(basis.primaries),
        )
    }

    /// [`Resident::as_value`] as the output of a render whose check is
    /// `late`: reading it back waits for that.
    pub(crate) fn as_output(&self, late: Option<&Arc<Late>>) -> Option<Value> {
        let mut image = self.as_image()?;
        for samples in std::iter::once(&mut image.rgb).chain(image.alpha.as_mut()) {
            if let Pixels::Gpu(g) = samples {
                g.late = late.cloned();
            }
        }
        Some(Value::Image(Arc::new(image)))
    }

    /// An image value whose samples are already in one device buffer in
    /// this layout (an output of an earlier render): no transfer.
    pub(crate) fn of_value(v: &Value) -> Option<Resident> {
        let Value::Image(img) = v else { return None };
        let Pixels::Gpu(rgb) = &img.rgb else {
            return None;
        };
        let n = img.rect.pixels() as u64;
        let colour_len = n * u64::from(img.channels);
        let alpha_in_place = match &img.alpha {
            None => true,
            Some(Pixels::Gpu(a)) => Arc::ptr_eq(&a.buffer, &rgb.buffer) && a.offset == colour_len,
            Some(Pixels::Cpu(_)) => false,
        };
        (rgb.offset == 0 && rgb.len as u64 == colour_len && alpha_in_place).then(|| Resident {
            buffer: rgb.buffer.clone(),
            shape: Shape {
                rect: img.rect,
                layout: Layout::Image {
                    channels: img.channels,
                    alpha: img.alpha.is_some(),
                    colour: img.colour,
                    basis: Basis::of(img),
                },
            },
        })
    }
}

/// The late checks a session has out at most (`FastPath::CheckLate`).
pub(crate) const LATE_MOST: usize = 2;

/// One late render's checks, on their way back from the card. It holds no
/// value and no session: the session lists it and the cache files by it, and
/// neither is kept alive through it.
#[derive(Debug)]
pub(crate) struct Late(Mutex<Back>);

#[derive(Debug)]
enum Back {
    Out {
        checked: Vec<(usize, Uid, Shape)>,
        coming: dev::Coming,
    },
    In(Result<(), PixlError>),
}

impl Late {
    fn lock(&self) -> MutexGuard<'_, Back> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The verdict, the card waited for where it is still out.
    pub(crate) fn wait(&self, session: &GpuSession) -> Result<(), PixlError> {
        let mut back = self.lock();
        let verdict = match std::mem::replace(&mut *back, Back::In(Ok(()))) {
            Back::Out { checked, coming } => {
                dev::arrive(session, coming).and_then(|words| verdict(&checked, &words))
            }
            Back::In(verdict) => verdict,
        };
        *back = Back::In(verdict.clone());
        verdict
    }

    /// Whether the counters are here, without a wait.
    fn arrived(&self, session: &GpuSession) -> bool {
        match &mut *self.lock() {
            Back::Out { coming, .. } => dev::ready(session, coming),
            Back::In(_) => true,
        }
    }

    /// Whether it passed, once it has been read; `None` before that. Never
    /// waits.
    pub(crate) fn passed(&self) -> Option<bool> {
        let back = match self.0.try_lock() {
            Ok(back) => back,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        match &*back {
            Back::In(verdict) => Some(verdict.is_ok()),
            Back::Out { .. } => None,
        }
    }
}

/// What a session's late renders have left to hear of.
#[derive(Debug, Default)]
pub(crate) struct Unheard {
    /// Oldest first.
    out: VecDeque<Arc<Late>>,
    /// The first refusal heard and not yet given.
    refused: Option<PixlError>,
}

impl Unheard {
    /// The oldest check read, waiting for it.
    fn hear(&mut self, session: &GpuSession) {
        if let Some(late) = self.out.pop_front()
            && let Err(e) = late.wait(session)
        {
            self.refused.get_or_insert(e);
        }
    }
}

impl GpuSession {
    fn unheard(&self) -> MutexGuard<'_, Unheard> {
        self.unheard.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Read the late checks that have arrived, and wait for the oldest while
    /// more than `most` are out. The first refusal not yet given is this
    /// call's.
    pub(crate) fn hear(&self, most: usize) -> Result<(), PixlError> {
        let mut unheard = self.unheard();
        while unheard.out.len() > most || unheard.out.front().is_some_and(|l| l.arrived(self)) {
            unheard.hear(self);
        }
        unheard.refused.take().map_or(Ok(()), Err)
    }

    /// Wait for every check a late render (`FastPath::CheckLate`) still has
    /// out. Refused by the first of them that found a bad sample and that no
    /// render has yet been refused by (`Invariant` naming `nodes[<uid>]`), or
    /// by a lost device.
    pub fn settle(&self) -> Result<(), PixlError> {
        self.hear(0)
    }

    /// How many late checks are out, for the tests.
    #[doc(hidden)]
    pub fn checks_out(&self) -> usize {
        self.unheard().out.len()
    }

    /// `late` listed, once there is room for it.
    fn send_out(&self, late: Arc<Late>) {
        let mut unheard = self.unheard();
        // Renders side by side may each have found room when they began.
        while unheard.out.len() >= LATE_MOST {
            unheard.hear(self);
        }
        unheard.out.push_back(late);
    }
}

/// A buffer of the render's holding `words`, and how many words those are.
fn send(rec: &mut dev::Recorder, words: &Words) -> Result<(Arc<GpuBuffer>, u64), PixlError> {
    let [first, second] = words.runs()?;
    let len = (first.len() + second.len()).div_ceil(4) as u64;
    let buffer = rec.for_writing(len, "upload")?;
    rec.write(&buffer, 0, first)?;
    rec.write(&buffer, first.len() as u64 / 4, second)?;
    Ok((buffer, len))
}

/// Kernels run outside a render (a live stroke's state, a picture on its way
/// into a texture): recorded as a render's are, then submitted together.
/// Nothing waits.
pub(crate) struct Direct {
    session: Arc<GpuSession>,
    rec: dev::Recorder,
    /// Bound where a kernel uses no scratch, or counts nothing.
    unused: [Arc<GpuBuffer>; 2],
}

/// One kernel of a [`Direct`], over `threads` threads.
pub(crate) struct Run<'a> {
    pub(crate) spec: &'static super::spec::OpSpec,
    pub(crate) threads: u32,
    pub(crate) dst: &'a Resident,
    pub(crate) sources: [Option<&'a Resident>; 3],
    pub(crate) tmp: Option<&'a Arc<GpuBuffer>>,
    pub(crate) flags: Option<&'a Arc<GpuBuffer>>,
    pub(crate) fields: super::spec::Pack,
}

impl Direct {
    pub(crate) fn new(session: &Arc<GpuSession>) -> Result<Direct, PixlError> {
        // Nothing to cancel it: the parts only bound what is on the device.
        let mut rec = dev::Recorder::new(session, par::Threads::Scoped(1), Cancel::NONE)?;
        let unused = [rec.zeroed(1)?, rec.zeroed(1)?];
        Ok(Direct {
            session: session.clone(),
            rec,
            unused,
        })
    }

    /// A value of `shape`, uninitialised.
    pub(crate) fn value(&mut self, shape: Shape, label: &str) -> Result<Resident, PixlError> {
        let words = shape.layout.samples(shape.rect.pixels() as u64);
        Ok(Resident {
            buffer: self.rec.alloc(words, label)?,
            shape,
        })
    }

    /// `words` words, all 0.
    pub(crate) fn zeroed(&mut self, words: u64) -> Result<Arc<GpuBuffer>, PixlError> {
        self.rec.zeroed(words)
    }

    pub(crate) fn upload(&mut self, u: &Upload) -> Result<Resident, PixlError> {
        let (buffer, _) = send(&mut self.rec, &u.words)?;
        Ok(Resident {
            buffer,
            shape: u.shape,
        })
    }

    /// `image` where it lies on this device in one buffer, or uploaded.
    pub(crate) fn picture(&mut self, image: &Arc<ImageValue>) -> Result<Resident, PixlError> {
        let held = Resident::of_value(&Value::Image(image.clone()));
        if let Some(r) = held.filter(|r| Arc::ptr_eq(&r.buffer.session, &self.session)) {
            return Ok(r);
        }
        self.upload(&Upload {
            shape: Shape {
                rect: image.rect,
                layout: Layout::Image {
                    channels: image.channels,
                    alpha: image.alpha.is_some(),
                    colour: image.colour,
                    basis: Basis::of(image),
                },
            },
            words: Words::Image(image.clone()),
        })
    }

    pub(crate) fn run(&mut self, run: Run<'_>) -> Result<(), PixlError> {
        let field = run.spec.name;
        let mut words = vec![run.threads];
        words.extend(desc(run.dst.shape.rect, run.dst.shape.layout, field)?);
        for source in run.sources {
            words.extend(match source {
                Some(r) => desc(r.shape.rect, r.shape.layout, field)?,
                None => [0; 7],
            });
        }
        words.push(0);
        debug_assert_eq!(words.len(), dev::HEADER);
        words.extend(run.fields.done()?);
        self.rec.dispatch(&dev::Dispatch {
            spec: run.spec,
            entry: "main",
            words,
            dst: dev::Bound::Value(&run.dst.buffer),
            sources: run.sources.map(|s| s.map(|r| dev::Bound::Value(&r.buffer))),
            tmp: run.tmp.unwrap_or(&self.unused[0]),
            flags: run.flags.unwrap_or(&self.unused[1]),
        })
    }

    pub(crate) fn submit(mut self) -> Result<(), PixlError> {
        self.rec.submit()
    }
}

/// The picture on `rect` of `held` where that lies and of `strips` where they
/// do (over it), which together cover it. In `held`'s own buffer where that is
/// the same picture but for the one strip and nothing else has it, so nobody
/// can see it change; else in a new one. Submitted; nothing waits, and nothing
/// is checked again.
pub(crate) fn moved(
    session: &Arc<GpuSession>,
    held: Resident,
    strips: &[Resident],
    rect: Rect,
) -> Result<Resident, PixlError> {
    // An alpha plane where any of them has one.
    let mut layout = strips.first().unwrap_or(&held).shape.layout;
    if let Layout::Image { alpha, .. } = &mut layout {
        *alpha |=
            held.shape.layout.has_alpha() || strips.iter().any(|s| s.shape.layout.has_alpha());
    }
    if strips
        .iter()
        .chain([&held])
        .any(|s| s.shape.layout.channels() != layout.channels())
    {
        return Err(PixlError::invariant(
            "moved",
            "a strip of other channels than the picture held",
        ));
    }
    let mut direct = Direct::new(session)?;
    let shape = Shape { rect, layout };
    if let [part] = strips
        && held.shape.rect == rect
        && held.shape.layout.has_alpha() == layout.has_alpha()
        && Arc::strong_count(&held.buffer) == 1
    {
        let out = Resident {
            buffer: held.buffer,
            shape,
        };
        direct.run(Run {
            spec: &PATCH,
            threads: part.shape.rect.pixels() as u32,
            dst: &out,
            sources: [Some(part), None, None],
            tmp: None,
            flags: None,
            fields: PATCH.pack(),
        })?;
        direct.submit()?;
        return Ok(out);
    }
    let mut sources = [Some(&held), None, None];
    for (to, strip) in sources[1..].iter_mut().zip(strips) {
        *to = Some(strip);
    }
    let out = direct.value(shape, "moved")?;
    direct.run(Run {
        spec: &MOVED,
        threads: rect.pixels() as u32,
        dst: &out,
        sources,
        tmp: None,
        flags: None,
        fields: MOVED.pack(),
    })?;
    direct.submit()?;
    Ok(out)
}

/// `image`, on `session`'s device or the CPU, as interleaved RGBA of f16 or
/// f32, `row` pixels from one line to the next, on the device.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn interleaved(
    session: &Arc<GpuSession>,
    image: &Arc<ImageValue>,
    half: bool,
    row: u32,
) -> Result<Arc<GpuBuffer>, PixlError> {
    let mut direct = Direct::new(session)?;
    let rect = image.rect;
    let from = direct.picture(image)?;
    let texel = if half { 2 } else { 4 };
    // Neither is cleared: the kernel writes every texel a copy reads, and
    // only lends the picture's shape to a buffer it does not write.
    let words = u64::from(row) * u64::from(rect.height) * texel;
    let out = direct.rec.alloc(words, "texture lines")?;
    let spare = Resident {
        buffer: direct.rec.alloc(1, "texture shape")?,
        shape: from.shape,
    };
    direct.run(Run {
        spec: &FRAME_EGRESS,
        threads: rect.pixels() as u32,
        dst: &spare,
        sources: [Some(&from), None, None],
        tmp: None,
        flags: Some(&out),
        fields: FRAME_EGRESS.pack().u("f16", u32::from(half)).u("row", row),
    })?;
    direct.submit()?;
    Ok(out)
}

/// `image`, on `session`'s device or the CPU, as a display's picture: the
/// bytes `EncodeFrame`'s kernel makes of it by `signal` in `layout`, one plane
/// whose lines are `stride` bytes apart, on the device.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn displayed(
    session: &Arc<GpuSession>,
    image: &Arc<ImageValue>,
    (layout, stride): (&FrameLayout, u32),
    signal: &OutputSignal,
    dither: Dither,
) -> Result<Arc<GpuBuffer>, PixlError> {
    let rect = image.rect;
    let mut packing = layout.packing(rect.width, rect.height);
    for plane in packing.to.planes.as_chunks_mut::<4>().0 {
        plane[1] = stride;
    }
    packing.bytes = u64::from(stride) * u64::from(rect.height);
    let fields = frame_pack_fields(
        (layout, &packing),
        (image.channels, &image.colour),
        signal,
        dither,
    )?
    .map_err(|why| PixlError::invalid("signal", why))?;
    let mut direct = Direct::new(session)?;
    let from = direct.picture(image)?;
    let words = packing.bytes.div_ceil(4);
    let out = direct.zeroed(words)?;
    // The picture's shape, on a buffer the kernel does not write.
    let spare = Resident {
        buffer: direct.zeroed(1)?,
        shape: from.shape,
    };
    direct.run(Run {
        spec: &FRAME_PACK,
        threads: words as u32,
        dst: &spare,
        sources: [Some(&from), None, None],
        tmp: None,
        flags: Some(&out),
        fields,
    })?;
    direct.submit()?;
    Ok(out)
}

/// Where a finished value is: on the CPU, on the device, or both (after a
/// transfer, which is never repeated for the same value).
#[derive(Debug, Clone)]
pub(crate) enum Slot {
    Host(Value),
    Device(Resident),
    Both(Value, Resident),
}

impl Slot {
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Slot::Host(v) => v.bytes(),
            Slot::Device(r) => r.bytes(),
            Slot::Both(v, r) => v.bytes() + r.bytes(),
        }
    }

    /// The pixels a raster value covers; `None` for any other.
    pub(crate) fn rect(&self) -> Option<Rect> {
        match self {
            Slot::Host(v) | Slot::Both(v, _) => v.rect(),
            Slot::Device(r) => Some(r.shape.rect),
        }
    }
}

/// Which way a [`Transfer`] went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum TransferDirection {
    /// A CPU value onto the device, for a GPU node.
    Upload,
    /// A device value back, for a CPU node or a requested output.
    Readback,
}

/// One transfer the executor made: the node whose value moved, which way,
/// and its bytes.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Transfer {
    /// The node whose value moved.
    pub uid: Uid,
    /// Which way it moved.
    pub direction: TransferDirection,
    /// In bytes.
    pub bytes: u64,
}

/// One render's executor on a session: its recording, its counters (two
/// words a node: the check's first bad sample, and one the node's kernels
/// may count into), the transfers made, and what is still to be read back.
pub(crate) struct Exec {
    session: Arc<GpuSession>,
    rec: dev::Recorder,
    flags: Arc<GpuBuffer>,
    pub(crate) transfers: Vec<Transfer>,
    /// The caller's, for the copies out of what the card wrote.
    threads: par::Threads,
    /// The caller's cache, where paths' words stay on the device.
    cache: Option<Arc<RenderCache>>,
    checked: Vec<(usize, Uid, Shape)>,
    /// Per node (in evaluation order): its output is CHECKed on the device
    /// when made. The caller computes it where wanted outputs and CPU
    /// consumers are known; without validation it names only those, with
    /// validation every node.
    checks: Vec<bool>,
    /// The counts still on the device.
    pending: Vec<Pending>,
    /// The report lines the counts read so far made, by their nodes' places
    /// in the evaluation order.
    pub(crate) details: Vec<(usize, String)>,
    /// The values nodes keep of their own ([`Step::Keep`]), for the caller's
    /// cache once [`Exec::finish`] has passed.
    pub(crate) keeps: Vec<(NodeKey, Resident)>,
}

/// A node's counts on the device: `len` words of `counters` from word `at`,
/// and the report's line they make (`None`: it has none).
struct Pending {
    /// The node's place in the evaluation order.
    n: usize,
    counters: Arc<GpuBuffer>,
    at: u64,
    len: u64,
    /// Whether the line is worded from the words, or stands without them.
    reads: bool,
    #[allow(clippy::type_complexity)]
    line: Box<dyn FnOnce(&[u32]) -> Result<Option<String>, PixlError> + Send>,
}

impl Pending {
    fn graded(n: usize, g: Graded) -> Pending {
        Pending {
            n,
            counters: g.counters.clone(),
            at: g.at,
            len: g.len,
            reads: !g.tallies.is_empty(),
            line: Box::new(move |w| {
                let ops = super::lines(&g.settle(w));
                Ok((!ops.is_empty()).then(|| ops.join("; ")))
            }),
        }
    }
}

const NONE_BAD: u32 = u32::MAX;

fn coord(v: i64, field: &str) -> Result<u32, PixlError> {
    i32::try_from(v).map(|v| v as u32).map_err(|_| {
        PixlError::invalid(
            field,
            "a canvas coordinate past what the GPU's 32-bit descriptors hold",
        )
    })
}

/// A value's descriptor words (`graph.wgsl`'s `Desc`).
pub(super) fn desc(rect: Rect, layout: Layout, field: &str) -> Result<[u32; 7], PixlError> {
    Ok([
        coord(rect.x, field)?,
        coord(rect.y, field)?,
        rect.width,
        rect.height,
        layout.channels(),
        u32::from(layout.has_alpha()),
        1,
    ])
}

impl Exec {
    pub(crate) fn new(
        session: &Arc<GpuSession>,
        checks: Vec<bool>,
        cache: Option<Arc<RenderCache>>,
        threads: par::Threads,
        cancel: Cancel,
    ) -> Result<Exec, PixlError> {
        let mut rec = dev::Recorder::new(session, threads.clone(), cancel)?;
        let init: Vec<u32> = checks.iter().flat_map(|_| [NONE_BAD, 0]).collect();
        let flags = rec.for_writing(init.len() as u64, "counters")?;
        rec.write(&flags, 0, bytemuck::cast_slice(&init))?;
        Ok(Exec {
            session: session.clone(),
            rec,
            flags,
            transfers: Vec::new(),
            threads,
            cache,
            checked: Vec::new(),
            checks,
            pending: Vec::new(),
            details: Vec::new(),
            keeps: Vec::new(),
        })
    }

    /// `slot` on this render's device, uploading a CPU value once (reported);
    /// a copy on another session's device is no copy here.
    pub(crate) fn resident<'s>(
        &mut self,
        uid: Uid,
        slot: &'s mut Slot,
    ) -> Result<&'s Resident, PixlError> {
        let here = |r: &Resident| Arc::ptr_eq(&r.buffer.session, &self.session);
        let host = match &*slot {
            Slot::Host(v) => Some(v.clone()),
            Slot::Both(v, r) if !here(r) => Some(v.clone()),
            Slot::Both(..) | Slot::Device(_) => None,
        };
        if let Some(v) = host {
            let r = match Resident::of_value(&v).filter(here) {
                Some(r) => r,
                None => self.upload(uid, &v)?,
            };
            *slot = Slot::Both(v, r);
        }
        match slot {
            Slot::Device(r) | Slot::Both(_, r) => Ok(r),
            Slot::Host(_) => Err(PixlError::invariant(
                "gpu",
                "an upload left no device value",
            )),
        }
    }

    /// The picture in `slot` as it lies on this render's device, its samples
    /// left there; none where it is not one there.
    pub(crate) fn lying(&self, slot: &Slot) -> Option<Value> {
        match slot {
            Slot::Device(r) | Slot::Both(_, r) if Arc::ptr_eq(&r.buffer.session, &self.session) => {
                r.as_value()
            }
            Slot::Device(_) | Slot::Both(..) | Slot::Host(_) => None,
        }
    }

    fn upload(&mut self, uid: Uid, v: &Value) -> Result<Resident, PixlError> {
        let (shape, words) = match v {
            Value::Image(img) => (
                Shape {
                    rect: img.rect,
                    layout: Layout::Image {
                        channels: img.channels,
                        alpha: img.alpha.is_some(),
                        colour: img.colour,
                        basis: Basis::of(img),
                    },
                },
                Words::Image(img.clone()),
            ),
            Value::Plane(p) => (
                Shape {
                    rect: p.rect,
                    layout: Layout::Plane { role: p.role },
                },
                Words::Plane(p.clone()),
            ),
            other => {
                return Err(PixlError::invariant(
                    &format!("nodes[{uid}]"),
                    format!("a {:?} has no device form", other.ty()),
                ));
            }
        };
        let (buffer, words) = send(&mut self.rec, &words)?;
        self.transfers.push(Transfer {
            uid,
            direction: TransferDirection::Upload,
            bytes: words * 4,
        });
        Ok(Resident { buffer, shape })
    }

    /// `slot` on the CPU, read back once (reported) after the checks so far
    /// have passed.
    pub(crate) fn host<'s>(
        &mut self,
        uid: Uid,
        slot: &'s mut Slot,
    ) -> Result<&'s Value, PixlError> {
        if let Slot::Device(r) = slot {
            let v = self.read_back(uid, r)?;
            *slot = Slot::Both(v, r.clone());
        }
        match slot {
            Slot::Host(v) | Slot::Both(v, _) => Ok(v),
            Slot::Device(_) => Err(PixlError::invariant("gpu", "a readback left no value")),
        }
    }

    fn read_back(&mut self, uid: Uid, r: &Resident) -> Result<Value, PixlError> {
        let n = r.pixels();
        let total = r.shape.layout.samples(n);
        if let Layout::Bytes { len } = r.shape.layout {
            let mut got = self.collect::<u8>(&[(&r.buffer, 0, total)])?;
            let mut bytes = got.pop().unwrap_or_default();
            bytes.truncate(len as usize);
            self.transfers.push(Transfer {
                uid,
                direction: TransferDirection::Readback,
                bytes: total * 4,
            });
            return Ok(Value::Encoded(Arc::new(bytes)));
        }
        // An image's colour, then its alpha, each into memory of its own.
        let first = match r.shape.layout {
            Layout::Image { channels, .. } => n * u64::from(channels),
            Layout::Plane { .. } | Layout::Bytes { .. } => total,
        };
        let parts = [(&*r.buffer, 0, first), (&*r.buffer, first, total - first)];
        let parts = &parts[..1 + usize::from(total > first)];
        let mut got = self.collect(parts)?.into_iter();
        let (all, rest) = (got.next().unwrap_or_default(), got.next());
        let floats = bytemuck::cast_vec::<u32, f32>;
        self.transfers.push(Transfer {
            uid,
            direction: TransferDirection::Readback,
            bytes: total * 4,
        });
        Ok(match r.shape.layout {
            Layout::Image {
                channels,
                alpha,
                colour,
                basis,
            } => Value::Image(Arc::new(
                ImageValue::new(
                    r.shape.rect,
                    channels,
                    Pixels::Cpu(floats(all)),
                    rest.filter(|_| alpha).map(|a| Pixels::Cpu(floats(a))),
                    colour,
                )
                .on_planes(basis.planes)
                .on_primaries(basis.primaries),
            )),
            Layout::Plane { role } => Value::Plane(Arc::new(PlaneValue {
                rect: r.shape.rect,
                data: floats(all),
                role,
            })),
            Layout::Bytes { .. } => {
                return Err(PixlError::invariant("gpu", "bytes read back as samples"));
            }
        })
    }

    /// A picture or a coverage plane on `rect` that is never made, for a node
    /// its readers draw from words: its shape, on a buffer nothing reads.
    pub(crate) fn unmade(&self, rect: Rect, ty: ValueType) -> Resident {
        let layout = if matches!(ty, ValueType::Plane) {
            Layout::Plane {
                role: PlaneRole::Coverage,
            }
        } else {
            super::paint::PICTURE
        };
        Resident {
            buffer: self.flags.clone(),
            shape: Shape { rect, layout },
        }
    }

    /// Node `n`'s work recorded: its buffers made, its steps in order, then
    /// the check of its output into its counter. `spent` says of each input
    /// whether this is the last use of its value; a grade of one this render
    /// made is then made in place, on the input's own buffer. A grade's lines
    /// wait in [`Exec::details`] until its counts are read.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn run(
        &mut self,
        n: usize,
        uid: Uid,
        field: &str,
        out: Rect,
        work: GpuWork,
        inputs: &[&Resident],
        spent: &[bool],
        cancel: Cancel,
    ) -> Result<(Resident, ParityClass), PixlError> {
        let output = Shape {
            rect: out,
            layout: work.output,
        };
        let pixels = out.pixels() as u64;
        let samples = output.layout.samples(pixels);
        let taken = work.grades_whole().or(work.onto).filter(|&k| {
            spent.get(k).copied().unwrap_or(false)
                && inputs.get(k).is_some_and(|r| {
                    r.shape.rect == out
                        && r.shape.layout.samples(pixels) == samples
                        && self.rec.spent(&r.buffer)
                })
        });
        // Work with nothing to do on the picture it lies on, of its very
        // shape, is that picture: no one writes a buffer two values hold.
        let lent = work
            .onto
            .filter(|&k| work.steps.is_empty() && inputs.get(k).is_some_and(|r| r.shape == output));
        // A ground's input is no buffer: nothing takes it.
        let held = match work.ground {
            Some(_) => None,
            None => taken.or(lent),
        };
        let dst = Resident {
            buffer: match held {
                Some(k) => inputs[k].buffer.clone(),
                None => self.rec.alloc(samples, field)?,
            },
            shape: output,
        };
        let mut buffers = Vec::with_capacity(work.buffers.len());
        for s in &work.buffers {
            buffers.push(Resident {
                buffer: self
                    .rec
                    .alloc(s.layout.samples(s.rect.pixels() as u64), "work")?,
                shape: *s,
            });
        }
        let mut uploads = Vec::with_capacity(work.uploads.len());
        for u in &work.uploads {
            let (buffer, words) = send(&mut self.rec, &u.words)?;
            self.transfers.push(Transfer {
                uid,
                direction: TransferDirection::Upload,
                bytes: words * 4,
            });
            uploads.push(Resident {
                buffer,
                shape: u.shape,
            });
        }
        let flags = match &work.count {
            Some(c) => self.rec.zeroed(c.len)?,
            None => self.flags.clone(),
        };
        let tmp = self.rec.alloc(work.scratch, "scratch")?;
        let pick = |b: &Buf| -> Result<(&Arc<GpuBuffer>, Shape), PixlError> {
            match b {
                Buf::Output => Ok((&dst.buffer, dst.shape)),
                Buf::Work(k) => buffers
                    .get(*k)
                    .map(|r| (&r.buffer, r.shape))
                    .ok_or_else(|| {
                        PixlError::invariant(field, "a step names a work buffer the node has not")
                    }),
                Buf::Upload(k) => uploads
                    .get(*k)
                    .map(|r| (&r.buffer, r.shape))
                    .ok_or_else(|| {
                        PixlError::invariant(field, "a step names an upload the node has not")
                    }),
                Buf::Input(k) => inputs.get(*k).map(|r| (&r.buffer, r.shape)).ok_or_else(|| {
                    PixlError::invariant(field, "a step names an input the node has not")
                }),
                Buf::Frame(_) => Err(PixlError::invariant(field, "a frame is no value")),
                Buf::Held(_) => Err(PixlError::invariant(field, "a held value is only read")),
            }
        };
        let mut parity = ParityClass::Exact;
        // A rectangle of the canvas, inside `out`, in the picture's own pixels.
        let within = |a: Rect| {
            [
                a.x - out.x,
                a.y - out.y,
                a.right() - out.x,
                a.bottom() - out.y,
            ]
            .map(|v| v as u32)
        };
        // A picture that cannot be taken over is copied first, and a ground
        // filled, unless a run lays on it: that starts from it, in the same
        // pass.
        let runs = match work.steps.first() {
            Some(Step::Stamp(_) | Step::Path(_)) => true,
            Some(Step::Kernel(k)) => k.spec.template == Template::Boxes,
            Some(_) | None => false,
        };
        let ground = work.ground;
        let mut base = Base::Nothing;
        let copy = match (ground, work.onto.filter(|_| held.is_none())) {
            (Some((_, rgb)), _) if runs => {
                base = Base::Colour(rgb);
                None
            }
            (Some((_, rgb)), _) => Some(Step::Kernel(super::kernels::solid_step(rgb, 1.0)?)),
            (None, Some(k)) => match work.steps.first() {
                Some(Step::Stamp(_) | Step::Path(_)) => {
                    let (buffer, shape) = pick(&Buf::Input(k))?;
                    base = Base::Picture((buffer.clone(), desc(shape.rect, shape.layout, field)?));
                    None
                }
                Some(_) | None => Some(Step::Kernel(super::kernels::cut(
                    Buf::Input(k),
                    Buf::Output,
                )?)),
            },
            (None, None) => None,
        };
        for step in copy.into_iter().chain(work.steps) {
            cancel.check(field)?;
            match step {
                Step::Kernel(k) => {
                    parity = parity.max(k.spec.parity);
                    let (dst_buf, dst_shape) = pick(&k.dst)?;
                    let threads = match k.threads {
                        Threads::Destination => {
                            let r = dst_shape.rect;
                            match k.spec.template.block(k.entry) {
                                None => r.pixels() as u32,
                                Some(sides) => super::blocked([r.width, r.height], sides, field)?,
                            }
                        }
                        Threads::Count(n) => n,
                    };
                    let mut words = vec![threads];
                    words.extend(desc(dst_shape.rect, dst_shape.layout, field)?);
                    let mut sources: [Option<dev::Bound<'_>>; 3] = [None, None, None];
                    for (slot, s) in k.sources.iter().enumerate() {
                        match s {
                            None => words.extend([0; 7]),
                            // A ground is no buffer: nothing is bound.
                            Some(Buf::Input(i)) if ground.is_some_and(|g| g.0 == *i) => {
                                words.extend([0; 7]);
                            }
                            Some(Buf::Frame(f)) => {
                                words.extend(desc(dst_shape.rect, dst_shape.layout, field)?);
                                sources[slot] = Some(dev::Bound::Frame(f));
                            }
                            Some(Buf::Held(r)) => {
                                words.extend(desc(r.shape.rect, r.shape.layout, field)?);
                                sources[slot] = Some(dev::Bound::Value(&r.buffer));
                            }
                            Some(b) => {
                                let (buf, shape) = pick(b)?;
                                words.extend(desc(shape.rect, shape.layout, field)?);
                                sources[slot] = Some(dev::Bound::Value(buf));
                            }
                        }
                    }
                    words.push(0);
                    debug_assert_eq!(words.len(), dev::HEADER);
                    // Only the step that starts the output takes it.
                    std::mem::replace(&mut base, Base::Nothing).state(&mut words);
                    words.extend(&k.fields);
                    // Bytes are words, so they go through the binding of words.
                    let (dst_buf, flags) = match dst_shape.layout {
                        Layout::Bytes { .. } => (&flags, dst_buf),
                        Layout::Image { .. } | Layout::Plane { .. } => (dst_buf, &flags),
                    };
                    self.rec.dispatch(&dev::Dispatch {
                        spec: k.spec,
                        entry: k.entry,
                        words,
                        dst: dev::Bound::Value(dst_buf),
                        sources,
                        tmp: &tmp,
                        flags,
                    })?;
                }
                Step::Draw(d) => {
                    let (view, _) = pick(&d.view)?;
                    self.rec.draw(&dev::Draw {
                        words: &d.words,
                        view,
                        size: d.size,
                        edges: d.edges,
                        vertices: d.vertices,
                        into: &tmp,
                        at: d.at,
                        stride: d.stride,
                        samples: d.samples,
                    })?;
                }
                Step::Stamp(s) => {
                    parity = parity.max(s.parity);
                    let source = |b: &Buf| -> Result<_, PixlError> {
                        let (buffer, shape) = pick(b)?;
                        Ok((buffer.clone(), desc(shape.rect, shape.layout, field)?))
                    };
                    self.rec.stamp(Layer {
                        on: &dst.buffer,
                        head: desc(out, dst.shape.layout, field)?,
                        // Only the run's first layer starts it: a later run
                        // of the same node lies on what this one drew.
                        base: std::mem::replace(&mut base, Base::Nothing),
                        from: source(&s.from)?,
                        mask: s.mask.as_ref().map(source).transpose()?,
                        record: &s.record,
                        area: within(s.area),
                        hides: s.hides,
                    })?;
                }
                Step::Path(s) => {
                    parity = parity.max(PATHS.parity);
                    let head = desc(out, dst.shape.layout, field)?;
                    let base = std::mem::replace(&mut base, Base::Nothing);
                    let bytes = self.rec.path(
                        (&dst.buffer, base),
                        head,
                        s,
                        within,
                        self.cache.as_deref(),
                    )?;
                    // Words the device already holds do not move.
                    if bytes > 0 {
                        self.transfers.push(Transfer {
                            uid,
                            direction: TransferDirection::Upload,
                            bytes,
                        });
                    }
                }
                Step::Grade(g) => {
                    parity = parity.max(g.parity);
                    let (on, shape) = pick(&g.on)?;
                    let (from, source) = pick(&g.from)?;
                    let graded = self.rec.grade(
                        on,
                        (!Arc::ptr_eq(on, from)).then_some((from, source.layout.has_alpha())),
                        shape.rect.pixels() as u32,
                        g.program,
                        g.report,
                        cancel,
                    )?;
                    self.pending.push(Pending::graded(n, graded));
                }
                Step::Host(h) => {
                    let from = h
                        .from
                        .iter()
                        .map(|b| {
                            let (buffer, s) = pick(b)?;
                            Ok((&**buffer, 0, s.layout.samples(s.rect.pixels() as u64)))
                        })
                        .collect::<Result<Vec<(&GpuBuffer, u64, u64)>, PixlError>>()?;
                    let samples = self
                        .rec
                        .read::<u32>(&from, &self.threads)?
                        .into_iter()
                        .map(|words| words.into_iter().map(f32::from_bits).collect())
                        .collect();
                    let (made, line) = (h.make)(samples, cancel)?;
                    self.rec
                        .write(pick(&h.to)?.0, 0, bytemuck::cast_slice(&made))?;
                    for (direction, words) in [
                        (TransferDirection::Readback, from.iter().map(|f| f.2).sum()),
                        (TransferDirection::Upload, made.len() as u64),
                    ] {
                        self.transfers.push(Transfer {
                            uid,
                            direction,
                            bytes: words * 4,
                        });
                    }
                    self.details.push((n, line));
                }
                Step::Line(line) => self.details.push((n, line)),
                Step::Write(to, at, words) => {
                    self.rec
                        .write(pick(&to)?.0, at, bytemuck::cast_slice(&words))?;
                    self.transfers.push(Transfer {
                        uid,
                        direction: TransferDirection::Upload,
                        bytes: words.len() as u64 * 4,
                    });
                }
                Step::Keep(b, key) => {
                    let (buffer, shape) = pick(&b)?;
                    let kept = Resident {
                        buffer: buffer.clone(),
                        shape,
                    };
                    // Checked when made: its reader takes it as it is.
                    self.check((n, uid), &kept, field)?;
                    self.keeps.push((key, kept));
                }
                Step::Stow(b, key) => {
                    let (buffer, shape) = pick(&b)?;
                    let buffer = buffer.clone();
                    self.keeps.push((key, Resident { buffer, shape }));
                }
                Step::Load(held, words) => self.rec.copy(&held.buffer, &tmp, words)?,
                Step::Save(b, words) => self.rec.copy(&tmp, pick(&b)?.0, words)?,
            }
        }
        if let Some(c) = work.count {
            let field = field.to_string();
            self.pending.push(Pending {
                n,
                counters: flags,
                at: 0,
                len: c.len,
                reads: true,
                line: Box::new(move |w| (c.line)(w).map(Some).map_err(|e| under(e, &field))),
            });
        }
        // The picture was checked; bytes are no numbers to check.
        let counted = !matches!(dst.shape.layout, Layout::Bytes { .. });
        if counted && self.checks.get(n) == Some(&true) {
            self.check((n, uid), &dst, field)?;
        }
        Ok((dst, parity))
    }

    /// The check (Pass 98) of `of`, node `n`'s value, on the device, into that
    /// node's counter: recorded here, read by [`Exec::finish`] or the next
    /// readback.
    pub(crate) fn check(
        &mut self,
        (n, uid): (usize, Uid),
        of: &Resident,
        field: &str,
    ) -> Result<(), PixlError> {
        // The kernel uses no scratch; its layout binds one.
        let tmp = self.rec.alloc(1, "scratch")?;
        let pixels = of.pixels();
        let samples = of.shape.layout.samples(pixels);
        let mut words = vec![samples.div_ceil(CHECK_RUN) as u32];
        words.extend(desc(of.shape.rect, of.shape.layout, field)?);
        words.extend([0; 21]);
        words.push(0);
        words.extend(
            CHECK
                .pack()
                .u("samples", samples as u32)
                .u("bounded_from", of.shape.layout.bounded_from(pixels) as u32)
                .u("counter", 2 * n as u32)
                .done()?,
        );
        self.rec.dispatch(&dev::Dispatch {
            spec: &CHECK,
            entry: "main",
            words,
            dst: dev::Bound::Value(&of.buffer),
            sources: [None, None, None],
            tmp: &tmp,
            flags: &self.flags,
        })?;
        self.checked.push((n, uid, of.shape));
        Ok(())
    }

    /// What waits on the device, read back behind one wait: the checks so
    /// far, every pending grade's counts, and `pixels` (returned) when a
    /// value is wanted, as words or bytes. Submits what is recorded either way.
    fn collect<T: bytemuck::Pod + Send>(
        &mut self,
        pixels: &[(&GpuBuffer, u64, u64)],
    ) -> Result<Vec<Vec<T>>, PixlError> {
        let pending = std::mem::take(&mut self.pending);
        let flags = (!self.checked.is_empty()).then_some((&*self.flags, 0, self.flags.floats));
        let wants: Vec<(&GpuBuffer, u64, u64)> = pending
            .iter()
            .map(|p| (&*p.counters, p.at, p.len))
            .chain(flags)
            .chain(pixels.iter().copied())
            .collect();
        if wants.is_empty() {
            self.rec.submit()?;
            return Ok(Vec::new());
        }
        let mut got = self.rec.read::<T>(&wants, &self.threads)?.into_iter();
        let words =
            |v: Option<Vec<T>>| bytemuck::pod_collect_to_vec::<T, u32>(&v.unwrap_or_default());
        for p in pending {
            if let Some(line) = (p.line)(&words(got.next()))? {
                self.details.push((p.n, line));
            }
        }
        if !self.checked.is_empty() {
            let words = words(got.next());
            verdict(&std::mem::take(&mut self.checked), &words)?;
        }
        Ok(got.collect())
    }

    /// Why the render cannot end without a wait, if it cannot: what the host
    /// has read or must still read of the card's, the checks apart.
    pub(crate) fn must_wait(&self) -> Option<&'static str> {
        if self.waited() {
            Some("the host read from the card during the render")
        } else if self.pending.iter().any(|p| p.reads) {
            Some("a node's counts are read back")
        } else if self.rec.mirrored() {
            Some("the WebGPU mirror reads back every batch")
        } else {
            None
        }
    }

    /// Whether the host has waited on the card for something it read.
    pub(crate) fn waited(&self) -> bool {
        self.rec.waited()
    }

    /// The render's end without a wait, where [`Exec::must_wait`] gives no
    /// reason against: everything submitted, and the checks on their way back,
    /// listed on the session. `None` where there was nothing to check.
    ///
    /// **The buffers are safe to use again while the card still works on
    /// them.** No storage buffer is ever mapped for the host: the host reaches
    /// one only through the queue, whose writes, clears, copies and later
    /// dispatches all run after what is submitted here. So a buffer that goes
    /// back to the pool now (the counters among them) is written after this
    /// frame is done with it, and its counters are copied out before that.
    /// What the host does read is a buffer of its own, held in the [`Late`]
    /// until it is mapped. [`GpuTexture::write`](super::texture::GpuTexture)
    /// and its bound on unfinished copies are the queue's work too, and keep
    /// the same order.
    pub(crate) fn send_off(&mut self) -> Result<Option<Arc<Late>>, PixlError> {
        for p in std::mem::take(&mut self.pending) {
            if let Some(line) = (p.line)(&[])? {
                self.details.push((p.n, line));
            }
        }
        if self.checked.is_empty() {
            self.rec.submit()?;
            return Ok(None);
        }
        let coming = self.rec.send_off(&self.flags, self.flags.floats)?;
        let late = Arc::new(Late(Mutex::new(Back::Out {
            checked: std::mem::take(&mut self.checked),
            coming,
        })));
        self.session.send_out(late.clone());
        Ok(Some(late))
    }

    /// The render's end: everything submitted, the checks and counts read.
    pub(crate) fn finish(&mut self) -> Result<(), PixlError> {
        self.collect::<u32>(&[]).map(drop)
    }
}

/// The checks in `checked`, from their counters `words`: the first node (in
/// evaluation order) whose output held a bad sample fails with `Invariant`
/// naming `nodes[<uid>]`, as the CPU's check does.
fn verdict(checked: &[(usize, Uid, Shape)], words: &[u32]) -> Result<(), PixlError> {
    for &(n, uid, shape) in checked {
        let bad = words.get(2 * n).copied().unwrap_or(NONE_BAD);
        if bad == NONE_BAD {
            continue;
        }
        let pixels = shape.rect.pixels() as u64;
        let ch = u64::from(shape.layout.channels().max(1));
        let k = u64::from(bad);
        let at = if k < pixels * ch && shape.layout.channels() > 0 {
            format!("pixel {}, channel {}", k / ch, k % ch)
        } else {
            format!(
                "the {} plane's pixel {}",
                if shape.layout.channels() > 0 {
                    "alpha"
                } else {
                    ""
                },
                k % pixels.max(1)
            )
        };
        return Err(PixlError::invariant(
            &format!("nodes[{uid}]"),
            format!(
                "the GPU's output holds a sample that is not a number, or a weight outside 0..=1, at {at}"
            ),
        ));
    }
    Ok(())
}
