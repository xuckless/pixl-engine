//! The wgpu side of [`super::GpuSession`] (`--features gpu`): the device,
//! its two kernel families compiled (the grade family in one module, each
//! graph spec in its own), buffers made, written and read, a batch of graph
//! dispatches, and a grade program run in place on a buffer.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use wgpu::util::DeviceExt;

use super::card::{self, Targets};
use super::kernels::Edges;
use super::kernels::{
    Base, Layer, PathInk, PathStep, PathWords, Source, paths_build, stamps_build,
};
use super::mirror::{self, Pipe};
use super::pipelines::{self, Layouts, Pipelines, Runs};
use super::spec::{self, GRAPH_HEADER, OpSpec, PATH_SHAPE_WORDS, PATHS, STAMP_SOURCES, STAMPS};
use super::texture::GpuTexel;
use super::{
    COUNTER_WORDS, GpuAdapter, GpuBackend, GpuBuffer, GpuFrame, GpuSession, GpuSpec, Graded,
    Kernel, Program, Scratchpad, Span, Step, Then, WORKGROUP, Way, grid, reword,
};
use crate::cancel::{Cancel, CancelToken};
use crate::color::grade::GradeReport;
use crate::error::PixlError;
use crate::graph::{NodeKey, Rect, RenderCache};
use crate::par::{self, Threads};

/// A `paths` entry's words (`tpl_paths.wgsl`): a header, where its lists and
/// data begin, and its picture's corner, width and height.
const PATH_ENTRY_WORDS: usize = PATH_SHAPE_WORDS as usize + 6;

/// The longest wait for a batch's work (a driver resets a hung GPU sooner).
const WAIT: Duration = Duration::from_secs(60);

/// The work of one part, in threads times records ([`Recorder::queue`]): about
/// 2 ms of an RTX 5060, which does a 3.1 MP picture through some 90 such
/// passes in 38 ms. A frame under it is one submit.
const PART_WORK: u64 = 16 << 20;

/// The parts a recorder leaves unfinished on the device at most.
const PARTS: usize = 2;

/// A render's queued work, measured, and the parts of it handed to the device
/// and not waited for, each by what it is waited for by (`I`).
struct Parts<I> {
    /// Queued since the last submit.
    work: u64,
    /// Oldest first.
    unfinished: VecDeque<I>,
}

impl<I> Parts<I> {
    fn new() -> Parts<I> {
        Parts {
            work: 0,
            unfinished: VecDeque::new(),
        }
    }

    /// `work` more queued: whether what is queued is now past a part.
    fn add(&mut self, work: u64) -> bool {
        self.work = self.work.saturating_add(work);
        self.work > PART_WORK
    }

    /// The part to wait for before another may go.
    fn before_next(&mut self) -> Option<I> {
        match self.unfinished.len() < PARTS {
            true => None,
            false => self.unfinished.pop_front(),
        }
    }

    /// What was queued has gone as `part`.
    fn sent(&mut self, part: I) {
        self.work = 0;
        self.unfinished.push_back(part);
    }

    /// Everything submitted has been waited for.
    fn waited(&mut self) {
        self.work = 0;
        self.unfinished.clear();
    }
}

/// One run of a readback's copy, in words (1 MiB): below it a thread costs more
/// than it saves.
const BACK_MIN_WORDS: usize = 1 << 18;

/// This thread alone.
const ONE: Threads = Threads::Scoped(1);

/// What [`Device::spare`] holds at most (256 MiB); a return past it frees the
/// buffer.
const SPARE_MAX_BYTES: u64 = 256 << 20;

/// Each family's storage bindings from 0: which are read-only.
const GRADE_READ_ONLY: [bool; 8] = [true, false, true, false, false, false, false, false];
const GRAPH_READ_ONLY: [bool; 7] = [true, false, true, true, true, false, false];
/// The stamps': its words, the picture, [`STAMP_SOURCES`] to read.
const TILES_READ_ONLY: [bool; 2 + STAMP_SOURCES] =
    [true, false, true, true, true, true, true, true];

/// Whether wgpu validation scopes wrap GPU work: in a debug build, or when
/// `PIXL_GPU_VALIDATE=1` is set in the environment (read once).
///
/// The trap this guards: `cfg!(debug_assertions)` is false under the `ci`
/// profile, which inherits release, so without the environment override a
/// CI-profile build silently runs unvalidated. Set `PIXL_GPU_VALIDATE=1`
/// wherever a release-profile build must still validate.
pub(crate) fn validation_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        cfg!(debug_assertions) || std::env::var("PIXL_GPU_VALIDATE").as_deref() == Ok("1")
    });
    *ON
}

/// What a [`GpuSession`] holds on the device.
pub(crate) struct Device {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// The compiled kernels, their layouts and the render pipeline.
    pub(super) pipelines: Pipelines,
    /// The longest side of the render pipeline's targets.
    pub(super) max_target: u32,
    /// `card::takes_four`.
    pub(super) takes_four: bool,
    /// The largest buffer a kernel may bind.
    pub(super) max_binding: u64,
    /// The longest grid side, in workgroups.
    max_groups: u32,
    /// Where a storage binding may start in a buffer (a step's words).
    offset_align: u64,
    /// Whose the device is, and so how its failures are learnt.
    health: Health,
    /// Free buffers between renders, by room in words, and their bytes: the
    /// next frame is mostly the last one's sizes, and a new buffer is the
    /// driver's work and a clear. Only a [`Pool`]'s buffers enter. All work
    /// that names one is submitted (a [`Recorder`] holds what its queue names),
    /// and one queue runs in order, so it is used again without waiting.
    spare: Mutex<Spare>,
    /// The copies of caller's textures submitted and not waited for, across
    /// calls and threads: at most [`PARTS`] ([`copy_texture`]).
    copies: Mutex<Parts<wgpu::SubmissionIndex>>,
    /// One-word stand-ins for a binding a kernel does not read, made once in
    /// `open`: `read` for a read-only source, `write` for the grade family's
    /// unused writable one (one buffer cannot be bound twice in a dispatch
    /// with conflicting access, so the two are distinct buffers).
    unbound_read: wgpu::Buffer,
    unbound_write: wgpu::Buffer,
    /// The WebGPU test instrument's child ([`mirror`]), almost always `None`.
    mirror: Option<Arc<Mutex<Pipe>>>,
}

/// How a session learns that its device has failed.
pub(super) enum Health {
    /// PIXL's own device: its error handler and lost callback keep the first
    /// failure, and once it is set every batch refuses.
    Own(Arc<Mutex<Option<String>>>),
    /// The host's device, whose one handler and one callback are left as they
    /// are: every batch is scoped, and loss is asked of the device.
    Host,
}

/// Free buffers by room in words, those the host reads apart, free card
/// targets, and the bytes they all take.
#[derive(Default)]
struct Spare {
    bytes: u64,
    free: HashMap<u64, Vec<wgpu::Buffer>>,
    back: HashMap<u64, Vec<wgpu::Buffer>>,
    targets: Vec<Targets>,
}

impl Device {
    /// A buffer the host reads, of room for `words`: a kept one where there is
    /// one. A new one is memory the driver must map for the card first, which
    /// takes longer than the copy into it.
    fn back(&self, words: u64) -> wgpu::Buffer {
        let size = room(words, u64::MAX / 4) * 4;
        let mut spare = self.spare();
        if let Some(kept) = spare.back.get_mut(&size).and_then(Vec::pop) {
            spare.bytes -= size;
            return kept;
        }
        drop(spare);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Keep a buffer [`Device::back`] gave, read and unmapped, for the next.
    fn release_back(&self, buffer: wgpu::Buffer) {
        let mut spare = self.spare();
        if spare.bytes + buffer.size() <= SPARE_MAX_BYTES {
            spare.bytes += buffer.size();
            spare.back.entry(buffer.size()).or_default().push(buffer);
        }
    }

    fn spare(&self) -> MutexGuard<'_, Spare> {
        self.spare.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Keep a buffer no render holds for the next one, within
    /// [`SPARE_MAX_BYTES`].
    pub(super) fn release(&self, buffer: wgpu::Buffer) {
        let mut spare = self.spare();
        if spare.bytes + buffer.size() > SPARE_MAX_BYTES {
            drop(spare);
            return self.forget(&buffer);
        }
        spare.bytes += buffer.size();
        spare
            .free
            .entry(buffer.size() / 4)
            .or_default()
            .push(buffer);
    }

    /// [`Device::release`] for a card pass's targets.
    fn release_targets(&self, targets: Targets) {
        let mut spare = self.spare();
        if spare.bytes + targets.bytes() <= SPARE_MAX_BYTES {
            spare.bytes += targets.bytes();
            spare.targets.push(targets);
        }
    }

    /// Kept targets of `size` and `samples`.
    fn reuse_targets(&self, size: [u32; 2], samples: u32) -> Option<Targets> {
        let mut spare = self.spare();
        let mut kept = spare.targets.iter();
        let k = kept.position(|t| t.size == size && t.samples == samples)?;
        let targets = spare.targets.swap_remove(k);
        spare.bytes -= targets.bytes();
        Some(targets)
    }

    /// A kept buffer of `room` words.
    fn reuse(&self, room: u64) -> Option<wgpu::Buffer> {
        let mut spare = self.spare();
        let buffer = spare.free.get_mut(&room)?.pop()?;
        spare.bytes -= buffer.size();
        Some(buffer)
    }

    /// The mirror's pipe, held: what one request sends and is answered goes
    /// out under one guard. No [`GpuBuffer`] may drop while it is held
    /// ([`Device::forget`] takes it).
    fn pipe(&self) -> Option<MutexGuard<'_, Pipe>> {
        self.mirror
            .as_ref()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// `buffer` is about to be freed.
    pub(crate) fn forget(&self, buffer: &wgpu::Buffer) {
        if let Some(mut pipe) = self.pipe() {
            pipe.forget(buffer);
        }
    }

    /// `bytes` written into `buffer` from byte `at` (a word's), a tail short
    /// of a word padded with zeros: wgpu copies whole words. The queue takes
    /// its one copy of them into its staging memory.
    fn put(&self, buffer: &wgpu::Buffer, at: u64, bytes: &[u8]) -> Result<(), PixlError> {
        let (whole, tail) = bytes.split_at(bytes.len() - bytes.len() % 4);
        let mut last = [0u8; 4];
        last[..tail.len()].copy_from_slice(tail);
        let padded = (!tail.is_empty()).then_some((at + whole.len() as u64, &last[..]));
        for (at, part) in std::iter::once((at, whole)).chain(padded) {
            self.queue.write_buffer(buffer, at, part);
            if let Some(mut pipe) = self.pipe() {
                pipe.write(buffer, at, part)?;
            }
        }
        Ok(())
    }
}

/// [`GpuSession::open`] and [`GpuSession::open_compiled`] with the `gpu`
/// feature.
pub(crate) fn open(
    spec: GpuSpec,
    id: u64,
    compiled: Option<&[u8]>,
) -> Result<Arc<GpuSession>, PixlError> {
    let started = Instant::now();
    let compiled = compiled.map(pipelines::unframed).transpose()?.flatten();
    let backends = match spec.backend {
        GpuBackend::Metal => wgpu::Backends::METAL,
        GpuBackend::Vulkan => wgpu::Backends::VULKAN,
        GpuBackend::WebGpu => wgpu::Backends::BROWSER_WEBGPU,
    };
    if !wgpu::Instance::enabled_backend_features().contains(backends) {
        return Err(PixlError::invalid(
            "gpu.backend",
            format!(
                "{:?} is not in this build (Metal on Apple's systems, Vulkan on the others); name this platform's backend",
                spec.backend
            ),
        ));
    }
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    let power_preference = match spec.adapter {
        GpuAdapter::HighPerformance => wgpu::PowerPreference::HighPerformance,
        GpuAdapter::LowPower => wgpu::PowerPreference::LowPower,
    };
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference,
        ..Default::default()
    }))
    .map_err(|e| {
        PixlError::invalid(
            "gpu.adapter",
            format!("no {:?} adapter on this machine ({e})", spec.backend),
        )
    })?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu && std::env::var_os("PIXL_GPU_SOFTWARE").is_none()
    {
        return Err(PixlError::invalid(
            "gpu.adapter",
            format!(
                "{} is a software adapter, not a GPU; render on the CPU",
                info.name
            ),
        ));
    }
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pixl"),
        required_features: adapter.features() & wgpu::Features::PIPELINE_CACHE,
        required_limits: limits.clone(),
        ..Default::default()
    }))
    .map_err(|e| PixlError::grade("gpu", format!("{}: no device ({e})", info.name)))?;

    let health = watch(&device);
    Ok(session_on(
        (id, started, spec.backend),
        &info,
        (device, queue),
        &limits,
        health,
        mirror::open()?,
        compiled,
    ))
}

/// The [`Health`] of a device PIXL made, learnt through its handler and its
/// lost callback: errors a batch's scopes don't catch, and a lost device (a
/// driver reset reports itself only there).
pub(super) fn watch(device: &wgpu::Device) -> Health {
    let broken = Arc::new(Mutex::new(None::<String>));
    let mark = |b: &Arc<Mutex<Option<String>>>, why: String| {
        let mut g = b.lock().unwrap_or_else(|e| e.into_inner());
        g.get_or_insert(why);
    };
    let on_error = broken.clone();
    device.on_uncaptured_error(Arc::new(move |e| mark(&on_error, format!("{e}"))));
    let on_lost = broken.clone();
    device.set_device_lost_callback(move |reason, msg| {
        mark(&on_lost, format!("device lost ({reason:?}): {msg}"))
    });
    Health::Own(broken)
}

/// The session on `device` and `queue`, numbered `id`: what every way of
/// opening one shares. It changes nothing about the device.
pub(super) fn session_on(
    (id, started, backend): (u64, Instant, GpuBackend),
    info: &wgpu::AdapterInfo,
    (device, queue): (wgpu::Device, wgpu::Queue),
    limits: &wgpu::Limits,
    health: Health,
    mirror: Option<Pipe>,
    compiled: Option<&[u8]>,
) -> Arc<GpuSession> {
    let mut adapter_name = format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);
    let mut max_binding = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    let mut max_groups = limits.max_compute_workgroups_per_dimension;
    let mut max_target = limits.max_texture_dimension_2d;
    let takes_four = super::card::takes_four(&device);
    let mut offset_align = u64::from(limits.min_storage_buffer_offset_alignment);
    // Mirrored, what a browser cannot bind is refused by the same fields.
    if let Some(m) = &mirror {
        adapter_name = format!("{adapter_name} through WebGPU ({})", m.name);
        max_binding = max_binding.min(m.max_binding);
        max_groups = max_groups.min(m.max_groups);
        // WebGPU's default, which the mirror's device has at least.
        max_target = max_target.min(8192);
        offset_align = offset_align.max(m.offset_align);
    }
    let mirror = mirror.map(|m| Arc::new(Mutex::new(m)));

    // A step's words (binding 0) take a dynamic offset into one buffer of a
    // batch's steps (Pass 118c), so a batch binds once a step.
    let layout_of = |read_only: &[bool]| {
        let entries: Vec<wgpu::BindGroupLayoutEntry> = read_only
            .iter()
            .enumerate()
            .map(|(binding, &read_only)| wgpu::BindGroupLayoutEntry {
                binding: binding as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: binding == 0,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        })
    };
    let layouts = Layouts {
        grade: (layout_of(&GRADE_READ_ONLY), &GRADE_READ_ONLY),
        graph: (layout_of(&GRAPH_READ_ONLY), &GRAPH_READ_ONLY),
        tiles: (layout_of(&TILES_READ_ONLY), &TILES_READ_ONLY),
    };
    let pipelines = Pipelines::new(&device, &info.name, layouts, mirror.clone(), compiled);
    let unbound = |label: &str| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    let unbound_read = unbound("unbound read");
    let unbound_write = unbound("unbound write");
    Arc::new(GpuSession {
        unheard: Default::default(),
        id,
        adapter: adapter_name,
        backend,
        open_ms: started.elapsed().as_secs_f64() * 1e3,
        dev: Device {
            device,
            queue,
            pipelines,
            max_target,
            takes_four,
            max_binding,
            max_groups,
            offset_align,
            health,
            spare: Mutex::new(Spare::default()),
            copies: Mutex::new(Parts::new()),
            unbound_read,
            unbound_write,
            mirror,
        },
    })
}

impl GpuSession {
    fn check(&self) -> Result<(), PixlError> {
        let why = match &self.dev.health {
            Health::Own(broken) => broken.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            Health::Host => self
                .dev
                .device
                .as_core()
                .is_some_and(|d| !d.is_valid())
                .then(|| "device lost".to_string()),
        };
        match why {
            Some(why) => Err(PixlError::grade(
                "gpu",
                format!("{}: {why}; open a new session", self.adapter),
            )),
            None => Ok(()),
        }
    }

    /// Refused past what the device binds.
    fn fits(&self, what: &str, bytes: u64) -> Result<(), PixlError> {
        if bytes > self.dev.max_binding {
            return Err(PixlError::invalid(
                "placement",
                format!(
                    "{what} ({} MiB) is past what {} binds ({} MiB); render a smaller region or on the CPU",
                    bytes >> 20,
                    self.adapter,
                    self.dev.max_binding >> 20
                ),
            ));
        }
        Ok(())
    }
}

/// Run `work` inside a validation and an out-of-memory scope, then wait:
/// an error either raised is the batch's. On PIXL's own device without
/// [`validation_on`] no scopes are pushed: errors then surface through the
/// device's handler and the next [`GpuSession::check`], which every batch
/// reaches. On a host's they are always pushed, so that no error of PIXL's
/// reaches the host's handler; the scopes are popped before this returns.
fn scoped<T>(
    session: &GpuSession,
    work: impl FnOnce() -> Result<T, PixlError>,
) -> Result<T, PixlError> {
    session.check()?;
    if matches!(session.dev.health, Health::Own(_)) && !validation_on() {
        return work();
    }
    let device = &session.dev.device;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let out = work();
    if let Some(e) = pollster::block_on(oom.pop()) {
        return Err(PixlError::grade("gpu", format!("out of memory: {e}")));
    }
    if let Some(e) = pollster::block_on(scope.pop()) {
        return Err(PixlError::grade("gpu", format!("{e}")));
    }
    session.check()?;
    out
}

const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

/// A buffer's room for `words`: its size class (from 64 words, a quarter of
/// a power of two apart), no more than `most`.
fn room(words: u64, most: u64) -> u64 {
    let words = words.max(64);
    words.next_multiple_of(1 << (words.ilog2() - 2)).min(most)
}

/// Who writes a buffer taken from a [`Pool`] first.
// A buffer's hash is its identity, which its interior mutability never moves.
#[allow(clippy::mutable_key_type)]
#[derive(Clone, Copy)]
enum First<'a> {
    /// Work recorded from now on: the queue keeps it after the last use.
    Recorded,
    /// The queue's write or a clear, which run before the queued work: never
    /// a buffer that work names (these).
    Ahead(&'a HashSet<wgpu::Buffer>),
}

/// A render's free buffers, by room in words. Its [`Recorder`] owns it and a
/// [`GpuBuffer`] knows it weakly; what is free at the render's end, and a
/// buffer that outlives it, go to the session's few ([`Device::spare`]).
pub(crate) struct Pool {
    session: Arc<GpuSession>,
    /// Oldest returned at the front. Raw buffers, so that no [`GpuBuffer`]
    /// can drop under this lock.
    free: Mutex<HashMap<u64, VecDeque<wgpu::Buffer>>>,
    /// One pair of card targets a size the render has drawn at.
    targets: Mutex<Vec<Targets>>,
}

impl Pool {
    fn free(&self) -> MutexGuard<'_, HashMap<u64, VecDeque<wgpu::Buffer>>> {
        self.free.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A buffer nobody holds any more. Queued work may still name it: what is
    /// recorded later runs after that (one queue, in order).
    pub(super) fn give(&self, buffer: wgpu::Buffer) {
        self.free()
            .entry(buffer.size() / 4)
            .or_default()
            .push_back(buffer);
    }

    /// The render's card targets of `size`: its own, the session's spare, or
    /// new ones. Recorded work alone names them, in order.
    fn targets(&self, size: [u32; 2], samples: u32) -> Result<Targets, PixlError> {
        let mut held = self.targets.lock().unwrap_or_else(|e| e.into_inner());
        let mut mine = held.iter();
        if let Some(t) = mine.find(|t| t.size == size && t.samples == samples) {
            return Ok(t.clone());
        }
        let dev = &self.session.dev;
        let made = match dev.reuse_targets(size, samples) {
            Some(t) => t,
            None => scoped(&self.session, || {
                Ok(Targets::new(&dev.device, size, samples))
            })?,
        };
        held.push(made.clone());
        Ok(made)
    }

    /// A storage buffer of `floats` 4-byte words (at least one),
    /// uninitialised: a free one of its class, or a new one.
    fn take(
        self: &Arc<Self>,
        floats: u64,
        label: &str,
        first: First<'_>,
    ) -> Result<Arc<GpuBuffer>, PixlError> {
        let session = &self.session;
        let floats = floats.max(1);
        session.fits(label, floats * 4)?;
        let room = room(floats, session.dev.max_binding / 4);
        let free = self.free().get_mut(&room).and_then(|class| match first {
            First::Recorded => class.pop_back(),
            First::Ahead(named) => match class.front().is_some_and(|b| !named.contains(b)) {
                true => class.pop_front(),
                false => None,
            },
        });
        let buffer = match free.or_else(|| session.dev.reuse(room)) {
            Some(buffer) => buffer,
            None => scoped(session, || {
                Ok(session.dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: room * 4,
                    usage: STORAGE,
                    mapped_at_creation: false,
                }))
            })?,
        };
        Ok(Arc::new(GpuBuffer {
            session: session.clone(),
            floats,
            buffer,
            home: Arc::downgrade(self),
        }))
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let free = self.free.get_mut().unwrap_or_else(|e| e.into_inner());
        for (_, class) in free.drain() {
            for buffer in class {
                self.session.dev.release(buffer);
            }
        }
        let targets = self.targets.get_mut().unwrap_or_else(|e| e.into_inner());
        for t in targets.drain(..) {
            self.session.dev.release_targets(t);
        }
    }
}

/// `len` words of `buffer` from word `at`, of work already submitted.
pub(crate) fn read(buffer: &GpuBuffer, at: u64, len: u64) -> Result<Vec<u32>, PixlError> {
    let encoder = buffer
        .session
        .dev
        .device
        .create_command_encoder(&Default::default());
    let wants = [(&buffer.buffer, at, len)];
    let pipe = buffer.session.dev.pipe();
    submit(&buffer.session, encoder, &wants, pipe, &ONE)
        .map(|(_, mut got)| got.pop().unwrap_or_default())
}

/// What a submit answers with: what to wait for it by (`None` on the web,
/// which waits for no submission in particular), and what was wanted back.
type Submitted<T> = (Option<wgpu::SubmissionIndex>, Vec<Vec<T>>);

/// `encoder`'s work submitted, then `len` words of each wanted buffer from
/// word `at`: every readback of one submit behind one wait, and no wait when
/// nothing is wanted. With the mirror's `pipe`, the words returned are the
/// child's; `None` reads this device's own. What is large is copied out on
/// `threads`, into words or bytes as the caller takes them.
fn submit<T: bytemuck::Pod + Send>(
    session: &GpuSession,
    mut encoder: wgpu::CommandEncoder,
    wants: &[(&wgpu::Buffer, u64, u64)],
    pipe: Option<MutexGuard<'_, Pipe>>,
    threads: &Threads,
) -> Result<Submitted<T>, PixlError> {
    scoped(session, || {
        let staging: Vec<wgpu::Buffer> = wants
            .iter()
            .map(|&(source, at, len)| {
                let to = session.dev.back(len);
                if len > 0 {
                    encoder.copy_buffer_to_buffer(source, at * 4, &to, 0, len * 4);
                }
                to
            })
            .collect();
        let index = session.dev.queue.submit([encoder.finish()]);
        if wants.is_empty() {
            return Ok((index, Vec::new()));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        for to in &staging {
            let tx = tx.clone();
            // Whole: a kept one's room past what is wanted is not read.
            to.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        }
        wait(session, None)?;
        for _ in &staging {
            rx.recv_timeout(WAIT)
                .map_err(|e| PixlError::grade("gpu", format!("readback: {e}")))?
                .map_err(|e| PixlError::grade("gpu", format!("readback: {e}")))?;
        }
        let native = staging
            .into_iter()
            .zip(wants)
            .map(|(from, &(_, _, len))| {
                let size = size_of::<T>();
                let mut out = bytemuck::zeroed_vec::<T>(len as usize * 4 / size);
                let view = from
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| PixlError::grade("gpu", format!("readback: {e:?}")))?;
                // New memory is given page by page as it is first written,
                // which takes longer than the copy: shared out with it.
                let bytes = &view[..len as usize * 4];
                let least = BACK_MIN_WORDS * 4 / size;
                par::for_each_run_min(&mut out, 1, least, threads, |first, run| {
                    let to = bytemuck::cast_slice_mut::<T, u8>(run);
                    to.copy_from_slice(&bytes[first * size..][..to.len()]);
                });
                drop(view);
                from.unmap();
                session.dev.release_back(from);
                Ok(out)
            })
            .collect::<Result<Vec<_>, PixlError>>()?;
        let got = match pipe {
            None => native,
            Some(mut pipe) => {
                let all = pipe.read(wants)?;
                all.iter()
                    .map(|w| bytemuck::pod_collect_to_vec(w))
                    .collect()
            }
        };
        Ok((index, got))
    })
}

/// A recording's queued work, encoded and not yet submitted, and what the
/// mirror is sent of it.
struct Batch {
    encoder: wgpu::CommandEncoder,
    queued: Vec<Queued>,
    params: Vec<u8>,
    clears: Vec<wgpu::Buffer>,
}

/// A buffer a graph dispatch binds.
pub(crate) enum Bound<'a> {
    Value(&'a Arc<GpuBuffer>),
    Frame(&'a GpuFrame),
}

impl Bound<'_> {
    fn buffer(&self) -> &wgpu::Buffer {
        match self {
            Bound::Value(b) => &b.buffer,
            Bound::Frame(f) => &f.buffer,
        }
    }
}

/// One graph dispatch: a spec's entry point, its words (the header and the
/// fields), its thread count, and its buffers (`dst`, three sources, the
/// scratch, the counters).
pub(crate) struct Dispatch<'a> {
    pub spec: &'static OpSpec,
    pub entry: &'static str,
    pub words: Vec<u32>,
    pub dst: Bound<'a>,
    pub sources: [Option<Bound<'a>>; 3],
    pub tmp: &'a Arc<GpuBuffer>,
    pub flags: &'a Arc<GpuBuffer>,
}

/// The words a graph dispatch's header carries before its fields.
pub(crate) const HEADER: usize = GRAPH_HEADER as usize;

/// The counter words a recorder's buffer holds: programs take theirs one
/// after another, and a full buffer is followed by another.
const TALLIES: u64 = 1024;
/// The queued words past which a recorder submits what it has.
const PARAMS_MAX_BYTES: usize = 32 << 20;
/// The bytes written since the last submit past which a recorder submits: the
/// queue stages each write until then.
const WRITES_MAX_BYTES: u64 = 64 << 20;

/// The bindings a dispatch is laid out by.
#[derive(Clone, Copy)]
pub(super) enum Family {
    Grade,
    Graph,
    /// The graph family's words and picture, and [`STAMP_SOURCES`] read-only
    /// pictures in place of its sources and scratch (`tpl_stamps.wgsl`).
    Tiles,
}

/// A dispatch or a card pass not submitted yet, its words at `at` in the
/// recorder's.
pub(super) struct Queued {
    pub(super) pass: Pass,
    /// Bindings 1 and up.
    pub(super) binds: Vec<wgpu::Buffer>,
    pub(super) at: u64,
    pub(super) bytes: u64,
}

/// What a [`Queued`] runs.
pub(super) enum Pass {
    Compute {
        family: Family,
        runs: Runs,
        groups: [u32; 2],
    },
    /// [`card::pass`].
    Card {
        edges: Edges,
        targets: Box<Targets>,
        vertices: u32,
        into: wgpu::Buffer,
        /// The word of `into` the numbers start at, and the words a row.
        at: u64,
        stride: u32,
    },
    /// The first `words` words of `from` copied to `to`'s start, by the
    /// encoder: it binds nothing.
    Copy {
        from: wgpu::Buffer,
        to: wgpu::Buffer,
        words: u64,
    },
}

/// One card pass: its words (`ops/scene_card.wgsl`'s `p`), the view's buffer,
/// and where in `into` the numbers of its targets of `size` go.
pub(crate) struct Draw<'a> {
    pub words: &'a [u32],
    pub view: &'a Arc<GpuBuffer>,
    pub size: [u32; 2],
    pub edges: Edges,
    pub vertices: u32,
    pub into: &'a Arc<GpuBuffer>,
    pub at: u64,
    pub stride: u32,
    /// A pixel's in the targets: 4 takes four samples at once.
    pub samples: u32,
}

/// A pass over a picture still taking records (`grade.wgsl`'s `chain`).
struct Chain {
    on: Arc<GpuBuffer>,
    /// The picture it starts from, and whether that has an alpha to copy;
    /// `None` works in place.
    from: Option<(Arc<GpuBuffer>, bool)>,
    pixels: u32,
    /// What its records touch of the scratch.
    spans: Vec<Span>,
    /// The kernels its records run ([`super::Kernel::bit`]).
    kernels: u128,
    names: Vec<&'static str>,
    words: Vec<u32>,
}

/// A run's tile, pixels a side (`tpl_tiles.wgsl`).
const RUN_TILE: u32 = 32;

/// The tiles of [`RUN_TILE`] pixels `area` touches, both x0, y0, x1, y1, half
/// open.
fn tiles_over([x0, y0, x1, y1]: [u32; 4]) -> [u32; 4] {
    [
        x0 / RUN_TILE,
        y0 / RUN_TILE,
        x1.div_ceil(RUN_TILE),
        y1.div_ceil(RUN_TILE),
    ]
}

/// A run of layers still taking records, one dispatch when it closes
/// (`tpl_tiles.wgsl`).
struct Run {
    /// The picture drawn on.
    on: Arc<GpuBuffer>,
    of: RunOf,
    records: Vec<u32>,
    /// The tiles each record touches: x0, y0, x1, y1, half open.
    spans: Vec<[u32; 4]>,
    /// The records that replace what lies under them, each with the tiles it
    /// covers whole (as `spans`), in order.
    hiding: Vec<(usize, [u32; 4])>,
    /// The tiles touched, summed over the records.
    entries: u64,
    /// Words after the tile lists: a run of paths' entries.
    tail: Vec<u32>,
}

/// What a run's records lay.
enum RunOf {
    /// Layers (`tpl_stamps.wgsl`).
    Stamps {
        /// The picture's descriptor.
        head: [u32; 7],
        /// The pictures and planes bound, slot k after the picture drawn on.
        sources: Vec<Source>,
        /// What the run starts from; a picture is slot 0.
        base: Base,
    },
    /// Document paths (`tpl_paths.wgsl`).
    Paths {
        /// The picture's descriptor.
        head: [u32; 7],
        /// What the run starts from.
        base: Base,
        from: PathSource,
    },
}

/// Where a run of paths reads its words.
enum PathSource {
    /// A shelf on the device, the words there already.
    Shelf(Arc<Shelf>),
    /// Uploaded with the run.
    Table {
        /// Every entry's lists and data, end to end.
        table: Vec<u32>,
        /// Where each path's lie in it, by its address; held so that no
        /// other path takes the address while the run is open.
        placed: HashMap<usize, (Arc<PathWords>, [u32; 2])>,
    },
}

/// Paths' words resident on a session's device, kept in the caller's cache
/// between renders: each path's put once and found again by its address.
///
/// Words are only ever appended, so a write never lands under work that reads
/// the place it writes: a queue's writes land before the work submitted next,
/// and what was written is never written again. So a write here forces no
/// submit, unlike [`Recorder::write`]. Every run that reads a shelf writes what
/// is placed on it first, in one piece.
struct Shelf {
    /// Its length, [`GpuBuffer::floats`], is the words it holds.
    buffer: Arc<GpuBuffer>,
    shelved: Mutex<Shelved>,
}

/// What lies on a [`Shelf`].
struct Shelved {
    /// The words taken that are not written yet: the last of `used`.
    fresh: Vec<u32>,
    /// The words taken, from the buffer's start.
    used: u64,
    /// Where each path's lists and data begin, by its address; the `Weak`
    /// keeps the address from a second path.
    at: HashMap<usize, (Weak<PathWords>, [u32; 2])>,
}

/// Where each entry's lists and data begin on a shelf, in the entries' order,
/// and the bytes of the words that were not there.
type Places = (Vec<[u32; 2]>, u64);

/// The words of a cache's first shelf: a page's.
const SHELF_WORDS: u64 = 1 << 20;

impl Shelf {
    fn shelved(&self) -> MutexGuard<'_, Shelved> {
        self.shelved.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `entries`' places, those of words not on the shelf after the last;
    /// `None` where one does not fit. What is new is written by
    /// [`Shelf::write`].
    fn place(&self, entries: &[([u32; 4], PathInk)]) -> Option<Places> {
        let mut shelved = self.shelved();
        let Shelved { fresh, used, at } = &mut *shelved;
        let before = *used;
        let places = entries
            .iter()
            .map(|(_, ink)| {
                let words = &ink.words;
                let address = Arc::as_ptr(words) as usize;
                if let Some((_, place)) = at.get(&address) {
                    return Some(*place);
                }
                let end = *used + words.len() as u64;
                if end > self.buffer.floats {
                    return None;
                }
                // A shelf is within a binding, so its places fit a word.
                let lists = *used as u32;
                let place = [lists, lists + words.lists.len() as u32];
                fresh.extend_from_slice(&words.lists);
                fresh.extend_from_slice(&words.data);
                *used = end;
                at.insert(address, (Arc::downgrade(words), place));
                Some(place)
            })
            .collect::<Option<_>>()?;
        Some((places, (*used - before) * 4))
    }

    /// The words placed since the last time, whichever render placed them, onto
    /// the device: before the work that reads them is submitted. Returns their
    /// bytes.
    fn write(&self) -> Result<u64, PixlError> {
        let mut shelved = self.shelved();
        let bytes = shelved.fresh.len() as u64 * 4;
        if bytes > 0 {
            let at = shelved.used * 4 - bytes;
            let session = &self.buffer.session;
            scoped(session, || {
                let words = bytemuck::cast_slice(&shelved.fresh);
                session.dev.put(&self.buffer.buffer, at, words)
            })?;
            shelved.fresh.clear();
        }
        Ok(bytes)
    }
}

/// The words of a stamp's record that state its picture's slot, whether it is
/// masked and the mask's slot (`tpl_stamps.wgsl`).
const STAMP_SLOT: usize = 24;
const STAMP_MASK_SLOT: usize = 26;

fn same_source(a: &Source, b: &Source) -> bool {
    Arc::ptr_eq(&a.0, &b.0) && a.1 == b.1
}

impl Run {
    /// The pictures it reads beside the one it draws on.
    fn sources(&self) -> &[Source] {
        match &self.of {
            RunOf::Stamps { sources, .. } => sources,
            RunOf::Paths {
                base: Base::Picture(picture),
                ..
            } => std::slice::from_ref(picture),
            RunOf::Paths {
                base: Base::Nothing | Base::Colour(_),
                ..
            } => &[],
        }
    }

    /// Whether `d` must wait for this run: it binds the picture drawn on, or
    /// may write one the run reads.
    fn held_by(&self, d: &Dispatch<'_>) -> bool {
        let written = [d.dst.buffer(), &d.tmp.buffer, &d.flags.buffer];
        d.sources
            .iter()
            .flatten()
            .map(Bound::buffer)
            .chain(written)
            .any(|b| *b == self.on.buffer)
            || written
                .iter()
                .any(|w| self.sources().iter().any(|s| s.0.buffer == **w))
    }
}

/// What still takes work before it is queued.
enum Open {
    Chain(Chain),
    Run(Run),
}

/// A render's work on the device, recorded and submitted as late as it can
/// be: when something is read back, at the render's end, or once what is
/// queued is a part ([`PART_WORK`]). No more than [`PARTS`] parts are left
/// unfinished and the render's cancel is read between them, so a dropped
/// render gives the device back within about one. Consecutive pixel
/// kernels on one picture join one pass, whichever nodes they come from; the
/// scratch and the counters are the render's, not a node's. An open pass or
/// run is never split.
// A buffer's hash is its identity, which its interior mutability never moves.
#[allow(clippy::mutable_key_type)]
pub(crate) struct Recorder {
    /// The cache's shelf of paths' words, once asked for.
    shelf: Option<Arc<Shelf>>,
    session: Arc<GpuSession>,
    queued: Vec<Queued>,
    params: Vec<u8>,
    /// Buffers to zero before the queued work.
    clears: Vec<wgpu::Buffer>,
    /// Every buffer the queued work and the clears name. The queue's writes
    /// land before them, so writing one of these submits first.
    named: HashSet<wgpu::Buffer>,
    /// Bytes written since the last submit.
    written: u64,
    /// Buffers from outside this render (a cached value) the queued or open
    /// work names, held until a submit that is waited for.
    borrowed: Vec<Arc<GpuBuffer>>,
    parts: Parts<Option<wgpu::SubmissionIndex>>,
    /// The render's, read before each part goes and after each wait.
    cancel: Option<Arc<CancelToken>>,
    /// The guard's marks, `planes` and `words` (bindings 5 to 7).
    scratch: [Arc<GpuBuffer>; 3],
    counters: Arc<GpuBuffer>,
    tallied: u64,
    open: Option<Open>,
    /// Whether the host has waited for something it read.
    waited: bool,
    /// This render's free buffers.
    pool: Arc<Pool>,
    /// The caller's: what compiles the kernels that are not there yet.
    threads: Threads,
}

impl Recorder {
    pub(crate) fn new(
        session: &Arc<GpuSession>,
        threads: Threads,
        cancel: Cancel,
    ) -> Result<Recorder, PixlError> {
        let pool = Arc::new(Pool {
            session: session.clone(),
            free: Mutex::new(HashMap::new()),
            targets: Mutex::new(Vec::new()),
        });
        let one = || pool.take(1, "scratch", First::Recorded);
        let scratch = [one()?, one()?, one()?];
        let counters = one()?;
        Ok(Recorder {
            threads,
            shelf: None,
            session: session.clone(),
            queued: Vec::new(),
            params: Vec::new(),
            clears: Vec::new(),
            named: HashSet::new(),
            written: 0,
            borrowed: Vec::new(),
            parts: Parts::new(),
            cancel: cancel.token(),
            scratch,
            // Full from the start: the first program takes a zeroed buffer.
            tallied: counters.floats,
            counters,
            open: None,
            waited: false,
            pool,
        })
    }

    /// A buffer of `floats` words, uninitialised, for recorded work to fill:
    /// one this render made and no longer holds, or a new one.
    pub(crate) fn alloc(&mut self, floats: u64, label: &str) -> Result<Arc<GpuBuffer>, PixlError> {
        self.pool.take(floats, label, First::Recorded)
    }

    /// [`Recorder::alloc`] for [`Recorder::write`] to fill: one the write
    /// reaches without a submit.
    pub(crate) fn for_writing(
        &mut self,
        floats: u64,
        label: &str,
    ) -> Result<Arc<GpuBuffer>, PixlError> {
        self.pool.take(floats, label, First::Ahead(&self.named))
    }

    /// Counters of `words` words, all 0. Never a buffer the queued work
    /// names: they are zeroed before everything queued.
    pub(crate) fn zeroed(&mut self, words: u64) -> Result<Arc<GpuBuffer>, PixlError> {
        let fresh = self
            .pool
            .take(words, "counters", First::Ahead(&self.named))?;
        self.clears.push(fresh.buffer.clone());
        self.named.insert(fresh.buffer.clone());
        Ok(fresh)
    }

    /// Whether `buffer` is this render's own.
    fn owns(&self, buffer: &GpuBuffer) -> bool {
        std::ptr::eq(buffer.home.as_ptr(), Arc::as_ptr(&self.pool))
    }

    /// The open pass's or run's pictures: the one it writes, and those it
    /// reads.
    fn drawing(&self) -> impl Iterator<Item = &Arc<GpuBuffer>> {
        let (pictures, sources): ([Option<&Arc<GpuBuffer>>; 2], &[Source]) = match &self.open {
            None => ([None, None], &[]),
            Some(Open::Chain(c)) => ([Some(&c.on), c.from.as_ref().map(|(b, _)| b)], &[]),
            Some(Open::Run(r)) => ([Some(&r.on), None], r.sources()),
        };
        pictures
            .into_iter()
            .flatten()
            .chain(sources.iter().map(|s| &s.0))
    }

    /// Whether `buffer` is this render's own and held by nobody but the one
    /// value asked about (and the open pass or run), so that value may be
    /// written over.
    pub(crate) fn spent(&self, buffer: &Arc<GpuBuffer>) -> bool {
        let open = self.drawing().filter(|b| Arc::ptr_eq(b, buffer)).count();
        self.owns(buffer) && Arc::strong_count(buffer) == 1 + open
    }

    /// A buffer this render did not make is kept until the work that names it
    /// is submitted: its own render may be running, and would use it again.
    fn hold(&mut self, buffer: &Arc<GpuBuffer>) {
        if !self.owns(buffer) {
            self.borrowed.push(buffer.clone());
        }
    }

    /// `bytes` written into `buffer` from word `at` ([`Device::put`]), after
    /// everything recorded so far. A queue's writes land before the work
    /// submitted next, so only a buffer that work names makes it go first.
    /// They go in parts of [`WRITES_MAX_BYTES`], submitted as that fills, so
    /// the queue's staging stays bounded.
    pub(crate) fn write(
        &mut self,
        buffer: &GpuBuffer,
        at: u64,
        bytes: &[u8],
    ) -> Result<(), PixlError> {
        if self.named.contains(&buffer.buffer) || self.drawing().any(|b| b.buffer == buffer.buffer)
        {
            self.submit()?;
        }
        let mut to = at * 4;
        for part in bytes.chunks(WRITES_MAX_BYTES as usize) {
            scoped(&buffer.session, || {
                buffer.session.dev.put(&buffer.buffer, to, part)
            })?;
            to += part.len() as u64;
            self.written += part.len() as u64;
            if self.written > WRITES_MAX_BYTES {
                self.submit()?;
            }
        }
        Ok(())
    }

    fn queue(
        &mut self,
        family: Family,
        runs: Runs,
        name: std::fmt::Arguments<'_>,
        words: &[u32],
        binds: Vec<wgpu::Buffer>,
        records: u64,
    ) -> Result<(), PixlError> {
        let dev = &self.session.dev;
        let threads = words.first().copied().unwrap_or(0);
        if threads == 0 {
            return Ok(());
        }
        let Some(groups) = grid(threads, dev.max_groups) else {
            return Err(PixlError::invalid(
                "placement",
                format!(
                    "{name}'s {threads} threads are past what {} dispatches",
                    self.session.adapter
                ),
            ));
        };
        // The pass's work: its workgroups times their size, each thread
        // running `records` records.
        let work = u64::from(groups[0]) * u64::from(groups[1]) * u64::from(WORKGROUP) * records;
        let pass = Pass::Compute {
            family,
            runs,
            groups,
        };
        self.push(pass, words, binds, work)
    }

    /// `pass` of `work` threads times records, with its `words` and bindings,
    /// after what is queued; handed over once that is a part.
    fn push(
        &mut self,
        pass: Pass,
        words: &[u32],
        binds: Vec<wgpu::Buffer>,
        work: u64,
    ) -> Result<(), PixlError> {
        let bytes = words.len() as u64 * 4;
        self.session.fits("a kernel's words", bytes)?;
        let align = self.session.dev.offset_align.max(4);
        let at = (self.params.len() as u64).next_multiple_of(align);
        self.params.resize(at as usize, 0);
        self.params
            .extend_from_slice(bytemuck::cast_slice::<u32, u8>(words));
        self.named.extend(binds.iter().cloned());
        match &pass {
            Pass::Compute { .. } => {}
            Pass::Card { into, .. } => {
                self.named.insert(into.clone());
            }
            Pass::Copy { from, to, .. } => {
                self.named.extend([from.clone(), to.clone()]);
            }
        }
        self.queued.push(Queued {
            pass,
            binds,
            at,
            bytes,
        });
        match self.parts.add(work) || self.params.len() > PARAMS_MAX_BYTES {
            true => self.encode::<u32>(&[], &ONE).map(drop),
            false => Ok(()),
        }
    }

    /// The run a record of `words` words over `area` joins: the open one,
    /// where it draws on `on`, `same` says it lays what this record does and
    /// its words still bind; else what is open is queued and a run of `of`
    /// begins.
    fn run_on(
        &mut self,
        on: &Arc<GpuBuffer>,
        words: usize,
        area: [u32; 4],
        same: impl Fn(&RunOf) -> bool,
        of: impl FnOnce() -> RunOf,
    ) -> Result<Run, PixlError> {
        let [x0, y0, x1, y1] = tiles_over(area);
        let touched = u64::from(x1 - x0) * u64::from(y1 - y0);
        let most = (PARAMS_MAX_BYTES as u64).min(self.session.dev.max_binding) / 4;
        match self.open.take() {
            // At most: a tile and its start for each entry, and one start
            // more.
            Some(Open::Run(run))
                if Arc::ptr_eq(&run.on, on)
                    && same(&run.of)
                    && (HEADER + 2 + run.records.len() + run.tail.len() + words) as u64
                        + 3 * (run.entries + touched)
                        < most =>
            {
                Ok(run)
            }
            open => {
                self.open = open;
                self.close()?;
                Ok(Run {
                    on: on.clone(),
                    of: of(),
                    records: Vec::new(),
                    spans: Vec::new(),
                    hiding: Vec::new(),
                    entries: 0,
                    tail: Vec::new(),
                })
            }
        }
    }

    /// `record` over `area` added to `run`, which is then the open one.
    fn join(&mut self, mut run: Run, record: &[u32], area: [u32; 4]) {
        let span = tiles_over(area);
        run.records.extend_from_slice(record);
        run.spans.push(span);
        run.entries += u64::from(span[2] - span[0]) * u64::from(span[3] - span[1]);
        self.open = Some(Open::Run(run));
    }

    /// One layer laid on its picture through the `stamps` kernel, after what
    /// is recorded so far. It joins the open run where the picture is the
    /// run's, its sources fit the run's [`STAMP_SOURCES`] and the run's words
    /// still bind. A `base` is stated only on a picture nothing has drawn on
    /// yet, so it always begins a run.
    pub(crate) fn stamp(&mut self, layer: Layer<'_>) -> Result<(), PixlError> {
        let Layer {
            on,
            head,
            base,
            from,
            mask,
            record,
            area,
            hides,
        } = layer;
        let reads = [Some(&from), mask.as_ref()];
        let first = match &base {
            Base::Picture(picture) => Some(picture.clone()),
            Base::Nothing | Base::Colour(_) => None,
        };
        let mut run = self.run_on(
            on,
            // Its record, and the run's own words before the records.
            1 + 7 * STAMP_SOURCES + record.len(),
            area,
            |of| {
                matches!(of, RunOf::Stamps { head: h, sources, .. }
                    if *h == head
                        && sources.len()
                            + reads
                                .iter()
                                .flatten()
                                .filter(|r| !sources.iter().any(|s| same_source(s, r)))
                                .count()
                            <= STAMP_SOURCES)
            },
            || RunOf::Stamps {
                head,
                sources: first.into_iter().collect(),
                base,
            },
        )?;
        let mut record = record.to_vec();
        if let RunOf::Stamps { sources, .. } = &mut run.of {
            for (at, read) in [STAMP_SLOT, STAMP_MASK_SLOT].into_iter().zip(reads) {
                let Some(read) = read else { continue };
                let slot = match sources.iter().position(|s| same_source(s, read)) {
                    Some(slot) => slot,
                    None => {
                        sources.push(read.clone());
                        sources.len() - 1
                    }
                };
                record[at] = slot as u32;
            }
        }
        if hides {
            // The tiles it covers to their edges, or to the picture's.
            let whole = |lo: u32, hi: u32, side: u32| {
                let end = match hi == side {
                    true => hi.div_ceil(RUN_TILE),
                    false => hi / RUN_TILE,
                };
                [lo.div_ceil(RUN_TILE), end]
            };
            let [x0, x1] = whole(area[0], area[2], head[2]);
            let [y0, y1] = whole(area[1], area[3], head[3]);
            run.hiding.push((run.spans.len(), [x0, y0, x1, y1]));
        }
        self.join(run, &record, area);
        Ok(())
    }

    /// The shelf in `cache` holding `entries`' words, and their places: the
    /// session's, or a new one of twice its size where they do not fit it, up
    /// to what one buffer, one stage of writes and a quarter of the cache's
    /// budget hold. `None` where they do not fit even so. The cache is asked
    /// once a recorder.
    fn shelve(
        &mut self,
        cache: &RenderCache,
        entries: &[([u32; 4], PathInk)],
    ) -> Result<Option<(Arc<Shelf>, Places)>, PixlError> {
        let id = self.session.id;
        let held = match self.shelf.take() {
            Some(shelf) => Some(shelf),
            None => cache
                .state(&NodeKey::shelf(id))
                .and_then(|s| s.downcast::<Shelf>().ok()),
        };
        if let Some(shelf) = &held
            && let Some(places) = shelf.place(entries)
        {
            self.shelf = held.clone();
            return Ok(Some((shelf.clone(), places)));
        }
        let bytes = WRITES_MAX_BYTES.min(self.session.dev.max_binding);
        let limit = bytes.min(cache.budget() as u64 / 4) / 4;
        // A buffer's room is its size class ([`room`], from 64 words): the
        // largest class within the limit is the largest shelf.
        if limit < 64 {
            return Ok(None);
        }
        let largest = limit - limit % (1 << (limit.ilog2() - 2));
        // At most what they need: a path named twice counts once on the shelf.
        let need: u64 = entries.iter().map(|(_, ink)| ink.words.len() as u64).sum();
        if need > largest {
            self.shelf = held;
            return Ok(None);
        }
        let old = held.map_or(SHELF_WORDS / 2, |shelf| shelf.buffer.floats);
        let shelf = Arc::new(Shelf {
            buffer: self.for_writing((2 * old).max(need).min(largest), "paths")?,
            shelved: Mutex::new(Shelved {
                fresh: Vec::new(),
                used: 0,
                at: HashMap::new(),
            }),
        });
        let places = shelf
            .place(entries)
            .ok_or_else(|| PixlError::invariant("gpu", "a new shelf too small for its paths"))?;
        let held_bytes = shelf.buffer.held_bytes() as usize;
        cache.put_state(NodeKey::shelf(id), shelf.clone(), held_bytes);
        self.shelf = Some(shelf.clone());
        Ok(Some((shelf, places)))
    }

    /// Layers of document paths laid on `on` (its descriptor `head`) through
    /// the `paths` kernel, in order, after what is recorded so far; `within`
    /// takes a layer's area into `on`'s own pixels, as [`Recorder::stamp`]
    /// takes it, `base` too. Each joins the open run on `on` while the run's
    /// words still bind and they are read from the same place: `cache`'s
    /// shelf ([`Recorder::shelve`]), or without a cache (or past a shelf) a
    /// table uploaded with the run. Returns the bytes of path words it
    /// uploads.
    pub(crate) fn path(
        &mut self,
        (on, mut base): (&Arc<GpuBuffer>, Base),
        head: [u32; 7],
        step: PathStep,
        within: impl Fn(Rect) -> [u32; 4],
        cache: Option<&RenderCache>,
    ) -> Result<u64, PixlError> {
        let shelved = match cache {
            Some(cache) => self.shelve(cache, &step.entries)?,
            None => None,
        };
        let mut uploaded = shelved.as_ref().map_or(0, |(_, (_, bytes))| *bytes);
        let bound = WRITES_MAX_BYTES.min(self.session.dev.max_binding) / 4;
        let stride = step.records.len() / step.layers.len().max(1);
        let mut record = Vec::with_capacity(stride + 3);
        // Where this layer's entries begin among the step's.
        let mut next = 0;
        for (own, layer) in step.records.chunks_exact(stride.max(1)).zip(&step.layers) {
            let taken = next..next + layer.entries as usize;
            next = taken.end;
            let entries = &step.entries[taken.clone()];
            // At most: a path the run holds already adds nothing.
            let more: usize = entries.iter().map(|(_, ink)| ink.words.len()).sum();
            let words = own.len() + 3 + entries.len() * PATH_ENTRY_WORDS;
            let area = within(layer.area);
            let from_base = std::mem::replace(&mut base, Base::Nothing);
            let mut run = self.run_on(
                on,
                words,
                area,
                |of| {
                    matches!(of, RunOf::Paths { head: h, from, .. }
                    if *h == head && match (from, &shelved) {
                        (PathSource::Shelf(a), Some((b, _))) => Arc::ptr_eq(a, b),
                        (PathSource::Table { table, .. }, None) => {
                            (table.len() + more) as u64 <= bound
                        }
                        (PathSource::Shelf(_), None)
                        | (PathSource::Table { .. }, Some(_)) => false,
                    })
                },
                || RunOf::Paths {
                    head,
                    base: from_base,
                    from: match &shelved {
                        Some((shelf, _)) => PathSource::Shelf(shelf.clone()),
                        None => PathSource::Table {
                            table: Vec::new(),
                            placed: HashMap::new(),
                        },
                    },
                },
            )?;
            // The entries fit a word: `run_on` holds a run's words to a binding.
            let first = (run.tail.len() / PATH_ENTRY_WORDS) as u32;
            record.clear();
            record.extend_from_slice(own);
            record.extend([first, layer.paints, layer.entries - layer.paints]);
            if shelved.is_none() {
                uploaded += more as u64 * 4;
            }
            if let Run {
                of: RunOf::Paths { from, .. },
                tail,
                ..
            } = &mut run
            {
                for (k, (corner, ink)) in taken.zip(entries) {
                    let at = match (&mut *from, &shelved) {
                        (PathSource::Table { table, placed }, _) => {
                            let words = &ink.words;
                            placed
                                .entry(Arc::as_ptr(words) as usize)
                                .or_insert_with(|| {
                                    let lists = table.len() as u32;
                                    table.extend_from_slice(&words.lists);
                                    let data = table.len() as u32;
                                    table.extend_from_slice(&words.data);
                                    (words.clone(), [lists, data])
                                })
                                .1
                        }
                        (PathSource::Shelf(_), Some((_, (places, _)))) => places[k],
                        (PathSource::Shelf(_), None) => {
                            return Err(PixlError::invariant("gpu", "a run on a shelf not held"));
                        }
                    };
                    tail.extend_from_slice(&ink.shape);
                    tail.extend(at);
                    tail.extend(*corner);
                }
            }
            self.join(run, &record, area);
        }
        Ok(uploaded)
    }

    /// A run's records binned by tile, their order kept, and queued as one
    /// dispatch over the tiles that hold any.
    fn queue_run(&mut self, run: Run) -> Result<(), PixlError> {
        // The thread count, known once the tiles are.
        let mut words = vec![0];
        // Whether every tile is laid: the picture holds nothing yet.
        let every;
        // What the run starts from, where the header states it.
        let ground;
        let (spec, build, family, fields, sources) = match run.of {
            RunOf::Stamps {
                head,
                sources,
                base,
            } => {
                every = !matches!(base, Base::Nothing);
                let based = matches!(base, Base::Picture(_));
                ground = base;
                words.extend(head);
                // No source stated in the family's places, and the word that
                // is always 0.
                words.extend([0; 22]);
                let mut fields = vec![u32::from(based)];
                for k in 0..STAMP_SOURCES {
                    fields.extend(sources.get(k).map_or([0; 7], |s| s.1));
                }
                let sources: Vec<Arc<GpuBuffer>> = sources.into_iter().map(|s| s.0).collect();
                let build = stamps_build(&run.records);
                (&STAMPS, build, Family::Tiles, fields, sources)
            }
            RunOf::Paths { head, base, from } => {
                every = !matches!(base, Base::Nothing);
                words.extend(head);
                // The paths' words are no picture; the one the run starts from
                // (none: zeros); the third source and the word that is always 0.
                words.extend([0; 7]);
                let picture = match &base {
                    Base::Picture(picture) => Some(picture),
                    Base::Nothing | Base::Colour(_) => None,
                };
                words.extend(picture.map_or([0; 7], |p| p.1));
                words.extend([0; 8]);
                let picture = picture.map(|p| p.0.clone());
                ground = base;
                let from = match from {
                    PathSource::Shelf(shelf) => {
                        // The queue stages them until a submit.
                        self.written += shelf.write()?;
                        shelf.buffer.clone()
                    }
                    PathSource::Table { table, .. } => {
                        let from = self.for_writing(table.len().max(1) as u64, "paths")?;
                        self.write(&from, 0, bytemuck::cast_slice(&table))?;
                        from
                    }
                };
                let sources = std::iter::once(from).chain(picture).collect();
                let build = paths_build(&run.records, &run.tail);
                (&PATHS, build, Family::Graph, Vec::new(), sources)
            }
        };
        debug_assert_eq!(words.len(), HEADER);
        ground.state(&mut words);
        // The output's width and height.
        let across = words[3].div_ceil(RUN_TILE) as usize;
        let mut count = vec![0u32; across * words[4].div_ceil(RUN_TILE) as usize];
        let tiles_of = move |[x0, y0, x1, y1]: [u32; 4]| {
            (y0..y1).flat_map(move |y| (x0..x1).map(move |x| y as usize * across + x as usize))
        };
        // Each tile's first record: the last that hides what is under it.
        let mut first = vec![0usize; count.len()];
        for &(r, covered) in &run.hiding {
            for t in tiles_of(covered) {
                first[t] = r;
            }
        }
        for (r, &span) in run.spans.iter().enumerate() {
            for t in tiles_of(span).filter(|&t| r >= first[t]) {
                count[t] += 1;
            }
        }
        // Each tile's count becomes where its next entry goes.
        let (mut tiles, mut starts, mut total) = (Vec::new(), Vec::new(), 0);
        for (t, c) in count.iter_mut().enumerate() {
            let held = *c;
            if held > 0 || every {
                tiles.push(t as u32);
                starts.push(total);
                *c = total;
                total += held;
            }
        }
        starts.push(total);
        let mut entries = vec![0u32; total as usize];
        for (r, &span) in run.spans.iter().enumerate() {
            for t in tiles_of(span).filter(|&t| r >= first[t]) {
                entries[count[t] as usize] = r as u32;
                count[t] += 1;
            }
        }
        words[0] = tiles.len() as u32 * RUN_TILE * RUN_TILE;
        // A thread runs its own tile's entries: the mean of them.
        let records = entries.len().div_ceil(tiles.len().max(1)).max(1) as u64;
        words.extend(fields);
        words.extend([run.spans.len() as u32, tiles.len() as u32]);
        words.extend(run.records);
        words.extend(tiles);
        words.extend(starts);
        words.extend(entries);
        words.extend(run.tail);
        self.hold(&run.on);
        for source in &sources {
            self.hold(source);
        }
        let unread = &self.session.dev.unbound_read;
        let mut binds = vec![run.on.buffer.clone()];
        binds.extend(sources.iter().map(|s| s.buffer.clone()));
        match family {
            // Slots not filled read nothing.
            Family::Tiles => binds.resize(1 + STAMP_SOURCES, unread.clone()),
            // The paths use no scratch and count nothing; their layout binds
            // both.
            Family::Graph | Family::Grade => {
                binds.resize(4, unread.clone());
                binds.extend(self.scratch[..2].iter().map(|b| b.buffer.clone()));
            }
        }
        self.queue(
            family,
            Runs::Spec(spec, build, "main"),
            format_args!("{}", spec.name),
            &words,
            binds,
            records,
        )
    }

    /// One graph dispatch, after what is recorded so far (WebGPU's rule: a
    /// dispatch's writes are visible to the next). A source a kernel does
    /// not read is bound to the session's stand-in (its descriptor says so).
    pub(crate) fn dispatch(&mut self, d: &Dispatch<'_>) -> Result<(), PixlError> {
        // A run still open takes records after this dispatch, and is queued
        // after it: only where neither can see that (a mask made between two
        // layers).
        if !matches!(&self.open, Some(Open::Run(run)) if !run.held_by(d)) {
            self.close()?;
        }
        let build = d.spec.build(&d.words[HEADER..]);
        let runs = Runs::Spec(d.spec, build, d.entry);
        for bound in std::iter::once(&d.dst).chain(d.sources.iter().flatten()) {
            match bound {
                Bound::Value(b) => self.hold(b),
                Bound::Frame(_) => {}
            }
        }
        self.hold(d.tmp);
        self.hold(d.flags);
        let binds = std::iter::once(d.dst.buffer())
            .chain(d.sources.iter().map(|s| {
                s.as_ref()
                    .map_or(&self.session.dev.unbound_read, Bound::buffer)
            }))
            .chain([&d.tmp.buffer, &d.flags.buffer])
            .cloned()
            .collect();
        self.queue(
            Family::Graph,
            runs,
            format_args!("{}::{}", d.spec.name, d.entry),
            &d.words,
            binds,
            1,
        )
    }

    /// One card pass ([`card`]), after what is recorded so far.
    pub(crate) fn draw(&mut self, d: &Draw<'_>) -> Result<(), PixlError> {
        self.close()?;
        let targets = Box::new(self.pool.targets(d.size, d.samples)?);
        self.hold(d.view);
        self.hold(d.into);
        let pass = Pass::Card {
            edges: d.edges,
            targets,
            vertices: d.vertices,
            into: d.into.buffer.clone(),
            at: d.at,
            stride: d.stride,
        };
        let work = u64::from(d.size[0]) * u64::from(d.size[1]) * u64::from(d.samples);
        self.push(pass, d.words, vec![d.view.buffer.clone()], work)
    }

    /// The first `words` words of `from` copied to `to`'s start, after what
    /// is recorded so far.
    pub(crate) fn copy(
        &mut self,
        from: &Arc<GpuBuffer>,
        to: &Arc<GpuBuffer>,
        words: u64,
    ) -> Result<(), PixlError> {
        self.close()?;
        self.hold(from);
        self.hold(to);
        let pass = Pass::Copy {
            from: from.buffer.clone(),
            to: to.buffer.clone(),
            words,
        };
        self.push(pass, &[], Vec::new(), words)
    }

    /// Bindings 1 to 7 of the grade family (`grade.wgsl`).
    fn grade_binds(&self, on: &GpuBuffer, from: Option<&GpuBuffer>) -> Vec<wgpu::Buffer> {
        let dev = &self.session.dev;
        [
            &on.buffer,
            from.map_or(&dev.unbound_read, |b| &b.buffer),
            &dev.unbound_write,
            &self.counters.buffer,
        ]
        .into_iter()
        .chain(self.scratch.iter().map(|b| &b.buffer))
        .cloned()
        .collect()
    }

    /// The open pass or run queued: nothing joins it any more.
    fn close(&mut self) -> Result<(), PixlError> {
        let chain = match self.open.take() {
            None => return Ok(()),
            Some(Open::Run(run)) => return self.queue_run(run),
            Some(Open::Chain(chain)) => chain,
        };
        let alpha = chain.from.as_ref().is_some_and(|(_, alpha)| *alpha);
        let mut words = vec![
            chain.pixels,
            chain.names.len() as u32,
            u32::from(chain.from.is_some()),
            u32::from(alpha),
        ];
        debug_assert_eq!(words.len(), spec::CHAIN_HEADER as usize);
        words.extend(&chain.words);
        let binds = self.grade_binds(&chain.on, chain.from.as_ref().map(|(b, _)| &**b));
        self.queue(
            Family::Grade,
            Runs::Chain(chain.kernels),
            format_args!("chain {:?}", chain.names),
            &words,
            binds,
            chain.names.len() as u64,
        )
    }

    /// One step of a program on `on`, whose counters start at `tally`.
    fn step(
        &mut self,
        on: &Arc<GpuBuffer>,
        pixels: u32,
        tally: u64,
        step: Step,
    ) -> Result<(), PixlError> {
        match step.kernel.way() {
            Way::Pixel(touch) => {
                if step.words.first() != Some(&pixels) {
                    return Err(PixlError::invariant(
                        "gpu",
                        format!("{} is not over its picture's pixels", step.kernel.name()),
                    ));
                }
                let spans = touch.spans(&step.words);
                let mut chain = match self.open.take() {
                    Some(Open::Chain(c))
                        if Arc::ptr_eq(&c.on, on)
                            && c.pixels == pixels
                            && !spans
                                .iter()
                                .any(|s| c.spans.iter().any(|p| s.clashes(*p, pixels))) =>
                    {
                        c
                    }
                    open => {
                        self.open = open;
                        self.close()?;
                        Chain {
                            on: on.clone(),
                            from: None,
                            pixels,
                            spans: Vec::new(),
                            kernels: 0,
                            names: Vec::new(),
                            words: Vec::new(),
                        }
                    }
                };
                chain.spans.extend(spans);
                chain.kernels |= step.kernel.bit();
                chain.names.push(step.kernel.name());
                let record = [
                    step.kernel.index() as u32,
                    step.words.len() as u32,
                    tally as u32,
                ];
                debug_assert_eq!(record.len(), spec::RECORD_HEADER as usize);
                chain.words.extend(record);
                chain.words.extend(step.words);
                self.open = Some(Open::Chain(chain));
                Ok(())
            }
            Way::Grid => {
                self.close()?;
                let binds = self.grade_binds(on, None);
                self.queue(
                    Family::Grade,
                    Runs::Grid(step.kernel),
                    format_args!("{}", step.kernel.name()),
                    &step.words,
                    binds,
                    1,
                )
            }
        }
    }

    /// A grade program (`plan_grade_held`) run on `on`'s first `pixels · 3`
    /// words (an RGB image's colour), in place, or starting from another
    /// picture of the same shape (its alpha copied when it has one). Pauses
    /// only where a read plans what follows; the counts its lines quote stay
    /// on the device until [`Graded::settle`].
    pub(crate) fn grade(
        &mut self,
        on: &Arc<GpuBuffer>,
        from: Option<(&Arc<GpuBuffer>, bool)>,
        pixels: u32,
        mut program: Program,
        mut report: GradeReport,
        cancel: Cancel,
    ) -> Result<Graded, PixlError> {
        let marks = program.steps.iter().any(|s| s.kernel == Kernel::GuardMark);
        let needs = [
            (u64::from(marks) * u64::from(pixels), "the guard's marks"),
            (program.planes, "the grade's f32 scratch"),
            (program.words, "the grade's u32 scratch"),
        ];
        for (k, (need, label)) in needs.into_iter().enumerate() {
            if self.scratch[k].floats < need {
                self.close()?;
                self.scratch[k] = self.alloc(need, label)?;
            }
        }
        let len = program.counters.max(COUNTER_WORDS);
        if self.tallied + len > self.counters.floats {
            self.close()?;
            self.counters = self.zeroed(len.max(TALLIES))?;
            self.tallied = 0;
        }
        let tally = self.tallied;
        self.tallied += len;

        self.hold(on);
        if let Some((source, alpha)) = from {
            self.close()?;
            self.hold(source);
            self.open = Some(Open::Chain(Chain {
                on: on.clone(),
                from: Some((source.clone(), alpha)),
                pixels,
                spans: Vec::new(),
                kernels: 0,
                names: Vec::new(),
                words: Vec::new(),
            }));
        }
        let tallies = std::mem::take(&mut program.tallies);
        let counters = self.counters.clone();
        let (runs, reads) = program.into_runs()?;
        let mut runs = runs.into_iter();
        for step in runs.next().unwrap_or_default() {
            self.step(on, pixels, tally, step)?;
        }
        for (read, run) in reads.into_iter().zip(runs) {
            let (mut pad, mut at, mut len, mut then) = (read.from, read.at, read.len, read.then);
            let (steps, line) = loop {
                cancel.check("grade")?;
                let (source, first) = match pad {
                    Scratchpad::Working => (on.clone(), at),
                    Scratchpad::Planes => (self.scratch[1].clone(), at),
                    Scratchpad::Words => (self.scratch[2].clone(), at),
                    Scratchpad::Counters => (counters.clone(), tally + at),
                };
                let got = self
                    .read(&[(&*source, first, len)], &ONE)?
                    .pop()
                    .unwrap_or_default();
                match then(&got)? {
                    Then::Steps { steps, line } => break (steps, line),
                    Then::Again {
                        from,
                        at: next,
                        len: more,
                        then: after,
                    } => (pad, at, len, then) = (from, next, more, after),
                }
            };
            if let (Some(line), Some(op)) = (line, read.op) {
                reword(&mut report, op, line);
            }
            for step in steps.into_iter().chain(run) {
                self.step(on, pixels, tally, step)?;
            }
        }
        Ok(Graded {
            report,
            tallies,
            counters,
            at: tally,
            len,
        })
    }

    /// Everything recorded so far on its way to the device.
    pub(crate) fn submit(&mut self) -> Result<(), PixlError> {
        self.close()?;
        match self.queued.is_empty() && self.clears.is_empty() && self.written == 0 {
            true => Ok(()),
            false => self.encode::<u32>(&[], &ONE).map(drop),
        }
    }

    /// `len` words of each buffer from word `at`, after everything recorded
    /// so far: one submit, one wait (with two parts unfinished, the oldest's
    /// before it).
    pub(crate) fn read<T: bytemuck::Pod + Send>(
        &mut self,
        wants: &[(&GpuBuffer, u64, u64)],
        threads: &Threads,
    ) -> Result<Vec<Vec<T>>, PixlError> {
        self.close()?;
        let wants: Vec<_> = wants
            .iter()
            .map(|(b, at, len)| (&b.buffer, *at, *len))
            .collect();
        self.encode(&wants, threads)
    }

    /// Whether the host has waited for something it read.
    pub(crate) fn waited(&self) -> bool {
        self.waited
    }

    /// Whether every batch is also the mirror's, which reads it back.
    pub(crate) fn mirrored(&self) -> bool {
        self.session.dev.mirror.is_some()
    }

    /// The queued work taken and encoded, each run of dispatches one compute
    /// pass. Nothing goes once the render is cancelled, nor before the oldest
    /// of [`PARTS`] unfinished parts is done.
    fn batch(&mut self) -> Result<Batch, PixlError> {
        let cancel = Cancel::of(self.cancel.as_ref());
        cancel.check("gpu")?;
        if let Some(oldest) = self.parts.before_next() {
            wait(&self.session, oldest)?;
            cancel.check("gpu")?;
        }
        let queued = std::mem::take(&mut self.queued);
        let params = std::mem::take(&mut self.params);
        let clears = std::mem::take(&mut self.clears);
        let session = &self.session;
        let device = &session.dev.device;
        let kernels = &session.dev.pipelines;
        let runs = queued.iter().filter_map(|q| match &q.pass {
            Pass::Compute { runs, .. } => Some(*runs),
            Pass::Card { .. } => Some(Runs::Card),
            Pass::Copy { .. } => None,
        });
        kernels.ready(runs, &self.threads)?;
        let encoder =
            scoped(session, || {
                let mut encoder = device.create_command_encoder(&Default::default());
                for b in &clears {
                    encoder.clear_buffer(b, 0, None);
                }
                if queued.is_empty() {
                    return Ok(encoder);
                }
                let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("steps"),
                    contents: &params,
                    usage: wgpu::BufferUsages::STORAGE,
                });
                // The open compute pass; a card pass and a copy end it.
                let mut open: Option<wgpu::ComputePass<'static>> = None;
                for q in &queued {
                    let words = wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params,
                            offset: 0,
                            size: std::num::NonZeroU64::new(q.bytes),
                        }),
                    };
                    let entries: Vec<wgpu::BindGroupEntry<'_>> =
                        std::iter::once(words)
                            .chain(q.binds.iter().zip(1..).map(|(b, binding)| {
                                wgpu::BindGroupEntry {
                                    binding,
                                    resource: b.as_entire_binding(),
                                }
                            }))
                            .collect();
                    let group = |layout: &wgpu::BindGroupLayout| {
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout,
                            entries: &entries,
                        })
                    };
                    match &q.pass {
                        Pass::Compute {
                            family,
                            runs,
                            groups,
                        } => {
                            let group = group(match family {
                                Family::Grade => &kernels.layouts.grade.0,
                                Family::Graph => &kernels.layouts.graph.0,
                                Family::Tiles => &kernels.layouts.tiles.0,
                            });
                            let pass = open.get_or_insert_with(|| {
                                encoder
                                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                                        label: Some("render"),
                                        timestamp_writes: None,
                                    })
                                    .forget_lifetime()
                            });
                            pass.set_pipeline(&kernels.of(*runs)?);
                            pass.set_bind_group(0, &group, &[q.at as u32]);
                            pass.dispatch_workgroups(groups[0], groups[1], 1);
                        }
                        Pass::Card {
                            edges,
                            targets,
                            vertices,
                            into,
                            at,
                            stride,
                        } => {
                            // Made when the pass was queued.
                            let card = kernels.card()?;
                            let spread = (targets.samples > 1).then(|| {
                                let words = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &params,
                                    offset: 0,
                                    size: std::num::NonZeroU64::new(q.bytes),
                                });
                                card.spread_group(device, words, targets, into)
                            });
                            let group = group(&card.layout);
                            card::pass(
                                &mut encoder,
                                &mut open,
                                (card, *edges),
                                &group,
                                q.at as u32,
                                targets,
                                *vertices,
                                (into, *at, *stride),
                                spread.as_ref(),
                            );
                        }
                        Pass::Copy { from, to, words } => {
                            open = None;
                            encoder.copy_buffer_to_buffer(from, 0, to, 0, words * 4);
                        }
                    }
                }
                drop(open);
                Ok(encoder)
            })?;
        Ok(Batch {
            encoder,
            queued,
            params,
            clears,
        })
    }

    /// Everything recorded so far submitted, with `words` words of `of` on
    /// their way back and no wait for them.
    pub(crate) fn send_off(&mut self, of: &GpuBuffer, words: u64) -> Result<Coming, PixlError> {
        self.close()?;
        let mut encoder = self.batch()?.encoder;
        let session = self.session.clone();
        let coming = scoped(&session, || {
            let staging = session.dev.back(words);
            encoder.copy_buffer_to_buffer(&of.buffer, 0, &staging, 0, words * 4);
            let index = session.dev.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            Ok(Coming {
                staging,
                words,
                index,
                rx,
                mapped: None,
            })
        })?;
        self.named.clear();
        self.written = 0;
        Ok(coming)
    }

    /// The queued work submitted, with what is wanted back, copied out on
    /// `threads`. With nothing wanted it is one more part, and else all of it
    /// is waited for.
    fn encode<T: bytemuck::Pod + Send>(
        &mut self,
        wants: &[(&wgpu::Buffer, u64, u64)],
        threads: &Threads,
    ) -> Result<Vec<Vec<T>>, PixlError> {
        let Batch {
            encoder,
            queued,
            params,
            clears,
        } = self.batch()?;
        let session = &self.session;
        let kernels = &session.dev.pipelines;
        let mut pipe = session.dev.pipe();
        if let Some(pipe) = &mut pipe {
            pipe.batch(&clears, &params, &queued, kernels)?;
        }
        let (part, got) = submit(session, encoder, wants, pipe, threads)?;
        self.named.clear();
        self.written = 0;
        match wants.is_empty() {
            // What it borrowed stays held: an open chain or run may name it.
            true => self.parts.sent(part),
            false => {
                self.parts.waited();
                self.borrowed.clear();
                self.waited = true;
            }
        }
        Ok(got)
    }
}

/// Words on their way back from the card: the buffer they are copied to, what
/// says it is mapped, and what to wait for it by.
#[derive(Debug)]
pub(crate) struct Coming {
    staging: wgpu::Buffer,
    words: u64,
    index: Option<wgpu::SubmissionIndex>,
    rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    /// What `rx` said, once taken from it.
    mapped: Option<Result<(), wgpu::BufferAsyncError>>,
}

/// Whether `coming` is here, without a wait.
pub(crate) fn ready(session: &GpuSession, coming: &mut Coming) -> bool {
    if coming.mapped.is_none() {
        // A poll that fails is the wait's to report, which it will.
        let _ = session.dev.device.poll(wgpu::PollType::Poll);
        coming.mapped = coming.rx.try_recv().ok();
    }
    coming.mapped.is_some()
}

/// `coming`'s words, waited for where they are not here.
pub(crate) fn arrive(session: &GpuSession, coming: Coming) -> Result<Vec<u32>, PixlError> {
    let Coming {
        staging,
        words,
        index,
        rx,
        mapped,
    } = coming;
    let lost = |e: &dyn std::fmt::Display| PixlError::grade("gpu", format!("readback: {e}"));
    let mapped = match mapped {
        Some(mapped) => mapped,
        None => {
            wait(session, index)?;
            rx.recv_timeout(WAIT).map_err(|e| lost(&e))?
        }
    };
    mapped.map_err(|e| lost(&e))?;
    let view = staging
        .slice(..)
        .get_mapped_range()
        .map_err(|e| PixlError::grade("gpu", format!("readback: {e:?}")))?;
    let got = bytemuck::pod_collect_to_vec::<u8, u32>(&view[..words as usize * 4]);
    drop(view);
    staging.unmap();
    session.dev.release_back(staging);
    Ok(got)
}

/// Wait until `part`'s submission is done, or with `None` everything
/// submitted (the web does not block).
fn wait(session: &GpuSession, part: Option<wgpu::SubmissionIndex>) -> Result<(), PixlError> {
    session
        .dev
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: part,
            timeout: Some(WAIT),
        })
        .map_err(|e| PixlError::grade("gpu", format!("{}: {e}", session.adapter)))?;
    session.check()
}

/// A frame's bytes onto `session`'s device (Pass 116b), checked by the
/// caller already; refused by `gpu_frame` past the device's largest buffer.
/// The buffer is padded to wgpu's copy alignment (4 bytes), which an F16 RGB
/// frame of an odd pixel count needs.
pub(crate) fn upload_frame(session: &GpuSession, pixels: &[u8]) -> Result<wgpu::Buffer, PixlError> {
    let size = (pixels.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
    if size > session.dev.max_binding {
        return Err(PixlError::invalid(
            "gpu_frame",
            format!(
                "{size} bytes, past {}'s largest buffer ({} bytes): upload a smaller frame",
                session.adapter, session.dev.max_binding
            ),
        ));
    }
    scoped(session, || {
        let buffer = session.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size,
            usage: STORAGE,
            mapped_at_creation: false,
        });
        // A submit a part, so the queue's staging stays bounded.
        for (k, part) in pixels.chunks(WRITES_MAX_BYTES as usize).enumerate() {
            session
                .dev
                .put(&buffer, k as u64 * WRITES_MAX_BYTES, part)?;
            session.dev.queue.submit([]);
        }
        wait(session, None)?;
        Ok(buffer)
    })
}

/// A frame's bytes back from the device, as uploaded.
pub(crate) fn read_frame(frame: &GpuFrame) -> Result<Vec<u8>, PixlError> {
    let len = frame.spec.byte_len().unwrap_or(0);
    let line = len / frame.spec.height.max(1) as usize;
    let held = line / frame.spec.width.max(1) as usize * frame.row as usize;
    let whole = held * frame.spec.height as usize;
    let session = &frame.session;
    let encoder = session
        .dev
        .device
        .create_command_encoder(&Default::default());
    let words = submit(
        session,
        encoder,
        &[(&frame.buffer, 0, whole.div_ceil(4) as u64)],
        session.dev.pipe(),
        &ONE,
    )?
    .1
    .pop()
    .unwrap_or_default();
    let lines = bytemuck::cast_slice::<u32, u8>(&words).chunks(held.max(1));
    let bytes = lines.take(frame.spec.height as usize);
    Ok(bytes
        .flat_map(|l| &l[..line.min(l.len())])
        .copied()
        .collect())
}

/// The wgpu format of a caller's texture of `texel`s.
pub(crate) fn texture_format(texel: GpuTexel) -> wgpu::TextureFormat {
    match texel {
        GpuTexel::F16 => wgpu::TextureFormat::Rgba16Float,
        GpuTexel::F32 => wgpu::TextureFormat::Rgba32Float,
        GpuTexel::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
        GpuTexel::Bgra8 => wgpu::TextureFormat::Bgra8Unorm,
    }
}

/// Which way a texture is copied.
#[derive(Clone, Copy)]
pub(crate) enum TextureCopy {
    OutOfTexture,
    IntoTexture,
}

/// `buffer`, whose lines are `bytes_per_row` apart, and the `size` texels of
/// `texture` from `origin`, copied one into the other on the device.
///
/// With `hand_back` (a native texture, which another API reads after us) the
/// texture is put in that state (Vulkan's `GENERAL`) and the copy is waited
/// for. Without it the texture is the host's own device's: wgpu keeps its
/// state and its one queue keeps the order, so the copy is only submitted. No
/// more than [`PARTS`] such copies are left unfinished on the session: the next
/// waits for the oldest, and with it for the work submitted before it.
pub(crate) fn copy_texture(
    session: &GpuSession,
    (texture, hand_back): (&wgpu::Texture, Option<wgpu::wgt::TextureUses>),
    (buffer, bytes_per_row): (&wgpu::Buffer, u32),
    (origin, size): ([u32; 2], [u32; 2]),
    way: TextureCopy,
) -> Result<(), PixlError> {
    let size = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    let lines = wgpu::TexelCopyBufferInfo {
        buffer,
        layout: wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(size.height),
        },
    };
    let part = wgpu::TexelCopyTextureInfo {
        texture,
        mip_level: 0,
        origin: wgpu::Origin3d {
            x: origin[0],
            y: origin[1],
            z: 0,
        },
        aspect: wgpu::TextureAspect::All,
    };
    // The mirror has no textures: a copy's buffer crosses the pipe, the
    // child's words in before they go into a texture, this device's out
    // after they came from one.
    let lines_words = [(buffer, 0, buffer.size() / 4)];
    if let (TextureCopy::IntoTexture, Some(mut pipe)) = (way, session.dev.pipe()) {
        let words = pipe.read(&lines_words)?.pop().unwrap_or_default();
        session
            .dev
            .queue
            .write_buffer(buffer, 0, bytemuck::cast_slice(&words));
    }
    copied(
        session,
        hand_back.map(|state| (texture, state)),
        |encoder| match way {
            TextureCopy::OutOfTexture => encoder.copy_texture_to_buffer(part, lines, size),
            TextureCopy::IntoTexture => encoder.copy_buffer_to_texture(lines, part, size),
        },
    )?;
    if let (TextureCopy::OutOfTexture, Some(m)) = (way, &session.dev.mirror) {
        let encoder = session
            .dev
            .device
            .create_command_encoder(&Default::default());
        let words = submit::<u32>(session, encoder, &lines_words, None, &ONE)?
            .1
            .pop()
            .unwrap_or_default();
        let mut pipe = m.lock().unwrap_or_else(|e| e.into_inner());
        pipe.write(buffer, 0, bytemuck::cast_slice(&words))?;
    }
    Ok(())
}

/// The `size` texels of `from` at `from_at` copied into `to` at `to_at`, on the
/// device, as [`copy_texture`] orders a copy into `to`. The two are distinct.
pub(crate) fn copy_between(
    session: &GpuSession,
    (from, from_at): (&wgpu::Texture, [u32; 2]),
    (to, hand_back, to_at): (&wgpu::Texture, Option<wgpu::wgt::TextureUses>, [u32; 2]),
    size: [u32; 2],
) -> Result<(), PixlError> {
    fn part(texture: &wgpu::Texture, at: [u32; 2]) -> wgpu::TexelCopyTextureInfo<'_> {
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: at[0],
                y: at[1],
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        }
    }
    let size = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    copied(session, hand_back.map(|state| (to, state)), |encoder| {
        encoder.copy_texture_to_texture(part(from, from_at), part(to, to_at), size);
    })
}

/// One copy into or out of a caller's texture, recorded by `record` and
/// submitted; `hand_back` and the bound are [`copy_texture`]'s.
fn copied(
    session: &GpuSession,
    hand_back: Option<(&wgpu::Texture, wgpu::wgt::TextureUses)>,
    record: impl FnOnce(&mut wgpu::CommandEncoder),
) -> Result<(), PixlError> {
    // Held across the submit, so the bound holds for writers side by side.
    let mut unfinished = hand_back
        .is_none()
        .then(|| session.dev.copies.lock().unwrap_or_else(|e| e.into_inner()));
    if let Some(oldest) = unfinished.as_mut().and_then(|c| c.before_next()) {
        wait(session, Some(oldest))?;
    }
    let index = scoped(session, || {
        let mut encoder = session
            .dev
            .device
            .create_command_encoder(&Default::default());
        record(&mut encoder);
        if let Some((texture, state)) = hand_back {
            encoder.transition_resources(
                std::iter::empty(),
                std::iter::once(wgpu::wgt::TextureTransition {
                    texture,
                    selector: None,
                    state,
                }),
            );
        }
        let index = session.dev.queue.submit([encoder.finish()]);
        if hand_back.is_some() {
            wait(session, None)?;
        }
        Ok(index)
    })?;
    if let (Some(c), Some(index)) = (&mut unfinished, index) {
        c.sent(index);
    }
    Ok(())
}

/// The state a caller's texture is in between two uses of it here: two reads at
/// once, which is `GENERAL` in Vulkan.
pub(crate) const HANDED_OVER: wgpu::wgt::TextureUses =
    wgpu::wgt::TextureUses::COPY_SRC.union(wgpu::wgt::TextureUses::RESOURCE);

impl Device {
    pub(crate) fn wgpu(&self) -> &wgpu::Device {
        &self.device
    }

    /// Whether the device is the host's own `wgpu` device.
    pub(crate) fn hosted(&self) -> bool {
        matches!(self.health, Health::Host)
    }
}

/// A buffer a texture's lines are copied to, `bytes` long.
pub(crate) fn lines_buffer(session: &GpuSession, bytes: u64) -> Result<wgpu::Buffer, PixlError> {
    session.fits("the texture's copy", bytes)?;
    scoped(session, || {
        Ok(session.dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: bytes,
            usage: STORAGE,
            mapped_at_creation: false,
        }))
    })
}

#[cfg(test)]
pub(crate) mod tests {
    /// Every module the device compiles parses and validates as naga
    /// (wgpu's shader compiler) reads it, on any machine: the grade family's
    /// and each graph spec's. A WGSL slip shows on Linux, not first at a
    /// device's `GpuSession::open`.
    #[test]
    fn the_kernels_parse_and_validate() {
        use wgpu::naga;
        // The one module made only where the device takes it (`takes_four`).
        const FOUR: &str = "card of four";
        let modules = [
            (
                "grade".to_string(),
                super::spec::grade_module(super::Kernel::EVERY),
            ),
            ("card".to_string(), super::super::card::ONE.to_string()),
            (FOUR.to_string(), super::super::card::WGSL.to_string()),
            ("spread".to_string(), super::super::card::SPREAD.to_string()),
        ]
        .into_iter()
        .chain(
            crate::gpu::spec::GRAPH_SPECS
                .iter()
                .flat_map(|s| s.builds().iter().map(move |b| (s, *b)))
                .map(|(s, b)| (format!("{} {b:?}", s.name), super::spec::graph_module(s, b))),
        );
        for (name, source) in modules {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                match name == FOUR {
                    true => naga::valid::Capabilities::MULTISAMPLED_SHADING,
                    false => naga::valid::Capabilities::empty(),
                },
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        }
    }

    /// The classes are `q · 2^(k−2)` for `q` in `4..8`, from 64 words: a
    /// buffer gets the first that holds it, and never more than the device
    /// binds.
    #[test]
    fn a_buffers_room_is_its_size_class() {
        let classes: Vec<u64> = (6..=20)
            .flat_map(|k| (4..8).map(move |q| q << (k - 2)))
            .collect();
        for words in 1..=5000u64 {
            let want = classes.iter().copied().find(|&c| c >= words);
            assert_eq!(Some(super::room(words, u64::MAX)), want, "{words}");
        }
        assert_eq!(super::room(1000, 1001), 1001);
    }

    /// A part goes once the work queued passes [`super::PART_WORK`], and no
    /// more than two are left unfinished: the oldest is waited for first.
    #[test]
    fn work_goes_in_parts_two_unfinished() {
        let mut parts = super::Parts::<u32>::new();
        // What is queued, whether that is a part, and then the one to wait for.
        for (k, (work, due, wait)) in [
            (super::PART_WORK, false, None),
            (1, true, None),
            (super::PART_WORK + 1, true, None),
            (super::PART_WORK + 1, true, Some(0)),
            (u64::MAX, true, Some(1)),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(parts.add(work), due, "row {k}");
            if due {
                assert_eq!(parts.before_next(), wait, "row {k}");
                parts.sent(parts.unfinished.back().map_or(0, |last| last + 1));
            }
        }
        // A read waits for all of them.
        parts.waited();
        assert_eq!((parts.before_next(), parts.add(1)), (None, false));
    }

    /// A device, or `None` where there is none and none is required
    /// (`PIXL_GPU_REQUIRED=1` makes its lack a failure).
    pub(crate) fn session() -> Option<std::sync::Arc<crate::gpu::GpuSession>> {
        use crate::gpu::{GpuAdapter, GpuBackend, GpuSession, GpuSpec};
        let opened = GpuSession::open(GpuSpec {
            backend: if cfg!(target_vendor = "apple") {
                GpuBackend::Metal
            } else {
                GpuBackend::Vulkan
            },
            adapter: GpuAdapter::HighPerformance,
        });
        match opened {
            Ok(session) => Some(session),
            Err(e) if std::env::var_os("PIXL_GPU_REQUIRED").is_none() => {
                eprintln!("skipping: {e}");
                None
            }
            Err(e) => panic!("{e}"),
        }
    }

    /// Bytes land as they stand, four to a little-endian word and the tail
    /// padded with zeros: short of a word, and past what is staged at once.
    #[test]
    fn a_write_of_any_length_lands_whole() {
        let Some(session) = session() else { return };
        let mut rec = super::Recorder::new(&session, super::ONE, crate::cancel::Cancel::NONE)
            .expect("a recorder");
        let past = super::WRITES_MAX_BYTES as usize + 6;
        for len in [1, 4, 7, past] {
            let bytes: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let words = len.div_ceil(4) as u64;
            let buffer = rec.for_writing(words, "upload").expect("a buffer");
            rec.write(&buffer, 0, &bytes).expect("written");
            let want: Vec<u32> = (0..len.div_ceil(4))
                .map(|w| {
                    (0..4).fold(0u32, |v, k| {
                        v | u32::from(*bytes.get(4 * w + k).unwrap_or(&0)) << (8 * k)
                    })
                })
                .collect();
            let got = rec
                .read::<u32>(&[(&buffer, 0, words)], &super::ONE)
                .expect("read");
            assert!(got == [want], "{len} bytes");
        }
    }

    /// Dehaze's light from the device's list is the CPU's over the whole
    /// picture, bit for bit: a hazy picture, a flat sky past the list (the
    /// picture read back instead), negative samples and samples past 1, signed
    /// zeros at the cut, and tiny pictures.
    #[test]
    fn the_devices_atmospheric_light_is_the_cpus() {
        use crate::color::grade::{
            Blend, Dehaze, Grade, GradeLayer, GradeOp, GradeSpace, GradeStage,
        };
        use crate::gpu::{GuardSums, HeldCtx, plan_grade_held};

        let Some(session) = session() else { return };
        let noise = |i: usize| {
            let x = (i as u32).wrapping_mul(2_654_435_761) ^ 0x9E37_79B9;
            (x >> 8) as f32 / (1u32 << 24) as f32
        };
        type Picture<'a> = &'a dyn Fn(usize, usize, usize) -> f32;
        // Haze thickening toward the top.
        let hazy = |x: usize, y: usize, c: usize| {
            0.8 - 0.5 * (y as f32 / 360.0) + 0.2 * noise((y * 480 + x) * 3 + c)
        };
        // Most of it one bright value: 90 000 px reach the cut, past the list.
        let sky = |x: usize, y: usize, c: usize| match y < 225 {
            true => [0.7, 0.75, 0.9][c],
            false => 0.3 * noise((y * 400 + x) * 3 + c),
        };
        let wild = |x: usize, y: usize, c: usize| 3.0 * noise((y * 301 + x) * 3 + c) - 1.0;
        // The dark channel is a zero of either sign almost everywhere.
        let zeros = |x: usize, y: usize, c: usize| match (c, (x + y) % 3) {
            (0, 0) => -0.0,
            (0, _) => 0.0,
            _ => noise((y * 64 + x) * 3 + c),
        };
        let cases: [(&str, u32, u32, Picture<'_>, &str); 6] = [
            ("hazy", 480, 360, &hazy, "the device listed"),
            ("flat sky", 400, 300, &sky, "whole picture read back"),
            ("negative and past 1", 301, 203, &wild, "the device listed"),
            ("signed zeros", 64, 48, &zeros, "the device listed"),
            ("one pixel", 1, 1, &hazy, "the device listed"),
            ("3 by 2", 3, 2, &hazy, "the device listed"),
        ];
        let dehaze = Dehaze {
            amount: 0.5,
            radius: 0.02,
            smoothing: None,
        };
        let grade = Grade {
            layers: vec![GradeLayer {
                name: "look".into(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Dehaze(dehaze)],
                }],
            }],
        };
        for (name, w, h, at, read) in cases {
            let samples: Vec<f32> = (0..(w * h) as usize)
                .flat_map(|i| {
                    let (x, y) = (i % w as usize, i / w as usize);
                    [at(x, y, 0), at(x, y, 1), at(x, y, 2)]
                })
                .collect();
            let plan =
                crate::color::grade_run::plan(&grade, false, None, w, h, crate::limits::Cap::NONE)
                    .expect("planned");
            let window = crate::framing::Window::full(w, h);
            let ctx = HeldCtx::off();
            let (program, report) =
                plan_grade_held(&plan, &window, GuardSums::DoubleSingle, &ctx).expect("a program");
            let mut rec = super::Recorder::new(&session, super::ONE, crate::cancel::Cancel::NONE)
                .expect("a recorder");
            let picture = rec
                .for_writing(samples.len() as u64, "picture")
                .expect("a buffer");
            let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            rec.write(&picture, 0, &bytes).expect("written");
            let graded = rec
                .grade(
                    &picture,
                    None,
                    w * h,
                    program,
                    report,
                    crate::cancel::Cancel::NONE,
                )
                .expect("graded");
            let r = crate::color::detail::dehaze_radius_px(&dehaze, &window);
            let (want, _) =
                crate::color::detail::dehaze_light(&samples, w as usize, h as usize, r, 4);
            let made = ctx.made.lock().unwrap();
            let Some(crate::held::Held::Dehaze { light, .. }) = made.first().map(|m| &m.value)
            else {
                panic!("{name}: a light");
            };
            assert_eq!(light.map(f32::to_bits), want.map(f32::to_bits), "{name}");
            let line = &graded.report.layers[0].stages[0].ops[0];
            // Too dark a light models no haze, and says where it came from all
            // the same.
            assert!(line.contains(read), "{name}: {line}");
        }
    }

    /// Denoise's noise from the device's tile statistics is the CPU's over
    /// the whole picture: a noisy gradient with clipped tiles, a flat picture,
    /// one with most samples equal, and two no tile counts on (smaller than a
    /// tile, and a long strip read whole). The two planes differ only by the
    /// device's rounding, so the numbers do by as little.
    #[test]
    fn the_devices_noise_estimate_is_the_cpus() {
        use crate::color::grade::{
            Blend, Denoise, Grade, GradeLayer, GradeOp, GradeSpace, GradeStage,
        };
        use crate::gpu::{GuardSums, HeldCtx, plan_grade_held};

        let Some(session) = session() else { return };
        let noise = |i: usize| {
            let x = (i as u32).wrapping_mul(2_654_435_761) ^ 0x9E37_79B9;
            (x >> 8) as f32 / (1u32 << 24) as f32
        };
        type Picture<'a> = &'a dyn Fn(usize, usize, usize) -> f32;
        let gradient = |x: usize, y: usize, c: usize| {
            0.1 + 0.003 * x as f32 + 0.05 * noise((y * 301 + x) * 3 + c)
        };
        let flat = |_: usize, _: usize, c: usize| [0.5, 0.25, 0.125][c];
        let mostly = |x: usize, y: usize, c: usize| match (x + 3 * y) % 11 {
            0 => noise((y * 130 + x) * 3 + c),
            _ => 0.5,
        };
        let cases: [(&str, u32, u32, Picture<'_>); 5] = [
            ("noisy gradient", 301, 203, &gradient),
            ("flat", 96, 64, &flat),
            ("most samples equal", 130, 97, &mostly),
            ("smaller than a tile", 20, 12, &gradient),
            ("a strip", 400, 5, &gradient),
        ];
        let denoise = Denoise {
            luminance: 0.7,
            luminance_detail: 0.3,
            colour: 1.0,
            colour_detail: 0.5,
            reach: 0.1,
        };
        let grade = Grade {
            layers: vec![GradeLayer {
                name: "look".into(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Denoise(denoise)],
                }],
            }],
        };
        for (name, w, h, at) in cases {
            let samples: Vec<f32> = (0..(w * h) as usize)
                .flat_map(|i| {
                    let (x, y) = (i % w as usize, i / w as usize);
                    [at(x, y, 0), at(x, y, 1), at(x, y, 2)]
                })
                .collect();
            let plan =
                crate::color::grade_run::plan(&grade, false, None, w, h, crate::limits::Cap::NONE)
                    .expect("planned");
            let window = crate::framing::Window::full(w, h);
            let ctx = HeldCtx::off();
            let (program, report) =
                plan_grade_held(&plan, &window, GuardSums::DoubleSingle, &ctx).expect("a program");
            let mut rec = super::Recorder::new(&session, super::ONE, crate::cancel::Cancel::NONE)
                .expect("a recorder");
            let picture = rec
                .for_writing(samples.len() as u64, "picture")
                .expect("a buffer");
            let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            rec.write(&picture, 0, &bytes).expect("written");
            rec.grade(
                &picture,
                None,
                w * h,
                program,
                report,
                crate::cancel::Cancel::NONE,
            )
            .expect("graded");
            let (wide, high) = (w as usize, h as usize);
            let levels = crate::color::denoise::levels(denoise.reach, wide, high);
            let want = crate::color::denoise::measure(
                &mut samples.clone(),
                (wide, high),
                levels,
                &denoise,
                plan.layers[0].stages[0].luma,
                4,
            )
            .expect("measured");
            let made = ctx.made.lock().unwrap();
            let Some(crate::held::Held::Denoise { curves, .. }) = made.first().map(|m| &m.value)
            else {
                panic!("{name}: a noise estimate");
            };
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-6 + 1e-3 * b.abs();
            for (p, (got, want)) in curves.iter().zip(&want).enumerate() {
                let (Some(got), Some(want)) = (got, want) else {
                    panic!("{name}: plane {p} measured");
                };
                let (got, want) = (got.report(), want.report());
                assert_eq!(got.bins.len(), want.bins.len(), "{name}: plane {p}");
                for (g, c) in got.bins.iter().zip(&want.bins) {
                    assert_eq!(
                        (g.tiles, g.flat_tiles),
                        (c.tiles, c.flat_tiles),
                        "{name}: plane {p}"
                    );
                    assert!(
                        close(g.level, c.level)
                            && close(g.amplitude, c.amplitude)
                            && close(g.amplitude_read, c.amplitude_read),
                        "{name}: plane {p}: {g:?} for {c:?}"
                    );
                }
                assert!(
                    got.shape_read.len() == levels
                        && got
                            .shape_read
                            .iter()
                            .zip(&want.shape_read)
                            .all(|(&g, &c)| close(g, c)),
                    "{name}: plane {p}: {:?} for {:?}",
                    got.shape_read,
                    want.shape_read
                );
            }
        }
    }

    // A buffer's hash is its identity.
    #[allow(clippy::mutable_key_type)]
    #[test]
    fn a_renders_buffers_are_used_again() {
        use std::collections::HashSet;

        let Some(session) = session() else { return };
        let mut rec = super::Recorder::new(&session, super::ONE, crate::cancel::Cancel::NONE)
            .expect("a recorder");

        // 300 layers of 300 sizes, two alive at a time: at most two buffers
        // a class.
        let (mut made, mut classes) = (HashSet::new(), HashSet::new());
        let mut under = None;
        for i in 0..300u64 {
            let words = 100 + 37 * i;
            let layer = rec.alloc(words, "layer").expect("a layer");
            assert_eq!(layer.floats(), words);
            assert!(layer.buffer.size() >= words * 4);
            made.insert(layer.buffer.clone());
            classes.insert(layer.buffer.size());
            under = Some(layer);
        }
        assert!(
            made.len() <= 2 * classes.len(),
            "{} buffers, {} classes",
            made.len(),
            classes.len()
        );
        assert!(rec.spent(under.as_ref().expect("the last")));
        let also = under.clone();
        assert!(!rec.spent(also.as_ref().expect("the last")));

        // A buffer queued work names (here a clear) is not written ahead of
        // it: another is taken until the submit.
        let first = rec.zeroed(64).expect("zeroed");
        let named = first.buffer.clone();
        drop(first);
        let other = rec.for_writing(64, "upload").expect("another");
        assert!(other.buffer != named);
        rec.submit().expect("submits");
        let again = rec.for_writing(64, "upload").expect("the first");
        assert!(again.buffer == named);

        // A write to a buffer a queued clear names lands after the clear.
        let cleared = rec.zeroed(64).expect("zeroed");
        rec.write(&cleared, 0, &7u32.to_le_bytes())
            .expect("written");
        assert_eq!(
            rec.read::<u32>(&[(&cleared, 0, 2)], &super::ONE)
                .expect("read"),
            vec![vec![7, 0]]
        );
    }
}
