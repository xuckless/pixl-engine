//! PIXL behind a C interface (`include/pixl.h`, which states each function's
//! contract for C and Swift). One function makes every call of `pixl-host`;
//! the rest move bytes, objects and textures across, and play a compiled
//! program from an audio thread.
//!
//! What a pointer names is the caller's from the function that made it until
//! the function that frees it; nothing here keeps one past its call.

use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::ptr::NonNull;
use std::sync::Arc;

use pixl_engine::PixlError;
use pixl_engine::Time;
use pixl_engine::frame::{FrameFields, FrameLayout, MemoryFrame, PlaneAt};
use pixl_engine::graph::nodes::pixel_source::PixelColour;
use pixl_engine::graph::{Frame, FrameProvider};
use pixl_engine::pixl_audio::unit::FadeShape;
use pixl_engine::pixl_audio::{Event, EventKind, LoopRange, Program, Runtime};
use pixl_engine::{GpuSession, VulkanDevice};
use pixl_host::{Object, Objects, Reply, error_json};
use serde::Deserialize;
use serde_json::Value;

/// The ABI `pixl.h` describes; `abi.py` states when it is raised.
pub const PIXL_ABI_VERSION: u32 = 1;

/// [`PIXL_ABI_VERSION`] of this library.
#[unsafe(no_mangle)]
pub extern "C" fn pixl_abi_version() -> u32 {
    PIXL_ABI_VERSION
}

/// This crate's version, terminated and static.
#[unsafe(no_mangle)]
pub extern "C" fn pixl_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// An object of `pixl-host`, one reference to it.
pub struct PixlObject(Object);

/// A call's answer: the report and its objects, or the error's document.
pub struct PixlReply {
    ok: bool,
    json: Vec<u8>,
    objects: Vec<(String, Object)>,
}

fn reply(answer: Result<Reply, PixlError>) -> *mut PixlReply {
    let made = match answer {
        Ok(r) => PixlReply {
            ok: true,
            json: r.json.to_string().into_bytes(),
            objects: r.objects,
        },
        Err(e) => PixlReply {
            ok: false,
            json: error_json(&e).to_string().into_bytes(),
            objects: Vec::new(),
        },
    };
    Box::into_raw(Box::new(made))
}

/// `len` values at `data`; none when it is null.
///
/// # Safety
/// `data` is null, or `len` readable values that nothing changes during
/// `'a`.
unsafe fn slice<'a, T>(data: *const T, len: usize) -> &'a [T] {
    if data.is_null() {
        &[]
    } else {
        // SAFETY: not null, and the caller vouches for `len` values.
        unsafe { std::slice::from_raw_parts(data, len) }
    }
}

fn boxed(object: Object) -> *mut PixlObject {
    Box::into_raw(Box::new(PixlObject(object)))
}

/// One object of a call, by name.
#[repr(C)]
pub struct PixlNamed {
    pub name: *const c_char,
    pub object: *const PixlObject,
}

/// # Safety
/// `name` is null or a C string.
unsafe fn text<'a>(name: *const c_char, field: &str) -> Result<&'a str, PixlError> {
    if name.is_null() {
        return Err(PixlError::invalid(field, "is null"));
    }
    // SAFETY: not null, and the caller vouches for a C string.
    unsafe { CStr::from_ptr(name) }
        .to_str()
        .map_err(|_| PixlError::invalid(field, "is not UTF-8"))
}

/// Make call `name` with the JSON `request` and `count` objects, on this
/// thread, to its end. Never null.
///
/// # Safety
/// `name` is a C string, `request` is `request_len` bytes, and `objects` is
/// `count` entries whose names are C strings and whose objects are live; all
/// of it unchanged until this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_call(
    name: *const c_char,
    request: *const u8,
    request_len: usize,
    objects: *const PixlNamed,
    count: usize,
) -> *mut PixlReply {
    let made = || -> Result<Reply, PixlError> {
        // SAFETY: the caller's promise above, passed on.
        let (name, request, objects) = unsafe {
            (
                text(name, "call")?,
                slice(request, request_len),
                slice(objects, count),
            )
        };
        let request: Value = serde_json::from_slice(request)
            .map_err(|e| PixlError::invalid("request", format!("is not JSON: {e}")))?;
        let mut all = Objects::new();
        for entry in objects {
            // SAFETY: as above, for each entry's name and object.
            let (name, object) = unsafe { (text(entry.name, "objects")?, entry.object.as_ref()) };
            let object = object.ok_or_else(|| PixlError::invalid(name, "is null"))?;
            all.set(name, object.0.clone());
        }
        pixl_host::call(name, request, &all)
    };
    reply(made())
}

/// Whether call `name` takes a `cancel` object; `false` for no such call.
///
/// # Safety
/// `name` is null or a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_call_cancels(name: *const c_char) -> bool {
    // SAFETY: the caller's promise.
    let name = unsafe { text(name, "call") };
    name.is_ok_and(|name| {
        pixl_host::CALLS
            .iter()
            .any(|c| c.name == name && c.takes.iter().any(|group| group.contains(&"cancel")))
    })
}

/// Whether the call was made; if not, its JSON is the error's document.
///
/// # Safety
/// `reply` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_reply_ok(reply: *const PixlReply) -> bool {
    // SAFETY: the caller's promise.
    unsafe { reply.as_ref() }.is_some_and(|r| r.ok)
}

/// The JSON's bytes, `*len` of them, with no terminator; they live as long as
/// the reply.
///
/// # Safety
/// `reply` is live and `len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_reply_json(reply: *const PixlReply, len: *mut usize) -> *const u8 {
    // SAFETY: the caller's promise.
    unsafe { out(reply.as_ref().map(|r| r.json.as_slice()), len) }
}

/// # Safety
/// `len` is writable.
unsafe fn out<T>(found: Option<&[T]>, len: *mut usize) -> *const T {
    let (data, n) = found.map_or((ptr::null(), 0), |s| (s.as_ptr(), s.len()));
    // SAFETY: the caller's promise.
    unsafe { len.write(n) };
    data
}

/// # Safety
/// `reply` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_reply_count(reply: *const PixlReply) -> usize {
    // SAFETY: the caller's promise.
    unsafe { reply.as_ref() }.map_or(0, |r| r.objects.len())
}

/// The name of object `i`, `*len` UTF-8 bytes with no terminator; null past
/// the last.
///
/// # Safety
/// `reply` is live and `len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_reply_name(
    reply: *const PixlReply,
    i: usize,
    len: *mut usize,
) -> *const u8 {
    // SAFETY: the caller's promise.
    unsafe {
        out(
            reply
                .as_ref()
                .and_then(|r| r.objects.get(i))
                .map(|(name, _)| name.as_bytes()),
            len,
        )
    }
}

/// A new reference to object `i`, for `pixl_object_free`; null past the last.
///
/// # Safety
/// `reply` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_reply_object(reply: *const PixlReply, i: usize) -> *mut PixlObject {
    // SAFETY: the caller's promise.
    unsafe { reply.as_ref() }
        .and_then(|r| r.objects.get(i))
        .map_or(ptr::null_mut(), |(_, o)| boxed(o.clone()))
}

/// # Safety
/// `reply` is null or live, and not used after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_reply_free(reply: *mut PixlReply) {
    if !reply.is_null() {
        // SAFETY: made by `reply` above, and freed once by promise.
        drop(unsafe { Box::from_raw(reply) });
    }
}

/// An object of `len` bytes, copied.
///
/// # Safety
/// `data` is `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_object_from_bytes(data: *const u8, len: usize) -> *mut PixlObject {
    // SAFETY: the caller's promise.
    boxed(Object::Bytes(Arc::new(
        unsafe { slice(data, len) }.to_vec(),
    )))
}

/// An object of `len` samples, copied.
///
/// # Safety
/// `data` is `len` readable floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_object_from_floats(data: *const f32, len: usize) -> *mut PixlObject {
    // SAFETY: the caller's promise.
    boxed(Object::Floats(Arc::new(
        unsafe { slice(data, len) }.to_vec(),
    )))
}

/// The bytes of a bytes object, `*len` of them, living as long as it; null
/// for another kind.
///
/// # Safety
/// `object` is live and `len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_object_bytes(
    object: *const PixlObject,
    len: *mut usize,
) -> *const u8 {
    // SAFETY: the caller's promise.
    unsafe {
        let found = match object.as_ref() {
            Some(PixlObject(Object::Bytes(b))) => Some(b.as_slice()),
            Some(_) | None => None,
        };
        out(found, len)
    }
}

/// The samples of a floats object, as `pixl_object_bytes`.
///
/// # Safety
/// `object` is live and `len` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_object_floats(
    object: *const PixlObject,
    len: *mut usize,
) -> *const f32 {
    // SAFETY: the caller's promise.
    unsafe {
        let found = match object.as_ref() {
            Some(PixlObject(Object::Floats(f))) => Some(f.as_slice()),
            Some(_) | None => None,
        };
        out(found, len)
    }
}

/// Ask the calls holding the cancel token `object` to stop; any thread may.
/// `false` when it is no cancel token.
///
/// # Safety
/// `object` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_cancel(object: *const PixlObject) -> bool {
    // SAFETY: the caller's promise.
    match unsafe { object.as_ref() } {
        Some(PixlObject(Object::Cancel(token))) => {
            token.cancel();
            true
        }
        Some(_) | None => false,
    }
}

/// The steps the calls holding the cancel token `object` have counted.
/// `false`, and nothing written, when it is no cancel token.
///
/// # Safety
/// `object` is live, `done` and `total` writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_progress(
    object: *const PixlObject,
    done: *mut u64,
    total: *mut u64,
) -> bool {
    // SAFETY: the caller's promise.
    match unsafe { object.as_ref() } {
        Some(PixlObject(Object::Cancel(token))) => {
            let p = token.progress();
            // SAFETY: the caller's promise.
            unsafe {
                done.write(p.done);
                total.write(p.total);
            }
            true
        }
        Some(_) | None => false,
    }
}

/// # Safety
/// `object` is null or live, and not used after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_object_free(object: *mut PixlObject) {
    if !object.is_null() {
        // SAFETY: made by `boxed`, and freed once by promise.
        drop(unsafe { Box::from_raw(object) });
    }
}

// ── A decoder's frames ─────────────────────────────────────────────────────

/// The most planes a frame has.
pub const PIXL_MAX_PLANES: usize = 4;
/// The bytes a callback may write its error's text in.
pub const PIXL_ERROR_BYTES: usize = 512;

/// One decoded frame, in the decoder's own memory.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PixlFrameMemory {
    pub planes: [*const u8; PIXL_MAX_PLANES],
    /// Bytes from one row to the next.
    pub strides: [usize; PIXL_MAX_PLANES],
    /// The decoder's, for `done`.
    pub held: *mut c_void,
}

/// The functions a decoder answers with; `pixl.h` states what each promises.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PixlFrameSource {
    pub size: usize,
    pub user: *mut c_void,
    pub frame: Option<
        unsafe extern "C" fn(
            user: *mut c_void,
            ticks: i64,
            timescale: u32,
            out: *mut PixlFrameMemory,
            error: *mut c_char,
            error_len: usize,
        ) -> bool,
    >,
    pub done: Option<unsafe extern "C" fn(user: *mut c_void, frame: *mut PixlFrameMemory)>,
    pub release: Option<unsafe extern "C" fn(user: *mut c_void)>,
    /// Every frame is as the spec states it.
    pub described: bool,
}

/// What every frame of a source is.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FramesSpec {
    width: u32,
    height: u32,
    layout: FrameLayout,
    fields: FrameFields,
    colour: PixelColour,
    duration: Time,
}

struct Frames {
    source: PixlFrameSource,
    spec: FramesSpec,
}

impl Frames {
    /// What every frame is, its planes at `planes`.
    fn frame_at(&self, planes: Vec<PlaneAt>) -> MemoryFrame {
        MemoryFrame {
            width: self.spec.width,
            height: self.spec.height,
            layout: self.spec.layout,
            planes,
            fields: self.spec.fields,
            colour: self.spec.colour.clone(),
        }
    }
}

// SAFETY: `pixl.h` asks that a source's functions may be called from any
// thread, several at once; `user` is only ever handed to them.
unsafe impl Send for Frames {}
// SAFETY: as above.
unsafe impl Sync for Frames {}

impl Drop for Frames {
    fn drop(&mut self) {
        if let Some(release) = self.source.release {
            // SAFETY: called once, when nothing can call `frame` any more.
            unsafe { release(self.source.user) };
        }
    }
}

impl FrameProvider for Frames {
    fn frame(&self, at: Time) -> Result<Frame, PixlError> {
        let refused = |why: String| PixlError::Unsupported {
            operation: "frame source".to_string(),
            detail: why,
        };
        let ask = self
            .source
            .frame
            .ok_or_else(|| refused("has no `frame`".to_string()))?;
        let mut memory = PixlFrameMemory {
            planes: [ptr::null(); PIXL_MAX_PLANES],
            strides: [0; PIXL_MAX_PLANES],
            held: ptr::null_mut(),
        };
        let mut error = [0u8; PIXL_ERROR_BYTES];
        // SAFETY: `out` and `error` are live locals of the sizes given.
        let answered = unsafe {
            ask(
                self.source.user,
                at.ticks,
                at.timescale,
                &mut memory,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if !answered {
            let text = error.split(|&b| b == 0).next().unwrap_or(&[]);
            return Err(refused(match text {
                [] => "gave no frame and no reason".to_string(),
                text => String::from_utf8_lossy(text).into_owned(),
            }));
        }
        let s = &self.spec;
        let sizes = s.layout.plane_sizes(s.width, s.height);
        let (planes, len) = s.layout.packed(s.width, s.height);
        let mut bytes = vec![0u8; len as usize];
        let mut copied = Ok(());
        for (i, (at, size)) in planes.iter().zip(&sizes).enumerate() {
            let (from, stride, row) =
                (memory.planes[i], memory.strides[i], size.row_bytes as usize);
            if from.is_null() || stride < row {
                copied = Err(refused(format!(
                    "plane {i} is null or its stride, {stride}, is below a row's {row} bytes"
                )));
                break;
            }
            for y in 0..size.rows as usize {
                let to = at.offset as usize + y * at.stride as usize;
                // SAFETY: by `pixl.h` the plane holds every row, `stride`
                // bytes apart, until `done`.
                let line = unsafe { std::slice::from_raw_parts(from.add(y * stride), row) };
                bytes[to..to + row].copy_from_slice(line);
            }
        }
        if let Some(done) = self.source.done {
            // SAFETY: the frame `ask` answered with, handed back once.
            unsafe { done(self.source.user, &mut memory) };
        }
        copied?;
        Ok(Frame::Memory {
            frame: self.frame_at(planes),
            bytes: Arc::new(bytes),
        })
    }

    fn duration(&self) -> Time {
        self.spec.duration
    }

    fn size(&self) -> (u32, u32) {
        (self.spec.width, self.spec.height)
    }

    /// The spec's, where the source says its frames are as it states.
    fn describes(&self) -> Option<MemoryFrame> {
        self.source.described.then(|| {
            let s = &self.spec;
            self.frame_at(s.layout.packed(s.width, s.height).0)
        })
    }
}

/// A decoder as the reply's object `frame_source`, for a call's
/// `frame_sources/<key>`. `spec` is JSON: `{width, height, layout, fields,
/// colour, duration}`. Whatever comes back, `release` is called once.
///
/// # Safety
/// `source` is a live struct of `source.size` bytes whose functions keep
/// `pixl.h`'s promises; `spec` is `spec_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_frame_source(
    source: *const PixlFrameSource,
    spec: *const u8,
    spec_len: usize,
) -> *mut PixlReply {
    let made = || -> Result<Reply, PixlError> {
        // SAFETY: the caller's promise; `size` is the first field.
        let stated = unsafe { source.cast::<usize>().as_ref() }
            .ok_or_else(|| PixlError::invalid("source", "is null"))?;
        // A struct that ends before `described` is the one before it grew.
        let before = std::mem::offset_of!(PixlFrameSource, described);
        if *stated != before && *stated != std::mem::size_of::<PixlFrameSource>() {
            return Err(PixlError::invalid(
                "source.size",
                format!(
                    "is {stated}, and this library's PixlFrameSource is {}: build against its own pixl.h",
                    std::mem::size_of::<PixlFrameSource>()
                ),
            ));
        }
        let mut whole = std::mem::MaybeUninit::<PixlFrameSource>::zeroed();
        // SAFETY: `stated` bytes of `source` are the caller's, and no more than
        // this library's struct, by the check above.
        unsafe {
            ptr::copy_nonoverlapping(
                source.cast::<u8>(),
                whole.as_mut_ptr().cast::<u8>(),
                *stated,
            );
        }
        // SAFETY: zero is a value of every field (null, no function, false),
        // and the rest is the caller's struct.
        let (source, spec) = unsafe { (whole.assume_init(), slice(spec, spec_len)) };
        let spec = serde_json::from_slice::<FramesSpec>(spec);
        let release = |e: PixlError| {
            if let Some(release) = source.release {
                // SAFETY: nothing keeps the source.
                unsafe { release(source.user) };
            }
            e
        };
        let spec = spec.map_err(|e| release(PixlError::invalid("spec", e.to_string())))?;
        if source.frame.is_none() {
            return Err(release(PixlError::invalid("source.frame", "is null")));
        }
        Ok(Reply {
            json: serde_json::json!({}),
            objects: vec![(
                "frame_source".to_string(),
                Object::FrameSource(Arc::new(Frames { source, spec })),
            )],
        })
    };
    reply(made())
}

// ── Metal ──────────────────────────────────────────────────────────────────

/// The `id<MTLDevice>` the GPU session `gpu` runs on, borrowed: textures for
/// it are made on this device. Null when `gpu` is no session.
///
/// # Safety
/// `gpu` is live, and stays so while the device is used.
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_gpu_metal_device(gpu: *const PixlObject) -> *mut std::ffi::c_void {
    // SAFETY: the caller's promise.
    match unsafe { gpu.as_ref() } {
        Some(PixlObject(Object::Gpu(session))) => session
            .metal_device()
            .map_or(ptr::null_mut(), NonNull::as_ptr),
        Some(_) | None => ptr::null_mut(),
    }
}

/// The `id<MTLTexture>` `texture` as the reply's object `texture`, retained by
/// it. `spec` is `GpuTextureSpec`'s JSON.
///
/// # Safety
/// `gpu` is live; `texture` is a live `id<MTLTexture>` of that session's
/// device, as `GpuTexture::from_metal` asks; `spec` is `spec_len` bytes.
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_texture_from_metal(
    gpu: *const PixlObject,
    texture: *mut std::ffi::c_void,
    spec: *const u8,
    spec_len: usize,
) -> *mut PixlReply {
    let made = || -> Result<Reply, PixlError> {
        // SAFETY: the caller's promise.
        let (gpu, spec) = unsafe { (gpu.as_ref(), slice(spec, spec_len)) };
        let Some(PixlObject(Object::Gpu(session))) = gpu else {
            return Err(PixlError::invalid("gpu", "needs a GPU session"));
        };
        let spec =
            serde_json::from_slice(spec).map_err(|e| PixlError::invalid("spec", e.to_string()))?;
        let texture =
            NonNull::new(texture).ok_or_else(|| PixlError::invalid("texture", "is null"))?;
        // SAFETY: the caller's promise is this function's own.
        let texture =
            unsafe { pixl_engine::GpuTexture::from_metal(Arc::clone(session), texture, spec) }?;
        Ok(Reply {
            json: serde_json::json!({}),
            objects: vec![("texture".to_string(), Object::Texture(Arc::new(texture)))],
        })
    };
    reply(made())
}

// ── A host's GPU ───────────────────────────────────────────────────────────

/// A GPU session as the reply's object `gpu`, reported as the call `gpu`
/// reports it.
fn session_reply(session: Arc<GpuSession>) -> Reply {
    Reply {
        json: serde_json::json!({
            "adapter": session.adapter(),
            "backend": session.backend(),
            "open_ms": session.open_ms(),
        }),
        objects: vec![("gpu".to_string(), Object::Gpu(session))],
    }
}

/// The call `gpu`, its session begun from `compiled`, as the reply's object
/// `gpu`; the report says in `compiled_used` whether they were taken. A
/// function of its own, for what it has the caller promise.
///
/// # Safety
/// `spec` is null or `spec_len` readable bytes, and `compiled` likewise, which
/// are what the call `gpu_compiled` answered, unchanged: the driver takes them
/// as compiled code.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_gpu_from_compiled(
    spec: *const u8,
    spec_len: usize,
    compiled: *const u8,
    compiled_len: usize,
) -> *mut PixlReply {
    let made = || -> Result<Reply, PixlError> {
        // SAFETY: the caller's promise.
        let (spec, compiled) = unsafe { (slice(spec, spec_len), slice(compiled, compiled_len)) };
        let spec =
            serde_json::from_slice(spec).map_err(|e| PixlError::invalid("spec", e.to_string()))?;
        // SAFETY: the caller's promise is this function's own.
        let session = unsafe { GpuSession::open_compiled(spec, compiled) }?;
        let used = session.compiled_used();
        let mut reply = session_reply(session);
        reply.json["compiled_used"] = used.into();
        Ok(reply)
    };
    reply(made())
}

/// A GPU session on the host's `id<MTLDevice>` and `id<MTLCommandQueue>`, as
/// the reply's object `gpu`.
///
/// # Safety
/// `device` and `queue` are null or live objects of those protocols.
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_gpu_from_metal(
    device: *mut c_void,
    queue: *mut c_void,
) -> *mut PixlReply {
    let made = || -> Result<Reply, PixlError> {
        let device = NonNull::new(device).ok_or_else(|| PixlError::invalid("device", "is null"))?;
        let queue = NonNull::new(queue).ok_or_else(|| PixlError::invalid("queue", "is null"))?;
        // SAFETY: the caller's promise is this function's own.
        Ok(session_reply(unsafe {
            GpuSession::on_metal(device, queue)
        }?))
    };
    reply(made())
}

/// A Vulkan device of the host's; `pixl.h` states each field.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PixlVulkanDevice {
    pub size: usize,
    pub instance: *mut c_void,
    pub api_version: u32,
    pub physical_device: *mut c_void,
    pub device: *mut c_void,
    pub queue: *mut c_void,
    pub queue_family: u32,
    pub queue_index: u32,
    pub instance_extensions: *const *const c_char,
    pub instance_extension_count: usize,
    pub device_extensions: *const *const c_char,
    pub device_extension_count: usize,
}

/// A GPU session on the host's Vulkan device, as the reply's object `gpu`.
///
/// # Safety
/// `host` is null or a live struct of `host.size` bytes whose handles and
/// lists keep `pixl.h`'s promises.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_gpu_from_vulkan(host: *const PixlVulkanDevice) -> *mut PixlReply {
    let made = || -> Result<Reply, PixlError> {
        // SAFETY: the caller's promise; `size` is the first field.
        let stated = unsafe { host.cast::<usize>().as_ref() }
            .ok_or_else(|| PixlError::invalid("host", "is null"))?;
        if *stated != std::mem::size_of::<PixlVulkanDevice>() {
            return Err(PixlError::invalid(
                "host.size",
                "is not this library's PixlVulkanDevice: build against its own pixl.h",
            ));
        }
        // SAFETY: as large as this library's struct, by the check above.
        let host = unsafe { *host };
        let handle = |p: *mut c_void, field: &str| {
            NonNull::new(p).ok_or_else(|| PixlError::invalid(field, "is null"))
        };
        let names = |list: *const *const c_char, count: usize, field: &str| {
            // SAFETY: the caller's promise: `count` entries.
            unsafe { slice(list, count) }
                .iter()
                .map(|&name| {
                    if name.is_null() {
                        return Err(PixlError::invalid(field, "holds a null name"));
                    }
                    // SAFETY: not null, and the caller vouches for a C string.
                    Ok(unsafe { CStr::from_ptr(name) })
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let instance_extensions = names(
            host.instance_extensions,
            host.instance_extension_count,
            "host.instance_extensions",
        )?;
        let device_extensions = names(
            host.device_extensions,
            host.device_extension_count,
            "host.device_extensions",
        )?;
        let device = VulkanDevice {
            instance: handle(host.instance, "host.instance")?,
            api_version: host.api_version,
            physical_device: handle(host.physical_device, "host.physical_device")?,
            device: handle(host.device, "host.device")?,
            queue: handle(host.queue, "host.queue")?,
            queue_family: host.queue_family,
            queue_index: host.queue_index,
            instance_extensions: &instance_extensions,
            device_extensions: &device_extensions,
        };
        // SAFETY: the caller's promise is this function's own.
        Ok(session_reply(unsafe { GpuSession::on_vulkan(device) }?))
    };
    reply(made())
}

// ── Sound on the audio thread ──────────────────────────────────────────────

/// The most events one block takes.
pub const PIXL_MAX_EVENTS: usize = 1024;

/// A compiled program on its way to a player or back: a `Program` by another
/// name, so handing one over is a cast and allocates nothing.
#[repr(transparent)]
pub struct PixlProgram(#[allow(dead_code)] Program);

fn handed_out(program: Box<Program>) -> *mut PixlProgram {
    Box::into_raw(program).cast()
}

/// # Safety
/// `program` came from `handed_out` and is not used after.
unsafe fn handed_back(program: *mut PixlProgram) -> Option<Box<Program>> {
    let program: *mut Program = program.cast();
    // SAFETY: a `PixlProgram` is a `Program`, boxed by `handed_out`.
    (!program.is_null()).then(|| unsafe { Box::from_raw(program) })
}

/// Plays programs block by block. One thread at a time uses it.
pub struct PixlPlayer {
    runtime: Runtime,
    /// Holds a block's events; never grows past its capacity.
    events: Vec<Event>,
}

/// What an event is.
#[repr(C)]
#[derive(Clone, Copy)]
pub enum PixlEventKind {
    /// `key`, at `value` above 0 and at most 1.
    NoteOn = 0,
    /// `key`.
    NoteOff = 1,
    /// `value` semitones, for every note of the channel.
    Bend = 2,
    /// Every note of the channel released.
    AllOff = 3,
}

/// Something a player's key or controller did.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PixlEvent {
    /// Frames into the block it is given with.
    pub at: u32,
    /// A `PixlEventKind`; an event of any other number is refused.
    pub kind: u32,
    pub value: f32,
    pub channel: u8,
    pub key: u8,
}

fn event(e: &PixlEvent) -> Option<Event> {
    const NOTE_ON: u32 = PixlEventKind::NoteOn as u32;
    const NOTE_OFF: u32 = PixlEventKind::NoteOff as u32;
    const BEND: u32 = PixlEventKind::Bend as u32;
    const ALL_OFF: u32 = PixlEventKind::AllOff as u32;
    let kind = match e.kind {
        NOTE_ON => EventKind::NoteOn {
            key: e.key,
            velocity: e.value,
        },
        NOTE_OFF => EventKind::NoteOff { key: e.key },
        BEND => EventKind::Bend { semitones: e.value },
        ALL_OFF => EventKind::AllOff,
        _ => return None,
    };
    Some(Event {
        at: e.at,
        channel: e.channel,
        kind,
    })
    .filter(Event::playable)
}

/// Take the program out of the object `compile_audio` made. Off the audio
/// thread. Null when it is no program, was taken, or a call has it.
///
/// # Safety
/// `object` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_program_take(object: *const PixlObject) -> *mut PixlProgram {
    // SAFETY: the caller's promise.
    match unsafe { object.as_ref() } {
        Some(PixlObject(Object::Program(held))) => match held.take("program") {
            Ok(program) => handed_out(program),
            Err(_) => ptr::null_mut(),
        },
        Some(_) | None => ptr::null_mut(),
    }
}

/// Off the audio thread.
///
/// # Safety
/// `program` is null or live, and not used after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_program_free(program: *mut PixlProgram) {
    // SAFETY: made here, and freed once by promise.
    drop(unsafe { handed_back(program) });
}

/// A player of `program`, which it takes; stopped, at frame 0. Off the audio
/// thread. Null when `program` is.
///
/// # Safety
/// `program` is null or live, and not used after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_new(program: *mut PixlProgram) -> *mut PixlPlayer {
    // SAFETY: the caller's promise.
    unsafe { handed_back(program) }.map_or(ptr::null_mut(), |program| {
        Box::into_raw(Box::new(PixlPlayer {
            runtime: Runtime::new(program),
            events: Vec::with_capacity(PIXL_MAX_EVENTS),
        }))
    })
}

/// Off the audio thread, once it no longer uses the player.
///
/// # Safety
/// `player` is null or live, and not used after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_free(player: *mut PixlPlayer) {
    if !player.is_null() {
        // SAFETY: made by `pixl_player_new`, and freed once by promise.
        drop(unsafe { Box::from_raw(player) });
    }
}

/// # Safety
/// `player` is live and no other thread uses it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_play(player: *mut PixlPlayer) {
    // SAFETY: the caller's promise.
    if let Some(p) = unsafe { player.as_mut() } {
        p.runtime.play();
    }
}

/// The arrangement's notes are released; live ones and tails go on.
///
/// # Safety
/// `player` is live and no other thread uses it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_stop(player: *mut PixlPlayer) {
    // SAFETY: the caller's promise.
    if let Some(p) = unsafe { player.as_mut() } {
        p.runtime.stop();
    }
}

/// Move to timeline frame `at`.
///
/// # Safety
/// `player` is live and no other thread uses it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_seek(player: *mut PixlPlayer, at: i64) {
    // SAFETY: the caller's promise.
    if let Some(p) = unsafe { player.as_mut() } {
        p.runtime.seek(at);
    }
}

/// Play `start..end` over and over once its end is reached. `false`, and
/// nothing changed, when `end` is not past `start`.
///
/// # Safety
/// `player` is live and no other thread uses it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_loop(player: *mut PixlPlayer, start: i64, end: i64) -> bool {
    // SAFETY: the caller's promise.
    unsafe { player.as_mut() }.is_some_and(|p| p.runtime.set_loop(Some(LoopRange { start, end })))
}

/// # Safety
/// `player` is live and no other thread uses it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_clear_loop(player: *mut PixlPlayer) {
    // SAFETY: the caller's promise.
    if let Some(p) = unsafe { player.as_mut() } {
        p.runtime.set_loop(None);
    }
}

/// The timeline frame the next block starts at.
///
/// # Safety
/// `player` is live and no other thread changes it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_position(player: *const PixlPlayer) -> i64 {
    // SAFETY: the caller's promise.
    unsafe { player.as_ref() }.map_or(0, |p| p.runtime.position())
}

/// Frames the sound comes out late by.
///
/// # Safety
/// `player` is live and no other thread changes it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_latency(player: *const PixlPlayer) -> usize {
    // SAFETY: the caller's promise.
    unsafe { player.as_ref() }.map_or(0, |p| p.runtime.latency())
}

/// The program's channels, the samples of a frame of `pixl_player_process`.
///
/// # Safety
/// `player` is live and no other thread changes it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_channels(player: *const PixlPlayer) -> u16 {
    // SAFETY: the caller's promise.
    unsafe { player.as_ref() }.map_or(0, |p| p.runtime.config().channels)
}

/// Play `program` from the next block, fading over `fade` frames by a line;
/// units of the same id keep their state. Null when it was taken; `program`
/// itself, to use or free later, when the last swap still fades or its program
/// was not collected (`pixl_player_retired`), or the rate or the channels
/// differ. It allocates and frees nothing.
///
/// # Safety
/// `player` is live and no other thread uses it; `program` is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_swap(
    player: *mut PixlPlayer,
    program: *mut PixlProgram,
    fade: u32,
) -> *mut PixlProgram {
    // SAFETY: the caller's promise.
    unsafe { swap(player, program, fade, FadeShape::Linear) }
}

/// [`pixl_player_swap`], fading by quarter sines: the two programs' gains keep
/// their squares at 1, which keeps the power of unrelated sounds.
///
/// # Safety
/// As [`pixl_player_swap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_swap_equal_power(
    player: *mut PixlPlayer,
    program: *mut PixlProgram,
    fade: u32,
) -> *mut PixlProgram {
    // SAFETY: the caller's promise.
    unsafe { swap(player, program, fade, FadeShape::EqualPower) }
}

/// Both swaps.
///
/// # Safety
/// As [`pixl_player_swap`].
unsafe fn swap(
    player: *mut PixlPlayer,
    program: *mut PixlProgram,
    fade: u32,
    shape: FadeShape,
) -> *mut PixlProgram {
    // SAFETY: the caller's promise.
    let Some(p) = (unsafe { player.as_mut() }) else {
        return program;
    };
    // SAFETY: the caller's promise.
    let Some(next) = (unsafe { handed_back(program) }) else {
        return ptr::null_mut();
    };
    match p.runtime.swap(next, fade, shape) {
        Ok(()) => ptr::null_mut(),
        Err(refused) => handed_out(refused.program),
    }
}

/// The program the last swap replaced, once it has faded out, for another
/// thread to free; null until then.
///
/// # Safety
/// `player` is live and no other thread uses it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_retired(player: *mut PixlPlayer) -> *mut PixlProgram {
    // SAFETY: the caller's promise.
    unsafe { player.as_mut() }
        .and_then(|p| p.runtime.retired())
        .map_or(ptr::null_mut(), handed_out)
}

/// Make the next `frames` frames into `output`, interleaved by the program's
/// channels. `input` is the host's sound for them, `frames` frames of
/// `input_channels`, or null. `false`, with `output` silent, for more than
/// `PIXL_MAX_EVENTS` events, one of no known kind, or one whose value is out of
/// its kind's range (`PixlEventKind`). It allocates nothing, takes no lock and
/// waits for nothing.
///
/// # Safety
/// `player` is live and no other thread uses it; `output` is
/// `frames * channels` writable floats that nothing else reads; `input` is
/// null or `frames * input_channels` floats; `events` is `event_count`
/// events.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pixl_player_process(
    player: *mut PixlPlayer,
    input: *const f32,
    input_channels: u16,
    events: *const PixlEvent,
    event_count: usize,
    output: *mut f32,
    frames: usize,
) -> bool {
    // SAFETY: the caller's promise.
    let Some(p) = (unsafe { player.as_mut() }) else {
        return false;
    };
    if output.is_null() {
        return false;
    }
    let channels = usize::from(p.runtime.config().channels);
    // SAFETY: the caller's promises: the lengths are those it vouches for.
    let (input, events, output) = unsafe {
        (
            slice(input, frames * usize::from(input_channels)),
            slice(events, event_count),
            std::slice::from_raw_parts_mut(output, frames * channels),
        )
    };
    p.events.clear();
    let known = events.len() <= PIXL_MAX_EVENTS
        && events.iter().all(|e| match event(e) {
            Some(e) => {
                p.events.push(e);
                true
            }
            None => false,
        });
    if !known {
        output.fill(0.0);
        return false;
    }
    p.runtime.process(input, input_channels, &p.events, output);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A live event's value is held to its kind's range.
    #[test]
    fn a_live_event_out_of_range_is_refused() {
        use PixlEventKind::{AllOff, Bend, NoteOff, NoteOn};
        for (kind, value, taken) in [
            (NoteOn, 1.0, true),
            (NoteOn, f32::MIN_POSITIVE, true),
            (NoteOn, 0.0, false),
            (NoteOn, 100.0, false),
            (NoteOn, f32::NAN, false),
            (Bend, -12.0, true),
            (Bend, f32::INFINITY, false),
            (Bend, f32::NAN, false),
            (NoteOff, f32::NAN, true),
            (AllOff, f32::NAN, true),
        ] {
            let e = PixlEvent {
                at: 0,
                kind: kind as u32,
                value,
                channel: 0,
                key: 60,
            };
            assert_eq!(event(&e).is_some(), taken, "{} {value}", e.kind);
        }
    }

    /// Only a call with a `cancel` object is given one.
    #[test]
    fn a_call_says_whether_it_cancels() {
        for (name, cancels) in [
            (c"convert", true),
            (c"render", true),
            (c"probe", false),
            (c"graph", false),
            (c"nothing", false),
        ] {
            // SAFETY: a C string literal.
            assert_eq!(
                unsafe { pixl_call_cancels(name.as_ptr()) },
                cancels,
                "{name:?}"
            );
        }
    }

    /// A call through the C interface: the name of what is wrong comes back
    /// as JSON, and an object made by one call goes into the next.
    #[test]
    fn a_call_and_its_objects_cross() {
        let call = |name: &CStr, request: &str, objects: &[PixlNamed]| {
            // SAFETY: every pointer is to a live local of the length given.
            unsafe {
                pixl_call(
                    name.as_ptr(),
                    request.as_ptr(),
                    request.len(),
                    objects.as_ptr(),
                    objects.len(),
                )
            }
        };
        let read = |reply: *mut PixlReply| {
            let mut len = 0;
            // SAFETY: `reply` is live until it is freed at the end.
            unsafe {
                let ok = pixl_reply_ok(reply);
                let json = pixl_reply_json(reply, &mut len);
                let json: Value = serde_json::from_slice(slice(json, len)).unwrap();
                let object = pixl_reply_object(reply, 0);
                pixl_reply_free(reply);
                (ok, json, object)
            }
        };
        let (ok, error, none) = read(call(c"nothing", "{}", &[]));
        assert!(!ok && none.is_null());
        assert_eq!(error["detail"]["InvalidRequest"]["field"], "call");

        let samples = [0.0f32, 0.25, -0.5, 1.0];
        // SAFETY: `samples` is live and of the length given.
        let floats = unsafe { pixl_object_from_floats(samples.as_ptr(), samples.len()) };
        let given = |name: &'static CStr, object: *mut PixlObject| PixlNamed {
            name: name.as_ptr(),
            object,
        };
        let request = r#"{"rate":48000,"channels":2,"start":{"ticks":0,"timescale":1}}"#;
        let (ok, _, sound) = read(call(c"sound", request, &[given(c"samples", floats)]));
        assert!(ok);
        let (ok, report, back) = read(call(c"sound_samples", "{}", &[given(c"sound", sound)]));
        assert!(ok);
        assert_eq!(report["channels"], 2);
        let mut len = 0;
        // SAFETY: the three objects are live, and freed once.
        unsafe {
            assert_eq!(slice(pixl_object_floats(back, &mut len), len), samples);
            for object in [floats, sound, back] {
                pixl_object_free(object);
            }
        }
    }
}
