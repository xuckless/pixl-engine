//! Textures of the platform's, in and out of a session without passing through
//! the CPU: a Metal texture on Apple's systems, a DMA-BUF on Linux, a shared
//! D3D11 texture on Windows (through Vulkan's external memory), and on a
//! session made on the host's own `wgpu` device, that device's textures.
//!
//! The kernels work on buffers, so a frame is copied **once, on the device**,
//! each way: `GpuTexture::frame` out of the texture, `GpuTexture::write` into
//! it. For a native texture both return when the device has finished, so the
//! caller may use it again at once. For a texture of the host's own `wgpu`
//! device both only submit: the device's one queue runs the copy before
//! whatever the host submits after the call, and no more than two such copies
//! are left unfinished on a session, so a host that never waits is held back
//! by the third. Before a call, whatever else writes or reads a native texture
//! must have finished too. That order is the caller's to keep: the engine
//! takes no fence, semaphore or event.

use std::fmt;
use std::sync::Arc;

#[cfg(feature = "gpu")]
use crate::frame::{FrameLayout, FrameSample, RgbOrder};
#[cfg(feature = "gpu")]
use crate::graph::nodes::pixel_source::{PixelAlpha, SignalRange};

#[cfg(feature = "gpu")]
use super::GpuSample;
use super::{GpuFrame, GpuSession};
use crate::error::PixlError;
use crate::graph::ImageValue;
use crate::graph::nodes::pipeline::encode_file::OutputSignal;
use crate::request::Dither;

/// How a caller's texture keeps a pixel's four samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GpuTexel {
    /// RGBA half floats: Metal's `RGBA16Float`, Vulkan's
    /// `R16G16B16A16_SFLOAT`.
    F16,
    /// RGBA floats.
    F32,
    /// RGBA bytes, unorm: a display's encoded picture only.
    Rgba8,
    /// BGRA bytes, unorm: a display's encoded picture only.
    Bgra8,
}

#[cfg(feature = "gpu")]
impl GpuTexel {
    fn bytes(self) -> u32 {
        match self {
            GpuTexel::F16 => 8,
            GpuTexel::F32 => 16,
            GpuTexel::Rgba8 | GpuTexel::Bgra8 => 4,
        }
    }

    /// The frame sample the texel's floats are; `None` for bytes.
    fn float(self) -> Option<GpuSample> {
        match self {
            GpuTexel::F16 => Some(GpuSample::F16),
            GpuTexel::F32 => Some(GpuSample::F32),
            GpuTexel::Rgba8 | GpuTexel::Bgra8 => None,
        }
    }

    /// The frame an encoder's kernel makes of a picture for the texel: alpha
    /// premultiplied, every code from black to white.
    fn layout(self) -> FrameLayout {
        let (order, sample) = match self {
            GpuTexel::F16 => (RgbOrder::Rgba, FrameSample::F16),
            GpuTexel::F32 => (RgbOrder::Rgba, FrameSample::F32),
            GpuTexel::Rgba8 => (RgbOrder::Rgba, FrameSample::U8),
            GpuTexel::Bgra8 => (RgbOrder::Bgra, FrameSample::U8),
        };
        FrameLayout::Rgb {
            order,
            sample,
            range: SignalRange::Full,
            alpha: PixelAlpha::Premultiplied,
        }
    }

    /// Texels from one line of a copy of `width` to the next: a copy's lines
    /// start every 256 bytes.
    fn row(self, width: u32) -> u32 {
        width.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / self.bytes())
    }
}

/// What a picture becomes on its way into a texture.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum TextureSignal {
    /// As it stands: linear PixlRGB with straight alpha, which
    /// [`GpuTexture::frame`] reads back. Float textures only.
    Working,
    /// A display's own primaries and curve, alpha premultiplied, as
    /// `EncodeFrame` writes them: `Sdr` in a stated space, or `Linear`, which a
    /// float texture keeps past 1.0 (extended linear). An `Hdr` signal is
    /// measured on the CPU and is refused here by `signal`.
    Display {
        /// The space and curve.
        signal: OutputSignal,
        /// Before the one rounding, on colour.
        dither: Dither,
    },
}

/// What a caller's texture is: two-dimensional, one level, one sample, RGBA in
/// `sample`s. A float one's numbers are linear PixlRGB, 1.0 at SDR white, with
/// straight alpha, as a [`super::GpuFrameSpec`]'s are, unless it was written by
/// a [`TextureSignal::Display`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuTextureSpec {
    /// Refused by `texture.width` at 0.
    pub width: u32,
    /// Refused by `texture.height` at 0.
    pub height: u32,
    /// How it keeps a pixel.
    pub sample: GpuTexel,
}

/// A platform's texture on a session's device. Dropping it lets go of the
/// platform's object, which the caller may go on using.
pub struct GpuTexture {
    session: Arc<GpuSession>,
    spec: GpuTextureSpec,
    #[cfg(feature = "gpu")]
    texture: wgpu::Texture,
    /// The state a native texture is put back in after each use, for whatever
    /// else holds it. `None`: wgpu's own texture, whose state wgpu keeps.
    #[cfg(feature = "gpu")]
    hand_back: Option<wgpu::wgt::TextureUses>,
    #[cfg(not(feature = "gpu"))]
    never: std::convert::Infallible,
}

impl fmt::Debug for GpuTexture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuTexture")
            .field("spec", &self.spec)
            .field("session", &self.session.adapter)
            .finish_non_exhaustive()
    }
}

impl GpuTexture {
    /// The shape and format the texture was made with.
    pub fn spec(&self) -> GpuTextureSpec {
        self.spec
    }

    /// The session whose device holds it.
    pub fn session(&self) -> &Arc<GpuSession> {
        &self.session
    }

    /// What the texture holds now, as a frame a `GpuFrameRead` reads. The
    /// frame is its own: writing the texture later does not change it. Its
    /// samples are checked where a render's are, on the device. Refused by
    /// `texture.sample` for a texture of bytes, and by `placement` past the
    /// device's largest buffer.
    #[cfg(feature = "gpu")]
    pub fn frame(&self) -> Result<Arc<GpuFrame>, PixlError> {
        let started = std::time::Instant::now();
        let GpuTextureSpec {
            width,
            height,
            sample: texel,
        } = self.spec;
        let sample = self.float()?;
        let row = texel.row(width);
        let bytes = u64::from(row) * u64::from(height) * u64::from(texel.bytes());
        let buffer = super::device::lines_buffer(&self.session, bytes)?;
        super::device::copy_texture(
            &self.session,
            (&self.texture, self.hand_back),
            (&buffer, row * texel.bytes()),
            ([0, 0], [width, height]),
            super::device::TextureCopy::OutOfTexture,
        )?;
        Ok(Arc::new(GpuFrame {
            session: self.session.clone(),
            spec: super::GpuFrameSpec {
                width,
                height,
                sample,
                alpha: true,
            },
            upload_ms: started.elapsed().as_secs_f64() * 1e3,
            row,
            buffer,
        }))
    }

    /// [`GpuTexture::frame`] in a build without the device.
    #[cfg(not(feature = "gpu"))]
    pub fn frame(&self) -> Result<Arc<GpuFrame>, PixlError> {
        match self.never {}
    }

    /// `image` into the whole texture as [`TextureSignal::Working`]: a render's
    /// output left on this session's device (`GpuTarget::device_outputs`), or
    /// one on the CPU, which is uploaded. An `F16` texture rounds once. Refused
    /// by `image` when it is not the texture's size, and by `texture.sample`
    /// for a texture of bytes.
    #[cfg(feature = "gpu")]
    pub fn write(&self, image: &Arc<ImageValue>) -> Result<(), PixlError> {
        let (w, h) = (image.rect.width, image.rect.height);
        if (w, h) != (self.spec.width, self.spec.height) {
            return Err(PixlError::invalid(
                "image",
                format!(
                    "a {w}x{h} image for a {}x{} texture",
                    self.spec.width, self.spec.height
                ),
            ));
        }
        self.lay(image, [0, 0], &TextureSignal::Working)
    }

    /// [`GpuTexture::write`] in a build without the device.
    #[cfg(not(feature = "gpu"))]
    pub fn write(&self, _image: &Arc<ImageValue>) -> Result<(), PixlError> {
        match self.never {}
    }

    /// `image` at its place, the texture's texel (0, 0) being canvas pixel
    /// `origin` of the render's scale (`[0, 0]`: the canvas's own corner): a
    /// render of a `roi` written over a texture that holds the last frame, whose
    /// other texels keep what they held ([`crate::graph::changed_rect`] gives
    /// the `roi`), and a view scrolled to `origin` without moving the picture's
    /// rectangle. An empty image writes nothing. Refused by `image` where it
    /// does not lie inside the texture, by `texture.sample` for
    /// [`TextureSignal::Working`] into a texture of bytes, and by `signal`
    /// where the device has no way out to it.
    #[cfg(feature = "gpu")]
    pub fn write_at(
        &self,
        image: &Arc<ImageValue>,
        origin: [i64; 2],
        signal: &TextureSignal,
    ) -> Result<(), PixlError> {
        let r = image.rect;
        if r.is_empty() {
            return Ok(());
        }
        let texel = |at: i64, from: i64, side: u32, texture: u32| {
            at.checked_sub(from)
                .filter(|t| (0..=i64::from(texture) - i64::from(side)).contains(t))
                .map(|t| t as u32)
        };
        let GpuTextureSpec { width, height, .. } = self.spec;
        match (
            texel(r.x, origin[0], r.width, width),
            texel(r.y, origin[1], r.height, height),
        ) {
            (Some(x), Some(y)) => self.lay(image, [x, y], signal),
            (None, _) | (_, None) => Err(PixlError::invalid(
                "image",
                format!(
                    "a {}x{} image at ({}, {}) does not lie in a {width}x{height} texture showing canvas ({}, {}) at its corner",
                    r.width, r.height, r.x, r.y, origin[0], origin[1]
                ),
            )),
        }
    }

    /// [`GpuTexture::write_at`] in a build without the device.
    #[cfg(not(feature = "gpu"))]
    pub fn write_at(
        &self,
        _image: &Arc<ImageValue>,
        _origin: [i64; 2],
        _signal: &TextureSignal,
    ) -> Result<(), PixlError> {
        match self.never {}
    }

    /// `image` into the texels from `at`, which hold it.
    #[cfg(feature = "gpu")]
    fn lay(
        &self,
        image: &Arc<ImageValue>,
        at: [u32; 2],
        signal: &TextureSignal,
    ) -> Result<(), PixlError> {
        let texel = self.spec.sample;
        let size = [image.rect.width, image.rect.height];
        let row = texel.row(size[0]);
        let bytes_per_row = row * texel.bytes();
        let lines = match signal {
            TextureSignal::Working => {
                let half = self.float()? == GpuSample::F16;
                super::exec::interleaved(&self.session, image, half, row)?
            }
            TextureSignal::Display { signal, dither } => super::exec::displayed(
                &self.session,
                image,
                (&texel.layout(), bytes_per_row),
                signal,
                *dither,
            )?,
        };
        super::device::copy_texture(
            &self.session,
            (&self.texture, self.hand_back),
            (&lines.buffer, bytes_per_row),
            (at, size),
            super::device::TextureCopy::IntoTexture,
        )
    }

    /// The texels from `from_at` of `from`, another texture of this session
    /// and format, into those from `at`.
    #[cfg(feature = "gpu")]
    pub(crate) fn copy_from(
        &self,
        from: &GpuTexture,
        from_at: [u32; 2],
        at: [u32; 2],
        size: [u32; 2],
    ) -> Result<(), PixlError> {
        super::device::copy_between(
            &self.session,
            (&from.texture, from_at),
            (&self.texture, self.hand_back, at),
            size,
        )
    }

    /// The `size` texels from `at` made zero: clear in every signal.
    #[cfg(feature = "gpu")]
    pub(crate) fn clear(&self, at: [u32; 2], size: [u32; 2]) -> Result<(), PixlError> {
        let texel = self.spec.sample;
        let row = texel.row(size[0]);
        let bytes = u64::from(row) * u64::from(size[1]) * u64::from(texel.bytes());
        // A new buffer holds zeros.
        let zeros = super::device::lines_buffer(&self.session, bytes)?;
        super::device::copy_texture(
            &self.session,
            (&self.texture, self.hand_back),
            (&zeros, row * texel.bytes()),
            (at, size),
            super::device::TextureCopy::IntoTexture,
        )
    }

    /// The float sample of a texture of floats.
    #[cfg(feature = "gpu")]
    pub(crate) fn float(&self) -> Result<GpuSample, PixlError> {
        self.spec.sample.float().ok_or_else(|| {
            PixlError::invalid(
                "texture.sample",
                "a texture of bytes holds a display's picture, not linear light",
            )
        })
    }
}

#[cfg(feature = "gpu")]
mod import {
    use super::*;
    use crate::gpu::device::{HANDED_OVER, texture_format};
    #[allow(unused_imports)] // each platform reads its own
    use std::ffi::c_void;
    #[allow(unused_imports)]
    use std::ptr::NonNull;

    #[allow(dead_code)] // a platform with no import below uses only `own`
    fn refused(why: impl fmt::Display) -> PixlError {
        PixlError::invalid("texture", why.to_string())
    }

    fn describe(spec: GpuTextureSpec) -> Result<wgpu::TextureDescriptor<'static>, PixlError> {
        for (field, side) in [
            ("texture.width", spec.width),
            ("texture.height", spec.height),
        ] {
            if side == 0 {
                return Err(PixlError::invalid(field, "a texture has at least one"));
            }
        }
        Ok(wgpu::TextureDescriptor {
            label: Some("the caller's"),
            size: wgpu::Extent3d {
                width: spec.width,
                height: spec.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: texture_format(spec.sample),
            usage: wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    /// The same for the platform's layer below wgpu.
    #[cfg(any(target_os = "linux", windows))]
    fn describe_raw(desc: &wgpu::TextureDescriptor<'_>) -> wgpu::hal::TextureDescriptor<'static> {
        use wgpu::wgt::TextureUses;
        wgpu::hal::TextureDescriptor {
            label: Some("the caller's"),
            size: desc.size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: desc.dimension,
            format: desc.format,
            usage: TextureUses::COPY_DST | HANDED_OVER,
            memory_flags: wgpu::hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
            texture_binding_view_dimension: None,
        }
    }

    /// A caller's texture holds what the caller drew: wgpu is not to clear it
    /// before its first use.
    const FILLED: bool = true;

    /// Whether the driver has `extension`: wgpu turns on what it has of those an
    /// import takes.
    #[cfg(any(target_os = "linux", windows))]
    fn imports(device: &wgpu::hal::vulkan::Device, extension: &std::ffi::CStr) -> bool {
        device.enabled_device_extensions().contains(&extension)
    }

    impl GpuTexture {
        /// A texture of the host's own `wgpu` device, on a session made on
        /// that device ([`GpuSession::on_device`]): a swap chain's frame, or
        /// one the host draws from. Two-dimensional, one level and sample, of
        /// `Rgba16Float`, `Rgba32Float`, `Rgba8Unorm` or `Bgra8Unorm`, with
        /// `COPY_DST` usage (and `COPY_SRC` for [`GpuTexture::frame`]); wgpu
        /// keeps its state. Refused by `session` for a session PIXL opened,
        /// whose device no texture of the host's is on, and by
        /// `texture.format`, `texture.usage` or `texture` otherwise.
        pub fn of_wgpu(
            session: Arc<GpuSession>,
            texture: wgpu::Texture,
        ) -> Result<GpuTexture, PixlError> {
            if !session.dev.hosted() {
                return Err(PixlError::invalid(
                    "session",
                    "was not made on the host's device",
                ));
            }
            let sample = match texture.format() {
                wgpu::TextureFormat::Rgba16Float => GpuTexel::F16,
                wgpu::TextureFormat::Rgba32Float => GpuTexel::F32,
                wgpu::TextureFormat::Rgba8Unorm => GpuTexel::Rgba8,
                wgpu::TextureFormat::Bgra8Unorm => GpuTexel::Bgra8,
                other => {
                    return Err(PixlError::invalid(
                        "texture.format",
                        format!("is {other:?}, which PIXL does not write"),
                    ));
                }
            };
            if !texture.usage().contains(wgpu::TextureUsages::COPY_DST) {
                return Err(PixlError::invalid("texture.usage", "needs COPY_DST"));
            }
            if texture.dimension() != wgpu::TextureDimension::D2
                || texture.depth_or_array_layers() != 1
                || texture.mip_level_count() != 1
                || texture.sample_count() != 1
            {
                return Err(refused("is not two-dimensional, one level and one sample"));
            }
            Ok(GpuTexture {
                session,
                spec: GpuTextureSpec {
                    width: texture.width(),
                    height: texture.height(),
                    sample,
                },
                texture,
                hand_back: None,
            })
        }

        /// A texture of the engine's own that no other API reads: wgpu keeps
        /// its state, and no copy into it is waited for.
        pub(crate) fn kept(
            session: Arc<GpuSession>,
            spec: GpuTextureSpec,
        ) -> Result<Self, PixlError> {
            let desc = describe(spec)?;
            let most = session.dev.wgpu().limits().max_texture_dimension_2d;
            for (field, side) in [
                ("texture.width", spec.width),
                ("texture.height", spec.height),
            ] {
                if side > most {
                    return Err(PixlError::invalid(field, format!("is past {most}")));
                }
            }
            let texture = session.dev.wgpu().create_texture(&desc);
            Ok(GpuTexture {
                session,
                spec,
                texture,
                hand_back: None,
            })
        }

        /// A texture of the engine's own, for the tests of the copies.
        #[doc(hidden)]
        pub fn own(session: Arc<GpuSession>, spec: GpuTextureSpec) -> Result<Self, PixlError> {
            let desc = describe(spec)?;
            let texture = session.dev.wgpu().create_texture(&desc);
            Ok(GpuTexture {
                session,
                spec,
                texture,
                hand_back: Some(HANDED_OVER),
            })
        }
    }

    #[cfg(target_vendor = "apple")]
    mod metal {
        use super::*;
        use objc2::rc::Retained;
        use objc2::runtime::ProtocolObject;
        use objc2_metal::{MTLPixelFormat, MTLResource, MTLTexture, MTLTextureType};
        use wgpu::hal::api::Metal;

        impl GpuSession {
            /// The session's `id<MTLDevice>`, for the caller to make its
            /// textures on. It lives as long as the session. `None` on a
            /// session that is not Metal's.
            pub fn metal_device(&self) -> Option<NonNull<c_void>> {
                // SAFETY: the device is only named here, never destroyed or
                // used behind wgpu's back.
                let device = unsafe { self.dev.wgpu().as_hal::<Metal>() }?;
                NonNull::new(Retained::as_ptr(device.raw_device()).cast_mut().cast())
            }
        }

        impl GpuTexture {
            /// A caller's `id<MTLTexture>`: its own, one a
            /// `CVMetalTextureCache` made of a `CVPixelBuffer`, or one over an
            /// `IOSurface`. It must be private or shared storage on
            /// [`GpuSession::metal_device`], and is retained. Refused by
            /// `texture` when its device, kind, size or format is not what
            /// `spec` states.
            ///
            /// # Safety
            ///
            /// `texture` is a live object that conforms to `MTLTexture`, and
            /// no other work on it is unfinished when [`GpuTexture::frame`] or
            /// [`GpuTexture::write`] is called.
            pub unsafe fn from_metal(
                session: Arc<GpuSession>,
                texture: NonNull<c_void>,
                spec: GpuTextureSpec,
            ) -> Result<GpuTexture, PixlError> {
                let desc = describe(spec)?;
                let raw = texture.cast::<ProtocolObject<dyn MTLTexture>>();
                // SAFETY: the caller's promise: a live `MTLTexture`.
                let raw = unsafe { Retained::retain(raw.as_ptr()) }
                    .ok_or_else(|| refused("a null texture"))?;
                let own = Retained::as_ptr(&raw.device()).cast::<c_void>().cast_mut();
                if session.metal_device().map(NonNull::as_ptr) != Some(own) {
                    return Err(refused("the texture is on another device than the session"));
                }
                let format = match spec.sample {
                    GpuTexel::F16 => MTLPixelFormat::RGBA16Float,
                    GpuTexel::F32 => MTLPixelFormat::RGBA32Float,
                    GpuTexel::Rgba8 => MTLPixelFormat::RGBA8Unorm,
                    GpuTexel::Bgra8 => MTLPixelFormat::BGRA8Unorm,
                };
                let size = (raw.width(), raw.height());
                let stated = (spec.width as usize, spec.height as usize);
                if size != stated
                    || raw.pixelFormat() != format
                    || raw.textureType() != MTLTextureType::Type2D
                {
                    return Err(refused(format!(
                        "a {}x{} texture of format {:?}, not the {}x{} {:?} stated",
                        size.0,
                        size.1,
                        raw.pixelFormat(),
                        stated.0,
                        stated.1,
                        spec.sample
                    )));
                }
                // SAFETY: `raw` is what the arguments say, checked above.
                let held = unsafe {
                    wgpu::hal::metal::Device::texture_from_raw(
                        raw,
                        desc.format,
                        MTLTextureType::Type2D,
                        1,
                        1,
                        wgpu::hal::CopyExtent {
                            width: spec.width,
                            height: spec.height,
                            depth: 1,
                        },
                        None,
                    )
                };
                // SAFETY: made on this session's device, as `desc` says; Metal
                // has no layouts for the state to disagree with.
                let texture = unsafe {
                    session.dev.wgpu().create_texture_from_hal::<Metal>(
                        held,
                        &desc,
                        HANDED_OVER,
                        FILLED,
                    )
                };
                Ok(GpuTexture {
                    session,
                    spec,
                    texture,
                    hand_back: Some(HANDED_OVER),
                })
            }
        }
    }

    #[cfg(target_os = "linux")]
    mod dma_buf {
        use super::*;
        use std::os::fd::OwnedFd;
        use wgpu::hal::api::Vulkan;

        /// A Linux DMA-BUF of one plane.
        #[derive(Debug)]
        pub struct DmaBuf {
            /// Taken over: closed when the texture goes.
            pub fd: OwnedFd,
            /// The DRM format modifier.
            pub modifier: u64,
            /// Bytes from one line to the next.
            pub stride: u64,
            /// Where the plane starts, in bytes.
            pub offset: u64,
        }

        impl GpuTexture {
            /// A DMA-BUF of the DRM format `spec` states
            /// (`DRM_FORMAT_ABGR16161616F` for `F16`, `ABGR8888` for `Rgba8`,
            /// `ARGB8888` for `Bgra8`), in Vulkan's `GENERAL` layout before and
            /// after every call. Refused by
            /// `texture` when the driver cannot import one or this one.
            ///
            /// # Safety
            ///
            /// `buffer` describes the plane truthfully, and no other work on
            /// it is unfinished when [`GpuTexture::frame`] or
            /// [`GpuTexture::write`] is called.
            pub unsafe fn from_dma_buf(
                session: Arc<GpuSession>,
                buffer: DmaBuf,
                spec: GpuTextureSpec,
            ) -> Result<GpuTexture, PixlError> {
                let desc = describe(spec)?;
                // SAFETY: the device is only used to import, and the rest is
                // the caller's promise.
                let held = unsafe {
                    let device = session
                        .dev
                        .wgpu()
                        .as_hal::<Vulkan>()
                        .ok_or_else(|| refused("a DMA-BUF needs a Vulkan session"))?;
                    if !imports(&device, c"VK_EXT_external_memory_dma_buf") {
                        return Err(refused("this driver does not import DMA-BUFs"));
                    }
                    device.texture_from_dmabuf_fd(
                        buffer.fd,
                        &describe_raw(&desc),
                        buffer.modifier,
                        buffer.stride,
                        buffer.offset,
                    )
                }
                .map_err(|e| refused(format!("the driver did not import it: {e}")))?;
                // SAFETY: made on this session's device, as `desc` says, in the
                // layout the caller promises.
                let texture = unsafe {
                    session.dev.wgpu().create_texture_from_hal::<Vulkan>(
                        held,
                        &desc,
                        HANDED_OVER,
                        FILLED,
                    )
                };
                Ok(GpuTexture {
                    session,
                    spec,
                    texture,
                    hand_back: Some(HANDED_OVER),
                })
            }
        }
    }
    #[cfg(target_os = "linux")]
    pub use dma_buf::DmaBuf;

    #[cfg(windows)]
    mod d3d11 {
        use super::*;
        use wgpu::hal::api::Vulkan;

        impl GpuTexture {
            /// A D3D11 texture by its legacy shared handle
            /// (`IDXGIResource::GetSharedHandle` of a
            /// `D3D11_RESOURCE_MISC_SHARED` texture): Media Foundation's and most
            /// decoders' frames, or a swap chain's source. Refused by
            /// `texture` when the driver cannot import one or this one.
            ///
            /// # Safety
            ///
            /// `handle` names a live shared texture of `spec`'s size and
            /// format on the session's adapter, and no other work on it is
            /// unfinished (`Flush`, then a query) when [`GpuTexture::frame`] or
            /// [`GpuTexture::write`] is called.
            pub unsafe fn from_d3d11(
                session: Arc<GpuSession>,
                handle: NonNull<c_void>,
                spec: GpuTextureSpec,
            ) -> Result<GpuTexture, PixlError> {
                let desc = describe(spec)?;
                // SAFETY: the device is only used to import, and the rest is
                // the caller's promise.
                let held = unsafe {
                    let device = session
                        .dev
                        .wgpu()
                        .as_hal::<Vulkan>()
                        .ok_or_else(|| refused("a shared texture needs a Vulkan session"))?;
                    if !imports(&device, c"VK_KHR_external_memory_win32") {
                        return Err(refused("this driver does not import shared textures"));
                    }
                    device.texture_from_d3d11_shared_handle(
                        windows::Win32::Foundation::HANDLE(handle.as_ptr()),
                        &describe_raw(&desc),
                    )
                }
                .map_err(|e| refused(format!("the driver did not import it: {e}")))?;
                // SAFETY: made on this session's device, as `desc` says, in the
                // layout Vulkan gives an imported D3D11 texture.
                let texture = unsafe {
                    session.dev.wgpu().create_texture_from_hal::<Vulkan>(
                        held,
                        &desc,
                        HANDED_OVER,
                        FILLED,
                    )
                };
                Ok(GpuTexture {
                    session,
                    spec,
                    texture,
                    hand_back: Some(HANDED_OVER),
                })
            }
        }
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
pub use import::DmaBuf;
