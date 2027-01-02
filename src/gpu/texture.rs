//! Textures of the platform's, in and out of a session without passing through
//! the CPU: a Metal texture on Apple's systems, a DMA-BUF on Linux, a shared
//! D3D11 texture on Windows (through Vulkan's external memory).
//!
//! The kernels work on buffers, so a frame is copied **once, on the device**,
//! each way: `GpuTexture::frame` out of the texture, `GpuTexture::write` into
//! it. Both return when the device has finished, so the caller may use its
//! texture again at once; before a call, whatever else writes or reads the
//! texture must have finished too. That order is the caller's to keep: the
//! engine takes no fence, semaphore or event.

use std::fmt;
use std::sync::Arc;

use super::{GpuFrame, GpuSample, GpuSession};
use crate::error::PixlError;
use crate::graph::ImageValue;

/// What a caller's texture is: two-dimensional, one level, one sample, RGBA in
/// `sample`s. Its numbers are linear PixlRGB, 1.0 at SDR white, with straight
/// alpha, as a [`super::GpuFrameSpec`]'s are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuTextureSpec {
    /// Refused by `texture.width` at 0.
    pub width: u32,
    /// Refused by `texture.height` at 0.
    pub height: u32,
    /// `F16` is Metal's `RGBA16Float` and Vulkan's `R16G16B16A16_SFLOAT`.
    pub sample: GpuSample,
}

/// A platform's texture on a session's device. Dropping it lets go of the
/// platform's object, which the caller may go on using.
pub struct GpuTexture {
    session: Arc<GpuSession>,
    spec: GpuTextureSpec,
    #[cfg(feature = "gpu")]
    texture: wgpu::Texture,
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
    /// `placement` past the device's largest buffer.
    #[cfg(feature = "gpu")]
    pub fn frame(&self) -> Result<Arc<GpuFrame>, PixlError> {
        let started = std::time::Instant::now();
        let GpuTextureSpec {
            width,
            height,
            sample,
        } = self.spec;
        let row = self.row();
        let bytes = u64::from(row) * u64::from(height) * 4 * sample.bytes() as u64;
        let buffer = super::device::lines_buffer(&self.session, bytes)?;
        super::device::copy_texture(
            &self.session,
            &self.texture,
            &buffer,
            (row, sample),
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

    /// `image` into the texture: a render's output left on this session's
    /// device (`GpuTarget::device_outputs`), or one on the CPU, which is
    /// uploaded. An `F16` texture rounds once. Refused by `image` when it is
    /// not the texture's size.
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
        let half = self.spec.sample == GpuSample::F16;
        let lines = super::exec::interleaved(&self.session, image, half, self.row())?;
        super::device::copy_texture(
            &self.session,
            &self.texture,
            &lines.buffer,
            (self.row(), self.spec.sample),
            super::device::TextureCopy::IntoTexture,
        )
    }

    /// [`GpuTexture::write`] in a build without the device.
    #[cfg(not(feature = "gpu"))]
    pub fn write(&self, _image: &Arc<ImageValue>) -> Result<(), PixlError> {
        match self.never {}
    }

    /// Texels from one line of a copy to the next: a copy's lines start every
    /// 256 bytes.
    #[cfg(feature = "gpu")]
    fn row(&self) -> u32 {
        let texel = 4 * self.spec.sample.bytes() as u32;
        self.spec
            .width
            .next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / texel)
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
        /// A texture of the engine's own, for the tests of the copies.
        #[doc(hidden)]
        pub fn own(session: Arc<GpuSession>, spec: GpuTextureSpec) -> Result<Self, PixlError> {
            let desc = describe(spec)?;
            let texture = session.dev.wgpu().create_texture(&desc);
            Ok(GpuTexture {
                session,
                spec,
                texture,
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
                    GpuSample::F16 => MTLPixelFormat::RGBA16Float,
                    GpuSample::F32 => MTLPixelFormat::RGBA32Float,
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
            /// A DMA-BUF of `DRM_FORMAT_ABGR16161616F` (`F16`), in Vulkan's
            /// `GENERAL` layout before and after every call. Refused by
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
                })
            }
        }
    }
}

#[cfg(all(feature = "gpu", target_os = "linux"))]
pub use import::DmaBuf;
