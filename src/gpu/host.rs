//! A [`GpuSession`] on a device the host already owns: its `wgpu` device and
//! queue ([`GpuSession::on_device`]), or the platform's own handles
//! ([`GpuSession::on_metal`], [`GpuSession::on_vulkan`]). PIXL checks that the
//! device has what it needs and refuses by name what is missing, changes no
//! state of it, and reports its loss on the next call. No kernel differs: a
//! session is a session, whoever made its device.

use std::ffi::{CStr, c_void};
use std::ptr::NonNull;
use std::sync::Arc;

use super::GpuSession;
use crate::error::PixlError;

/// A Vulkan device of the host's, by its handles, for
/// [`GpuSession::on_vulkan`].
#[derive(Debug, Clone, Copy)]
pub struct VulkanDevice<'a> {
    /// The `VkInstance`.
    pub instance: NonNull<c_void>,
    /// The `VkApplicationInfo::apiVersion` the instance was made with.
    pub api_version: u32,
    /// The `VkPhysicalDevice` the device is of.
    pub physical_device: NonNull<c_void>,
    /// The `VkDevice`.
    pub device: NonNull<c_void>,
    /// The `VkQueue` PIXL submits to: the one `queue_family` and
    /// `queue_index` name.
    pub queue: NonNull<c_void>,
    /// A family with graphics and compute. Refused by `queue_family`.
    pub queue_family: u32,
    /// The queue's index within its family.
    pub queue_index: u32,
    /// The instance extensions enabled.
    pub instance_extensions: &'a [&'a CStr],
    /// The device extensions enabled. Refused by `device_extensions`, naming
    /// each that is missing.
    pub device_extensions: &'a [&'a CStr],
}

/// Refused by the first limit PIXL needs that `limits` lacks, naming all of
/// them. PIXL needs WebGPU's default limits, which its kernels are held to,
/// and no feature.
#[cfg(feature = "gpu")]
fn enough(limits: &wgpu::Limits) -> Result<(), PixlError> {
    let mut missing = Vec::new();
    wgpu::Limits::default().check_limits_with_fail_fn(limits, false, |name, need, has| {
        missing.push((name, format!("{name} is {has}, needs {need}")))
    });
    let Some(&(first, _)) = missing.first() else {
        return Ok(());
    };
    let all: Vec<&str> = missing.iter().map(|(_, why)| why.as_str()).collect();
    Err(PixlError::invalid(
        &format!("device.limits.{first}"),
        format!("the device has less than PIXL needs: {}", all.join("; ")),
    ))
}

#[cfg(feature = "gpu")]
impl GpuSession {
    /// A session on `device` and `queue`, which the host made and keeps using:
    /// `queue` is `device`'s own (wgpu cannot tell one device's queue from
    /// another's). They are clones of the host's handles, so they live as long
    /// as the session does.
    ///
    /// The device's error handler and lost callback are left as they are: PIXL
    /// wraps its own work in error scopes, popped before each call returns, on
    /// the calling thread, and answers a lost device as a refusal. A call
    /// that waits for the device ([`wgpu::Device::poll`]) also runs the
    /// host's finished map callbacks on its thread.
    ///
    /// Refused by `device.backend` for a backend PIXL has no kernels proved
    /// on, and by `device.limits.<name>` for a limit below WebGPU's default.
    pub fn on_device(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Arc<GpuSession>, PixlError> {
        let started = std::time::Instant::now();
        let info = device.adapter_info();
        let backend = match info.backend {
            wgpu::Backend::Metal => super::GpuBackend::Metal,
            wgpu::Backend::Vulkan => super::GpuBackend::Vulkan,
            wgpu::Backend::BrowserWebGpu => super::GpuBackend::WebGpu,
            other => {
                return Err(PixlError::invalid(
                    "device.backend",
                    format!("is {other:?}; PIXL runs on Metal, Vulkan and WebGPU"),
                ));
            }
        };
        let limits = device.limits();
        enough(&limits)?;
        Ok(super::device::session_on(
            (super::next_id(), started, backend),
            &info,
            (device.clone(), queue.clone()),
            &limits,
            super::device::Health::Host,
            None,
        ))
    }
}

/// What wgpu enables where the driver has it and a session does without: it
/// never presents, a texture is imported only where the host enabled what that
/// takes, and no memory budget is asked for.
#[cfg(all(
    feature = "gpu",
    any(target_os = "linux", target_os = "android", windows)
))]
const SPARE: [&CStr; 9] = [
    ash::khr::swapchain_mutable_format::NAME,
    ash::khr::incremental_present::NAME,
    ash::google::display_timing::NAME,
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::image_drm_format_modifier::NAME,
    ash::khr::external_memory_win32::NAME,
    ash::khr::external_semaphore_win32::NAME,
    ash::ext::memory_budget::NAME,
];

/// The session on a `wgpu` adapter wrapped round the host's native device,
/// `open` being that device and queue.
///
/// # Safety
/// `open` was made from `adapter`'s device, with no feature and the adapter's
/// limits.
#[cfg(all(
    feature = "gpu",
    any(
        target_vendor = "apple",
        target_os = "linux",
        target_os = "android",
        windows
    )
))]
unsafe fn wrapped<A: wgpu::hal::Api>(
    (backend, started): (super::GpuBackend, std::time::Instant),
    adapter: &wgpu::Adapter,
    open: wgpu::hal::OpenDevice<A>,
) -> Result<Arc<GpuSession>, PixlError> {
    let info = adapter.get_info();
    let limits = adapter.limits();
    enough(&limits)?;
    let descriptor = wgpu::DeviceDescriptor {
        label: Some("pixl on the host's device"),
        required_limits: limits.clone(),
        ..Default::default()
    };
    // SAFETY: the caller's promise.
    let (device, queue) = unsafe { adapter.create_device_from_hal::<A>(open, &descriptor) }
        .map_err(|e| PixlError::invalid("device", format!("{}: not taken ({e})", info.name)))?;
    // The wgpu device round the host's is PIXL's alone, so its handler and
    // callback are PIXL's to set.
    let health = super::device::watch(&device);
    Ok(super::device::session_on(
        (super::next_id(), started, backend),
        &info,
        (device, queue),
        &limits,
        health,
        None,
    ))
}

#[cfg(all(feature = "gpu", target_vendor = "apple"))]
impl GpuSession {
    /// A session on the host's `id<MTLDevice>` and `id<MTLCommandQueue>`. Both
    /// are retained. Refused by `device` or `queue` for null, by `queue` for
    /// another device's, and by `device.limits.<name>` as
    /// [`GpuSession::on_device`] is.
    ///
    /// # Safety
    ///
    /// `device` is a live object that conforms to `MTLDevice` and `queue` one
    /// that conforms to `MTLCommandQueue`.
    pub unsafe fn on_metal(
        device: NonNull<c_void>,
        queue: NonNull<c_void>,
    ) -> Result<Arc<GpuSession>, PixlError> {
        use objc2::rc::Retained;
        use objc2::runtime::ProtocolObject;
        use objc2_metal::{MTLCommandQueue, MTLDevice};
        use wgpu::hal::api::Metal;

        let started = std::time::Instant::now();
        // SAFETY: the caller's promise: a live `MTLDevice`.
        let device = unsafe {
            Retained::retain(device.cast::<ProtocolObject<dyn MTLDevice>>().as_ptr())
        }
        .ok_or_else(|| PixlError::invalid("device", "is null"))?;
        // SAFETY: the caller's promise: a live `MTLCommandQueue`.
        let queue = unsafe {
            Retained::retain(queue.cast::<ProtocolObject<dyn MTLCommandQueue>>().as_ptr())
        }
        .ok_or_else(|| PixlError::invalid("queue", "is null"))?;
        let own = Retained::as_ptr(&device).cast::<c_void>();
        if Retained::as_ptr(&queue.device()).cast::<c_void>() != own {
            return Err(PixlError::invalid("queue", "is another device's"));
        }
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::METAL))
            .into_iter()
            .find(|a| {
                // SAFETY: the adapter's device is only named.
                unsafe { a.as_hal::<Metal>() }
                    .is_some_and(|h| std::ptr::from_ref(h.raw_device()).cast::<c_void>() == own)
            })
            .ok_or_else(|| PixlError::invalid("device", "is none of this machine's"))?;
        // SAFETY: the device and its queue, checked above; PIXL states the
        // limits the adapter of that same device answers.
        let open = unsafe {
            wgpu::hal::OpenDevice::<Metal> {
                device: wgpu::hal::metal::Device::device_from_raw(
                    device,
                    wgpu::Features::empty(),
                    &adapter.limits(),
                ),
                // No timestamp is taken, so the period is never read.
                queue: wgpu::hal::metal::Queue::queue_from_raw(queue, 1.0),
            }
        };
        // SAFETY: made just above from this adapter's device.
        unsafe {
            wrapped(
                (super::GpuBackend::Metal, started),
                &adapter,
                open,
            )
        }
    }
}

#[cfg(all(
    feature = "gpu",
    any(target_os = "linux", target_os = "android", windows)
))]
impl GpuSession {
    /// A session on the host's Vulkan device. Nothing of the host's is
    /// destroyed when the session goes.
    ///
    /// Refused by `gpu.backend` with no Vulkan loader, by `physical_device`,
    /// `device_extensions`, `queue_family` or `queue` where the handles do not
    /// hold what is stated, and by `device.limits.<name>` as
    /// [`GpuSession::on_device`] is.
    ///
    /// # Safety
    ///
    /// The host promises:
    /// - the handles are live, of one another as stated, and stay so until the
    ///   session and everything made on it (frames, buffers, caches that hold
    ///   them) are dropped;
    /// - the extension lists are those the instance and device were made
    ///   with, and `queue_family` and `queue_index` name a queue the device
    ///   was made with;
    /// - the device was made with every feature wgpu enables for a device of
    ///   no optional features, where the physical device has it:
    ///   `robustBufferAccess`, `independentBlend`, `sampleRateShading`,
    ///   `imageCubeArray`, `samplerAnisotropy`, `depthBiasClamp`,
    ///   `fragmentStoresAndAtomics`, `multiDrawIndirect`, `timelineSemaphore`,
    ///   `robustImageAccess`, `shaderZeroInitializeWorkgroupMemory`, and, with
    ///   `VK_EXT_robustness2`, `robustBufferAccess2` and
    ///   `robustImageAccess2`. PIXL's shaders leave out the checks these
    ///   make;
    /// - nothing else uses the queue while a call of PIXL's runs (Vulkan asks
    ///   this of every queue).
    pub unsafe fn on_vulkan(host: VulkanDevice<'_>) -> Result<Arc<GpuSession>, PixlError> {
        use ash::vk::{self, Handle};
        use wgpu::hal::api::Vulkan;

        let started = std::time::Instant::now();
        let handle = |p: NonNull<c_void>| p.as_ptr() as u64;
        // SAFETY: the system's Vulkan loader, which the host uses already.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| PixlError::invalid("gpu.backend", format!("no Vulkan loader ({e})")))?;
        // SAFETY: the caller's promise: a live instance.
        let instance = unsafe {
            ash::Instance::load(
                entry.static_fn(),
                vk::Instance::from_raw(handle(host.instance)),
            )
        };
        let flags = wgpu::wgt::InstanceFlags::empty();
        // wgpu is told of the extensions it knows, by its own static names.
        let instance_extensions: Vec<&'static CStr> =
            wgpu::hal::vulkan::Instance::desired_extensions(&entry, host.api_version, flags)
                .map_err(|e| PixlError::invalid("instance", e.to_string()))?
                .into_iter()
                .filter(|name| host.instance_extensions.contains(name))
                .collect();
        // SAFETY: the caller's promise; the callback keeps wgpu from
        // destroying the host's instance. An Android SDK version only steers
        // presentation, which PIXL never does.
        let instance = unsafe {
            wgpu::hal::vulkan::Instance::from_raw(
                entry,
                instance,
                host.api_version,
                0,
                None,
                instance_extensions,
                flags,
                Default::default(),
                false,
                Default::default(),
                None,
                Some(Box::new(|| ())),
            )
        }
        .map_err(|e| PixlError::invalid("instance", e.to_string()))?;
        let physical = vk::PhysicalDevice::from_raw(handle(host.physical_device));
        let exposed = instance
            .expose_adapter(physical)
            .ok_or_else(|| PixlError::invalid("physical_device", "wgpu cannot run on it"))?;
        let raw = instance.shared_instance().raw_instance();
        // SAFETY: `physical` is the instance's, by the caller's promise.
        let families = unsafe { raw.get_physical_device_queue_family_properties(physical) };
        let needed = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        if !families
            .get(host.queue_family as usize)
            .is_some_and(|f| f.queue_flags.contains(needed))
        {
            return Err(PixlError::invalid(
                "queue_family",
                "is no family of this device with graphics and compute",
            ));
        }
        let has = |name: &&CStr| host.device_extensions.iter().any(|have| have == name);
        // All wgpu would enable where the driver has it.
        let known = exposed.adapter.required_device_extensions(wgpu::Features::empty());
        let missing: Vec<String> = known
            .iter()
            .filter(|name| !has(name) && !SPARE.contains(name))
            .map(|name| name.to_string_lossy().into_owned())
            .collect();
        if !missing.is_empty() {
            return Err(PixlError::invalid(
                "device_extensions",
                format!("the device needs {}", missing.join(", ")),
            ));
        }
        let enabled: Vec<&'static CStr> = known.into_iter().filter(has).collect();
        // SAFETY: the caller's promise: a live device of `physical`.
        let device = unsafe {
            ash::Device::load(
                raw.fp_v1_0(),
                vk::Device::from_raw(handle(host.device)),
            )
        };
        // SAFETY: the caller's promise of the device, its extensions, features
        // and queue, checked above where Vulkan can be asked; the callback
        // keeps wgpu from destroying the host's device.
        let open = unsafe {
            exposed.adapter.device_from_raw(
                device,
                Some(Box::new(|| ())),
                &enabled,
                wgpu::Features::empty(),
                &exposed.capabilities.limits,
                &Default::default(),
                host.queue_family,
                host.queue_index,
            )
        }
        .map_err(|e| PixlError::invalid("device", format!("not taken ({e})")))?;
        if open.queue.as_raw() != vk::Queue::from_raw(handle(host.queue)) {
            return Err(PixlError::invalid(
                "queue",
                "is not the queue queue_family and queue_index name",
            ));
        }
        // SAFETY: the instance that exposed the adapter.
        let adapter = unsafe {
            let whole = wgpu::Instance::from_hal::<Vulkan>(instance);
            whole.create_adapter_from_hal(exposed)
        };
        // SAFETY: made above from this adapter's device.
        unsafe {
            wrapped(
                (super::GpuBackend::Vulkan, started),
                &adapter,
                open,
            )
        }
    }
}

#[cfg(not(all(
    feature = "gpu",
    any(target_os = "linux", target_os = "android", windows)
)))]
impl GpuSession {
    /// [`GpuSession::on_vulkan`] in a build without Vulkan: refused by
    /// `gpu.backend`.
    ///
    /// # Safety
    ///
    /// None: nothing of `host` is read.
    pub unsafe fn on_vulkan(_host: VulkanDevice<'_>) -> Result<Arc<GpuSession>, PixlError> {
        Err(PixlError::invalid(
            "gpu.backend",
            "Vulkan is not in this build",
        ))
    }
}
