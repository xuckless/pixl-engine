//! The repository's one render pipeline: which of a scene's triangles is the
//! nearest to cover each pixel's sample (`ops/scene_card.wgsl`). Its making, its targets and its
//! pass are here; `device::Recorder::draw` places a pass among the compute
//! work, and a kernel (`ops/scene.wgsl`) shades.

use super::kernels::Edges;

/// The pass's module, a sample a pass.
pub(super) const ONE: &str = concat!(
    include_str!("ds.wgsl"),
    include_str!("ops/scene_edge.wgsl"),
    include_str!("ops/scene_solid.wgsl"),
    include_str!("ops/scene_card.wgsl")
);

/// The same with the tested edges of four samples in one pass.
pub(super) const WGSL: &str = concat!(
    include_str!("ds.wgsl"),
    include_str!("ops/scene_edge.wgsl"),
    include_str!("ops/scene_solid.wgsl"),
    include_str!("ops/scene_card.wgsl"),
    include_str!("ops/scene_card_four.wgsl")
);

/// Whether `device` has a fragment that runs once a sample, which Vulkan may
/// leave out and wgpu tells only by refusing its module. Without it the tested
/// edges take a pass a sample, to the same bits.
pub(super) fn takes_four(device: &wgpu::Device) -> bool {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pixl sample index"),
        source: wgpu::ShaderSource::Wgsl(
            "@fragment fn f(@builtin(sample_index) s: u32) -> @location(0) u32 { return s; }"
                .into(),
        ),
    });
    pollster::block_on(scope.pop()).is_none()
}

/// The module that lays a multisampled pass's numbers into the planes.
pub(super) const SPREAD: &str = include_str!("ops/scene_card_spread.wgsl");

const NUMBERS: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// A number's two halves: WebGPU multisamples no 32-bit integer.
const HALVES: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Uint;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

impl Edges {
    /// The module's entry points, the vertices' and the fragments'.
    fn entries(self) -> [&'static str; 2] {
        match self {
            Edges::Tested => ["corner", "nearest"],
            Edges::Hardware => ["corner_as_is", "nearest_as_is"],
        }
    }

    /// Those of a pass that takes four samples at once.
    fn several(self) -> [&'static str; 2] {
        match self {
            Edges::Tested => ["corner_several", "nearest_tested_several"],
            Edges::Hardware => ["corner_as_is", "nearest_several"],
        }
    }
}

/// The pipelines: binding 0 a pass's words (a dynamic offset into a batch's),
/// binding 1 the view's buffer, both read by both stages.
pub(super) struct Card {
    pub layout: wgpu::BindGroupLayout,
    tested: wgpu::RenderPipeline,
    hardware: wgpu::RenderPipeline,
    /// Four samples in one pass, by the tested edges and by the hardware's, and
    /// what lays them into the planes.
    /// None where the device takes one sample a pass ([`takes_four`]).
    tested_several: Option<wgpu::RenderPipeline>,
    hardware_several: wgpu::RenderPipeline,
    spread: wgpu::ComputePipeline,
    spread_layout: wgpu::BindGroupLayout,
}

impl Card {
    /// Made inside the caller's validation scope, its pipelines kept in
    /// `cache`.
    pub(super) fn new(
        device: &wgpu::Device,
        four: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Card {
        let entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: binding == 0,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[entry(0), entry(1)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pixl card"),
            source: wgpu::ShaderSource::Wgsl(if four { WGSL } else { ONE }.into()),
        });
        let pipeline = |[corner, nearest]: [&str; 2], format: wgpu::TextureFormat, count: u32| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("pixl card"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(corner),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                // No face is culled: the records' pass has left out what is not
                // drawn.
                primitive: wgpu::PrimitiveState::default(),
                // Strictly less: of equal depths the earlier triangle stays.
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(nearest),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache,
            })
        };
        let binding = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let storage = |read_only, has_dynamic_offset| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset,
            min_binding_size: None,
        };
        let spread_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                binding(0, storage(true, true)),
                binding(
                    1,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: true,
                    },
                ),
                binding(2, storage(false, false)),
            ],
        });
        let spread_pipelines = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&spread_layout)],
            immediate_size: 0,
        });
        let spread_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pixl card spread"),
            source: wgpu::ShaderSource::Wgsl(SPREAD.into()),
        });
        let spread = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pixl card spread"),
            layout: Some(&spread_pipelines),
            module: &spread_module,
            entry_point: Some("spread"),
            compilation_options: Default::default(),
            cache,
        });
        Card {
            tested: pipeline(Edges::Tested.entries(), NUMBERS, 1),
            hardware: pipeline(Edges::Hardware.entries(), NUMBERS, 1),
            tested_several: four.then(|| pipeline(Edges::Tested.several(), HALVES, 4)),
            hardware_several: pipeline(Edges::Hardware.several(), HALVES, 4),
            spread,
            spread_layout,
            layout,
        }
    }

    /// What lays a multisampled pass's `targets` into `into`, `words` the
    /// pass's.
    pub(super) fn spread_group(
        &self,
        device: &wgpu::Device,
        words: wgpu::BindingResource<'_>,
        targets: &Targets,
        into: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.spread_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: words,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&targets.number_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: into.as_entire_binding(),
                },
            ],
        })
    }
}

/// A pass's two targets of one size. A recorder's pool holds them from the
/// first pass that needs that size to its end, then the session's spare (their
/// bytes counted with its buffers'). Work names them in order on one queue, and
/// each pass clears them and is copied out before the next, so one pair serves
/// every pass.
#[derive(Clone)]
pub(super) struct Targets {
    pub size: [u32; 2],
    /// A pixel's: 1, or 4 for the multisampled pass.
    pub samples: u32,
    numbers: wgpu::Texture,
    number_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
}

impl Targets {
    pub(super) fn new(device: &wgpu::Device, size: [u32; 2], samples: u32) -> Targets {
        let make = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("card"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let numbers = match samples {
            1 => make(NUMBERS, attachment | wgpu::TextureUsages::COPY_SRC),
            _ => make(HALVES, attachment | wgpu::TextureUsages::TEXTURE_BINDING),
        };
        let depth = make(DEPTH, attachment);
        Targets {
            size,
            samples,
            number_view: numbers.create_view(&Default::default()),
            depth_view: depth.create_view(&Default::default()),
            numbers,
        }
    }

    /// Four bytes a sample each.
    pub(super) fn bytes(&self) -> u64 {
        8 * u64::from(self.size[0]) * u64::from(self.size[1]) * u64::from(self.samples)
    }
}

/// `vertices` drawn into `targets`, cleared first, and the numbers copied into
/// `into` from word `at`, `stride` words a row; multisampled targets are laid
/// there by `spread` instead, whose own words say where. The `open` compute
/// pass is ended first; `spread` opens the next, left for the kernels after it.
#[expect(clippy::too_many_arguments)]
pub(super) fn pass(
    encoder: &mut wgpu::CommandEncoder,
    open: &mut Option<wgpu::ComputePass<'static>>,
    (card, edges): (&Card, Edges),
    group: &wgpu::BindGroup,
    offset: u32,
    targets: &Targets,
    vertices: u32,
    (into, at, stride): (&wgpu::Buffer, u64, u32),
    spread: Option<&wgpu::BindGroup>,
) {
    *open = None;
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("card"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.number_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(match (spread, edges) {
            // Planned only where the device takes four.
            (Some(_), Edges::Tested) => card.tested_several.as_ref().unwrap_or(&card.tested),
            (Some(_), Edges::Hardware) => &card.hardware_several,
            (None, Edges::Tested) => &card.tested,
            (None, Edges::Hardware) => &card.hardware,
        });
        pass.set_bind_group(0, group, &[offset]);
        pass.draw(0..vertices, 0..1);
    }
    let [width, height] = targets.size;
    if let Some(group) = spread {
        let pass = open.insert(
            encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("render"),
                    timestamp_writes: None,
                })
                .forget_lifetime(),
        );
        pass.set_pipeline(&card.spread);
        pass.set_bind_group(0, group, &[offset]);
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        return;
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &targets.numbers,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: into,
            layout: wgpu::TexelCopyBufferLayout {
                offset: at * 4,
                bytes_per_row: Some(stride * 4),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}
