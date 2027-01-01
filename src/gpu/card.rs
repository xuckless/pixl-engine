//! The repository's one render pipeline: which of a scene's triangles is the
//! nearest to cover each pixel's sample (`ops/scene_card.wgsl`). Its making, its targets and its
//! pass are here; `device::Recorder::draw` places a pass among the compute
//! work, and a kernel (`ops/scene.wgsl`) shades.

/// The pass's module.
pub(super) const WGSL: &str = concat!(
    include_str!("ds.wgsl"),
    include_str!("ops/scene_edge.wgsl"),
    include_str!("ops/scene_solid.wgsl"),
    include_str!("ops/scene_card.wgsl")
);

const NUMBERS: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Who decides what a triangle covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edges {
    /// The kernel's own test of each sample.
    Tested,
    /// The hardware (`FastPath::HardwareEdges`).
    Hardware,
}

impl Edges {
    /// The module's entry points, the vertices' and the fragments'.
    fn entries(self) -> [&'static str; 2] {
        match self {
            Edges::Tested => ["corner", "nearest"],
            Edges::Hardware => ["corner_as_is", "nearest_as_is"],
        }
    }
}

/// The pipelines: binding 0 a pass's words (a dynamic offset into a batch's),
/// binding 1 the view's buffer, both read by both stages.
pub(super) struct Card {
    pub layout: wgpu::BindGroupLayout,
    tested: wgpu::RenderPipeline,
    hardware: wgpu::RenderPipeline,
}

impl Card {
    /// Made inside the caller's validation scope.
    pub(super) fn new(device: &wgpu::Device) -> Card {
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
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let pipeline = |edges: Edges| {
            let [corner, nearest] = edges.entries();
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
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(nearest),
                    compilation_options: Default::default(),
                    targets: &[Some(NUMBERS.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        Card {
            tested: pipeline(Edges::Tested),
            hardware: pipeline(Edges::Hardware),
            layout,
        }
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
    numbers: wgpu::Texture,
    number_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
}

impl Targets {
    pub(super) fn new(device: &wgpu::Device, size: [u32; 2]) -> Targets {
        let make = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("card"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let numbers = make(NUMBERS, attachment | wgpu::TextureUsages::COPY_SRC);
        let depth = make(DEPTH, attachment);
        Targets {
            size,
            number_view: numbers.create_view(&Default::default()),
            depth_view: depth.create_view(&Default::default()),
            numbers,
        }
    }

    /// Four bytes a texel each.
    pub(super) fn bytes(&self) -> u64 {
        8 * u64::from(self.size[0]) * u64::from(self.size[1])
    }
}

/// `vertices` drawn into `targets`, cleared first, and the numbers copied into
/// `into` from word `at`, `stride` words a row.
pub(super) fn pass(
    encoder: &mut wgpu::CommandEncoder,
    (card, edges): (&Card, Edges),
    group: &wgpu::BindGroup,
    offset: u32,
    targets: &Targets,
    vertices: u32,
    (into, at, stride): (&wgpu::Buffer, u64, u32),
) {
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
        pass.set_pipeline(match edges {
            Edges::Tested => &card.tested,
            Edges::Hardware => &card.hardware,
        });
        pass.set_bind_group(0, group, &[offset]);
        pass.draw(0..vertices, 0..1);
    }
    let [width, height] = targets.size;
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
