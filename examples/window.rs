//! Drawing on a device the host was given: a host makes its own `wgpu` device,
//! hands it to PIXL, has a frame drawn into its own texture in its display's
//! primaries and curve, and after an edit has only the part that changed drawn
//! again.
//!
//! ```sh
//! cargo run --release --features gpu --example window
//! ```

#[cfg(feature = "gpu")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use pixl_engine::graph::changed_rect;
    use pixl_engine::graph::{
        GpuTarget, Graph, Placement, RenderRequest, RenderSpan, Resources, Value, render,
    };
    use pixl_engine::wgpu;
    use pixl_engine::{GpuSession, GpuTexture, Rational, TextureSignal, Threads, Time};
    use std::sync::Arc;

    const WIDTH: u32 = 640;
    const HEIGHT: u32 = 360;

    // The host's own: an instance, a device, a queue and a texture. A window's
    // surface texture with `COPY_DST` usage stands where the texture does.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("the host's frame"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    let session = GpuSession::on_device(&device, &queue)?;
    let frame = GpuTexture::of_wgpu(session.clone(), texture)?;
    let shown: TextureSignal = serde_json::from_value(serde_json::json!({"Display": {
        "signal": {"Sdr": {
            "space": "DisplayP3",
            "intent": "RelativeColorimetric",
            "black_point_compensation": false,
            "gamut": "Clip",
        }},
        "dither": "None",
    }}))?;

    // A card over a backdrop; the card's place is the caller's to move.
    let drawing = |left: i64| -> Result<Graph, serde_json::Error> {
        let solid = |uid: u32, rect: [i64; 4], rgb: [f32; 3]| {
            serde_json::json!({
                "uid": format!("{uid:032x}"), "name": "", "curves": [], "inputs": [],
                "kind": {"Solid": {
                    "rect": {"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]},
                    "rgb": rgb,
                    "alpha": 1.0,
                    "colour": {"headroom_nits": null, "referred": "Display", "unbounded": false},
                }},
            })
        };
        let input = |port: &str, from: u32| serde_json::json!({"port": port, "from": format!("{from:032x}")});
        serde_json::from_value(serde_json::json!({
            "nodes": [
                solid(1, [0, 0, i64::from(WIDTH), i64::from(HEIGHT)], [0.05, 0.05, 0.06]),
                solid(2, [left, 120, 160, 90], [0.8, 0.4, 0.1]),
                {
                    "uid": format!("{:032x}", 3), "name": "", "curves": [],
                    "inputs": [input("under", 1), input("over", 2)],
                    "kind": {"Composite": {
                        "blend": {"mode": "Normal", "space": "LinearWorking"},
                        "opacity": 1.0,
                    }},
                },
            ],
            "outputs": [{"name": "frame", "from": format!("{:032x}", 3)}],
        }))
    };
    let request = |graph: Graph| RenderRequest {
        graph: graph.into(),
        outputs: vec!["frame".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Gpu(GpuTarget {
            session: Arc::clone(&session),
            device_outputs: vec!["frame".into()],
            fast: Vec::new(),
        }),
        threads: Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    };
    let draw = |request: RenderRequest| -> Result<(), Box<dyn std::error::Error>> {
        let report = render(request)?;
        let Value::Image(image) = &report.outputs[0].1 else {
            return Err("the frame is not a picture".into());
        };
        frame.write_at(image, [0, 0], &shown)?;
        println!("drew {:?}", image.rect);
        Ok(())
    };

    // The first frame is whole.
    draw(request(drawing(100)?))?;
    // The card moves: only where it was and where it is are drawn.
    let before = request(drawing(100)?);
    let mut after = request(drawing(130)?);
    let changed = changed_rect(&before, &after)?;
    after.roi = Some(changed);
    draw(after)?;
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn main() {
    eprintln!("build with --features gpu");
}
