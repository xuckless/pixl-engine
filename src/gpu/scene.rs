//! `SceneRender` and `SceneDepth` (`nodes::scene::raster`), and
//! `DeepFlatten`, which ends as they do. A scene: the view's
//! triangles clipped, culled and binned by the CPU's own code, then one
//! dispatch a shadow map, into the scratch, and one a lens point. The
//! faces' table, the shadow maps and the reflections' tree hold no camera, so
//! the caller's cache keeps them while the scene stands.

use std::sync::Arc;

use super::exec::Resident;
use super::kernels::{
    Basis, Buf, Count, GpuCx, GpuKernel, GpuWork, Layout, Shape, Step, Upload, blend_words, over,
    painted, placed, step, table, words,
};
use super::spec::{DEEP_FLATTEN, Pack, SCENE, SCENE_RESOLVE};
use crate::error::PixlError;
use crate::graph::cache::{NodeKey, RenderCache};
use crate::graph::nodes::deep::deep_flatten::DeepFlatten;
use crate::graph::nodes::scene::camera_at;
use crate::graph::nodes::scene::raster::{
    DeviceScene, DeviceView, Held, Output, SamplePattern, Tree, device,
};
use crate::graph::nodes::scene::reflections::Reflections;
use crate::graph::nodes::scene::scene_depth::SceneDepth;
use crate::graph::nodes::scene::scene_render::{PLACED, SceneRender, hold_peak};
use crate::graph::nodes::scene::shadow::Shadows;
use crate::graph::value::{CameraValue, ImagePlane, SceneValue};
use crate::graph::{ColourState, PlaneRole, Value};

const SCENE_PORT: usize = 0;
const CAMERA_PORT: usize = 1;

fn scene_of<'a>(cx: &GpuCx<'a>) -> Result<&'a SceneValue, PixlError> {
    match cx.plan.value(SCENE_PORT) {
        Some(Value::Scene(s)) => Ok(s),
        _ => Err(PixlError::invariant(cx.field, "no scene")),
    }
}

/// What a dispatch does with what its samples see.
#[derive(Clone, Copy)]
enum Write {
    /// Added to the views before it.
    Add,
    /// Its depth instead, or this where there is none.
    Depth { empty: f32 },
    /// The first view's.
    First,
    /// Its depth, kept in the scratch from this word.
    Map { first: u32 },
    /// No sample: the held shadow maps copied into the scratch.
    Load,
    /// No sample: the scratch's shadow maps copied out, to be held.
    Save,
}

/// A list of words uploaded; an empty one (a scene of no material) still binds
/// a word.
fn upload(list: Vec<u32>) -> Upload {
    let list = if list.is_empty() { vec![0] } else { list };
    Upload {
        shape: words(list.len(), 1),
        words: list,
    }
}

/// The materials and each view's lists uploaded; view `k`'s are upload
/// `k + 1`, the shadow maps' after them.
fn uploads(scene: &mut DeviceScene) -> Vec<Upload> {
    let views = scene.views.iter_mut().chain(&mut scene.thrown);
    let views = views.map(|v| std::mem::take(&mut v.words));
    std::iter::once(std::mem::take(&mut scene.materials))
        .chain(views)
        .map(upload)
        .collect()
}

/// `SCENE`'s words for view `view` of `scene`.
fn fields(
    scene: &DeviceScene,
    view: &DeviceView,
    taps: &[[f64; 2]],
    how: Write,
    weight: f32,
    shadows: Shadows,
) -> Pack {
    let (mode, empty, first) = match how {
        Write::Add => (0, 0.0, 0),
        Write::Depth { empty } => (1, empty, 0),
        Write::First => (2, 0.0, 0),
        // Farther than anything: the device's comparisons see no infinity.
        Write::Map { first } => (3, f32::MAX, first),
        Write::Load => (4, 0.0, 0),
        Write::Save => (5, 0.0, 0),
    };
    let (size, bias, softness) = match shadows {
        Shadows::None => (0, 0.0, 0),
        Shadows::Maps {
            size,
            bias,
            softness,
        } => (size, bias, softness),
    };
    let (samples, max_roughness, mirror_bias, tree, leaves) =
        scene.mirror.as_ref().map_or((0, 0.0, 0.0, 0, 0), |m| {
            (m.samples, m.max_roughness, m.bias, m.tree, m.leaves)
        });
    SCENE
        .pack()
        .u("mode", mode)
        .f("weight", weight)
        .f("empty", empty)
        .u("across", view.across)
        .u("lights", view.lights)
        .u("lists", view.lists)
        .u("entries", view.entries)
        .u("perspective", u32::from(view.perspective))
        .v3("to_eye", view.to_eye)
        .u("shadows", view.shadows)
        .u("size", size)
        .f("bias", bias as f32)
        .u("softness", softness)
        .u("first", first)
        .u("around", scene.around[0])
        .u("environments", scene.around[1])
        .u("samples", samples)
        .f("max_roughness", max_roughness)
        .f("mirror_bias", mirror_bias)
        .u("tree", tree)
        .u("leaves", leaves)
        .u("rays", view.rays)
        .u("taps", taps.len() as u32)
        .array(
            "offsets",
            &taps
                .iter()
                .flatten()
                .map(|v| *v as f32)
                .collect::<Vec<_>>(),
        )
}

/// The materials, view `k`'s lists and the faces' table, as `SCENE` binds
/// them.
fn sources(k: usize, faces: &Buf) -> [Option<Buf>; 3] {
    [
        Some(Buf::Upload(0)),
        Some(Buf::Upload(k + 1)),
        Some(faces.clone()),
    ]
}

/// The shadow maps put into the scratch: drawn, and kept under `key` where
/// there is a cache, or copied from the `held` ones.
fn maps(
    scene: &DeviceScene,
    shadows: Shadows,
    (drawn, faces): (&Buf, &Buf),
    held: Option<Arc<Resident>>,
    key: Option<NodeKey>,
    work: &mut GpuWork,
) -> Result<(), PixlError> {
    let Shadows::Maps { size, .. } = shadows else {
        return Ok(());
    };
    let square = u64::from(size).pow(2);
    let whole = square * scene.maps as u64;
    if u32::try_from(whole).is_err() {
        return Err(PixlError::invalid(
            "shadows.Maps.size",
            format!(
                "{} maps of {size} × {size} texels are more than a GPU word counts",
                scene.maps
            ),
        ));
    }
    if whole == 0 {
        return Ok(());
    }
    work.scratch = whole;
    // A copy reads no view, but takes a view's fields.
    let copy = |how| fields(scene, &scene.views[0], &[[0.5; 2]], how, 1.0, shadows);
    if let Some(held) = held {
        let from = [None, None, Some(Buf::Held(held))];
        let load = over(
            whole as usize,
            &SCENE,
            drawn.clone(),
            from,
            copy(Write::Load),
        )?;
        work.steps.push(load);
        return Ok(());
    }
    for (k, view) in scene.thrown.iter().enumerate() {
        let first = (k as u64 * square) as u32;
        work.steps.push(over(
            square as usize,
            &SCENE,
            drawn.clone(),
            sources(scene.views.len() + k, faces),
            fields(scene, view, &[[0.5; 2]], Write::Map { first }, 1.0, shadows),
        )?);
    }
    if let Some(key) = key {
        let save = Buf::Work(work.buffers.len());
        work.buffers.push(words(whole as usize, 1));
        let from = [None, None, None];
        let out = over(
            whole as usize,
            &SCENE,
            save.clone(),
            from,
            copy(Write::Save),
        )?;
        work.steps.push(out);
        work.steps.push(Step::Keep(save, key));
    }
    Ok(())
}

/// The scene on port 0 made ready for the device, into `work`: its uploads and
/// the steps that put its shadow maps in the scratch. What the caller's cache
/// holds of it is not made again, and what it does not is kept there. Returns
/// the scene and where its faces' table is.
fn readied(
    cx: &GpuCx,
    work: &mut GpuWork,
    camera: &CameraValue,
    (pattern, shadows, reflections, output): (SamplePattern, Shadows, Reflections, Output),
    drawn: &Buf,
) -> Result<(DeviceScene, Buf), PixlError> {
    let size = match shadows {
        Shadows::None => 0,
        Shadows::Maps { size, .. } => size,
    };
    // `kept` carries the key of the scene, the one input that is no parameter:
    // it stands while the meshes, their transforms, materials and lights do,
    // wherever the camera goes.
    let key = |kind: &str, payload: &[u8], device: u64| {
        cx.kept.map(|(cache, scene)| {
            let (scale, span) = (cx.plan.scale, cx.plan.span);
            let under = [(SCENE_PORT, scene)];
            let key = NodeKey::of(
                kind,
                payload,
                &[],
                &under,
                None,
                scale,
                span,
                None,
                device,
                false,
            );
            (cache, key)
        })
    };
    let table_key = key("Scene.faces", &[], cx.session.id);
    let maps_key = key("Scene.maps", &size.to_le_bytes(), cx.session.id);
    let tree_key = key("Scene.tree", &[], 0);
    let resident = |key: Option<(&RenderCache, NodeKey)>| {
        key.and_then(|(cache, key)| cache.state(&key)?.downcast::<Resident>().ok())
    };
    let (table, drawn_maps) = (resident(table_key), resident(maps_key));
    let tree = tree_key.and_then(|(cache, key)| cache.state(&key)?.downcast::<Tree>().ok());
    let held = Held {
        faces: table.is_some(),
        maps: drawn_maps.is_some(),
        tree,
    };
    // The caller's count of threads; `GpuCx` carries no pool.
    let threads = crate::par::Threads::Scoped(cx.threads as u32);
    let mut on = device(
        scene_of(cx)?,
        camera,
        cx.out,
        pattern,
        shadows,
        reflections,
        output,
        &held,
        &threads,
        cx.cancel,
        cx.session.binds_words(),
        cx.plan.limits,
        cx.field,
    )?;
    if held.tree.is_none()
        && let Some(mirror) = &on.mirror
        && let Some((cache, key)) = tree_key
    {
        cache.put_state(key, mirror.of.clone(), mirror.of.bytes());
    }
    work.uploads = uploads(&mut on);
    let faces = match table {
        Some(held) => Buf::Held(held),
        None => {
            let table = Buf::Upload(work.uploads.len());
            // A flattened mesh has a normal that is no number: it is refused
            // only where it is seen, and a kept value is checked all over.
            let sound = on.faces.iter().all(|w| f32::from_bits(*w).is_finite());
            work.uploads.push(upload(std::mem::take(&mut on.faces)));
            if let Some((_, key)) = table_key.filter(|_| sound) {
                work.steps.push(Step::Keep(table.clone(), key));
            }
            table
        }
    };
    let key = maps_key.map(|(_, key)| key);
    maps(&on, shadows, (drawn, &faces), drawn_maps, key, work)?;
    Ok((on, faces))
}

/// A picture's samples uploaded, colour then alpha.
fn picture(p: &ImagePlane) -> Result<Upload, PixlError> {
    let img = &p.image;
    let alpha = match &img.alpha {
        Some(a) => a.cpu()?,
        None => &[],
    };
    Ok(Upload {
        shape: Shape {
            rect: img.rect,
            layout: Layout::Image {
                channels: img.channels,
                alpha: img.alpha.is_some(),
                colour: img.colour,
                basis: Basis {
                    planes: img.planes,
                    ..Basis::WORKING
                },
            },
        },
        words: img
            .rgb
            .cpu()?
            .iter()
            .chain(alpha)
            .map(|v| v.to_bits())
            .collect(),
    })
}

pub(crate) fn scene_render(r: &SceneRender, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let scene = scene_of(cx)?;
    let camera = camera_at(&cx.plan, CAMERA_PORT)?;
    let colour = r.colour;
    let drawn = Buf::Work(0);
    let mut work = GpuWork::of(painted(colour, true));
    let (premultiplied, opacity, line) = match r.placed(scene, &camera)? {
        Some((p, map)) => {
            let source = picture(p)?;
            let (step, layout) = placed(
                &map,
                (Buf::Upload(0), source.shape),
                cx.out,
                p.resampler,
                drawn.clone(),
            )?;
            work.uploads.push(source);
            work.steps.push(Step::Kernel(step));
            work.buffers.push(Shape {
                rect: cx.out,
                layout,
            });
            if let Layout::Image {
                channels,
                alpha,
                basis,
                ..
            } = layout
            {
                work.output = Layout::Image {
                    channels,
                    alpha: alpha || p.opacity != 1.0,
                    colour,
                    basis,
                };
            }
            (false, p.opacity, PLACED.to_string())
        }
        None => {
            work.buffers.push(Shape {
                rect: cx.out,
                layout: work.output,
            });
            let shadows = r.shadows;
            let how = (r.antialiasing, shadows, r.reflections, Output::Colour);
            let (on, faces) = readied(cx, &mut work, &camera, how, &drawn)?;
            let weight = 1.0 / (on.offsets.len() * on.views.len()) as f32;
            for (k, view) in on.views.iter().enumerate() {
                let how = match k {
                    0 => Write::First,
                    _ => Write::Add,
                };
                let fields = fields(&on, view, &on.offsets, how, weight, shadows);
                let one = step(&SCENE, drawn.clone(), sources(k, &faces), fields)?;
                work.steps.push(Step::Kernel(one));
            }
            (true, 1.0, SceneRender::line(scene, on.views.len()))
        }
    };
    let gain = r.exposure_stops.exp2() as f32;
    work.steps
        .push(resolved(drawn, premultiplied, gain, opacity)?);
    work.count = Some(held(colour, line));
    Ok(GpuKernel::Work(work))
}

/// The premultiplied picture `drawn` made straight, times `gain`, its alpha
/// times `opacity`; the brightest value it reaches is counted.
fn resolved(drawn: Buf, premultiplied: bool, gain: f32, opacity: f32) -> Result<Step, PixlError> {
    let fields = SCENE_RESOLVE
        .pack()
        .u("premultiplied", u32::from(premultiplied))
        .f("gain", gain)
        .f("opacity", opacity);
    let sources = [Some(drawn), None, None];
    step(&SCENE_RESOLVE, Buf::Output, sources, fields).map(Step::Kernel)
}

/// That count held to `colour`'s headroom, then the report's `line`.
fn held(colour: ColourState, line: String) -> Count {
    Count {
        len: 1,
        line: Box::new(move |w: &[u32]| {
            hold_peak(f32::from_bits(w.first().copied().unwrap_or(0)), &colour)?;
            Ok(line)
        }),
    }
}

pub(crate) fn deep_flatten(d: &DeepFlatten, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let Some(Value::Deep(deep)) = cx.plan.value(0) else {
        return Err(PixlError::invariant(cx.field, "no deep input"));
    };
    let under = cx.input(1);
    if let Some((_, s)) = under
        && s.layout.channels() != 3
    {
        return Err(PixlError::invalid(
            "inputs",
            "the picture under a deep one has three channels",
        ));
    }
    let mut blends: Vec<u32> = Vec::new();
    for b in &deep.blends {
        let fields = match blend_words(b, &d.colour)? {
            Ok(words) => words,
            Err(why) => return Ok(GpuKernel::none(why)),
        };
        blends.extend(fields);
    }
    let each = deep.per_pixel();
    let mut starts = vec![0u32];
    let mut fragments: Vec<u32> = Vec::new();
    let mut count = 0u32;
    for y in cx.out.y..cx.out.bottom() {
        cx.cancel.check(cx.field)?;
        for x in cx.out.x..cx.out.right() {
            for s in 0..each {
                let seen = deep.seen(each, (x, y), s);
                for f in seen {
                    fragments.extend([f.rgb[0], f.rgb[1], f.rgb[2], f.alpha].map(f32::to_bits));
                    fragments.push(u32::from(f.blend));
                }
                // At most 2^28 in all (`deep::MAX_FRAGMENTS`).
                count += seen.len() as u32;
                starts.push(count);
            }
        }
    }
    let mut list = starts;
    list.append(&mut fragments);
    if u32::try_from(list.len()).is_err() {
        return Ok(GpuKernel::none(
            "the deep picture holds more than a GPU word counts",
        ));
    }
    let drawn = Buf::Work(0);
    let layout = painted(d.colour, true);
    let sources = [
        Some(Buf::Upload(0)),
        under.map(|(k, _)| Buf::Input(k)),
        None,
    ];
    let fields = DEEP_FLATTEN
        .pack()
        .u("each", each as u32)
        .bits("blends", &blends);
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(list),
        buffers: vec![Shape {
            rect: cx.out,
            layout,
        }],
        steps: vec![
            Step::Kernel(step(&DEEP_FLATTEN, drawn.clone(), sources, fields)?),
            resolved(drawn, true, 1.0, 1.0)?,
        ],
        count: Some(held(d.colour, DeepFlatten::line(each))),
        ..GpuWork::of(layout)
    }))
}

pub(crate) fn scene_depth(d: &SceneDepth, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let camera = camera_at(&cx.plan, CAMERA_PORT)?;
    let how = Write::Depth {
        empty: d.empty_depth,
    };
    let output = Output::Depth {
        empty: d.empty_depth,
    };
    let mut work = GpuWork::of(Layout::Plane {
        role: PlaneRole::Depth,
    });
    let seen = (
        SamplePattern::Centre,
        Shadows::None,
        Reflections::None,
        output,
    );
    let (on, faces) = readied(cx, &mut work, &camera, seen, &Buf::Output)?;
    // A depth is seen from one lens point, at one sample.
    for (k, view) in on.views.iter().enumerate() {
        let fields = fields(&on, view, &on.offsets, how, 1.0, Shadows::None);
        let one = step(&SCENE, Buf::Output, sources(k, &faces), fields)?;
        work.steps.push(Step::Kernel(one));
    }
    Ok(GpuKernel::Work(work))
}
