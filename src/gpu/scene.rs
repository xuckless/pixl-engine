//! `SceneRender` and `SceneDepth` (`nodes::scene::raster`), and
//! `DeepFlatten`, which ends as they do. A scene: the view's
//! triangles clipped, culled and binned by the CPU's own code, then one
//! dispatch a shadow map, into the scratch, and one a coverage sample.

use super::kernels::{
    Basis, Buf, Count, GpuCx, GpuKernel, GpuWork, Layout, Shape, Step, Upload, blend_words, over,
    painted, placed, step, table, words,
};
use super::spec::{DEEP_FLATTEN, Pack, SCENE, SCENE_RESOLVE};
use crate::error::PixlError;
use crate::graph::nodes::deep::deep_flatten::DeepFlatten;
use crate::graph::nodes::scene::camera_at;
use crate::graph::nodes::scene::raster::{DeviceScene, DeviceView, Output, SamplePattern, device};
use crate::graph::nodes::scene::reflections::Reflections;
use crate::graph::nodes::scene::scene_depth::SceneDepth;
use crate::graph::nodes::scene::scene_render::{PLACED, SceneRender, hold_peak};
use crate::graph::nodes::scene::shadow::Shadows;
use crate::graph::value::{ImagePlane, SceneValue};
use crate::graph::{ColourState, PlaneRole, Value};

const SCENE_PORT: usize = 0;
const CAMERA_PORT: usize = 1;

fn scene_of<'a>(cx: &GpuCx<'a>) -> Result<&'a SceneValue, PixlError> {
    match cx.plan.value(SCENE_PORT) {
        Some(Value::Scene(s)) => Ok(s),
        _ => Err(PixlError::invariant(cx.field, "no scene")),
    }
}

/// What a sample's dispatch does with its colour.
#[derive(Clone, Copy)]
enum Write {
    /// Added to the samples before it.
    Add,
    /// Its depth instead, or this where there is none.
    Depth { empty: f32 },
    /// The first sample's.
    First,
    /// Its depth, kept in the scratch from this word.
    Map { first: u32 },
}

/// The materials and each view's lists uploaded; view `k`'s are upload
/// `k + 1`, the shadow maps' after them.
fn uploads(scene: &mut DeviceScene) -> Vec<Upload> {
    let views = scene.views.iter_mut().chain(&mut scene.thrown);
    let views = views.map(|v| std::mem::take(&mut v.words));
    std::iter::once(std::mem::take(&mut scene.materials))
        .chain(views)
        // A scene of no material still binds a word.
        .map(|w| if w.is_empty() { vec![0] } else { w })
        .map(|w| Upload {
            shape: words(w.len(), 1),
            words: w,
        })
        .collect()
}

/// `SCENE`'s words for view `view` of `scene`.
fn fields(
    scene: &DeviceScene,
    view: &DeviceView,
    offset: [f64; 2],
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
        .v2("offset", offset.map(|v| v as f32))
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
}

/// The materials and view `k`'s lists, as `SCENE` binds them.
fn sources(k: usize) -> [Option<Buf>; 3] {
    [Some(Buf::Upload(0)), Some(Buf::Upload(k + 1)), None]
}

/// The shadow maps drawn into the scratch, and the words they take.
fn maps(scene: &DeviceScene, shadows: Shadows, drawn: &Buf) -> Result<(Vec<Step>, u64), PixlError> {
    let Shadows::Maps { size, .. } = shadows else {
        return Ok((Vec::new(), 0));
    };
    let square = u64::from(size).pow(2);
    let whole = square * scene.thrown.len() as u64;
    if u32::try_from(whole).is_err() {
        return Err(PixlError::invalid(
            "shadows.Maps.size",
            format!(
                "{} maps of {size} × {size} texels are more than a GPU word counts",
                scene.thrown.len()
            ),
        ));
    }
    let steps = scene
        .thrown
        .iter()
        .enumerate()
        .map(|(k, view)| {
            let first = (k as u64 * square) as u32;
            over(
                square as usize,
                &SCENE,
                drawn.clone(),
                sources(scene.views.len() + k),
                fields(scene, view, [0.5; 2], Write::Map { first }, 1.0, shadows),
            )
        })
        .collect::<Result<_, _>>()?;
    Ok((steps, whole))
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
            let (pattern, shadows) = (r.antialiasing, r.shadows);
            let mut on = device(
                scene,
                &camera,
                cx.out,
                pattern,
                shadows,
                r.reflections,
                Output::Colour,
                cx.plan.limits,
                cx.field,
            )?;
            work.uploads = uploads(&mut on);
            (work.steps, work.scratch) = maps(&on, shadows, &drawn)?;
            let weight = 1.0 / (on.offsets.len() * on.views.len()) as f32;
            for (k, view) in on.views.iter().enumerate() {
                for (s, offset) in on.offsets.iter().enumerate() {
                    let how = match (k, s) {
                        (0, 0) => Write::First,
                        _ => Write::Add,
                    };
                    let fields = fields(&on, view, *offset, how, weight, shadows);
                    let one = step(&SCENE, drawn.clone(), sources(k), fields)?;
                    work.steps.push(Step::Kernel(one));
                }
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
    let mut on = device(
        scene_of(cx)?,
        &camera,
        cx.out,
        SamplePattern::Centre,
        Shadows::None,
        Reflections::None,
        output,
        cx.plan.limits,
        cx.field,
    )?;
    let mut work = GpuWork::of(Layout::Plane {
        role: PlaneRole::Depth,
    });
    work.uploads = uploads(&mut on);
    for (k, view) in on.views.iter().enumerate() {
        for offset in &on.offsets {
            let fields = fields(&on, view, *offset, how, 1.0, Shadows::None);
            let one = step(&SCENE, Buf::Output, sources(k), fields)?;
            work.steps.push(Step::Kernel(one));
        }
    }
    Ok(GpuKernel::Work(work))
}
