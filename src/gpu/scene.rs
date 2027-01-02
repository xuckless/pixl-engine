//! `SceneRender` and `SceneDepth` (`nodes::scene::raster`), and
//! `DeepFlatten`, which ends as they do. A scene: the view's
//! triangles clipped, culled and binned by the CPU's own code, then one
//! dispatch a shadow map, into the scratch, and one a lens point. The
//! faces' table, the card's meshes, the materials, the shadow maps and the
//! reflections' tree hold no camera, and each is kept in the caller's cache by
//! what it is made from alone (`raster::SceneKeys`).

use std::sync::Arc;

use super::exec::Resident;
use super::kernels::Edges;
use super::kernels::{
    Basis, Buf, Count, DrawStep, GpuCx, GpuKernel, GpuWork, Layout, SceneGround, Shape, Step,
    Upload, Words, blend_words, over, painted, placed, step, table, words,
};
use super::spec::{
    DEEP_FLATTEN, Pack, SCENE, SCENE_CLEAR, SCENE_EXPAND, SCENE_FILL, SCENE_MIPS, SCENE_POINTS,
    SCENE_RECORDS, SCENE_RESOLVE, SCENE_TEXELS,
};
use crate::error::PixlError;
use crate::graph::cache::NodeKey;
use crate::graph::nodes::deep::deep_flatten::DeepFlatten;
use crate::graph::nodes::scene::camera_at;
use crate::graph::nodes::scene::environment::RECORD;
use crate::graph::nodes::scene::raster::{
    CARD_WORDS, DeviceCard, DeviceMaterials, DeviceScene, DeviceView, Held, Output, POINT_WORDS,
    SamplePattern, TILE, Tree, VERTEX_WORDS, device,
};
use crate::graph::nodes::scene::reflections::Reflections;
use crate::graph::nodes::scene::scene_depth::SceneDepth;
use crate::graph::nodes::scene::scene_render::{PLACED, SceneRender, hold_peak};
use crate::graph::nodes::scene::shadow::Shadows;
use crate::graph::value::{CameraValue, ImagePlane, SceneValue};
use crate::graph::{ColourState, FastPath, ImageValue, Pixels, PlaneRole, Value};

const SCENE_PORT: usize = 0;
const CAMERA_PORT: usize = 1;

/// The most samples one dispatch takes where the card draws, and so the planes
/// of numbers the scratch holds: the kernel takes its samples four at a time.
const CARD_TAPS: usize = 4;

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
}

/// What a colour's last dispatch does with what its samples summed to.
#[derive(Clone, Copy)]
enum Finish {
    /// Kept for the dispatch after it.
    Kept,
    /// Made straight, times this.
    Straight(f32),
    /// That, laid on the colour under it.
    Laid(f32, SceneGround),
}

/// `FastPath::ShadeOnce` and `MipTextures` as this render takes them.
#[derive(Clone, Copy)]
struct Taken {
    once: bool,
    mips: bool,
}

/// A list of words uploaded; an empty one (a scene of no material) still binds
/// a word.
fn upload(list: Vec<u32>) -> Upload {
    let list = if list.is_empty() { vec![0] } else { list };
    Upload {
        shape: words(list.len(), 1),
        words: Words::Made(list),
    }
}

/// `view`'s buffer into `work`: the host's words written where they lie, and
/// its boxes and entries made between them on the device; room for the card's
/// records of `carded` triangles after them.
fn lay_view(work: &mut GpuWork, view: &mut DeviceView, carded: u32) -> Result<Buf, PixlError> {
    let made = std::mem::take(&mut view.made);
    let starts = std::mem::take(&mut view.starts);
    let listed = std::mem::take(&mut view.listed);
    let [at_starts, at_listed] = [made.len(), made.len() + starts.len()];
    let to = Buf::Work(work.buffers.len());
    let records = view
        .card
        .as_ref()
        .map_or(0, |_| carded as usize * CARD_WORDS);
    work.buffers.push(words(view.len + records, 1));
    let entries = listed.len();
    let tiles = starts.len() / 2;
    let tail = std::mem::take(&mut view.tail);
    let past = (view.len - tail.len()) as u64;
    work.steps.extend([
        Step::Write(to.clone(), 0, std::mem::take(&mut view.head)),
        Step::Write(to.clone(), past, tail),
    ]);
    // A view that lists nothing (the card draws it whole) has no box or entry
    // to make.
    if listed.is_empty() {
        return Ok(to);
    }
    let from = Buf::Work(work.buffers.len());
    work.buffers.push(words(at_listed + listed.len(), 1));
    work.steps.extend([
        Step::Write(from.clone(), 0, made),
        Step::Write(from.clone(), at_starts as u64, starts),
        Step::Write(from.clone(), at_listed as u64, listed),
    ]);
    // The device binds the buffer, so its words fit a u32.
    let fields = SCENE_EXPAND
        .pack()
        .u("tiles", tiles as u32)
        .u("across", view.across)
        .u("starts", at_starts as u32)
        .u("listed", at_listed as u32)
        .u("boxes", view.boxes)
        .u("entries", view.entries);
    let sources = [Some(from), None, None];
    work.steps
        .push(over(entries, &SCENE_EXPAND, to.clone(), sources, fields)?);
    Ok(to)
}

/// Where the card's numbers lie in the scratch: from word `first`, a plane a
/// sample of as many rows as the picture, `stride` words each.
#[derive(Clone, Copy)]
struct Planes {
    first: u32,
    stride: u32,
}

/// `SCENE`'s words for view `view` of `scene`; `card` says where its numbers
/// lie, where the card draws part of it.
#[expect(clippy::too_many_arguments)]
fn fields(
    scene: &DeviceScene,
    view: &DeviceView,
    taps: &[[f64; 2]],
    how: Write,
    weight: f32,
    shadows: Shadows,
    card: Option<Planes>,
    (finish, fast): (Finish, Option<Taken>),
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
    let (count, records, planes) = match (card, &scene.meshes) {
        // A view's records follow its words, which fit a u32.
        (Some(planes), Some(meshes)) => (meshes.triangles, view.len as u32, planes),
        (Some(_), None) | (None, _) => {
            let none = Planes {
                first: 0,
                stride: 0,
            };
            (0, 0, none)
        }
    };
    let (finish, gain, under, cover) = match finish {
        Finish::Kept => (0, 1.0, [0.0; 3], 0.0),
        Finish::Straight(gain) => (1, gain, [0.0; 3], 0.0),
        Finish::Laid(gain, on) => (2, gain, on.under, on.opacity),
    };
    SCENE
        .pack()
        .u("mode", mode)
        .f("weight", weight)
        .f("empty", empty)
        .u("across", view.across)
        .u("left", view.tiles[0])
        .u("top", view.tiles[1])
        .u("span", view.tiles[2] - view.tiles[0])
        .u("lights", view.lights)
        .u("lists", view.lists)
        .u("boxes", view.boxes)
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
        .u("wide", u32::from(scene.wide))
        .u("textured", u32::from(scene.textured))
        .u("effects", u32::from(scene.effects))
        .u("blended", u32::from(scene.blended))
        .u("card", count)
        .u("records", records)
        .u("ids", planes.first)
        .u("stride", planes.stride)
        .u("finish", finish)
        .f("gain", gain)
        .v3("under", under)
        .f("cover", cover)
        .u(
            "fast",
            fast.map_or(0, |t| u32::from(t.once) | u32::from(t.mips) << 1),
        )
        .array(
            "offsets",
            &taps.iter().flatten().map(|v| *v as f32).collect::<Vec<_>>(),
        )
}

/// The threads that draw `view`: every pixel of its tiles.
fn threads(view: &DeviceView) -> usize {
    let [left, top, right, bottom] = view.tiles;
    ((right - left) * (bottom - top) * TILE * TILE) as usize
}

/// The materials, a view's buffer and the faces' table, as `SCENE` binds
/// them.
fn sources(view: &Buf, [materials, faces]: &[Buf; 2]) -> [Option<Buf>; 3] {
    [
        Some(materials.clone()),
        Some(view.clone()),
        Some(faces.clone()),
    ]
}

/// The shadow maps put into the scratch: drawn, and kept under `key` where
/// there is a cache, or copied from the `held` ones, both copies the
/// encoder's: the kernel reads its maps in the scratch, beside the card's
/// planes, and its three sources are taken. Where the card draws part
/// of a map (`meshes`, and the `points` its passes project into), its numbers
/// lie past the maps, one plane for each map in turn; returns that plane's
/// words, 0 where no map has one.
fn maps(
    scene: &DeviceScene,
    shadows: Shadows,
    (drawn, thrown, tables): (&Buf, &[Buf], &[Buf; 2]),
    (meshes, points): (Option<&Buf>, Option<&Buf>),
    held: Option<Arc<Resident>>,
    key: Option<NodeKey>,
    work: &mut GpuWork,
) -> Result<u64, PixlError> {
    let Shadows::Maps { size, .. } = shadows else {
        return Ok(0);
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
        return Ok(0);
    }
    work.scratch = whole;
    if let Some(held) = held {
        // First of all the node's steps, so the copy splits no compute pass.
        work.steps.insert(0, Step::Load(held, whole));
        return Ok(0);
    }
    // `raster::device` has the card draw only where these words fit.
    let stride = size.next_multiple_of(64);
    let planes = Planes {
        first: whole as u32,
        stride,
    };
    let mut plane = 0;
    for (k, (view, buf)) in scene.thrown.iter().zip(thrown).enumerate() {
        let first = (k as u64 * square) as u32;
        let card = match (&view.card, meshes, points) {
            (Some(card), Some(meshes), Some(points)) => {
                projected(work, scene, view, card, [meshes, buf, points])?;
                Some(card)
            }
            _ => None,
        };
        if let (Some(card), Some(mesh)) = (card, &scene.meshes) {
            plane = u64::from(stride) * u64::from(size);
            work.steps.push(Step::Draw(DrawStep {
                view: buf.clone(),
                // The texel's centre: no shift.
                words: pass_words(view, card, [0.5; 2], [size; 2]),
                samples: 1,
                size: [size; 2],
                // A map is the exact path's whatever the camera's view takes.
                edges: Edges::Tested,
                vertices: mesh.triangles.saturating_mul(3),
                at: u64::from(planes.first),
                stride,
            }));
        }
        // What no caster reaches is filled; the kernel takes the rest.
        let [left, top, right, bottom] = view.tiles.map(|t| (t * TILE).min(size));
        let outside = square - u64::from(right - left) * u64::from(bottom - top);
        if outside > 0 {
            let fields = SCENE_FILL
                .pack()
                .u("first", first)
                .u("size", size)
                .u("x0", left)
                .u("y0", top)
                .u("x1", right)
                .u("y1", bottom)
                .f("empty", f32::MAX);
            // A map's texels fit a GPU word's count.
            let n = outside as usize;
            let none = [None, None, None];
            work.steps
                .push(over(n, &SCENE_FILL, drawn.clone(), none, fields)?);
        }
        let n = threads(view);
        if n > 0 {
            let how = Write::Map { first };
            let planes = card.map(|_| planes);
            let end = (Finish::Kept, None);
            let taps = &[[0.5; 2]];
            let fields = fields(scene, view, taps, how, 1.0, shadows, planes, end);
            work.steps.push(over(
                n,
                &SCENE,
                drawn.clone(),
                sources(buf, tables),
                fields,
            )?);
        }
    }
    if let Some(key) = key {
        let save = Buf::Work(work.buffers.len());
        work.buffers.push(words(whole as usize, 1));
        work.steps.push(Step::Save(save.clone(), whole));
        work.steps.push(Step::Keep(save, key));
    }
    Ok(plane)
}

/// `image` where it lies on this session's device; none where its samples are
/// the host's. Another session's are refused, as on the CPU.
fn lying(cx: &GpuCx, image: &Arc<ImageValue>) -> Result<Option<Arc<Resident>>, PixlError> {
    match &image.rgb {
        Pixels::Cpu(_) => Ok(None),
        Pixels::Gpu(_) => Resident::of_value(&Value::Image(image.clone()))
            .filter(|r| Arc::ptr_eq(&r.buffer.session, cx.session))
            .map(|r| Some(Arc::new(r)))
            .ok_or_else(|| {
                PixlError::unsupported(
                    "graph",
                    "a picture on another GPU session reached a scene; read it back (GpuPixels::read_back)",
                )
            }),
    }
}

/// The materials' buffer made: the host's words written, the device's pictures
/// copied after them, and the reflections' `tree` at its end.
fn laid(
    cx: &GpuCx,
    work: &mut GpuWork,
    made: DeviceMaterials,
    tree: Vec<u32>,
) -> Result<Buf, PixlError> {
    let to = Buf::Work(work.buffers.len());
    work.buffers.push(words(made.len + tree.len(), 1));
    work.steps.push(Step::Write(to.clone(), 0, made.words));
    if !tree.is_empty() {
        let at = made.len as u64;
        work.steps.push(Step::Write(to.clone(), at, tree));
    }
    for copy in made.copies {
        let Some(from) = lying(cx, &copy.image)? else {
            return Err(PixlError::invariant(
                cx.field,
                "a copy of no device picture",
            ));
        };
        let fields = SCENE_TEXELS
            .pack()
            .u("at", copy.at)
            .u("data", u32::from(copy.data));
        let sources = [Some(Buf::Held(from)), None, None];
        let pixels = copy.image.rect.pixels();
        work.steps.push(over(
            pixels,
            &SCENE_TEXELS,
            to.clone(),
            sources.clone(),
            fields,
        )?);
        if copy.blocks > 0 {
            let texels = pixels as u32 * (u32::from(copy.image.channels) + 1);
            let fields = SCENE_CLEAR.pack().u("at", copy.at + texels);
            work.steps.push(over(
                copy.blocks,
                &SCENE_CLEAR,
                to.clone(),
                sources,
                fields,
            )?);
        }
    }
    for level in made.levels {
        let fields = SCENE_MIPS
            .pack()
            .u("from", level.from)
            .u("to", level.to)
            .u("width", level.width)
            .u("height", level.height)
            .u("stride", level.stride);
        let texels = (level.width / 2).max(1) as usize * (level.height / 2).max(1) as usize;
        let sources = [None, None, None];
        work.steps
            .push(over(texels, &SCENE_MIPS, to.clone(), sources, fields)?);
    }
    Ok(to)
}

/// The maps' key a node last asked for, and whether it differed from the one
/// before it.
struct Asked {
    key: NodeKey,
    new: bool,
}

/// The scene made ready for the device ([`readied`]).
struct Readied {
    scene: DeviceScene,
    /// Its materials and its faces' table.
    tables: [Buf; 2],
    /// Each view's buffer.
    views: Vec<Buf>,
    /// The card's meshes and the buffer its passes project them into, where a
    /// view or a shadow map has it draw.
    card: Option<[Buf; 2]>,
    /// The scratch words past the maps that the maps' card passes take.
    map_plane: u64,
}

/// The scene on port 0 made ready for the device, into `work`: its uploads and
/// the steps that make its materials and its views' buffers and put its shadow
/// maps in the scratch. What the caller's cache holds of it is not made again,
/// and what it does not is kept there.
fn readied(
    cx: &GpuCx,
    work: &mut GpuWork,
    camera: &CameraValue,
    (pattern, shadows, reflections, output): (SamplePattern, Shadows, Reflections, Output),
    mips: bool,
    drawn: &Buf,
) -> Result<Readied, PixlError> {
    // Each table is kept by what it is made from, so a scene that moved a mesh
    // or changed a colour keeps the tables that read neither; no camera is in
    // any.
    let cache = cx.kept.map(|k| k.0);
    let resident = |key: NodeKey| cache?.state(&key)?.downcast::<Resident>().ok();
    // The materials', the faces', the maps' and the meshes'.
    let mut found: [Option<Arc<Resident>>; 4] = Default::default();
    let mut had_tree = false;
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
        mips,
        cx.kept.map(|(c, scene)| (c, scene, cx.session.id)),
        |keys| {
            let mut tree = None;
            if let Some(keys) = keys {
                found = [
                    keys.materials.and_then(resident),
                    resident(keys.faces),
                    resident(keys.maps),
                    resident(keys.meshes),
                ];
                tree = cache.and_then(|c| c.state(&keys.tree)?.downcast::<Tree>().ok());
            }
            had_tree = tree.is_some();
            let [materials, faces, maps, meshes] = &found;
            Held {
                materials: materials.as_ref().map(|r| r.shape.rect.width as usize),
                faces: faces.is_some(),
                maps: maps.is_some(),
                meshes: meshes.is_some(),
                tree,
            }
        },
        &threads,
        cx.cancel,
        (cx.session.binds_words(), cx.session.target_side()),
        cx.plan.limits,
        cx.field,
    )?;
    let [stood, table, drawn_maps, meshes] = found;
    let keys = on.keys;
    if !had_tree
        && let Some(mirror) = &on.mirror
        && let Some((cache, keys)) = cache.zip(keys)
    {
        cache.put_state(keys.tree, mirror.of.clone(), mirror.of.bytes());
    }
    let carded = on.meshes.as_ref().map_or(0, |m| m.triangles);
    let mut bufs = on
        .views
        .iter_mut()
        .chain(&mut on.thrown)
        .map(|v| lay_view(work, v, carded))
        .collect::<Result<Vec<_>, _>>()?;
    let materials = match (stood, on.materials.take()) {
        (Some(held), _) => Buf::Held(held),
        (None, Some(made)) => {
            // A record that is no number is refused only where it is seen.
            let records = on.around[0] as usize + on.around[1] as usize * RECORD;
            let sound = made.words.iter().take(records);
            let sound = sound.copied().all(|w| f32::from_bits(w).is_finite());
            let tree = on.mirror.as_mut().map(|m| std::mem::take(&mut m.words));
            let to = laid(cx, work, made, tree.unwrap_or_default())?;
            if let Some(key) = keys.and_then(|k| k.materials).filter(|_| sound) {
                work.steps.push(Step::Keep(to.clone(), key));
            }
            to
        }
        (None, None) => return Err(PixlError::invariant(cx.field, "no materials")),
    };
    let faces = match table {
        Some(held) => Buf::Held(held),
        None => {
            let table = Buf::Upload(work.uploads.len());
            // A flattened mesh has a normal that is no number: it is refused
            // only where it is seen, and a kept value is checked all over.
            work.uploads.push(upload(std::mem::take(&mut on.faces)));
            if let Some(key) = keys.map(|k| k.faces).filter(|_| on.sound) {
                work.steps.push(Step::Keep(table.clone(), key));
            }
            table
        }
    };
    let meshes = match (on.meshes.as_mut(), meshes) {
        (None, _) => None,
        (Some(_), Some(held)) => Some(Buf::Held(held)),
        (Some(made), None) => {
            let buf = Buf::Upload(work.uploads.len());
            // Its vertices' words are positions, which may be no number.
            let positions = made.vertices as usize * VERTEX_WORDS;
            let mut held = made.words.iter().take(positions);
            let sound = held.all(|w| f32::from_bits(*w).is_finite());
            work.uploads.push(upload(std::mem::take(&mut made.words)));
            if let Some(key) = keys.map(|k| k.meshes).filter(|_| sound) {
                work.steps.push(Step::Keep(buf.clone(), key));
            }
            Some(buf)
        }
    };
    let card = meshes.zip(on.meshes.as_ref()).map(|(meshes, made)| {
        let points = Buf::Work(work.buffers.len());
        work.buffers
            .push(words(made.vertices as usize * POINT_WORDS, 1));
        [meshes, points]
    });
    // A map that is new in this render, as the one before was in the last, is
    // being dragged: copying it out would be for nobody. It is kept the second
    // time in a row it is asked for, so a scene that comes to rest draws it
    // once more.
    let mapped = keys.zip(cache);
    let mapped = mapped.filter(|_| matches!(shadows, Shadows::Maps { .. }));
    let key = mapped.and_then(|(keys, cache)| {
        let slot = NodeKey::part("Scene.maps.asked", &cx.uid, cx.session.id);
        let last = cache.state(&slot).and_then(|s| s.downcast::<Asked>().ok());
        let new = last.as_ref().is_none_or(|l| l.key != keys.maps);
        let dragged = new && last.is_some_and(|l| l.new);
        let asked = Asked {
            key: keys.maps,
            new,
        };
        cache.put_state(slot, Arc::new(asked), std::mem::size_of::<Asked>());
        (!dragged).then_some(keys.maps)
    });
    let tables = [materials, faces];
    let thrown = bufs.split_off(on.views.len());
    let map_plane = maps(
        &on,
        shadows,
        (drawn, &thrown, &tables),
        (card.as_ref().map(|c| &c[0]), card.as_ref().map(|c| &c[1])),
        drawn_maps,
        key,
        work,
    )?;
    Ok(Readied {
        scene: on,
        tables,
        views: bufs,
        card,
        map_plane,
    })
}

/// The card's passes over view `view`, before its dispatches: its meshes
/// projected into `points`, and the records written after the view's words.
fn projected(
    work: &mut GpuWork,
    scene: &DeviceScene,
    view: &DeviceView,
    card: &DeviceCard,
    [meshes, buf, points]: [&Buf; 3],
) -> Result<(), PixlError> {
    let Some(mesh) = &scene.meshes else {
        return Ok(());
    };
    let table = Buf::Work(work.buffers.len());
    work.buffers.push(words(card.table.len(), 1));
    work.steps
        .push(Step::Write(table.clone(), 0, card.table.clone()));
    let pair = |v: f64| [v as f32, (v - f64::from(v as f32)) as f32];
    let perspective = u32::from(view.perspective);
    let fields = SCENE_POINTS
        .pack()
        .u("perspective", perspective)
        .v2("x", pair(card.centre[0]))
        .v2("y", pair(card.centre[1]))
        .v2("k", pair(card.k));
    let from = [Some(meshes.clone()), Some(table.clone()), None];
    let n = mesh.vertices as usize;
    work.steps
        .push(over(n, &SCENE_POINTS, points.clone(), from, fields)?);
    let fields = SCENE_RECORDS
        .pack()
        // The meshes fit a buffer the device binds, and so a u32.
        .u("indices", mesh.vertices * VERTEX_WORDS as u32)
        .u("records", view.len as u32)
        .u("perspective", perspective);
    let from = [Some(meshes.clone()), Some(table), Some(points.clone())];
    let n = mesh.triangles as usize;
    work.steps
        .push(over(n, &SCENE_RECORDS, buf.clone(), from, fields)?);
    Ok(())
}

/// The words of a card pass (`ops/scene_card.wgsl`'s `p`) over `view`, the
/// sample `at` in its pixel, into targets of `size`.
fn pass_words(view: &DeviceView, card: &DeviceCard, at: [f64; 2], size: [u32; 2]) -> Vec<u32> {
    vec![
        // A view's records follow its words, which fit a u32.
        view.len as u32,
        (at[0] as f32).to_bits(),
        (at[1] as f32).to_bits(),
        (size[0] as f32).to_bits(),
        (size[1] as f32).to_bits(),
        card.z[0].to_bits(),
        card.z[1].to_bits(),
        0,
        card.near.to_bits(),
    ]
}

/// A placed picture as a kernel reads it: where it lies on the device, or
/// uploaded, colour then alpha.
fn picture(cx: &GpuCx, work: &mut GpuWork, p: &ImagePlane) -> Result<(Buf, Shape), PixlError> {
    let img = &p.image;
    if let Some(held) = lying(cx, img)? {
        let shape = held.shape;
        return Ok((Buf::Held(held), shape));
    }
    let shape = Shape {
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
    };
    let at = work.uploads.len();
    work.uploads.push(Upload {
        shape,
        words: Words::Image(img.clone()),
    });
    Ok((Buf::Upload(at), shape))
}

/// Whether `r` draws `cx`'s scene rather than placing its one picture
/// (`SceneRender::placed`): only a drawn one lays itself on a ground.
pub(crate) fn drawn_here(r: &SceneRender, cx: &GpuCx) -> Result<bool, PixlError> {
    let camera = camera_at(&cx.plan, CAMERA_PORT)?;
    Ok(r.placed(scene_of(cx)?, &camera)?.is_none())
}

pub(crate) fn scene_render(r: &SceneRender, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let scene = scene_of(cx)?;
    let camera = camera_at(&cx.plan, CAMERA_PORT)?;
    let colour = r.colour;
    let mut work = GpuWork::of(painted(colour, true));
    let gain = r.exposure_stops.exp2() as f32;
    let line = match r.placed(scene, &camera)? {
        Some((p, map)) => {
            let drawn = Buf::Work(0);
            let source = picture(cx, &mut work, p)?;
            let (step, layout) = placed(&map, source, cx.out, p.resampler, drawn.clone())?;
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
                    // Placing keeps the planes, not the file's primaries.
                    basis: Basis {
                        planes: basis.planes,
                        ..Basis::WORKING
                    },
                };
            }
            work.steps.push(resolved(drawn, false, gain, p.opacity)?);
            PLACED.to_string()
        }
        None => {
            // The samples are added in the output itself: nothing else holds
            // them, and the last dispatch resolves them where they lie.
            let drawn = Buf::Output;
            if let Some(on) = cx.lay {
                work.output = painted(on.colour, true);
            }
            let finish = match cx.lay {
                Some(on) => Finish::Laid(gain, on),
                None => Finish::Straight(gain),
            };
            let shadows = r.shadows;
            let how = (r.antialiasing, shadows, r.reflections, Output::Colour);
            let mips = cx.fast.contains(&FastPath::MipTextures);
            let Readied {
                scene: on,
                tables,
                views: bufs,
                card: held_card,
                map_plane,
            } = readied(cx, &mut work, &camera, how, mips, &drawn)?;
            // One sample is shaded once already.
            let taken = Taken {
                once: cx.fast.contains(&FastPath::ShadeOnce) && on.offsets.len() > 1,
                mips: mips && on.textured,
            };
            let weight = 1.0 / (on.offsets.len() * on.views.len()) as f32;
            let size = [cx.out.width, cx.out.height];
            let stride = size[0].next_multiple_of(64);
            // The numbers lie in the scratch after the shadow maps, over what
            // the maps' passes used there.
            let plane = u64::from(stride) * u64::from(size[1]);
            let planes = Planes {
                first: u32::try_from(work.scratch).map_err(|_| {
                    PixlError::invalid("shadows.Maps.size", "the maps fill a GPU word's count")
                })?,
                stride,
            };
            let camera_planes = match on.views.iter().any(|v| v.card.is_some()) {
                true => plane * on.offsets.len().min(CARD_TAPS) as u64,
                false => 0,
            };
            work.scratch += camera_planes.max(map_plane);
            let edges = match cx.fast.contains(&FastPath::HardwareEdges) {
                true => Edges::Hardware,
                false => Edges::Tested,
            };
            // `RotatedGrid4`'s places are the standard positions of four
            // samples. The tested edges take any four in one pass; the
            // hardware's only there, so one pass finds what four passes would.
            let standard = SamplePattern::RotatedGrid4.offsets();
            let at_once = taken.once
                && edges == Edges::Hardware
                && r.antialiasing == SamplePattern::RotatedGrid4;
            let mut how = Write::First;
            for (k, (view, buf)) in on.views.iter().zip(&bufs).enumerate() {
                let card = match (&view.card, &held_card) {
                    (Some(card), Some([meshes, points])) => {
                        projected(&mut work, &on, view, card, [meshes, buf, points])?;
                        Some(card)
                    }
                    _ => None,
                };
                let batch = card.map_or(on.offsets.len(), |_| CARD_TAPS);
                let mut batches = on.offsets.chunks(batch).peekable();
                while let Some(taps) = batches.next() {
                    let last = k + 1 == on.views.len() && batches.peek().is_none();
                    let together = match edges {
                        Edges::Tested => taps.len() == CARD_TAPS && cx.session.takes_four(),
                        Edges::Hardware => at_once,
                    };
                    // One pass, its shift none, for all four; or a pass each.
                    let passes: &[[f64; 2]] = match together {
                        true => &[[0.5; 2]],
                        false => taps,
                    };
                    for (s, o) in passes.iter().enumerate() {
                        let (Some(card), Some(mesh)) = (card, &on.meshes) else {
                            break;
                        };
                        let mut pass = pass_words(view, card, *o, size);
                        if together {
                            // Every plane's words lie in the scratch, which a
                            // u32 counts.
                            let whole = plane as u32;
                            // How far a sample lies from where the hardware
                            // asks about it, and where it lies.
                            let apart = taps
                                .iter()
                                .zip(&standard)
                                .map(|(o, h)| (o[0] - h[0]).hypot(o[1] - h[1]))
                                .fold(0.0, f64::max);
                            pass.extend([planes.first, stride, whole, (apart as f32).to_bits()]);
                            pass.extend(taps.iter().flatten().map(|&v| (v as f32).to_bits()));
                        }
                        work.steps.push(Step::Draw(DrawStep {
                            view: buf.clone(),
                            words: pass,
                            samples: if together { 4 } else { 1 },
                            size,
                            edges,
                            vertices: mesh.triangles.saturating_mul(3),
                            at: u64::from(planes.first) + s as u64 * plane,
                            stride,
                        }));
                    }
                    let held = card.map(|_| planes);
                    let end = if last { finish } else { Finish::Kept };
                    let end = (end, Some(taken));
                    let fields = fields(&on, view, taps, how, weight, shadows, held, end);
                    let n = threads(view);
                    work.steps.push(over(
                        n,
                        &SCENE,
                        drawn.clone(),
                        sources(buf, &tables),
                        fields,
                    )?);
                    how = Write::Add;
                }
            }
            let mut line = SceneRender::line(scene, on.views.len());
            if let Some(view) = on.views.first() {
                let [card, listed] = view.counts;
                line += &format!("; {card} triangles by the card, {listed} listed");
                if edges == Edges::Hardware && card > 0 {
                    line += "; the hardware's edges";
                }
            }
            if taken.once {
                line += "; shaded once a triangle";
            }
            if at_once && on.views.first().is_some_and(|v| v.card.is_some()) {
                line += "; four samples in one pass";
            }
            if on.thrown.iter().any(|v| v.card.is_some()) {
                line += "; shadow maps by the card";
            }
            if taken.mips {
                line += "; textures from halved levels";
            }
            if cx.lay.is_some() {
                line += "; laid on the colour under it";
            }
            line
        }
    };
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
        let fields = match blend_words(b, "inputs", false, &d.colour)? {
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
    let Readied {
        scene: on,
        tables,
        views: bufs,
        ..
    } = readied(cx, &mut work, &camera, seen, false, &Buf::Output)?;
    // A depth is seen from one lens point, at one sample.
    for (view, buf) in on.views.iter().zip(&bufs) {
        let (at, end) = (&on.offsets, (Finish::Kept, None));
        let fields = fields(&on, view, at, how, 1.0, Shadows::None, None, end);
        let n = threads(view);
        work.steps
            .push(over(n, &SCENE, Buf::Output, sources(buf, &tables), fields)?);
    }
    Ok(GpuKernel::Work(work))
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::super::device::tests::session;
    use super::super::device::{Bound, Dispatch, Recorder};
    use super::super::exec::desc;
    use super::super::kernels::Threads;
    use super::*;
    use crate::cancel::Cancel;
    use crate::graph::nodes::scene::raster::tests::entry_cases;

    /// `ops/scene_expand.wgsl` on a device against `Edge::of`'s words.
    #[test]
    fn the_devices_entries_are_the_cpus() {
        let Some(session) = session() else { return };
        for mut case in entry_cases() {
            let mut rec = Recorder::new(&session, crate::par::Threads::Scoped(1), Cancel::NONE)
                .expect("a recorder");
            let mut work = GpuWork::of(Layout::Plane {
                role: PlaneRole::Weight,
            });
            let Buf::Work(out) = lay_view(&mut work, &mut case.view, 0).expect("laid") else {
                panic!("a view's buffer is a work buffer");
            };
            let buffers: Vec<_> = work
                .buffers
                .iter()
                .map(|s| {
                    rec.alloc(u64::from(s.rect.width), "work")
                        .expect("a buffer")
                })
                .collect();
            let tmp = rec.alloc(1, "scratch").expect("a buffer");
            let flags = rec.zeroed(1).expect("a buffer");
            let described = |k: usize| {
                let s = work.buffers[k];
                desc(s.rect, s.layout, "n").expect("a descriptor")
            };
            for step in work.steps {
                match step {
                    Step::Write(Buf::Work(k), at, words) => rec
                        .write(&buffers[k], at, bytemuck::cast_slice(&words))
                        .expect("written"),
                    Step::Kernel(k) => {
                        let (Buf::Work(to), [Some(Buf::Work(from)), None, None]) =
                            (&k.dst, &k.sources)
                        else {
                            panic!("one source, both work buffers");
                        };
                        let Threads::Count(n) = k.threads else {
                            panic!("a thread an entry");
                        };
                        let mut words = vec![n];
                        words.extend(described(*to));
                        words.extend(described(*from));
                        words.extend([0; 15]);
                        words.extend(&k.fields);
                        rec.dispatch(&Dispatch {
                            spec: k.spec,
                            entry: k.entry,
                            words,
                            dst: Bound::Value(&buffers[*to]),
                            sources: [Some(Bound::Value(&buffers[*from])), None, None],
                            tmp: &tmp,
                            flags: &flags,
                        })
                        .expect("dispatched");
                    }
                    Step::Write(..)
                    | Step::Stamp(_)
                    | Step::Path(_)
                    | Step::Draw(_)
                    | Step::Grade(_)
                    | Step::Host(_)
                    | Step::Line(_)
                    | Step::Keep(..)
                    | Step::Stow(..)
                    | Step::Load(..)
                    | Step::Save(..) => panic!("{}: a step no view takes", case.name),
                }
            }
            let len = u64::from(work.buffers[out].rect.width);
            let got = rec
                .read(&[(&buffers[out], 0, len)], &crate::par::Threads::Scoped(1))
                .expect("read");
            case.check(&got[0]);
        }
    }
}
