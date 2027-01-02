//! The CPU oracle for scenes: a deterministic triangle rasteriser.
//!
//! Per lens point (one for a pinhole): every mesh and image plane is moved
//! into view space, clipped against the camera's near and far planes,
//! projected, culled by its faces and binned into 16 × 16 pixel tiles.
//! Tiles run in parallel (`crate::par`); inside a tile the solid triangles
//! run, then the blended, each in scene order, so the output is the same at
//! any thread count and a region is the full render cut (every sample
//! depends on its own position only).
//!
//! Per coverage sample: a z-buffer keeps the nearest `Opaque` or `Mask`
//! fragment (equal depths keep the earlier triangle; a `Mask` fragment
//! whose alpha is under its cutoff is not there); `Blend` fragments in
//! front of it are kept, sorted back to front by depth (equal depths in
//! scene order) and composited over it, so intersecting transparent
//! surfaces resolve per sample. Interpolation is perspective-correct;
//! textures are read through the engine's one sampler
//! (`warp::PointSampler`), its kernel widened by the fragment's screen
//! derivatives. A pixel is the mean of its samples (premultiplied), the
//! mean over lens points for a thin lens. Behind everything lie the shown
//! environments; where nothing is and none is shown, transparent black.
//!
//! A traced reflection (`reflections`) meets the same triangles where they
//! stand in the world, and shades what it meets as a fragment.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::ops::{Index, Range};
use std::sync::Arc;

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use super::super::transform3::{IDENTITY, inv3, mul};
use super::Texels;
use super::camera::Projector;
use super::deform;
use super::environment;
use super::reflections::{self, Bvh, Ray, Reflections};
use super::scene_environment::EnvironmentBackground;
use super::shade::{
    self, Around, Lighting, Surface, V3, WorldLight, direction, dot, point, sub, unit,
};
use super::shadow::{self, Shadow, ShadowView, Shadows};
use crate::error::PixlError;
use crate::graph::cache::{NodeKey, RenderCache};
use crate::graph::nodes::deep::{DeepFragment, DeepSamples};
use crate::graph::value::{
    AlphaMode, CameraValue, CoordinateSet, Faces, MeshGeometry, SceneContent, SceneMaterial,
    SceneTexture, SceneValue, Shading, TextureCoordinates, TextureSampler, TextureWrap,
};
use crate::graph::{ImageValue, Pixels, Rect};
use crate::limits::{Cap, Limits};
use crate::par;
use crate::warp::{PointSampler, Sample};

/// Where a pixel's coverage samples sit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum SamplePattern {
    /// One sample at the pixel's centre (aliased edges).
    Centre,
    /// `per_side × per_side` samples on a regular grid (`1..=8`).
    OrderedGrid {
        /// Samples along each side of the pixel, `1..=8`.
        per_side: u32,
    },
    /// Four samples on the rotated grid (offsets ⅛, ⅜, ⅝, ⅞ turned).
    RotatedGrid4,
}

impl SamplePattern {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match *self {
            SamplePattern::Centre | SamplePattern::RotatedGrid4 => Ok(()),
            SamplePattern::OrderedGrid { per_side } => {
                if (1..=8).contains(&per_side) {
                    Ok(())
                } else {
                    Err(PixlError::invalid(
                        &format!("{field}.per_side"),
                        "must be in 1..=8",
                    ))
                }
            }
        }
    }

    /// The samples' offsets inside a pixel (`0..1` on each axis).
    pub(crate) fn offsets(&self) -> Vec<[f64; 2]> {
        match *self {
            SamplePattern::Centre => vec![[0.5, 0.5]],
            SamplePattern::OrderedGrid { per_side } => {
                let n = f64::from(per_side);
                (0..per_side * per_side)
                    .map(|k| {
                        [
                            (f64::from(k % per_side) + 0.5) / n,
                            (f64::from(k / per_side) + 0.5) / n,
                        ]
                    })
                    .collect()
            }
            SamplePattern::RotatedGrid4 => vec![
                [0.375, 0.125],
                [0.875, 0.375],
                [0.125, 0.625],
                [0.625, 0.875],
            ],
        }
    }
}

pub(crate) const TILE: u32 = 16;

/// The most triangles a scene is drawn from: every mesh node has its own,
/// a few hundred bytes each, so shared geometry drawn many times adds up.
const MAX_TRIANGLES: u64 = 1 << 24;

/// The most entries the tile lists of one view hold (4 bytes each): triangles
/// times the tiles each one's box meets.
const MAX_BIN_ENTRIES: u64 = 1 << 27;

/// The most blended fragments one tile may keep waiting (24 bytes each, one
/// tile a thread): 1024 layers at 64 samples a pixel.
const MAX_TILE_BLENDED: u64 = 1 << 24;

/// What a render makes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Output {
    /// Shaded colour and coverage at these sample offsets.
    Colour,
    /// The nearest opaque surface's depth at the pixel's centre; `empty`
    /// where there is none.
    Depth { empty: f32 },
}

/// A material as the rasteriser reads it, its textures as `T` has them: the
/// CPU's texels, or the device's [`Picture`]s.
#[derive(Clone)]
struct Mat<'a, T = Arc<Texels<'a>>> {
    base: [f32; 3],
    alpha: f32,
    textures: Vec<(T, TextureSampler)>,
    /// Which of them is the base colour's, and the maps'.
    base_texture: Option<usize>,
    maps: Maps,
    shading: &'a Shading,
    alpha_mode: AlphaMode,
    faces: Faces,
    /// Whether the lights' shadows fall on it (`SceneShadow`).
    receives: bool,
}

/// A material's maps, by their places among its textures.
#[derive(Debug, Clone, Default)]
struct Maps {
    metallic_roughness: Option<usize>,
    normal: Option<(usize, f64)>,
    occlusion: Option<(usize, f64)>,
    emissive: Option<usize>,
}

/// A triangle's surface, in the world.
#[derive(Clone, Copy)]
struct Face {
    world: [V3; 3],
    normal: [V3; 3],
    /// Per vertex, per [`CoordinateSet`].
    uv: [[[f64; 2]; 2]; 3],
    mat: usize,
}

/// How much of a scene's triangle a projected one is.
#[derive(Clone)]
enum Part {
    /// All of the scene's triangle of this number, in scene order: its normals
    /// and texture points are that triangle's.
    Whole(u32),
    /// What the near or far plane left of the scene's triangle of this
    /// number: its own surface.
    Clipped(u32, Box<Face>),
}

/// A projected triangle.
#[derive(Clone)]
struct Tri {
    part: Part,
    mat: usize,
    /// Its corners in the world.
    world: [V3; 3],
    xy: [[f64; 2]; 3],
    /// 1 / w per vertex (perspective-correct weights).
    inv_w: [f64; 3],
    depth: [f64; 3],
    /// Twice the signed screen area. Screen y runs down, so the front, which
    /// is counter-clockwise in the world, is negative.
    area: f64,
    /// The scene node it came from (ties between blended fragments).
    order: usize,
}

impl Tri {
    /// Its screen box, `[left, top, right, bottom]`.
    fn bounds(&self) -> [f64; 4] {
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for v in &self.xy {
            x0 = x0.min(v[0]);
            y0 = y0.min(v[1]);
            x1 = x1.max(v[0]);
            y1 = y1.max(v[1]);
        }
        [x0, y0, x1, y1]
    }

    /// Its surface: the scene's triangle's, of `faces`, or its own.
    fn face<'a>(&'a self, faces: &'a [Face]) -> &'a Face {
        match &self.part {
            Part::Whole(number) => &faces[*number as usize],
            Part::Clipped(_, own) => own,
        }
    }
}

/// A view's triangles, in the runs that made them and numbered through them.
struct Tris {
    runs: Vec<Vec<Tri>>,
    /// The number of each run's first.
    starts: Vec<usize>,
    len: usize,
}

impl Tris {
    /// `runs`, at least one, end to end.
    fn of(runs: Vec<Vec<Tri>>) -> Tris {
        let mut len = 0;
        let starts = runs
            .iter()
            .map(|run| {
                let first = len;
                len += run.len();
                first
            })
            .collect();
        Tris { runs, starts, len }
    }

    /// The run triangle `i` lies in, and its place there.
    fn place(&self, i: usize) -> (usize, usize) {
        let run = self.starts.partition_point(|&first| first <= i) - 1;
        (run, i - self.starts[run])
    }

    /// The triangles from number `first` (at most `len`) on.
    fn onward(&self, first: usize) -> impl Iterator<Item = &Tri> {
        let (run, i) = self.place(first);
        self.runs[run][i..]
            .iter()
            .chain(self.runs[run + 1..].iter().flatten())
    }
}

impl Index<usize> for Tris {
    type Output = Tri;

    fn index(&self, i: usize) -> &Tri {
        let (run, i) = self.place(i);
        &self.runs[run][i]
    }
}

/// One vertex in view space with what it carries.
#[derive(Clone, Copy)]
struct Vert {
    view: V3,
    world: V3,
    normal: V3,
    uv: [[f64; 2]; 2],
}

fn lerp_vert(a: &Vert, b: &Vert, t: f64) -> Vert {
    let l3 = |p: V3, q: V3| [0, 1, 2].map(|i| p[i] + (q[i] - p[i]) * t);
    Vert {
        view: l3(a.view, b.view),
        world: l3(a.world, b.world),
        normal: l3(a.normal, b.normal),
        uv: [0, 1].map(|s| [0, 1].map(|c| a.uv[s][c] + (b.uv[s][c] - a.uv[s][c]) * t)),
    }
}

/// `poly` cut to `keep(depth) ≥ 0` (Sutherland–Hodgman on one plane).
fn clip(poly: Vec<Vert>, keep: impl Fn(f64) -> f64) -> Vec<Vert> {
    let mut out = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let (a, b) = (&poly[i], &poly[(i + 1) % poly.len()]);
        let (ka, kb) = (keep(-a.view[2]), keep(-b.view[2]));
        if ka >= 0.0 {
            out.push(*a);
        }
        if (ka >= 0.0) != (kb >= 0.0) {
            out.push(lerp_vert(a, b, ka / (ka - kb)));
        }
    }
    out
}

/// The normal matrix (inverse transpose of the linear part) of `m`.
pub(crate) fn normal_matrix(m: &[f64; 16]) -> [f64; 9] {
    let l = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]];
    match inv3(&l) {
        // Transposed inverse, row-major.
        Some(i) => [i[0], i[3], i[6], i[1], i[4], i[7], i[2], i[5], i[8]],
        None => l,
    }
}

/// An image plane as a quad in its canvas-local frame (texture
/// coordinates over the picture, clamped at its edge).
fn plane_quad(rect: Rect) -> MeshGeometry {
    let (x0, y0, x1, y1) = (
        rect.x as f32,
        rect.y as f32,
        rect.right() as f32,
        rect.bottom() as f32,
    );
    MeshGeometry {
        positions: vec![[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]],
        // The side the canvas frame's viewer sees (−z, into the screen is +z).
        normals: vec![[0.0, 0.0, -1.0]; 4],
        uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        second_uvs: Vec::new(),
        // Counter-clockwise from that side, as every mesh is from its front.
        indices: vec![0, 2, 1, 0, 3, 2],
        skin: Vec::new(),
        targets: Vec::new(),
    }
}

/// The scene's materials (image planes appended as their own) and every
/// mesh as `(world, geometry, material, node, box)`, the box its positions'.
type Draw = ([f64; 16], Arc<MeshGeometry>, usize, usize, [V3; 2]);

/// A box round no point.
const NOWHERE: [V3; 2] = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];

/// The box round two boxes.
fn grow([low, high]: [V3; 2], [a, b]: [V3; 2]) -> [V3; 2] {
    [
        [0, 1, 2].map(|c| low[c].min(a[c])),
        [0, 1, 2].map(|c| high[c].max(b[c])),
    ]
}

/// The box round `positions`, each where `at` puts it, `[low, high]`, on
/// `threads`.
fn extent(positions: &[[f32; 3]], at: impl Fn(V3) -> V3 + Sync, threads: &par::Threads) -> [V3; 2] {
    let count = positions.len();
    par::map_ranges_min(count, par::MIN_UNITS_PER_RUN, threads, |first, n| {
        positions[first..first + n].iter().fold(NOWHERE, |held, p| {
            let p = at(p.map(f64::from));
            grow(held, [p, p])
        })
    })
    .into_iter()
    .fold(NOWHERE, grow)
}

/// A picture a material reads, and whether as numbers: what the device's
/// materials are made from, none of its samples read.
type Picture<'a> = (&'a Arc<ImageValue>, bool);

/// What identifies one: a picture read the same way by two materials is held
/// once.
fn picture_key((image, data): Picture) -> (usize, bool) {
    (Arc::as_ptr(image) as usize, data)
}

/// The CPU's texels of a picture.
fn texels<'a>(
    image: &'a Arc<ImageValue>,
    data: bool,
    threads: &par::Threads,
) -> Result<Arc<Texels<'a>>, PixlError> {
    let read = if data {
        Texels::data(image)
    } else {
        Texels::of(image, threads)
    };
    read.map(Arc::new)
}

/// What `read` made of each picture.
type Pool<T> = HashMap<(usize, bool), T>;

fn pooled<'a, T: Clone>(
    pool: &mut Pool<T>,
    image: &'a Arc<ImageValue>,
    data: bool,
    read: &impl Fn(&'a Arc<ImageValue>, bool) -> Result<T, PixlError>,
) -> Result<T, PixlError> {
    let key = picture_key((image, data));
    if let Some(t) = pool.get(&key) {
        return Ok(t.clone());
    }
    let texture = read(image, data)?;
    pool.insert(key, texture.clone());
    Ok(texture)
}

/// [`extent`] of node `node`'s `mesh`, its points turned and scaled by
/// `turned` (`None`: as it has them), kept in `cache` by the mesh and that. A
/// placed picture's quad, made anew each render, is walked.
fn kept_extent(
    scene: &SceneValue,
    node: usize,
    mesh: &Arc<MeshGeometry>,
    turned: Option<&[f64; 16]>,
    cache: Option<&RenderCache>,
    threads: &par::Threads,
) -> [V3; 2] {
    let walk = || {
        let at = |p: V3| turned.map_or(p, |m| direction(m, p));
        extent(&mesh.positions, at, threads)
    };
    let kept = match &scene.nodes[node].content {
        SceneContent::Mesh { .. } => cache,
        SceneContent::ImagePlane(_) | SceneContent::Light(_) | SceneContent::Environment { .. } => {
            None
        }
    };
    let Some(cache) = kept else {
        return walk();
    };
    let of = (cache.serial(mesh), turned.map(linear));
    let key = NodeKey::part("Scene.box", &of, 0);
    let held = cache.state(&key).and_then(|s| s.downcast::<[V3; 2]>().ok());
    if let Some(held) = held {
        return *held;
    }
    let made = walk();
    cache.put_state(key, Arc::new(made), std::mem::size_of_val(&made));
    made
}

/// The scene's materials, each picture made into a texture by `read`, and
/// its draws. `boxes`: each draw's box as its mesh has it, where that is known.
fn gather<'a, T: Clone>(
    scene: &'a SceneValue,
    (cache, boxes): (Option<&RenderCache>, Option<&[[V3; 2]]>),
    threads: &par::Threads,
    read: impl Fn(&'a Arc<ImageValue>, bool) -> Result<T, PixlError>,
) -> Result<(Vec<Mat<'a, T>>, Vec<Draw>), PixlError> {
    let mut pool = Pool::new();
    let mut mats = Vec::with_capacity(scene.materials.len());
    for m in &scene.materials {
        mats.push(material(m, &mut pool, &read)?);
    }
    let mut draws = Vec::new();
    for (i, n) in scene.nodes.iter().enumerate() {
        match &n.content {
            SceneContent::Mesh { geometry, material } => {
                if *material >= mats.len() {
                    return Err(PixlError::invariant(
                        "scene",
                        format!("node {i} names material {material} of {}", mats.len()),
                    ));
                }
                let held = match boxes.and_then(|b| b.get(draws.len())) {
                    Some(held) => *held,
                    None => kept_extent(scene, i, geometry, None, cache, threads),
                };
                // A node shadows do not fall on draws a material of its own.
                let mat = if n.shadow.receives {
                    *material
                } else {
                    let own = Mat {
                        receives: false,
                        ..mats[*material].clone()
                    };
                    mats.push(own);
                    mats.len() - 1
                };
                draws.push((n.world, geometry.clone(), mat, i, held));
            }
            SceneContent::ImagePlane(p) => {
                mats.push(Mat {
                    base: [1.0; 3],
                    alpha: p.opacity,
                    textures: vec![(
                        pooled(&mut pool, &p.image, false, &read)?,
                        TextureSampler {
                            resampler: p.resampler,
                            wrap: [TextureWrap::ClampToEdge; 2],
                            coordinates: TextureCoordinates {
                                set: CoordinateSet::First,
                                offset: [0.0; 2],
                                rotate_degrees: 0.0,
                                scale: [1.0; 2],
                            },
                        },
                    )],
                    base_texture: Some(0),
                    maps: Maps::default(),
                    shading: &p.shading,
                    alpha_mode: AlphaMode::Blend,
                    faces: Faces::Both,
                    receives: n.shadow.receives,
                });
                let quad = Arc::new(plane_quad(p.image.rect));
                let held = extent(&quad.positions, |p| p, threads);
                draws.push((n.world, quad, mats.len() - 1, i, held));
            }
            SceneContent::Light(_) | SceneContent::Environment { .. } => {}
        }
    }
    let triangles: u64 = draws.iter().map(|d| d.1.indices.len() as u64 / 3).sum();
    if triangles > MAX_TRIANGLES {
        return Err(PixlError::invalid(
            "scene",
            format!("{triangles} triangles to draw, more than {MAX_TRIANGLES}"),
        ));
    }
    Ok((mats, draws))
}

fn material<'a, T: Clone>(
    m: &'a SceneMaterial,
    pool: &mut Pool<T>,
    read: &impl Fn(&'a Arc<ImageValue>, bool) -> Result<T, PixlError>,
) -> Result<Mat<'a, T>, PixlError> {
    let mut textures = Vec::new();
    let mut place = |t: &'a SceneTexture, data: bool| {
        Ok::<_, PixlError>(match t {
            SceneTexture::Untextured => None,
            SceneTexture::Image { image, sampler } => {
                textures.push((pooled(pool, image, data, read)?, *sampler));
                Some(textures.len() - 1)
            }
        })
    };
    let base_texture = place(&m.base_colour_texture, false)?;
    let maps = Maps {
        metallic_roughness: place(&m.maps.metallic_roughness, true)?,
        normal: place(&m.maps.normal.0, true)?.map(|k| (k, f64::from(m.maps.normal.1))),
        occlusion: place(&m.maps.occlusion.0, true)?.map(|k| (k, f64::from(m.maps.occlusion.1))),
        emissive: place(&m.maps.emissive, false)?,
    };
    Ok(Mat {
        base: m.base_colour,
        alpha: m.alpha,
        textures,
        base_texture,
        maps,
        shading: &m.shading,
        alpha_mode: m.alpha_mode,
        faces: m.faces,
        receives: true,
    })
}

/// `draws` as the shadow maps have them: a node that casts other than its
/// material does draws a copy of it, added to `mats`, with the alpha mode it
/// casts by. The triangles keep their numbers.
fn casting<T: Clone>(scene: &SceneValue, mats: &mut Vec<Mat<T>>, draws: &[Draw]) -> Vec<Draw> {
    draws
        .iter()
        .map(|(world, mesh, mat, node, held)| {
            let own = mats[*mat].alpha_mode;
            let mode = scene.nodes[*node].shadow.casts.mode(own);
            let mat = if mode == own {
                *mat
            } else {
                let cast = Mat {
                    alpha_mode: mode,
                    ..mats[*mat].clone()
                };
                mats.push(cast);
                mats.len() - 1
            };
            (*world, mesh.clone(), mat, *node, *held)
        })
        .collect()
}

/// The vertices of each of a mesh's triangles, by its number, wound as `world`
/// has it.
fn wound<'a>(world: &[f64; 16], g: &'a MeshGeometry) -> impl Fn(usize) -> [u32; 3] + use<'a> {
    let flip = deform::mirrored(world);
    let triangles = g.indices.as_chunks::<3>().0;
    move |k| {
        let [a, b, c] = triangles[k];
        if flip { [a, c, b] } else { [a, b, c] }
    }
}

/// A mesh's triangle by its number, wound as the world has it; `to_view` takes
/// its points into a view.
fn corners<'a>(
    world: &'a [f64; 16],
    to_view: [f64; 16],
    g: &'a MeshGeometry,
) -> impl Fn(usize) -> [Vert; 3] + 'a {
    let nm = normal_matrix(world);
    let ids = wound(world, g);
    let vert = move |i: u32| {
        let i = i as usize;
        let pos = g.positions[i].map(f64::from);
        let n = g.normals[i].map(f64::from);
        Vert {
            view: point(&to_view, pos),
            world: point(world, pos),
            normal: [
                nm[0] * n[0] + nm[1] * n[1] + nm[2] * n[2],
                nm[3] * n[0] + nm[4] * n[1] + nm[5] * n[2],
                nm[6] * n[0] + nm[7] * n[1] + nm[8] * n[2],
            ],
            // A mesh without a second set is never asked for it
            // (`MaterialSpec::coordinates_on`).
            uv: [
                g.uvs[i].map(f64::from),
                g.second_uvs.get(i).map_or([0.0; 2], |v| v.map(f64::from)),
            ],
        }
    };
    move |k| ids(k).map(&vert)
}

fn triangle_count(d: &Draw) -> usize {
    d.1.indices.len() / 3
}

/// Of lists of these `lengths` laid end to end, the parts the `n` places from
/// `first` lie in: which list, which of its places, and where the first of
/// them lies among all.
fn spans(
    lengths: impl Iterator<Item = usize>,
    first: usize,
    n: usize,
) -> impl Iterator<Item = (usize, Range<usize>, usize)> {
    let mut next = 0;
    lengths.enumerate().filter_map(move |(list, len)| {
        let start = next;
        next += len;
        let (a, b) = (first.max(start), (first + n).min(next));
        (a < b).then(|| (list, a - start..b - start, a))
    })
}

/// `put` every triangle of `draws`, as it stands in the world, into its own
/// `unit` of `out`, which holds them all in scene order.
fn each_face<T: Send + 'static>(
    draws: &[Draw],
    out: &mut [T],
    unit: usize,
    threads: &par::Threads,
    put: impl Fn(Face, &mut [T]) + Sync,
) {
    par::for_each_run_min(out, unit, par::MIN_UNITS_PER_RUN, threads, |first, run| {
        let n = run.len() / unit;
        let mut places = run.chunks_exact_mut(unit);
        for (d, ks, _) in spans(draws.iter().map(triangle_count), first, n) {
            let (world, g, mat, ..) = &draws[d];
            let at = corners(world, IDENTITY, g);
            for (k, to) in ks.zip(&mut places) {
                put(face(at(k), *mat), to);
            }
        }
    });
}

/// Every triangle of `draws` where it stands in the world, in scene order.
fn faces(draws: &[Draw], threads: &par::Threads) -> Vec<Face> {
    let blank = Face {
        world: [[0.0; 3]; 3],
        normal: [[0.0; 3]; 3],
        uv: [[[0.0; 2]; 2]; 3],
        mat: 0,
    };
    let mut out = vec![blank; draws.iter().map(triangle_count).sum()];
    each_face(draws, &mut out, 1, threads, |f, to| to.fill(f));
    out
}

fn face(v: [Vert; 3], mat: usize) -> Face {
    Face {
        world: v.map(|v| v.world),
        normal: v.map(|v| v.normal),
        uv: v.map(|v| v.uv),
        mat,
    }
}

/// What a traced reflection meets: every triangle where it stands, under a
/// tree of boxes. No camera is in it, so it stands while the meshes, their
/// transforms and materials do.
pub(crate) struct Tree {
    faces: Arc<Vec<Face>>,
    bvh: Bvh,
}

impl Tree {
    /// What the caller's cache is charged for it.
    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.faces[..])
            + std::mem::size_of_val(&self.bvh.boxes[..])
            + std::mem::size_of_val(&self.bvh.order[..])
    }
}

/// A traced reflection: how it casts, and what it meets.
struct Mirror {
    samples: u32,
    max_roughness: f64,
    bias: f64,
    tree: Arc<Tree>,
}

/// The reflection a render traces, over the `kept` tree or one built here
/// over `faces`; none where nothing is traced.
fn mirror(
    reflections: Reflections,
    kept: Option<Arc<Tree>>,
    faces: impl FnOnce() -> Arc<Vec<Face>>,
) -> Option<Mirror> {
    let Reflections::Traced {
        samples,
        max_roughness,
        bias,
    } = reflections
    else {
        return None;
    };
    let tree = kept.unwrap_or_else(|| {
        let faces = faces();
        let bvh = Bvh::of(faces.len(), |i| faces[i as usize].world);
        Arc::new(Tree { faces, bvh })
    });
    Some(Mirror {
        samples,
        max_roughness: f64::from(max_roughness),
        bias,
        tree,
    })
}

/// Where a surface is seen from: a point, or everywhere along one way (unit,
/// toward the eye).
#[derive(Clone, Copy)]
enum Eye {
    At(V3),
    Along(V3),
}

/// What a triangle reads of a vertex in one view.
#[derive(Clone, Copy)]
struct Corner {
    world: V3,
    xy: [f64; 2],
    inv_w: f64,
    depth: f64,
}

/// The tiles of `rect` the screen box `[x0, y0, x1, y1]` meets, as
/// `[left, right, top, bottom]`, all included; none where it meets none.
fn met(rect: Rect, [x0, y0, x1, y1]: [f64; 4]) -> Option<[u32; 4]> {
    let (tw, th) = (rect.width.div_ceil(TILE), rect.height.div_ceil(TILE));
    let tx = |x: f64| ((x - rect.x as f64) / f64::from(TILE)).floor();
    let ty = |y: f64| ((y - rect.y as f64) / f64::from(TILE)).floor();
    let (a, b) = (tx(x0).max(0.0), tx(x1).min(f64::from(tw) - 1.0));
    let (c, d) = (ty(y0).max(0.0), ty(y1).min(f64::from(th) - 1.0));
    (a <= b && c <= d).then_some([a as u32, b as u32, c as u32, d as u32])
}

/// How far a computed view point may lie from the exact one, as a share of the
/// magnitudes summed to make it: far above what `point` and a clip's
/// `lerp_vert` round by.
const ROUNDING: f64 = 1e-12;

#[cfg(test)]
thread_local! {
    /// Set by a test to draw what culling would leave out.
    static UNCULLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The triangles of `draws` seen through `p` that meet a tile of `rect`,
/// clipped, culled by their faces, projected, on the caller's threads, in
/// scene order. Each keeps its number among all of the scene's.
///
/// With `card`, a draw of an `Opaque` material whose box lies wholly between
/// the near and far planes is left to the card's rasteriser; the second list
/// says of each draw whether it is.
fn triangles<T: Sync>(
    draws: &[Draw],
    mats: &[Mat<T>],
    p: &Projector,
    rect: Rect,
    threads: &par::Threads,
    card: bool,
) -> (Tris, Vec<bool>) {
    #[cfg(test)]
    let cull = !UNCULLED.get();
    #[cfg(not(test))]
    let cull = true;
    let to_view: Vec<[f64; 16]> = draws.iter().map(|d| mul(&p.view, &d.0)).collect();
    // A draw is seen unless its box lies wholly past one plane of the view: then
    // no triangle of it meets a tile, and none of it is touched. A side plane
    // stands a pixel outside the tiles and is asked as `k·x − (edge −
    // centre)·w` (`w` the depth in perspective, 1 in a flat view), which is
    // linear in view space, so a box that reaches behind the eye needs no case
    // of its own.
    let [wide, high] = [rect.width, rect.height].map(|v| i64::from(v.next_multiple_of(TILE)));
    // `(axis, the side kept, the edge in pixels)`.
    let edges = [
        (0, 1.0, rect.x as f64 - 1.0),
        (0, -1.0, (rect.x + wide) as f64 + 1.0),
        (1, 1.0, rect.y as f64 - 1.0),
        (1, -1.0, (rect.y + high) as f64 + 1.0),
    ];
    // Of each draw: whether the CPU walks its triangles, and whether the card
    // draws them instead.
    let (walks, carded): (Vec<bool>, Vec<bool>) = draws
        .iter()
        .zip(&to_view)
        .map(|((_, _, mat, _, [low, top]), m)| {
            let corners: [V3; 8] = std::array::from_fn(|k| {
                let at = [0, 1, 2].map(|c| if k >> c & 1 == 0 { low[c] } else { top[c] });
                point(m, at)
            });
            let most = [0, 1, 2].map(|c| low[c].abs().max(top[c].abs()));
            let slack = [0, 1, 2].map(|c| {
                let summed = m[c].abs() * most[0]
                    + m[4 + c].abs() * most[1]
                    + m[8 + c].abs() * most[2]
                    + m[12 + c].abs();
                ROUNDING * summed
            });
            // Clipping leaves nothing of it.
            let before = corners.iter().all(|v| -v[2] - p.near < -slack[2]);
            let beyond = corners.iter().all(|v| -v[2] - p.far > slack[2]);
            // In perspective a side plane says where a point lands only if every
            // point drawn is surely in front of the eye.
            let beside = (!p.perspective || p.near > slack[2])
                && edges.iter().any(|&(axis, side, edge)| {
                    let off = edge - p.centre[axis];
                    let deep = if p.perspective { slack[2] } else { 0.0 };
                    let margin = p.k * slack[axis] + off.abs() * deep;
                    // Screen y runs down.
                    let scale = [p.k, -p.k][axis];
                    corners.iter().all(|v| {
                        let w = if p.perspective { -v[2] } else { 1.0 };
                        side * (scale * v[axis] - off * w) < -margin
                    })
                });
            let seen = !cull || !(before || beyond || beside);
            let between = corners
                .iter()
                .all(|v| -v[2] - p.near >= slack[2] && p.far + v[2] >= slack[2]);
            let by_card = card && seen && between && mats[*mat].alpha_mode == AlphaMode::Opaque;
            (seen && !by_card, by_card)
        })
        .unzip();
    let corner = |d: usize, i: usize| {
        let (world, g, ..) = &draws[d];
        let pos = g.positions[i].map(f64::from);
        let (xy, w, depth) = p.project(point(&to_view[d], pos));
        Corner {
            world: point(world, pos),
            xy,
            inv_w: 1.0 / w,
            depth,
        }
    };
    // Each vertex once a draw, before its triangles. A draw's table has no more
    // places than its triangles have corners, so that their cap bounds it too: a
    // vertex past them (a mesh with more vertices than corners) is worked out
    // where it is read.
    // Of each draw: its places in the table (none for one not walked) and its
    // first triangle's number in the scene.
    let (mut end, mut number) = (0, 0);
    let held: Vec<(Range<usize>, usize)> = draws
        .iter()
        .zip(&walks)
        .map(|(d, &walks)| {
            let (first, from) = (end, number);
            if walks {
                end += d.1.positions.len().min(d.1.indices.len());
            }
            number += triangle_count(d);
            (first..end, from)
        })
        .collect();
    let blank = Corner {
        world: [0.0; 3],
        xy: [0.0; 2],
        inv_w: 0.0,
        depth: 0.0,
    };
    let mut table = vec![blank; end];
    par::for_each_run_min(
        &mut table,
        1,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            let n = run.len();
            let mut places = run.iter_mut();
            for (d, is, _) in spans(held.iter().map(|d| d.0.len()), first, n) {
                for (i, to) in is.zip(&mut places) {
                    *to = corner(d, i);
                }
            }
        },
    );
    let inside = |v: &Corner| {
        let d = v.depth;
        (!p.near.is_finite() || d - p.near >= 0.0) && (!p.far.is_finite() || p.far - d >= 0.0)
    };
    // The triangles walked of each draw.
    let walked = |d: usize| {
        if walks[d] {
            triangle_count(&draws[d])
        } else {
            0
        }
    };
    let total = (0..draws.len()).map(walked).sum();
    let runs = par::map_ranges_min(total, par::MIN_UNITS_PER_RUN, threads, |first, n| {
        let mut tris = Vec::with_capacity(n);
        for (d, run, _) in spans((0..draws.len()).map(walked), first, n) {
            let (world, g, mat, order, _) = &draws[d];
            let ids = wound(world, g);
            let whole = corners(world, to_view[d], g);
            let (own, from) = &held[d];
            let table = &table[own.clone()];
            let mut put = |v: [Corner; 3], part: Part| {
                let xy = v.map(|v| v.xy);
                let area = (xy[1][0] - xy[0][0]) * (xy[2][1] - xy[0][1])
                    - (xy[2][0] - xy[0][0]) * (xy[1][1] - xy[0][1]);
                if !(area.is_finite() && area != 0.0) {
                    return;
                }
                if area > 0.0 && mats[*mat].faces == Faces::Front {
                    return;
                }
                let tri = Tri {
                    part,
                    mat: *mat,
                    world: v.map(|v| v.world),
                    xy,
                    inv_w: v.map(|v| v.inv_w),
                    depth: v.map(|v| v.depth),
                    area,
                    order: *order,
                };
                // One that no tile would list gets no record.
                if !cull || met(rect, tri.bounds()).is_some() {
                    tris.push(tri);
                }
            };
            // At most `MAX_TRIANGLES`.
            let number = (from + run.start) as u32;
            for (number, k) in (number..).zip(run) {
                let t = ids(k).map(|i| {
                    let i = i as usize;
                    table.get(i).copied().unwrap_or_else(|| corner(d, i))
                });
                if t.iter().all(inside) {
                    put(t, Part::Whole(number));
                    continue;
                }
                // Only a triangle the planes cross is given a list of its own.
                let mut poly = whole(k).to_vec();
                if p.near.is_finite() {
                    poly = clip(poly, |d| d - p.near);
                }
                if p.far.is_finite() {
                    poly = clip(poly, |d| p.far - d);
                }
                if poly.len() < 3 {
                    continue;
                }
                for k in 1..poly.len() - 1 {
                    let v = [poly[0], poly[k], poly[k + 1]];
                    let shot = v.map(|v| {
                        let (xy, w, depth) = p.project(v.view);
                        Corner {
                            world: v.world,
                            xy,
                            inv_w: 1.0 / w,
                            depth,
                        }
                    });
                    put(shot, Part::Clipped(number, Box::new(face(v, *mat))));
                }
            }
        }
        tris
    });
    (Tris::of(runs), carded)
}

/// The edge opposite each vertex, by its ends.
const EDGES: [(usize, usize); 3] = [(1, 2), (2, 0), (0, 1)];

/// A triangle's edge, oriented so inside is positive: `v = y·(q.y − a.y) +
/// x·(q.x − a.x)`.
#[derive(Clone, Copy)]
struct Edge {
    a: [f64; 2],
    x: f64,
    y: f64,
}

impl Edge {
    fn of(t: &Tri, (a, b): (usize, usize)) -> Edge {
        let (a, b, s) = (t.xy[a], t.xy[b], t.area.signum());
        Edge {
            a,
            x: -s * (b[1] - a[1]),
            y: s * (b[0] - a[0]),
        }
    }

    fn at(&self, q: [f64; 2]) -> f64 {
        self.y * (q[1] - self.a[1]) + self.x * (q[0] - self.a[0])
    }

    /// The top-left rule: a sample on the edge is this triangle's.
    fn owns(&self) -> bool {
        self.x < 0.0 || (self.x == 0.0 && self.y > 0.0)
    }
}

/// Perspective-correct weights of `t` at screen point `q` (extrapolated
/// outside the triangle), and whether `q` is covered (top-left rule).
fn weights(t: &Tri, q: [f64; 2]) -> ([f64; 3], bool) {
    let mut inside = true;
    let lam = EDGES.map(|e| {
        let e = Edge::of(t, e);
        let v = e.at(q);
        inside &= v > 0.0 || (v == 0.0 && e.owns());
        v / t.area.abs()
    });
    let p = [0, 1, 2].map(|i| lam[i] * t.inv_w[i]);
    let sum = p[0] + p[1] + p[2];
    (p.map(|v| v / sum), inside)
}

/// The weights a pixel right of `q` and a pixel down.
fn beside(t: &Tri, q: [f64; 2]) -> [[f64; 3]; 2] {
    [[q[0] + 1.0, q[1]], [q[0], q[1] + 1.0]].map(|q| weights(t, q).0)
}

/// The fragment of `t` at `q`: depth, and (for shading) its weights.
fn depth_at(t: &Tri, w: &[f64; 3]) -> f64 {
    w[0] * t.depth[0] + w[1] * t.depth[1] + w[2] * t.depth[2]
}

fn wrap(v: f64, mode: TextureWrap) -> f64 {
    match mode {
        TextureWrap::ClampToEdge => v,
        TextureWrap::Repeat => v - v.floor(),
        TextureWrap::MirroredRepeat => {
            let m = v - 2.0 * (v / 2.0).floor();
            if m > 1.0 { 2.0 - m } else { m }
        }
    }
}

/// The material's colour and alpha on `f` at the weights `w`; `near` are the
/// weights a pixel right and down.
fn surface_colour(
    f: &Face,
    m: &Mat,
    near: &[[f64; 3]; 2],
    w: &[f64; 3],
    samplers: &mut [PointSampler],
) -> ([f32; 3], f32) {
    let Some(k) = m.base_texture else {
        return (m.base, m.alpha);
    };
    let (rgb, a) = texture_at(f, &m.textures[k], near, w, &mut samplers[k]);
    (
        [m.base[0] * rgb[0], m.base[1] * rgb[1], m.base[2] * rgb[2]],
        m.alpha * a,
    )
}

/// The corners of `t` in the coordinates `s` reads.
fn coordinates(t: &Face, s: &TextureSampler) -> [[f64; 2]; 3] {
    let rows = s.coordinates.rows();
    t.uv.map(|v| {
        let [u, v] = v[s.coordinates.set as usize];
        rows.map(|r| r[0] * u + r[1] * v + r[2])
    })
}

/// A texture on `t` at the weights `w` (premultiplied) and its alpha, its
/// kernel widened by how far `near` lies (not at all where `near` is `w`).
fn texture_at(
    t: &Face,
    (tex, s): &(Arc<Texels>, TextureSampler),
    near: &[[f64; 3]; 2],
    w: &[f64; 3],
    sampler: &mut PointSampler,
) -> ([f32; 3], f32) {
    let mut texel = [0f32; 4];
    let corners = coordinates(t, s);
    let uv_at = |w: &[f64; 3]| {
        [0, 1].map(|c| w[0] * corners[0][c] + w[1] * corners[1][c] + w[2] * corners[2][c])
    };
    let uv = uv_at(w);
    let ux = uv_at(&near[0]);
    let uy = uv_at(&near[1]);
    let (tw, th) = (f64::from(tex.width), f64::from(tex.height));
    let at = (wrap(uv[0], s.wrap[0]) * tw, wrap(uv[1], s.wrap[1]) * th);
    let scale = (
        ((ux[0] - uv[0]) * tw).hypot((uy[0] - uv[0]) * tw),
        ((ux[1] - uv[1]) * th).hypot((uy[1] - uv[1]) * th),
    );
    let scale = (
        if scale.0.is_finite() { scale.0 } else { 1.0 },
        if scale.1.is_finite() { scale.1 } else { 1.0 },
    );
    let unit_len = tex.ch + usize::from(tex.alpha.is_some());
    sampler.sample(
        &tex.source(),
        &Sample {
            at: [at; 3],
            scale: [scale; 3],
        },
        &mut texel[..unit_len],
    );
    let rgb = if tex.ch == 1 {
        [texel[0]; 3]
    } else {
        [texel[0], texel[1], texel[2]]
    };
    let a = if tex.alpha.is_some() {
        texel[tex.ch]
    } else {
        1.0
    };
    (rgb, a)
}

/// `normal` bent by a tangent-space `map` (`0..=1` a channel), its x along
/// the texture's u on the surface and its y against v; `uv` the corners in
/// the map's own [`coordinates`].
fn bent(t: &Face, uv: [[f64; 2]; 3], normal: V3, map: [f32; 3], scale: f64) -> V3 {
    let (e1, e2) = (sub(t.world[1], t.world[0]), sub(t.world[2], t.world[0]));
    let d = |a: usize, c: usize| uv[a][c] - uv[0][c];
    let turn = d(1, 0) * d(2, 1) - d(2, 0) * d(1, 1);
    if turn == 0.0 {
        return normal;
    }
    let along = |a: f64, b: f64| {
        let v = [0, 1, 2].map(|c| (e1[c] * a + e2[c] * b) / turn);
        let off = dot(v, normal);
        unit([0, 1, 2].map(|c| v[c] - normal[c] * off))
    };
    let across = along(d(2, 1), -d(1, 1));
    let down = along(-d(2, 0), d(1, 0));
    let m = map.map(|v| 2.0 * f64::from(v) - 1.0);
    unit([0, 1, 2].map(|c| across[c] * m[0] * scale - down[c] * m[1] * scale + normal[c] * m[2]))
}

/// A blended fragment waiting for its turn.
struct Pending {
    sample: usize,
    depth: f64,
    tri: u32,
}

/// Every tile's triangles in one list: tile `k`'s solid ones are
/// `listed[starts[2 * k]..starts[2 * k + 1]]`, its blended ones follow up to
/// `starts[2 * k + 2]`; each kind in scene order.
struct Bins {
    starts: Vec<u32>,
    listed: Vec<u32>,
}

impl Bins {
    /// Tile `k`'s triangles, its solid ones first.
    fn tile(&self, k: usize) -> &[u32] {
        &self.listed[self.starts[2 * k] as usize..self.starts[2 * k + 2] as usize]
    }
}

/// A run of the triangles, and what it lists.
struct BinRun {
    triangles: Range<usize>,
    /// For each tile its solid entries, then its blended: how many the run
    /// has, and once summed, where it writes its next.
    slots: Vec<u32>,
    /// The samples each tile's blended boxes cover.
    waiting: Vec<u64>,
}

/// The triangles whose screen box meets each tile of `rect`.
/// Refused by `{field}.scene` past [`MAX_BIN_ENTRIES`], or where a tile's
/// blended boxes cover more than [`MAX_TILE_BLENDED`] of its `samples` a
/// pixel (0: none is kept waiting).
fn binned<T: Sync>(
    tris: &Tris,
    mats: &[Mat<T>],
    rect: Rect,
    samples: usize,
    threads: &par::Threads,
    field: &str,
) -> Result<Bins, PixlError> {
    let tw = rect.width.div_ceil(TILE);
    let tiles = tile_count(rect);
    // A view the card draws whole has no triangle here, at every frame of a
    // moving camera.
    if tris.len == 0 {
        return Ok(Bins {
            starts: vec![0; 2 * tiles + 1],
            listed: Vec::new(),
        });
    }
    let refuse = |why: String| Err(PixlError::invalid(&format!("{field}.scene"), why));
    // Each triangle's box and the tiles it meets.
    let mut boxes = vec![([0.0f64; 4], None::<[u32; 4]>); tris.len];
    par::for_each_run_min(
        &mut boxes,
        1,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            for (to, t) in run.iter_mut().zip(tris.onward(first)) {
                let b = t.bounds();
                *to = (b, met(rect, b));
            }
        },
    );
    let entries: u64 = boxes
        .iter()
        .filter_map(|b| b.1)
        .map(|[a, b, c, d]| u64::from(b - a + 1) * u64::from(d - c + 1))
        .sum();
    if entries > MAX_BIN_ENTRIES {
        return refuse(format!(
            "its triangles meet {entries} tiles, more than {MAX_BIN_ENTRIES}"
        ));
    }
    // The slot `t` takes in each tile it meets.
    let slots = |t: &Tri, [a, b, c, d]: [u32; 4]| {
        let kind = match mats[t.mat].alpha_mode {
            AlphaMode::Opaque | AlphaMode::Mask { .. } => 0,
            AlphaMode::Blend => 1,
        };
        (c..=d).flat_map(move |y| (a..=b).map(move |x| 2 * (y * tw + x) as usize + kind))
    };
    // The triangles in runs: each counts its own, per tile.
    let mut runs = par::map_ranges_min(tris.len, par::MIN_UNITS_PER_RUN, threads, |first, n| {
        let mut run = BinRun {
            triangles: first..first + n,
            slots: vec![0; 2 * tiles],
            waiting: vec![0; tiles],
        };
        for (i, t) in run.triangles.clone().zip(tris.onward(first)) {
            let ([x0, y0, x1, y1], Some(found)) = boxes[i] else {
                continue;
            };
            for slot in slots(t, found) {
                run.slots[slot] += 1;
                if slot % 2 == 1 && samples > 0 {
                    // The pixels `TileCx::seen` walks for it in this tile.
                    let across = |low: f64, high: f64, from: i64, end: i64| {
                        let low = (low.floor() as i64).max(from);
                        let high = (high.ceil() as i64).min(end);
                        high.saturating_sub(low).max(0) as u64
                    };
                    let r = tile_rect(rect, slot / 2);
                    run.waiting[slot / 2] += across(x0, x1, r.x, r.right())
                        * across(y0, y1, r.y, r.bottom())
                        * samples as u64;
                }
            }
        }
        run
    });
    if (0..tiles).any(|k| runs.iter().map(|r| r.waiting[k]).sum::<u64>() > MAX_TILE_BLENDED) {
        return refuse(format!(
            "one tile's blended surfaces cover more than {MAX_TILE_BLENDED} samples"
        ));
    }
    // Slot after slot, and in a slot run after run: scene order at any thread
    // count. At most `MAX_BIN_ENTRIES`, so a place fits its word.
    let mut starts = Vec::with_capacity(2 * tiles + 1);
    let mut next = 0;
    for slot in 0..2 * tiles {
        starts.push(next);
        for run in &mut runs {
            let n = run.slots[slot];
            run.slots[slot] = next;
            next += n;
        }
    }
    starts.push(next);
    // The runs write at once, each to places of its own, so a store needs no
    // order; the threads' join comes before the list is read.
    let listed: Vec<AtomicU32> = (0..next).map(|_| AtomicU32::new(0)).collect();
    par::for_each_run_min(&mut runs, 1, 1, threads, |_, mine| {
        for run in mine {
            let first = run.triangles.start;
            for (i, t) in run.triangles.clone().zip(tris.onward(first)) {
                let Some(found) = boxes[i].1 else {
                    continue;
                };
                for slot in slots(t, found) {
                    // At most `MAX_TRIANGLES` clipped into a few each.
                    listed[run.slots[slot] as usize].store(i as u32, Ordering::Relaxed);
                    run.slots[slot] += 1;
                }
            }
        }
    });
    Ok(Bins {
        starts,
        listed: listed.into_iter().map(AtomicU32::into_inner).collect(),
    })
}

/// Rasterise `scene` through `camera` onto `rect`: `(premultiplied rgb,
/// alpha)` for [`Output::Colour`], `(depth, nothing)` for [`Output::Depth`].
#[expect(clippy::too_many_arguments)]
pub(crate) fn render(
    scene: &SceneValue,
    camera: &CameraValue,
    rect: Rect,
    pattern: SamplePattern,
    shadows: Shadows,
    reflections: Reflections,
    output: Output,
    cache: Option<&RenderCache>,
    threads: &crate::par::Threads,
    cancel: crate::cancel::Cancel,
    limits: Option<&Limits>,
    field: &str,
) -> Result<(Vec<f32>, Vec<f32>), PixlError> {
    let on = ready(
        scene,
        shadows,
        reflections,
        cache,
        threads,
        cancel,
        limits,
        field,
    )?;
    let (offsets, lens) = match output {
        Output::Colour => (pattern.offsets(), camera.lens_points()),
        Output::Depth { .. } => (vec![[0.5, 0.5]], vec![[0.0, 0.0]]),
    };
    let n = rect.pixels();
    let (mut rgb, mut alpha) = match output {
        Output::Colour => (vec![0f32; n * 3], vec![0f32; n]),
        Output::Depth { .. } => (vec![0f32; n], Vec::new()),
    };
    for l in &lens {
        cancel.check(field)?;
        let p = camera.projector(*l)?;
        let tris = triangles(&on.draws, &on.mats, &p, rect, threads, false).0;
        let samples = match output {
            Output::Colour => offsets.len(),
            Output::Depth { .. } => 0,
        };
        let bins = binned(&tris, &on.mats, rect, samples, threads, field)?;
        let ctx = TileCx {
            tris: &tris,
            faces: &on.faces,
            mats: &on.mats,
            lighting: &on.lighting,
            mirror: on.mirror.as_ref(),
            p: &p,
            offsets: &offsets,
            output,
        };
        let done = ctx.tiles(rect, &bins, threads);
        let share = 1.0 / lens.len() as f32;
        for (r, c, a) in done.into_iter().flatten() {
            for j in 0..r.height as usize {
                for i in 0..r.width as usize {
                    let s = j * r.width as usize + i;
                    let d = ((r.y - rect.y) as usize + j) * rect.width as usize
                        + (r.x - rect.x) as usize
                        + i;
                    match output {
                        Output::Depth { .. } => rgb[d] = c[s],
                        Output::Colour => {
                            for ch in 0..3 {
                                rgb[d * 3 + ch] += c[s * 3 + ch] * share;
                            }
                            alpha[d] += a[s] * share;
                        }
                    }
                }
            }
        }
    }
    Ok((rgb, alpha))
}

/// What one draw is drawn from, told apart between renders: a mesh's
/// triangles by the serial the cache gave them, a placed picture's quad (made
/// anew each render) by its rectangle.
#[derive(Debug, Clone, Copy)]
#[expect(dead_code)] // read as written out, in a `NodeKey::part`
enum Form {
    Mesh(u64),
    Quad(Rect),
}

fn forms(cache: &RenderCache, scene: &SceneValue, draws: &[Draw]) -> Vec<Form> {
    draws
        .iter()
        .map(|(_, mesh, _, node, _)| match &scene.nodes[*node].content {
            SceneContent::ImagePlane(p) => Form::Quad(p.image.rect),
            SceneContent::Mesh { .. }
            | SceneContent::Light(_)
            | SceneContent::Environment { .. } => Form::Mesh(cache.serial(mesh)),
        })
        .collect()
}

/// The bits of the part of `world` that turns and scales: all of it a normal, or
/// a winding, depends on.
fn linear(m: &[f64; 16]) -> [u64; 9] {
    [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]].map(f64::to_bits)
}

/// The reflections' tree's key: the triangles where they stand, and the
/// material each names.
fn tree_key(cache: &RenderCache, scene: &SceneValue, draws: &[Draw]) -> NodeKey {
    let stood: Vec<_> = forms(cache, scene, draws)
        .into_iter()
        .zip(draws)
        .map(|(form, d)| (form, d.0.map(f64::to_bits), d.2))
        .collect();
    NodeKey::part("Scene.tree", &stood, 0)
}

/// The picture whose alpha a `Mask` caster of node `node` is cut by, and how
/// it is read.
fn cut_by(scene: &SceneValue, node: usize) -> Option<(&Arc<ImageValue>, String)> {
    match &scene.nodes[node].content {
        SceneContent::Mesh { material, .. } => {
            match &scene.materials.get(*material)?.base_colour_texture {
                SceneTexture::Untextured => None,
                SceneTexture::Image { image, sampler } => Some((image, format!("{sampler:?}"))),
            }
        }
        SceneContent::ImagePlane(p) => Some((&p.image, format!("{:?}", p.resampler))),
        SceneContent::Light(_) | SceneContent::Environment { .. } => None,
    }
}

/// The shadow maps' key on `device`: their size and the ball their cameras
/// fit (`maps`), how each light throws, and every draw as it casts. No colour,
/// no light's strength and no camera is in it.
fn maps_key<T>(
    cache: &RenderCache,
    scene: &SceneValue,
    (draws, mats): (&[Draw], &[Mat<T>]),
    lights: &[WorldLight],
    maps: Option<(u32, (V3, f64))>,
    device: u64,
) -> NodeKey {
    let casters: Vec<_> = forms(cache, scene, draws)
        .into_iter()
        .zip(draws)
        .map(|(form, (world, _, mat, node, _))| {
            let m = &mats[*mat];
            let mode = scene.nodes[*node].shadow.casts.mode(m.alpha_mode);
            // Only a mask reads its material's alpha, and its picture's.
            let cut = matches!(mode, AlphaMode::Mask { .. }).then(|| {
                let picture = cut_by(scene, *node);
                (m.alpha, picture.map(|(p, how)| (cache.serial(p), how)))
            });
            (form, world.map(f64::to_bits), m.faces, mode, cut)
        })
        .collect();
    let throws: Vec<_> = lights.iter().map(WorldLight::throw).collect();
    NodeKey::part("Scene.maps", &(maps, throws, casters), device)
}

/// The materials' buffer's key on `device`: what each record is written from,
/// each picture and environment by the serial the cache gave it, with the
/// textures' levels (`mips`) or without.
fn materials_key(
    cache: &RenderCache,
    scene: &SceneValue,
    mats: &[Mat<Picture>],
    mips: bool,
    device: u64,
) -> NodeKey {
    let records: Vec<_> = mats
        .iter()
        .map(|m| {
            let textures: Vec<_> = m
                .textures
                .iter()
                .map(|((picture, data), s)| (cache.serial(picture), *data, *s))
                .collect();
            (
                m.base,
                m.alpha,
                m.alpha_mode,
                m.shading,
                m.receives,
                m.base_texture,
                &m.maps,
                textures,
            )
        })
        .collect();
    let around: Vec<_> = scene
        .nodes
        .iter()
        .filter_map(|n| match &n.content {
            SceneContent::Environment { light, background } => {
                Some((cache.serial(light), n.world, *background))
            }
            SceneContent::Mesh { .. } | SceneContent::ImagePlane(_) | SceneContent::Light(_) => {
                None
            }
        })
        .collect();
    NodeKey::part("Scene.materials", &(records, around, mips), device)
}

/// The keys the device's tables of a scene are kept under, each of what it is
/// made from alone, so that an edit makes again only what reads what it
/// changed.
#[derive(Clone, Copy)]
pub(crate) struct SceneKeys {
    /// Every triangle's normals and texture points: the meshes and how each is
    /// turned and scaled. A translation leaves it.
    pub faces: NodeKey,
    /// The card's meshes, as the meshes have them: no transform is in them.
    pub meshes: NodeKey,
    pub maps: NodeKey,
    pub tree: NodeKey,
    /// None where a traced tree follows the materials: made every time.
    pub materials: Option<NodeKey>,
}

/// What of a scene no camera changes, kept by the scene's own key, so a camera
/// that moves asks for no mesh's box and names no table again.
struct Standing {
    /// Each draw's box as its mesh has it.
    boxes: Vec<[V3; 2]>,
    /// The shadow maps' size and the ball they fit; none without shadows.
    fitted: Option<(u32, (V3, f64))>,
    keys: SceneKeys,
}

#[expect(clippy::too_many_arguments)]
fn scene_keys(
    cache: &RenderCache,
    scene: &SceneValue,
    (draws, mats): (&[Draw], &[Mat<Picture>]),
    lights: &[WorldLight],
    maps: Option<(u32, (V3, f64))>,
    reflections: Reflections,
    mips: bool,
    device: u64,
) -> SceneKeys {
    let forms = forms(cache, scene, draws);
    let turned: Vec<_> = forms
        .iter()
        .zip(draws)
        .map(|(&form, d)| (form, linear(&d.0)))
        .collect();
    let held: Vec<_> = forms
        .iter()
        .zip(draws)
        .map(|(&form, d)| {
            let opaque = mats[d.2].alpha_mode == AlphaMode::Opaque;
            (form, deform::mirrored(&d.0), opaque)
        })
        .collect();
    SceneKeys {
        faces: NodeKey::part("Scene.faces", &turned, device),
        meshes: NodeKey::part("Scene.meshes", &held, device),
        maps: maps_key(cache, scene, (draws, mats), lights, maps, device),
        tree: tree_key(cache, scene, draws),
        materials: match reflections {
            Reflections::None => Some(materials_key(cache, scene, mats, mips, device)),
            Reflections::Traced { .. } => None,
        },
    }
}

/// Draws' share of the faces' table, and whether every word of it is a number
/// (a flattened mesh has a normal that is none).
struct Surfaces {
    words: Vec<u32>,
    sound: bool,
}

fn surfaces(draws: &[Draw], threads: &par::Threads) -> Surfaces {
    let count: usize = draws.iter().map(triangle_count).sum();
    let mut words = vec![0; count * SURFACE_WORDS];
    each_face(draws, &mut words, SURFACE_WORDS, threads, |f, to| {
        for (to, word) in to.iter_mut().zip(surface_words(&f)) {
            *to = word;
        }
    });
    let sound = words.iter().all(|w| f32::from_bits(*w).is_finite());
    Surfaces { words, sound }
}

/// The faces' table: every triangle's [`SURFACE_WORDS`] in scene order. With a
/// cache each draw's share is kept by its mesh and the [`linear`] part of its
/// transform, which is all it depends on, and only what is not held is made.
fn surface_table(
    scene: &SceneValue,
    draws: &[Draw],
    cache: Option<&RenderCache>,
    threads: &par::Threads,
) -> Surfaces {
    let Some(cache) = cache else {
        return surfaces(draws, threads);
    };
    let keys: Vec<NodeKey> = forms(cache, scene, draws)
        .into_iter()
        .zip(draws)
        .map(|(form, d)| NodeKey::part("Scene.surfaces", &(form, linear(&d.0)), 0))
        .collect();
    let mut parts: Vec<Option<Arc<Surfaces>>> = cache
        .states(&keys)
        .into_iter()
        .map(|s| s?.downcast::<Surfaces>().ok())
        .collect();
    let missing: Vec<usize> = (0..draws.len()).filter(|&k| parts[k].is_none()).collect();
    let work = missing.iter().map(|&k| triangle_count(&draws[k])).sum();
    let made = par::map_shared(
        &missing,
        work,
        par::MIN_UNITS_PER_RUN,
        threads,
        |&k, _: &mut (), within| {
            let threads = par::Threads::Scoped(within as u32);
            Arc::new(surfaces(&draws[k..=k], &threads))
        },
    );
    cache.put_states(missing.iter().zip(&made).map(|(&k, part)| {
        let bytes = std::mem::size_of_val(&part.words[..]);
        let state: Arc<dyn Any + Send + Sync> = part.clone();
        (keys[k], state, bytes)
    }));
    for (k, part) in missing.into_iter().zip(made) {
        parts[k] = Some(part);
    }
    let count: usize = draws.iter().map(triangle_count).sum();
    let mut table = Surfaces {
        words: Vec::with_capacity(count * SURFACE_WORDS),
        sound: true,
    };
    // Every place is filled: what was not held was made.
    for part in parts.iter().flatten() {
        table.words.extend_from_slice(&part.words);
        table.sound &= part.sound;
    }
    table
}

/// The ball round everything drawn.
fn shadow_ball(
    scene: &SceneValue,
    draws: &[Draw],
    cache: Option<&RenderCache>,
    threads: &par::Threads,
) -> (V3, f64) {
    // The box of a mesh's points turned and scaled, then moved. `point` adds
    // the move last, and adding one number to each keeps which is least and
    // greatest after rounding too: this is the box of the points as `world`
    // puts them, to the bit.
    let drawn = draws.iter().map(|(world, mesh, _, node, _)| {
        kept_extent(scene, *node, mesh, Some(world), cache, threads)
            .map(|side| [0, 1, 2].map(|c| side[c] + world[12 + c]))
    });
    shadow::ball(drawn.fold(NOWHERE, grow))
}

/// The shadow maps of `lights`, held at once, are held to `limits` together,
/// before one is drawn.
fn hold_maps(
    lights: &[WorldLight],
    ball: (V3, f64),
    size: u32,
    limits: Option<&Limits>,
    field: &str,
) -> Result<(), PixlError> {
    let maps: u64 = lights
        .iter()
        .filter_map(|l| l.throw())
        .map(|t| shadow::cameras(&t, ball, size).len() as u64)
        .sum();
    let name = format!("{field}.shadows.Maps.size");
    Cap::new(limits, &name).check_together(u64::from(size), u64::from(size), maps)
}

/// What the CPU draws a scene from through any camera.
struct Ready<'a> {
    mats: Vec<Mat<'a>>,
    draws: Vec<Draw>,
    faces: Arc<Vec<Face>>,
    lighting: Lighting<'a>,
    mirror: Option<Mirror>,
}

/// `scene` made ready to draw: its shadow maps and reflections' tree are the
/// caller's cache's where it holds them, and are kept there where it does
/// not.
#[expect(clippy::too_many_arguments)]
fn ready<'a>(
    scene: &'a SceneValue,
    shadows: Shadows,
    reflections: Reflections,
    cache: Option<&RenderCache>,
    threads: &par::Threads,
    cancel: crate::cancel::Cancel,
    limits: Option<&Limits>,
    field: &str,
) -> Result<Ready<'a>, PixlError> {
    let (mats, draws) = gather(scene, (cache, None), threads, |image, data| {
        texels(image, data, threads)
    })?;
    // No camera is in the faces: every view and the reflections read one table.
    let table = Arc::new(faces(&draws, threads));
    let lighting = lit(
        scene,
        (&mats, &draws, &table),
        shadows,
        cache,
        threads,
        cancel,
        limits,
        field,
    )?;
    // The device keeps the same tree under the same key.
    let key = cache.map(|c| (c, tree_key(c, scene, &draws)));
    let held = key.and_then(|(cache, key)| cache.state(&key)?.downcast::<Tree>().ok());
    let mirror = mirror(reflections, held.clone(), || table.clone());
    if let (None, Some(m), Some((cache, key))) = (held, &mirror, key) {
        cache.put_state(key, m.tree.clone(), m.tree.bytes());
    }
    Ok(Ready {
        mats,
        draws,
        faces: table,
        lighting,
        mirror,
    })
}

/// The host's shadow maps, of each light that throws any.
type HostMaps = Vec<Option<Arc<Vec<ShadowView>>>>;

/// The scene's lights, each with the maps of its shadow when `shadows` asks
/// for them.
#[expect(clippy::too_many_arguments)]
fn lit<'a>(
    scene: &'a SceneValue,
    (mats, draws, faces): (&[Mat], &[Draw], &[Face]),
    shadows: Shadows,
    cache: Option<&RenderCache>,
    threads: &crate::par::Threads,
    cancel: crate::cancel::Cancel,
    limits: Option<&Limits>,
    field: &str,
) -> Result<Lighting<'a>, PixlError> {
    let mut lighting = Lighting::of(scene);
    let Shadows::Maps {
        size,
        bias,
        softness,
    } = shadows
    else {
        return Ok(lighting);
    };
    let ball = shadow_ball(scene, draws, cache, threads);
    hold_maps(&lighting.lights, ball, size, limits, field)?;
    // A map holds no camera, bias or softness.
    let key = cache.map(|c| {
        let maps = Some((size, ball));
        let key = maps_key(c, scene, (draws, mats), &lighting.lights, maps, 0);
        (c, key)
    });
    let held = key.and_then(|(cache, key)| cache.state(&key)?.downcast::<HostMaps>().ok());
    let maps = match held {
        Some(maps) => maps,
        None => {
            let mut casters = mats.to_vec();
            let thrown = casting(scene, &mut casters, draws);
            let nothing = Lighting {
                lights: Vec::new(),
                shadows: Vec::new(),
                around: Vec::new(),
            };
            let rect = Rect::new(0, 0, size, size);
            let mut maps = HostMaps::with_capacity(lighting.lights.len());
            for light in &lighting.lights {
                let Some(throw) = light.throw() else {
                    maps.push(None);
                    continue;
                };
                let mut views = Vec::new();
                for camera in shadow::cameras(&throw, ball, size) {
                    cancel.check(field)?;
                    let projector = camera.projector([0.0, 0.0])?;
                    let tris = triangles(&thrown, &casters, &projector, rect, threads, false).0;
                    let bins = binned(&tris, &casters, rect, 0, threads, field)?;
                    let ctx = TileCx {
                        tris: &tris,
                        faces,
                        mats: &casters,
                        lighting: &nothing,
                        mirror: None,
                        p: &projector,
                        offsets: &[[0.5, 0.5]],
                        output: Output::Depth {
                            empty: f32::INFINITY,
                        },
                    };
                    let mut depth = vec![0f32; rect.pixels()];
                    for (r, seen, _) in ctx.tiles(rect, &bins, threads).into_iter().flatten() {
                        crate::graph::value::copy_overlap(&seen, r, &mut depth, rect, 1);
                    }
                    views.push(ShadowView { projector, depth });
                }
                maps.push(Some(Arc::new(views)));
            }
            let maps = Arc::new(maps);
            if let Some((cache, key)) = key {
                let bytes: usize = maps
                    .iter()
                    .flatten()
                    .flat_map(|views| views.iter())
                    .map(|v| std::mem::size_of_val(v) + std::mem::size_of_val(&v.depth[..]))
                    .sum();
                cache.put_state(key, maps.clone(), bytes);
            }
            maps
        }
    };
    for (shadow, views) in lighting.shadows.iter_mut().zip(maps.iter()) {
        *shadow = views.clone().map(|views| Shadow {
            views,
            size,
            bias,
            softness,
        });
    }
    Ok(lighting)
}

fn tile_count(rect: Rect) -> usize {
    rect.width.div_ceil(TILE) as usize * rect.height.div_ceil(TILE) as usize
}

/// Tile `k` of `rect`, in rows.
fn tile_rect(rect: Rect, k: usize) -> Rect {
    let across = rect.width.div_ceil(TILE);
    let (x, y) = (k as u32 % across, k as u32 / across);
    Rect::new(
        rect.x + i64::from(x * TILE),
        rect.y + i64::from(y * TILE),
        TILE.min(rect.width - x * TILE),
        TILE.min(rect.height - y * TILE),
    )
}

/// Every fragment of `scene` through `camera`'s lens centre on `rect`: each
/// coverage sample's, nearest first, down to the first solid one.
#[expect(clippy::too_many_arguments)]
pub(crate) fn deep(
    scene: &SceneValue,
    camera: &CameraValue,
    rect: Rect,
    pattern: SamplePattern,
    shadows: Shadows,
    reflections: Reflections,
    cache: Option<&RenderCache>,
    threads: &crate::par::Threads,
    cancel: crate::cancel::Cancel,
    limits: Option<&Limits>,
    field: &str,
) -> Result<DeepSamples, PixlError> {
    let on = ready(
        scene,
        shadows,
        reflections,
        cache,
        threads,
        cancel,
        limits,
        field,
    )?;
    let offsets = pattern.offsets();
    DeepSamples::holds(rect, offsets.len(), field)?;
    let p = camera.projector([0.0, 0.0])?;
    let tris = triangles(&on.draws, &on.mats, &p, rect, threads, false).0;
    let bins = binned(&tris, &on.mats, rect, offsets.len(), threads, field)?;
    let ctx = TileCx {
        tris: &tris,
        faces: &on.faces,
        mats: &on.mats,
        lighting: &on.lighting,
        mirror: on.mirror.as_ref(),
        p: &p,
        offsets: &offsets,
        output: Output::Colour,
    };
    cancel.check(field)?;
    let total = AtomicU64::new(0);
    #[allow(clippy::type_complexity)]
    let runs: Vec<Result<Vec<(Rect, Vec<DeepFragment>, Vec<u32>)>, PixlError>> =
        par::map_ranges_min(tile_count(rect), 1, threads, |first, count| {
            (first..first + count)
                .map(
                    |k| -> Result<(Rect, Vec<DeepFragment>, Vec<u32>), PixlError> {
                        cancel.check(field)?;
                        let r = tile_rect(rect, k);
                        let (fragments, counts) = ctx.fragments(r, bins.tile(k));
                        DeepSamples::gather(&total, fragments.len(), field)?;
                        Ok((r, fragments, counts))
                    },
                )
                .collect()
        });
    let done = runs.into_iter().collect::<Result<Vec<_>, _>>()?;
    cancel.check(field)?;
    let ns = offsets.len();
    // Where each tile row's samples lie in the picture's.
    let place = |r: Rect, row: usize| {
        (((r.y - rect.y) as usize + row) * rect.width as usize + (r.x - rect.x) as usize) * ns
    };
    let mut counts = vec![0u32; rect.pixels() * ns];
    for (r, _, held) in done.iter().flatten() {
        let across = r.width as usize * ns;
        for (row, held) in held.chunks_exact(across).enumerate() {
            let at = place(*r, row);
            counts[at..at + across].copy_from_slice(held);
        }
    }
    let mut samples = DeepSamples::of_counts(&counts);
    let nothing = DeepFragment {
        depth: 0.0,
        rgb: [0.0; 3],
        alpha: 0.0,
        blend: 0,
    };
    samples.fragments = vec![nothing; total.into_inner() as usize];
    for (r, fragments, held) in done.iter().flatten() {
        let across = r.width as usize * ns;
        let mut taken = 0;
        for (row, held) in held.chunks_exact(across).enumerate() {
            let at = place(*r, row);
            let n: usize = held.iter().map(|c| *c as usize).sum();
            let to = samples.starts[at] as usize;
            samples.fragments[to..to + n].copy_from_slice(&fragments[taken..taken + n]);
            taken += n;
        }
    }
    Ok(samples)
}

/// What of a scene is held already, and so is not made again.
pub(crate) struct Held {
    /// The materials are on the device, in this many words.
    pub materials: Option<usize>,
    /// The faces' table is on the device.
    pub faces: bool,
    /// So are the shadow maps.
    pub maps: bool,
    /// So are the card's meshes.
    pub meshes: bool,
    /// The reflections' tree, on the host.
    pub tree: Option<Arc<Tree>>,
}

/// A scene as the device draws it (`ops/scene.wgsl`).
pub(crate) struct DeviceScene {
    /// The materials' buffer; none where it is held. Where reflections are
    /// traced, the mirror's words follow it.
    pub materials: Option<DeviceMaterials>,
    /// Where the environments begin, and how many they are.
    pub around: [u32; 2],
    pub mirror: Option<DeviceMirror>,
    /// One a lens point.
    pub views: Vec<DeviceView>,
    /// One a shadow map, light after light; empty where the maps are held.
    pub thrown: Vec<DeviceView>,
    /// How many shadow maps there are, drawn here or held.
    pub maps: usize,
    /// Every triangle's normals and texture points, [`SURFACE_WORDS`] each in
    /// scene order: what the views' records of whole triangles refer to. Empty
    /// where it is held.
    pub faces: Vec<u32>,
    /// Whether every word of `faces` is a number.
    pub sound: bool,
    /// What the tables are kept under; none without a cache.
    pub keys: Option<SceneKeys>,
    /// The coverage samples inside a pixel.
    pub offsets: Vec<[f64; 2]>,
    /// What the card draws from; none where no view has it draw.
    pub meshes: Option<DeviceMeshes>,
    /// Whether a texture is read by a filter wider than bilinear.
    pub wide: bool,
    /// Whether any material has a texture.
    pub textured: bool,
    /// Whether shadows are asked for or an environment lights it.
    pub effects: bool,
    /// Whether any material is `Blend`.
    pub blended: bool,
}

/// Every draw of an `Opaque` material as the card's passes read it
/// (`ops/scene_points.wgsl`), whatever the camera: each vertex ([`VERTEX_WORDS`]:
/// its position as the mesh has it, its draw), then each triangle
/// ([`INDEX_WORDS`]: its vertices, wound as the world has it, its draw, its
/// number in the scene), in scene order. Draws are numbered among these.
pub(crate) struct DeviceMeshes {
    /// Empty where they are held.
    pub words: Vec<u32>,
    pub vertices: u32,
    pub triangles: u32,
}

/// What a view's card passes take beside the meshes.
pub(crate) struct DeviceCard {
    /// A draw of the meshes, [`DRAW_WORDS`] each: bit 0 the card draws it in
    /// this view, bit 1 only its front is drawn; its material; world → view,
    /// three rows of four double-singles; world less the origin, the same.
    pub table: Vec<u32>,
    /// The frame's centre from the view rectangle's corner, in pixels.
    pub centre: [f64; 2],
    /// Pixels a view unit ([`Projector::k`]).
    pub k: f64,
    /// The card's depth of a view depth `d`: `(d − z[0]) · z[1]`, in `0..1`.
    pub z: [f32; 2],
    /// The nearest view depth of the boxes drawn; 0 in a flat view.
    pub near: f32,
}

/// What of the materials' buffer no camera is in, so the caller's cache keeps
/// it while the scene stands.
pub(crate) struct DeviceMaterials {
    /// A material in [`MATERIAL_WORDS`] each; an environment in
    /// [`environment::RECORD`] words each; the texels of the host's pictures,
    /// premultiplied, alpha beside its colour; the environments' texels.
    pub words: Vec<u32>,
    /// The pictures that lie on the device: their texels come after `words`,
    /// copied there.
    pub copies: Vec<Copied>,
    /// The textures' halved levels, which come last, made there in order.
    pub levels: Vec<Level>,
    /// The words of all of them, at least one.
    pub len: usize,
}

/// A level of a texture to halve into the next: both in the materials' buffer,
/// `stride` words a texel.
pub(crate) struct Level {
    pub from: u32,
    pub to: u32,
    /// The larger one's size.
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

/// A device picture's texels in the materials' buffer.
pub(crate) struct Copied {
    pub image: Arc<ImageValue>,
    /// Their first word.
    pub at: u32,
    /// Read as numbers: no alpha.
    pub data: bool,
    /// How many blocks of them are marked after them ([`CLEAR_BLOCK`]): none
    /// without an alpha.
    pub blocks: usize,
}

/// A traced reflection as the device draws it.
pub(crate) struct DeviceMirror {
    pub samples: u32,
    pub max_roughness: f32,
    pub bias: f32,
    /// Where the boxes begin in the materials' buffer, 8 words each, the
    /// root first: its end, where `words` are written.
    pub tree: u32,
    /// Where the leaves' triangles begin, 33 words each; `tree` where
    /// there is nothing to meet.
    pub leaves: u32,
    /// The boxes, then the triangles, as the eye has them.
    pub words: Vec<u32>,
    /// What the boxes and triangles were written from, for the caller's cache.
    pub of: Arc<Tree>,
}

/// The scene from one lens point, as one buffer of `len` words: its lights,
/// its triangles ([`TRIANGLE_WORDS`] each), the normals and texture points of
/// the clipped ones, then for each tile where its solid entries start and where
/// its blended ones do (and the last tile's end), the entries' boxes (a word
/// each) and the entries ([`ENTRY_WORDS`] each); then, where shadows are
/// thrown, each light's first map and how many it has, and each map's view
/// ([`shadow::view_words`]); last, the world way through the rectangle's
/// corner and what it gains a pixel right and a pixel down. The host writes
/// `head` and `tail`; the boxes and entries between them are made on the device
/// from `made`, `starts` and `listed` (`ops/scene_expand.wgsl`).
pub(crate) struct DeviceView {
    /// The buffer's words up to its boxes.
    pub head: Vec<u32>,
    /// Its words past its entries.
    pub tail: Vec<u32>,
    /// Each triangle's [`MADE_WORDS`].
    pub made: Vec<u32>,
    /// `head`'s tile starts, and the end.
    pub starts: Vec<u32>,
    /// The triangle of each entry.
    pub listed: Vec<u32>,
    pub len: usize,
    pub lights: u32,
    pub lists: u32,
    pub boxes: u32,
    pub entries: u32,
    /// Where the lights' maps are listed; 0 where none is thrown.
    pub shadows: u32,
    /// Where the three ways for the background begin.
    pub rays: u32,
    pub across: u32,
    /// The tiles its dispatch takes, `[left, top, right, bottom]`: all of
    /// them, and of a shadow map those [`covered`].
    pub tiles: [u32; 4],
    pub perspective: bool,
    pub to_eye: [f32; 3],
    /// Where the card draws part of it: its records follow the `len` words,
    /// [`CARD_WORDS`] a triangle of the meshes.
    pub card: Option<DeviceCard>,
    /// How many of the scene's triangles the card draws, and how many records
    /// the CPU made.
    pub counts: [u32; 2],
}

/// A texture's words in a material (`ops/scene.wgsl`).
const TEXTURE_WORDS: usize = 15;
const MATERIAL_WORDS: usize = 14 + 5 * TEXTURE_WORDS;
/// A triangle's words in a view (`ops/scene.wgsl`): its material, whether its
/// back is seen and whether it is clipped; 1 / w, depths and corners; where its
/// normals and texture points are; its number in the scene.
const TRIANGLE_WORDS: usize = 19;
/// A tile list's entry: the triangle; its edges' values at the tile's corner,
/// then their slopes. Its box of pixels in the tile and which edges it owns lie
/// apart, so a walk reads only those until a pixel is in one.
const ENTRY_WORDS: usize = 10;
/// What a triangle's boxes and entries are made from (`ops/scene_expand.wgsl`):
/// the edges it owns (bits 0 to 2) and whether its back is seen (bit 3); the
/// first and last pixel of its box across, then down, from the view
/// rectangle's corner and kept to its tiles; its screen corners from that
/// corner, x then y, each a double-single.
pub(crate) const MADE_WORDS: usize = 17;
/// A card mesh's vertex, and its triangle ([`DeviceMeshes`]).
pub(crate) const VERTEX_WORDS: usize = 4;
pub(crate) const INDEX_WORDS: usize = 5;
/// A draw's words in a view's table ([`DeviceCard::table`]).
pub(crate) const DRAW_WORDS: usize = 50;
/// A projected vertex (`ops/scene_points.wgsl`): x and y from the view
/// rectangle's corner and the view depth, double-singles; its world point from
/// the origin.
pub(crate) const POINT_WORDS: usize = 9;
/// A card triangle's record (`ops/scene_records.wgsl`): a view's
/// [`TRIANGLE_WORDS`], then its screen corners as [`MADE_WORDS`] has them.
pub(crate) const CARD_WORDS: usize = TRIANGLE_WORDS + 12;
/// A traced triangle: its material, its number, whether only its front is met,
/// its corners and [`SURFACE_WORDS`].
const LEAF_WORDS: usize = 12 + SURFACE_WORDS;
/// A triangle's normals and both sets of texture points.
const SURFACE_WORDS: usize = 21;

fn floats(v: impl IntoIterator<Item = f64>) -> impl Iterator<Item = u32> {
    v.into_iter().map(|v| (v as f32).to_bits())
}

/// `v` as a double-single's words, high then low.
fn pair(v: f64) -> [u32; 2] {
    let hi = v as f32;
    [hi.to_bits(), ((v - f64::from(hi)) as f32).to_bits()]
}

/// `scene` through `camera` onto `rect`, clipped, culled and binned by the
/// code [`render`] runs, less what `held` answers is held under the keys of
/// `kept`'s cache and device; refused where a view takes more than `most`
/// words.
#[expect(clippy::too_many_arguments)]
pub(crate) fn device(
    scene: &SceneValue,
    camera: &CameraValue,
    rect: Rect,
    pattern: SamplePattern,
    shadows: Shadows,
    reflections: Reflections,
    output: Output,
    // Whether the materials hold their textures' halved levels.
    mips: bool,
    kept: Option<(&RenderCache, NodeKey, u64)>,
    held: impl FnOnce(Option<&SceneKeys>) -> Held,
    threads: &par::Threads,
    cancel: crate::cancel::Cancel,
    (most, side): (usize, u32),
    limits: Option<&Limits>,
    field: &str,
) -> Result<DeviceScene, PixlError> {
    let cache = kept.map(|k| k.0);
    let size = match shadows {
        Shadows::None => 0,
        Shadows::Maps { size, .. } => size,
    };
    let traced = matches!(reflections, Reflections::Traced { .. });
    let stood = kept.map(|(c, scene, device)| {
        let of = (scene.0, size, traced, mips);
        (c, NodeKey::part("Scene.standing", &of, device))
    });
    let standing = stood.and_then(|(c, key)| c.state(&key)?.downcast::<Standing>().ok());
    let boxes = standing.as_ref().map(|s| s.boxes.as_slice());
    let (mut mats, draws) = gather(scene, (cache, boxes), threads, |image, data| {
        Ok((image, data))
    })?;
    // The card's meshes: the draws of an `Opaque` material, in every view.
    let meshed: Vec<bool> = draws
        .iter()
        .map(|d| mats[d.2].alpha_mode == AlphaMode::Opaque)
        .collect();
    // Always made, so that a view's materials are the same with shadows and
    // without.
    let casters = casting(scene, &mut mats, &draws);
    let lighting = Lighting::of(scene);
    let lights = &lighting.lights;
    let fitted = match shadows {
        Shadows::None => None,
        Shadows::Maps { size, .. } => {
            let ball = match standing.as_ref().and_then(|s| s.fitted) {
                Some((_, ball)) => ball,
                None => shadow_ball(scene, &draws, cache, threads),
            };
            hold_maps(lights, ball, size, limits, field)?;
            Some((size, ball))
        }
    };
    let thrown: Vec<Vec<Projector>> = match fitted {
        None => Vec::new(),
        Some((size, ball)) => lights
            .iter()
            .map(|l| {
                let cameras = l.throw().map(|t| shadow::cameras(&t, ball, size));
                let cameras = cameras.into_iter().flatten();
                cameras.map(|c| c.projector([0.0, 0.0])).collect()
            })
            .collect::<Result<_, PixlError>>()?,
    };
    let keys = match (&standing, kept) {
        (Some(s), _) => Some(s.keys),
        (None, None) => None,
        (None, Some((cache, _, device))) => {
            let drawn = (draws.as_slice(), mats.as_slice());
            let keys = scene_keys(
                cache,
                scene,
                drawn,
                lights,
                fitted,
                reflections,
                mips,
                device,
            );
            if let Some((_, key)) = stood {
                let boxes: Vec<_> = draws.iter().map(|d| d.4).collect();
                let bytes = std::mem::size_of::<Standing>() + std::mem::size_of_val(&boxes[..]);
                let made = Standing {
                    boxes,
                    fitted,
                    keys,
                };
                cache.put_state(key, Arc::new(made), bytes);
            }
            Some(keys)
        }
    };
    let held = held(keys.as_ref());
    let lens = match output {
        Output::Colour => camera.lens_points(),
        Output::Depth { .. } => vec![[0.0, 0.0]],
    };
    // Every world point, in every view, is taken relative to the camera's eye
    // (a flat view's first corner), so f32 holds what is near it.
    let pinhole = camera.projector([0.0, 0.0])?;
    let corner = draws.first().and_then(|(world, mesh, ..)| {
        let first = mesh.positions.first()?;
        Some(point(world, first.map(f64::from)))
    });
    let origin = match pinhole.perspective {
        true => pinhole.eye,
        false => corner.unwrap_or([0.0; 3]),
    };
    let views = lens
        .into_iter()
        .map(|l| {
            cancel.check(field)?;
            let p = camera.projector(l)?;
            let seen = (lights.as_slice(), thrown.as_slice());
            let fits = rect.width.max(rect.height) <= side;
            let card = matches!(output, Output::Colour) && fits;
            device_view(
                &draws, &mats, &meshed, seen, &p, origin, rect, card, threads, most, field,
            )
        })
        .collect::<Result<Vec<DeviceView>, PixlError>>()?;
    let maps: usize = thrown.iter().map(Vec::len).sum();
    let square = match shadows {
        Shadows::None => rect,
        Shadows::Maps { size, .. } => Rect::new(0, 0, size, size),
    };
    // The card finds a map's opaque triangles where a map fits its target, and
    // the numbers it finds, a plane of rows of a multiple of 64 past the maps,
    // fit the scratch with them.
    let plane = u64::from(square.width.next_multiple_of(64)) * u64::from(square.height);
    let found = maps as u64 * square.pixels() as u64 + plane;
    let card_maps = square.width <= side && found <= most as u64;
    let thrown = thrown
        .iter()
        .flatten()
        .filter(|_| !held.maps)
        .map(|p| {
            cancel.check(field)?;
            let view = device_view(
                &casters,
                &mats,
                &meshed,
                (&[], &[]),
                p,
                origin,
                square,
                card_maps,
                threads,
                most,
                field,
            )?;
            Ok::<_, PixlError>(DeviceView {
                tiles: covered(&casters, p, square.width),
                ..view
            })
        })
        .collect::<Result<Vec<DeviceView>, PixlError>>()?;
    let meshes = views
        .iter()
        .chain(&thrown)
        .any(|v| v.card.is_some())
        .then(|| device_meshes(&draws, &mats, held.meshes, most, field))
        .transpose()?;
    let around = [
        (mats.len() * MATERIAL_WORDS) as u32,
        lighting.around.len() as u32,
    ];
    let (materials, len) = match held.materials {
        Some(len) => (None, len),
        None => {
            let made = device_materials(&mats, &lighting.around, mips, threads, most, field)?;
            let len = made.len;
            (Some(made), len)
        }
    };
    let standing = || Arc::new(faces(&draws, threads));
    let traced = mirror(reflections, held.tree.clone(), standing)
        .map(|m| {
            let boxes = m.tree.bvh.boxes.len() * 8;
            let order = &m.tree.bvh.order;
            let all = boxes + order.len() * LEAF_WORDS;
            if len + all > most {
                return Err(PixlError::invalid(
                    &format!("{field}.reflections"),
                    "the scene's materials and triangles are more than one GPU buffer binds",
                ));
            }
            let mut words = Vec::with_capacity(all);
            for b in &m.tree.bvh.boxes {
                words.extend(floats(sub(b.low, origin)));
                words.push(b.first);
                words.extend(floats(sub(b.high, origin)));
                words.push(b.count);
            }
            words.resize(all, 0);
            par::for_each_run_min(
                &mut words[boxes..],
                LEAF_WORDS,
                par::MIN_UNITS_PER_RUN,
                threads,
                |first, run| {
                    let leaves = run.as_chunks_mut::<LEAF_WORDS>().0;
                    for (&i, to) in order[first..].iter().zip(leaves) {
                        let f = &m.tree.faces[i as usize];
                        let front = u32::from(mats[f.mat].faces == Faces::Front);
                        let leaf = [(f.mat * MATERIAL_WORDS) as u32, i, front]
                            .into_iter()
                            .chain(floats(corner_offsets(f.world, origin)))
                            .chain(surface_words(f));
                        for (to, word) in to.iter_mut().zip(leaf) {
                            *to = word;
                        }
                    }
                },
            );
            Ok(DeviceMirror {
                samples: m.samples,
                max_roughness: m.max_roughness as f32,
                bias: m.bias as f32,
                tree: len as u32,
                leaves: (len + boxes) as u32,
                words,
                of: m.tree,
            })
        })
        .transpose()?;
    let table = match held.faces {
        true => Surfaces {
            words: Vec::new(),
            sound: true,
        },
        false => surface_table(scene, &draws, kept.map(|k| k.0), threads),
    };
    Ok(DeviceScene {
        materials,
        around,
        mirror: traced,
        views,
        thrown,
        maps,
        faces: table.words,
        sound: table.sound,
        keys,
        meshes,
        wide: mats.iter().flat_map(|m| &m.textures).any(|(_, s)| {
            !matches!(
                s.resampler,
                crate::request::Resampler::Nearest | crate::request::Resampler::Bilinear
            )
        }),
        textured: mats.iter().any(|m| !m.textures.is_empty()),
        effects: !matches!(shadows, Shadows::None) || !lighting.around.is_empty(),
        blended: mats.iter().any(|m| m.alpha_mode == AlphaMode::Blend),
        offsets: match output {
            Output::Colour => pattern.offsets(),
            Output::Depth { .. } => SamplePattern::Centre.offsets(),
        },
    })
}

/// The card's meshes of `draws` ([`DeviceMeshes`]), their words unless `held`.
fn device_meshes<T>(
    draws: &[Draw],
    mats: &[Mat<T>],
    held: bool,
    most: usize,
    field: &str,
) -> Result<DeviceMeshes, PixlError> {
    // Each opaque draw with its first triangle's number in the scene.
    let mut number = 0;
    let solid: Vec<(&Draw, usize)> = draws
        .iter()
        .filter_map(|d| {
            let first = number;
            number += triangle_count(d);
            (mats[d.2].alpha_mode == AlphaMode::Opaque).then_some((d, first))
        })
        .collect();
    let vertices: usize = solid.iter().map(|(d, _)| d.1.positions.len()).sum();
    let triangles: usize = solid.iter().map(|(d, _)| triangle_count(d)).sum();
    let len = vertices * VERTEX_WORDS + triangles * INDEX_WORDS;
    // A projected vertex is the larger of the two a vertex becomes.
    if len.max(vertices * POINT_WORDS) > most {
        return Err(PixlError::invalid(
            &format!("{field}.scene"),
            "its meshes are more than one GPU buffer binds",
        ));
    }
    let mut words = Vec::new();
    if !held {
        words.reserve(len);
        for (draw, ((_, g, ..), _)) in (0u32..).zip(&solid) {
            for [x, y, z] in &g.positions {
                words.extend([x.to_bits(), y.to_bits(), z.to_bits(), draw]);
            }
        }
        // Each fits a word: `most` bounds the vertices, `MAX_TRIANGLES` the
        // triangles.
        let mut base = 0u32;
        for (draw, ((world, g, ..), first)) in (0u32..).zip(&solid) {
            let ids = wound(world, g);
            for k in 0..g.indices.len() / 3 {
                words.extend(ids(k).map(|i| base + i));
                words.extend([draw, (first + k) as u32]);
            }
            base += g.positions.len() as u32;
        }
    }
    Ok(DeviceMeshes {
        words,
        vertices: vertices as u32,
        triangles: triangles as u32,
    })
}

/// The card's part of a view through `p` of `rect`, where `meshed` says which
/// of `draws` are in its meshes and `carded` which of those it draws here.
fn device_card<T>(
    draws: &[Draw],
    mats: &[Mat<T>],
    (meshed, carded): (&[bool], &[bool]),
    p: &Projector,
    origin: V3,
    rect: Rect,
) -> DeviceCard {
    let mut table = Vec::with_capacity(draws.len() * DRAW_WORDS);
    // The nearest and farthest view depth of the boxes drawn.
    let (mut near, mut far) = (f64::INFINITY, f64::NEG_INFINITY);
    for ((world, _, mat, _, [low, top]), (&meshed, &by_card)) in
        draws.iter().zip(meshed.iter().zip(carded))
    {
        if !meshed {
            continue;
        }
        let to_view = mul(&p.view, world);
        if by_card {
            for k in 0..8 {
                let at = [0, 1, 2].map(|c| if k >> c & 1 == 0 { low[c] } else { top[c] });
                let depth = -point(&to_view, at)[2];
                (near, far) = (near.min(depth), far.max(depth));
            }
        }
        let front = u32::from(mats[*mat].faces == Faces::Front);
        table.extend([
            u32::from(by_card) | front << 1,
            (mat * MATERIAL_WORDS) as u32,
        ]);
        let rows = |m: [f64; 16], from: V3| {
            (0..3).flat_map(move |r| [m[r], m[4 + r], m[8 + r], m[12 + r] - from[r]])
        };
        let both = rows(to_view, [0.0; 3]).chain(rows(*world, origin));
        table.extend(both.flat_map(pair));
    }
    // A power of two scales every f32 depth exactly, so what the card compares
    // is what the kernel does. A flat view's depth may be below 0: it is
    // counted from the nearest box.
    let from = if p.perspective { 0.0 } else { near };
    let span = (far - from).max(1e-30);
    let z = [
        from as f32,
        0.5f64.powi(span.log2().ceil() as i32 + 1) as f32,
    ];
    DeviceCard {
        table,
        centre: [p.centre[0] - rect.x as f64, p.centre[1] - rect.y as f64],
        k: p.k,
        z,
        near: if p.perspective { near as f32 } else { 0.0 },
    }
}

/// The tiles of a `size` × `size` map through `p` that a caster's box reaches,
/// as `[left, top, right, bottom]`, a texel to spare: no other tile lists a
/// triangle or has one marked by the card. All of them where a box reaches
/// behind the near plane of a perspective view; none where the boxes lie off
/// the map.
fn covered(casters: &[Draw], p: &Projector, size: u32) -> [u32; 4] {
    let all = size.div_ceil(TILE);
    let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for (world, .., [from, to]) in casters {
        let to_view = mul(&p.view, world);
        for k in 0..8 {
            let at = [0, 1, 2].map(|c| if k >> c & 1 == 0 { from[c] } else { to[c] });
            let v = point(&to_view, at);
            let depth = -v[2];
            if p.perspective && (depth.is_nan() || depth < p.near) {
                return [0, 0, all, all];
            }
            let (xy, ..) = p.project(v);
            low = [0, 1].map(|c| low[c].min(xy[c]));
            high = [0, 1].map(|c| high[c].max(xy[c]));
        }
    }
    let side = f64::from(size);
    let first = low.map(|v| (v - 1.0).floor().clamp(0.0, side) as u32);
    let past = high.map(|v| (v + 1.0).ceil().clamp(0.0, side) as u32);
    if first[0] >= past[0] || first[1] >= past[1] {
        return [0; 4];
    }
    [
        first[0] / TILE,
        first[1] / TILE,
        past[0].div_ceil(TILE),
        past[1].div_ceil(TILE),
    ]
}

/// A side of the blocks of texels the device marks as clear or not
/// (`ops/scene_clear.wgsl`).
const CLEAR_BLOCK: u32 = 8;

fn clear_blocks(rect: Rect) -> usize {
    let [across, down] = [rect.width, rect.height].map(|v| v.div_ceil(CLEAR_BLOCK) as usize);
    across * down
}

/// The materials' buffer of `mats` and the environments `around` them: its
/// layout first, refused past `most` words before any of it is made, then the
/// host's texels written on `threads`.
fn device_materials(
    mats: &[Mat<Picture>],
    around: &[Around],
    mips: bool,
    threads: &par::Threads,
    most: usize,
    field: &str,
) -> Result<DeviceMaterials, PixlError> {
    // Each picture once, as it is first met.
    let mut pictures: Vec<Picture> = Vec::new();
    let mut numbers = HashMap::new();
    for &(picture, _) in mats.iter().flat_map(|m| &m.textures) {
        numbers.entry(picture_key(picture)).or_insert_with(|| {
            pictures.push(picture);
            pictures.len() - 1
        });
    }
    // A texel's words: its colour, and its alpha where it is read.
    let stride = |(image, data): Picture| {
        usize::from(image.channels) + usize::from(image.alpha.is_some() && !data)
    };
    let on_host = |p: Picture| matches!(p.0.rgb, Pixels::Cpu(_));
    // After a device picture's texels, a word a block of those with an alpha.
    let blocks = |p: Picture| match !on_host(p) && stride(p) > usize::from(p.0.channels) {
        true => clear_blocks(p.0.rect),
        false => 0,
    };
    let size = |p: Picture| p.0.rect.pixels() * stride(p) + blocks(p);
    let records = mats.len() * MATERIAL_WORDS + around.len() * environment::RECORD;
    let (mut host, mut copied) = (0, 0);
    for &p in &pictures {
        *if on_host(p) { &mut host } else { &mut copied } += size(p);
    }
    let lit: usize = around.iter().map(|a| a.light.texel_words()).sum();
    // The textures some material filters: a `Nearest` one takes no levels.
    let filtered: HashSet<(usize, bool)> = mats
        .iter()
        .flat_map(|m| &m.textures)
        .filter(|(_, s)| mips && crate::warp::support_of(s.resampler).is_some_and(|k| k != 0))
        .map(|&(p, _)| picture_key(p))
        .collect();
    let halved = |rect: Rect| {
        let mut size = (rect.width, rect.height);
        std::iter::from_fn(move || {
            (size.0 > 1 || size.1 > 1).then(|| {
                let from = size;
                size = ((size.0 / 2).max(1), (size.1 / 2).max(1));
                (from, size)
            })
        })
    };
    let leveled: usize = pictures
        .iter()
        .filter(|&&p| filtered.contains(&picture_key(p)))
        .map(|&p| {
            let texels: usize = halved(p.0.rect)
                .map(|(_, (w, h))| w as usize * h as usize)
                .sum();
            texels * stride(p)
        })
        .sum();
    let len = (records + host + lit + copied + leveled).max(1);
    if len > most {
        return Err(PixlError::invalid(
            &format!("{field}.scene"),
            format!("its materials and textures are {len} words, and one GPU buffer binds {most}"),
        ));
    }
    // The host's after the records, the device's after all that is written.
    let (mut next_host, mut next_device) = (records, records + host + lit);
    let at: Vec<usize> = pictures
        .iter()
        .map(|&p| {
            let next = match on_host(p) {
                true => &mut next_host,
                false => &mut next_device,
            };
            let at = *next;
            *next += size(p);
            at
        })
        .collect();
    // Each filtered picture's levels, after everything else.
    let mut levels = Vec::new();
    let mut next_level = records + host + lit + copied;
    let level_at: Vec<usize> = pictures
        .iter()
        .zip(&at)
        .map(|(&p, &at)| {
            if !filtered.contains(&picture_key(p)) {
                return 0;
            }
            let first = next_level;
            let mut from = at;
            for ((width, height), (w, h)) in halved(p.0.rect) {
                // Every place is below `len`, which `most` bounds.
                levels.push(Level {
                    from: from as u32,
                    to: next_level as u32,
                    width,
                    height,
                    stride: stride(p) as u32,
                });
                from = next_level;
                next_level += w as usize * h as usize * stride(p);
            }
            if from == at { 0 } else { first }
        })
        .collect();
    let mut words = vec![0; (records + host).max(1)];
    words.reserve(lit);
    let mut copies = Vec::new();
    for (&p, &at) in pictures.iter().zip(&at) {
        let (image, data) = p;
        if !on_host(p) {
            copies.push(Copied {
                image: image.clone(),
                at: at as u32,
                data,
                blocks: blocks(p),
            });
            continue;
        }
        let rgb = image.rgb.cpu()?;
        let alpha = match &image.alpha {
            Some(a) if !data => Some(a.cpu()?),
            Some(_) | None => None,
        };
        let (ch, stride) = (usize::from(image.channels), stride(p));
        par::for_each_run_min(
            &mut words[at..at + size(p)],
            stride,
            par::MIN_UNITS_PER_RUN,
            threads,
            |first, run| {
                for (k, to) in (first..).zip(run.chunks_exact_mut(stride)) {
                    // `Texels::of`: colour premultiplied by alpha.
                    let by = alpha.map_or(1.0, |a| a[k]);
                    for (to, v) in to.iter_mut().zip(&rgb[k * ch..][..ch]) {
                        *to = (v * by).to_bits();
                    }
                    if let Some(a) = alpha {
                        to[ch] = a[k].to_bits();
                    }
                }
            },
        );
    }
    for (k, a) in around.iter().enumerate() {
        let first = words.len();
        let shown = a.background == EnvironmentBackground::Shown;
        let record = a.light.words(&a.into, shown, first, &mut words);
        words[mats.len() * MATERIAL_WORDS + k * environment::RECORD..][..environment::RECORD]
            .copy_from_slice(&record);
    }
    for (number, m) in mats.iter().enumerate() {
        let (mode, cutoff) = match m.alpha_mode {
            AlphaMode::Opaque => (0, 0.0),
            AlphaMode::Mask { cutoff } => (1, cutoff),
            AlphaMode::Blend => (2, 0.0),
        };
        let (shading, metallic, roughness, emissive) = match *m.shading {
            Shading::Unlit => (0, 0.0, 0.0, [0.0; 3]),
            // The kernel's word: 1 lit, 2 lit with no shadow falling on it.
            Shading::MetallicRoughness {
                metallic,
                roughness,
                emissive,
            } => (
                if m.receives { 1 } else { 2 },
                metallic,
                roughness,
                emissive,
            ),
        };
        let mut record = Vec::with_capacity(MATERIAL_WORDS);
        record.extend(m.base.map(f32::to_bits));
        record.extend([m.alpha.to_bits(), mode, cutoff.to_bits(), shading]);
        record.extend([metallic, roughness].map(f32::to_bits));
        record.extend(emissive.map(f32::to_bits));
        let places = [
            m.base_texture,
            m.maps.metallic_roughness,
            m.maps.normal.map(|(k, _)| k),
            m.maps.occlusion.map(|(k, _)| k),
            m.maps.emissive,
        ];
        record.extend(
            places
                .into_iter()
                .flat_map(|k| match k.map(|k| &m.textures[k]) {
                    None => [0; TEXTURE_WORDS],
                    Some(&(picture, s)) => {
                        let at = at[numbers[&picture_key(picture)]];
                        let (image, _) = picture;
                        let alpha = stride(picture) > usize::from(image.channels);
                        let mode = |w: TextureWrap| match w {
                            TextureWrap::ClampToEdge => 0,
                            TextureWrap::Repeat => 1,
                            TextureWrap::MirroredRepeat => 2,
                        };
                        // Coordinates to texels: a row for each axis.
                        let (width, height) = (image.rect.width, image.rect.height);
                        let size = [width, height].map(f64::from);
                        let rows = s.coordinates.rows();
                        let mut words = [0; TEXTURE_WORDS];
                        words[..8].copy_from_slice(&[
                            at as u32,
                            width,
                            height,
                            stride(picture) as u32,
                            u32::from(alpha) + u32::from(blocks(picture) > 0),
                            crate::warp::support_of(s.resampler).unwrap_or(0) as u32,
                            mode(s.wrap[0]),
                            mode(s.wrap[1]),
                        ]);
                        let texels = (0..6).map(|k| rows[k / 3][k % 3] * size[k / 3]);
                        for (to, v) in words[8..14].iter_mut().zip(floats(texels)) {
                            *to = v;
                        }
                        // The set, and from bit 1 where its levels begin:
                        // none where this material reads it `Nearest`.
                        let nearest = crate::warp::support_of(s.resampler).unwrap_or(0) == 0;
                        let levels = match nearest {
                            true => 0,
                            false => level_at[numbers[&picture_key(picture)]],
                        };
                        words[14] = s.coordinates.set as u32 | (levels as u32) << 1;
                        words
                    }
                }),
        );
        let by = |map: Option<(usize, f64)>| (map.map_or(0.0, |(_, by)| by) as f32).to_bits();
        record.extend([by(m.maps.normal), by(m.maps.occlusion)]);
        words[number * MATERIAL_WORDS..][..MATERIAL_WORDS].copy_from_slice(&record);
    }
    Ok(DeviceMaterials {
        words,
        copies,
        levels,
        len,
    })
}

/// A triangle's corners as `ops/scene.wgsl` reads them: places from `origin`.
fn corner_offsets(world: [V3; 3], origin: V3) -> impl Iterator<Item = f64> {
    world.into_iter().flat_map(move |v| sub(v, origin))
}

/// A face's normals and both sets of texture points, as the device reads them:
/// no camera is in them.
fn surface_words(f: &Face) -> impl Iterator<Item = u32> {
    floats(f.normal.into_iter().flatten()).chain(floats(f.uv.into_iter().flatten().flatten()))
}

#[expect(clippy::too_many_arguments)]
fn device_view<T: Sync>(
    draws: &[Draw],
    mats: &[Mat<T>],
    meshed: &[bool],
    (lights, thrown): (&[WorldLight], &[Vec<Projector>]),
    p: &Projector,
    origin: V3,
    rect: Rect,
    card: bool,
    threads: &par::Threads,
    most: usize,
    field: &str,
) -> Result<DeviceView, PixlError> {
    let (tris, carded) = triangles(draws, mats, p, rect, threads, card);
    let bins = binned(&tris, mats, rect, 0, threads, field)?;
    let mut tail = Vec::new();
    let mut first = 0;
    for maps in thrown {
        tail.extend([first, maps.len() as u32]);
        first += maps.len() as u32;
    }
    for map in thrown.iter().flatten() {
        tail.extend(shadow::view_words(map, origin));
    }
    let ways = tail.len();
    let corner = p.through([rect.x as f64, rect.y as f64]);
    let along = |x: f64, y: f64| sub(p.through([rect.x as f64 + x, rect.y as f64 + y]), corner);
    for way in [corner, along(1.0, 0.0), along(0.0, 1.0)] {
        tail.extend(floats(direction(&p.world, way)));
    }

    // Every part's size is known, so each is written once, where it stays.
    let lamps: Vec<u32> = lights.iter().flat_map(|l| l.words(origin)).collect();
    let clipped = tris
        .onward(0)
        .filter(|t| matches!(t.part, Part::Clipped(..)))
        .count();
    let surfaces = lamps.len() + tris.len * TRIANGLE_WORDS;
    let lists = surfaces + clipped * SURFACE_WORDS;
    let boxes = lists + bins.starts.len();
    let entries = boxes + bins.listed.len();
    let end = entries + bins.listed.len() * ENTRY_WORDS;
    let card = carded
        .iter()
        .any(|&c| c)
        .then(|| device_card(draws, mats, (meshed, &carded), p, origin, rect));
    // The card's records are one a triangle of its meshes. A caster the card
    // draws is among them: it casts as `Opaque` only by an `Opaque` material.
    let (mut records_held, mut by_card) = (0, 0);
    for (d, (&m, &c)) in draws.iter().zip(meshed.iter().zip(&carded)) {
        if card.is_some() && m {
            records_held += triangle_count(d) * CARD_WORDS;
        }
        if c {
            by_card += triangle_count(d);
        }
    }
    if end + tail.len() + records_held > most {
        return Err(PixlError::invalid(
            &format!("{field}.scene"),
            "its triangles and tile lists are more than the device binds; render a smaller region or on the CPU",
        ));
    }
    let mut head = vec![0u32; boxes];
    let (to_records, starts) = head.split_at_mut(lists);
    starts.copy_from_slice(&bins.starts);
    let (to_records, own) = to_records.split_at_mut(surfaces);
    let (to_lights, records) = to_records.split_at_mut(lamps.len());
    to_lights.copy_from_slice(&lamps);

    par::for_each_run_min(
        records,
        TRIANGLE_WORDS,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            let places = run.as_chunks_mut::<TRIANGLE_WORDS>().0;
            for (to, t) in places.iter_mut().zip(tris.onward(first)) {
                let back = u32::from(t.area > 0.0);
                // A clipped triangle's own surface is placed after the records.
                let (cut, surface, number) = match t.part {
                    Part::Whole(number) => (0, number * SURFACE_WORDS as u32, number),
                    Part::Clipped(number, _) => (1 << 1, 0, number),
                };
                // The weights are a ratio, so any one scale of 1 / w serves.
                let most = t.inv_w.iter().fold(0f64, |m, v| m.max(v.abs()));
                let record = [(t.mat * MATERIAL_WORDS) as u32, back | cut]
                    .into_iter()
                    .chain(floats(t.inv_w.map(|v| v / most)))
                    .chain(floats(t.depth))
                    .chain(floats(corner_offsets(t.world, origin)))
                    .chain([surface, number]);
                for (to, word) in to.iter_mut().zip(record) {
                    *to = word;
                }
            }
        },
    );
    let cut = tris
        .onward(0)
        .enumerate()
        .filter_map(|(i, t)| match &t.part {
            Part::Clipped(_, own) => Some((i, own)),
            Part::Whole(_) => None,
        });
    let places = own.as_chunks_mut::<SURFACE_WORDS>().0;
    for (k, ((i, face), to)) in cut.zip(places).enumerate() {
        records[i * TRIANGLE_WORDS + 17] = (surfaces + k * SURFACE_WORDS) as u32;
        for (to, word) in to.iter_mut().zip(surface_words(face)) {
            *to = word;
        }
    }
    let across = rect.width.div_ceil(TILE);
    // The last pixel of the tiles, across and down.
    let last = [across, rect.height.div_ceil(TILE)].map(|n| f64::from(n * TILE - 1));
    let mut made = vec![0u32; tris.len * MADE_WORDS];
    par::for_each_run_min(
        &mut made,
        MADE_WORDS,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            let places = run.as_chunks_mut::<MADE_WORDS>().0;
            for (to, t) in places.iter_mut().zip(tris.onward(first)) {
                let owns = (0..3).fold(0, |bits, k| {
                    bits | u32::from(Edge::of(t, EDGES[k]).owns()) << k
                });
                // The pixels `TileCx::seen` walks for it.
                let [x0, y0, x1, y1] = t.bounds();
                let pixel =
                    |v: f64, from: i64, last: f64| (v - from as f64).clamp(0.0, last) as u32;
                let held = [
                    owns | u32::from(t.area > 0.0) << 3,
                    pixel(x0.floor(), rect.x, last[0]),
                    pixel(x1.ceil() - 1.0, rect.x, last[0]),
                    pixel(y0.floor(), rect.y, last[1]),
                    pixel(y1.ceil() - 1.0, rect.y, last[1]),
                ];
                let corners =
                    t.xy.into_iter()
                        .flat_map(|[x, y]| [x - rect.x as f64, y - rect.y as f64])
                        .flat_map(pair);
                for (to, word) in to.iter_mut().zip(held.into_iter().chain(corners)) {
                    *to = word;
                }
            }
        },
    );
    let shadows = match thrown.is_empty() {
        true => 0,
        false => end as u32,
    };
    let rays = (end + ways) as u32;
    Ok(DeviceView {
        tiles: [0, 0, across, rect.height.div_ceil(TILE)],
        len: end + tail.len(),
        head,
        tail,
        made,
        starts: bins.starts,
        listed: bins.listed,
        shadows,
        rays,
        lights: lights.len() as u32,
        lists: lists as u32,
        boxes: boxes as u32,
        entries: entries as u32,
        across,
        card,
        // At most `MAX_TRIANGLES`, clipped into a few each.
        counts: [by_card as u32, tris.len as u32],
        perspective: p.perspective,
        to_eye: match p.perspective {
            true => sub(p.eye, origin).map(|v| v as f32),
            false => unit(p.eye).map(|v| v as f32),
        },
    })
}

/// A finished tile: its rectangle, colour and alpha.
type TileOut = (Rect, Vec<f32>, Vec<f32>);

/// What the coverage samples of a tile see: the nearest solid depth and its
/// triangle, and the blended fragments in front of it, by sample and then
/// farthest first.
struct Seen {
    zbuf: Vec<f64>,
    frag: Vec<Option<u32>>,
    pending: Vec<Pending>,
    /// One a texture, by material.
    samplers: Vec<Vec<PointSampler>>,
}

struct TileCx<'a> {
    tris: &'a Tris,
    /// The surfaces of the whole ones.
    faces: &'a [Face],
    mats: &'a [Mat<'a>],
    lighting: &'a Lighting<'a>,
    mirror: Option<&'a Mirror>,
    p: &'a Projector,
    offsets: &'a [[f64; 2]],
    output: Output,
}

impl TileCx<'_> {
    /// Every tile of `rect`, in runs.
    fn tiles(&self, rect: Rect, bins: &Bins, threads: &crate::par::Threads) -> Vec<Vec<TileOut>> {
        par::map_ranges_min(tile_count(rect), 1, threads, |first, count| {
            (first..first + count)
                .map(|k| {
                    let r = tile_rect(rect, k);
                    let (c, a) = self.tile(r, bins.tile(k));
                    (r, c, a)
                })
                .collect()
        })
    }

    /// Which fragments each coverage sample of a tile sees.
    fn seen(&self, r: Rect, bin: &[u32]) -> Seen {
        let ns = self.offsets.len();
        let px = r.pixels();
        let mut zbuf = vec![f64::INFINITY; px * ns];
        let mut frag: Vec<Option<u32>> = vec![None; px * ns];
        let mut pending: Vec<Pending> = Vec::new();
        let mut samplers: Vec<Vec<PointSampler>> = self
            .mats
            .iter()
            .map(|m| {
                m.textures
                    .iter()
                    .map(|(_, s)| PointSampler::new(s.resampler))
                    .collect()
            })
            .collect();
        let colour_pass = matches!(self.output, Output::Colour);
        for &ti in bin {
            let t = &self.tris[ti as usize];
            let m = &self.mats[t.mat];
            let [x0, y0, x1, y1] = t.bounds();
            let i0 = ((x0.floor() as i64).max(r.x) - r.x) as usize;
            let i1 = ((x1.ceil() as i64).min(r.right()) - r.x).max(0) as usize;
            let j0 = ((y0.floor() as i64).max(r.y) - r.y) as usize;
            let j1 = ((y1.ceil() as i64).min(r.bottom()) - r.y).max(0) as usize;
            for j in j0..j1.min(r.height as usize) {
                for i in i0..i1.min(r.width as usize) {
                    for (s, o) in self.offsets.iter().enumerate() {
                        let q = [
                            (r.x + i as i64) as f64 + o[0],
                            (r.y + j as i64) as f64 + o[1],
                        ];
                        let (w, inside) = weights(t, q);
                        if !inside {
                            continue;
                        }
                        let d = depth_at(t, &w);
                        if !(d.is_finite() && d >= self.p.near && d <= self.p.far) {
                            continue;
                        }
                        let k = (j * r.width as usize + i) * ns + s;
                        match m.alpha_mode {
                            AlphaMode::Blend => {
                                if colour_pass {
                                    pending.push(Pending {
                                        sample: k,
                                        depth: d,
                                        tri: ti,
                                    });
                                }
                            }
                            AlphaMode::Opaque | AlphaMode::Mask { .. } => {
                                if d >= zbuf[k] {
                                    continue;
                                }
                                if let AlphaMode::Mask { cutoff } = m.alpha_mode {
                                    let near = beside(t, q);
                                    let own = &mut samplers[t.mat];
                                    let f = t.face(self.faces);
                                    let (_, a) = surface_colour(f, m, &near, &w, own);
                                    if a < cutoff {
                                        continue;
                                    }
                                }
                                zbuf[k] = d;
                                frag[k] = Some(ti);
                            }
                        }
                    }
                }
            }
        }
        // Blended fragments in front of the opaque one, back to front.
        pending.retain(|f| f.depth < zbuf[f.sample]);
        pending.sort_by(|a, b| {
            a.sample
                .cmp(&b.sample)
                .then(b.depth.total_cmp(&a.depth))
                .then(
                    self.tris[a.tri as usize]
                        .order
                        .cmp(&self.tris[b.tri as usize].order),
                )
                .then(a.tri.cmp(&b.tri))
        });
        Seen {
            zbuf,
            frag,
            pending,
            samplers,
        }
    }

    /// Where coverage sample `k` of tile `r` sits.
    fn spot(&self, r: Rect, k: usize) -> [f64; 2] {
        let ns = self.offsets.len();
        let (pix, o) = (k / ns, self.offsets[k % ns]);
        [
            (r.x + (pix % r.width as usize) as i64) as f64 + o[0],
            (r.y + (pix / r.width as usize) as i64) as f64 + o[1],
        ]
    }

    /// The colour and alpha of triangle `tri` at coverage sample `k` of
    /// tile `r`.
    fn shaded(
        &self,
        r: Rect,
        k: usize,
        tri: u32,
        samplers: &mut [Vec<PointSampler>],
    ) -> ([f32; 3], f32) {
        let q = self.spot(r, k);
        let t = &self.tris[tri as usize];
        let (w, _) = weights(t, q);
        let eye = if self.p.perspective {
            Eye::At(self.p.eye)
        } else {
            Eye::Along(unit(self.p.eye))
        };
        let near = beside(t, q);
        let f = t.face(self.faces);
        self.fragment(f, t.area > 0.0, &near, &w, eye, self.mirror, samplers)
    }

    /// The light, straight, and the alpha of `f` at the weights `w`, seen
    /// from `eye`; `near` are the weights a pixel right and down, `back` that
    /// its back is seen, `mirror` traces what it mirrors.
    #[expect(clippy::too_many_arguments)]
    fn fragment(
        &self,
        f: &Face,
        back: bool,
        near: &[[f64; 3]; 2],
        w: &[f64; 3],
        eye: Eye,
        mirror: Option<&Mirror>,
        samplers: &mut [Vec<PointSampler>],
    ) -> ([f32; 3], f32) {
        let m = &self.mats[f.mat];
        let own = &mut samplers[f.mat];
        let (base, alpha) = surface_colour(f, m, near, w, own);
        let mix = |v: &[V3; 3]| [0, 1, 2].map(|c| w[0] * v[0][c] + w[1] * v[1][c] + w[2] * v[2][c]);
        let rgb = match *m.shading {
            Shading::Unlit => base,
            Shading::MetallicRoughness {
                metallic,
                roughness,
                emissive,
            } => {
                let mut map = |k: usize| texture_at(f, &m.textures[k], near, w, &mut own[k]).0;
                let steer = m.maps.metallic_roughness.map_or([1.0; 3], &mut map);
                let glow = m.maps.emissive.map_or([1.0; 3], &mut map);
                let open = m.maps.occlusion.map_or(1.0, |(k, by)| {
                    1.0 + by * (f64::from(map(k)[0]).clamp(0.0, 1.0) - 1.0)
                });
                let at = mix(&f.world);
                let mut normal = unit(mix(&f.normal));
                if let Some((k, scale)) = m.maps.normal {
                    let uv = coordinates(f, &m.textures[k].1);
                    normal = bent(f, uv, normal, map(k), scale);
                }
                if back {
                    normal = normal.map(|c| -c);
                }
                let surface = Surface {
                    at,
                    normal,
                    to_eye: match eye {
                        Eye::At(from) => unit(sub(from, at)),
                        Eye::Along(way) => way,
                    },
                    base,
                    metallic: f64::from(metallic * steer[2]).clamp(0.0, 1.0),
                    roughness: f64::from(roughness * steer[1]).clamp(0.0, 1.0),
                    emissive: [0, 1, 2].map(|c| emissive[c] * glow[c]),
                    open,
                    shadowed: m.receives,
                };
                let traced = mirror.filter(|r| surface.roughness <= r.max_roughness);
                let seen = traced.map(|r| {
                    let from = [0, 1, 2].map(|c| at[c] + normal[c] * r.bias);
                    let off = unit(surface.off());
                    reflections::mirrored(r.samples, surface.roughness, off, normal, |way| {
                        self.along(r, from, way, samplers)
                    })
                });
                shade::shade(&surface, self.lighting, seen)
            }
        };
        (rgb, alpha)
    }

    /// What a ray sees: the surfaces it meets, front to back, down to the
    /// first solid one, and past them the environments' sharp maps. What it
    /// meets mirrors the environments only.
    fn along(&self, mirror: &Mirror, from: V3, way: V3, samplers: &mut [Vec<PointSampler>]) -> V3 {
        let ray = Ray::new(from, way);
        let (mut sum, mut through, mut after) = ([0.0f64; 3], 1.0f64, None);
        while through > 0.0 {
            let met = ray.nearest(&mirror.tree.bvh, after, |i| {
                let f = &mirror.tree.faces[i as usize];
                (f.world, self.mats[f.mat].faces)
            });
            let Some(met) = met else {
                for around in &self.lighting.around {
                    let light = around.light.sharp(around.turned(way));
                    for (s, l) in sum.iter_mut().zip(light) {
                        *s += through * l;
                    }
                }
                break;
            };
            after = Some((met.t, met.face));
            let f = &mirror.tree.faces[met.face as usize];
            let m = &self.mats[f.mat];
            // A ray reads textures at their own texels: it has no next pixel.
            let near = [met.w; 2];
            let solid = match m.alpha_mode {
                AlphaMode::Opaque => true,
                AlphaMode::Blend => false,
                AlphaMode::Mask { cutoff } => {
                    let own = &mut samplers[f.mat];
                    if surface_colour(f, m, &near, &met.w, own).1 < cutoff {
                        continue;
                    }
                    true
                }
            };
            let eye = Eye::Along(way.map(|v| -v));
            let (rgb, alpha) = self.fragment(f, met.back, &near, &met.w, eye, None, samplers);
            let cover = if solid { 1.0 } else { f64::from(alpha) };
            for (s, c) in sum.iter_mut().zip(rgb) {
                *s += through * cover * f64::from(c);
            }
            through *= 1.0 - cover;
        }
        sum
    }

    /// The shown environments toward coverage sample `k` of tile `r`, added;
    /// none where none is shown.
    fn behind(&self, r: Rect, k: usize) -> Option<[f32; 3]> {
        let shown = self
            .lighting
            .around
            .iter()
            .filter(|a| a.background == EnvironmentBackground::Shown);
        shown
            .map(|a| {
                let way = direction(&self.p.world, self.p.through(self.spot(r, k)));
                a.light.sharp(a.turned(way))
            })
            .reduce(|a, b| [0, 1, 2].map(|c| a[c] + b[c]))
            .map(|rgb| rgb.map(|v| v as f32))
    }

    /// One tile's fragments, every coverage sample's nearest first; the
    /// second list holds how many each sample has.
    fn fragments(&self, r: Rect, bin: &[u32]) -> (Vec<DeepFragment>, Vec<u32>) {
        let mut seen = self.seen(r, bin);
        let mut out = Vec::new();
        let mut counts = vec![0u32; seen.zbuf.len()];
        // Sorted by sample, and farthest first within one: from the end, the
        // last sample's nearest comes first.
        let mut blended = seen.pending.iter().rev().peekable();
        for k in (0..counts.len()).rev() {
            let first = out.len();
            while let Some(f) = blended.next_if(|f| f.sample == k) {
                let (rgb, alpha) = self.shaded(r, k, f.tri, &mut seen.samplers);
                out.push(DeepFragment {
                    depth: f.depth as f32,
                    rgb,
                    alpha,
                    blend: 0,
                });
            }
            let solid = match seen.frag[k] {
                Some(tri) => {
                    let (rgb, _) = self.shaded(r, k, tri, &mut seen.samplers);
                    Some((seen.zbuf[k] as f32, rgb))
                }
                // The background: farther than any surface.
                None => self.behind(r, k).map(|rgb| (f32::MAX, rgb)),
            };
            if let Some((depth, rgb)) = solid {
                out.push(DeepFragment {
                    depth,
                    rgb,
                    alpha: 1.0,
                    blend: 0,
                });
            }
            counts[k] = (out.len() - first) as u32;
            out[first..].reverse();
        }
        out.reverse();
        (out, counts)
    }

    /// One tile: premultiplied colour (three a pixel) and alpha, or (for
    /// depth) the depth in the colour's first third and nothing else used.
    fn tile(&self, r: Rect, bin: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let ns = self.offsets.len();
        let px = r.pixels();
        let Seen {
            zbuf,
            frag,
            pending,
            mut samplers,
        } = self.seen(r, bin);
        if let Output::Depth { empty } = self.output {
            let depth = zbuf
                .iter()
                .map(|d| if d.is_finite() { *d as f32 } else { empty })
                .collect();
            return (depth, Vec::new());
        }
        // Shade the opaque layer, sample by sample (premultiplied, α = 1).
        let mut col = vec![0f32; px * ns * 3];
        let mut cov = vec![0f32; px * ns];
        for k in 0..px * ns {
            let solid = match frag[k] {
                Some(tri) => Some(self.shaded(r, k, tri, &mut samplers).0),
                None => self.behind(r, k),
            };
            let Some(c) = solid else {
                continue;
            };
            col[k * 3..k * 3 + 3].copy_from_slice(&c);
            cov[k] = 1.0;
        }
        for f in &pending {
            let k = f.sample;
            let (c, a) = self.shaded(r, k, f.tri, &mut samplers);
            for ch in 0..3 {
                col[k * 3 + ch] = c[ch] * a + col[k * 3 + ch] * (1.0 - a);
            }
            cov[k] = a + cov[k] * (1.0 - a);
        }
        // Mean over the pixel's samples.
        let inv = 1.0 / ns as f32;
        let mut out_c = vec![0f32; px * 3];
        let mut out_a = vec![0f32; px];
        for pix in 0..px {
            for s in 0..ns {
                let k = pix * ns + s;
                for ch in 0..3 {
                    out_c[pix * 3 + ch] += col[k * 3 + ch] * inv;
                }
                out_a[pix] += cov[k] * inv;
            }
        }
        (out_c, out_a)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gpu::ds;
    use crate::graph::nodes::scene::primitives::Primitive;
    use crate::graph::nodes::scene::scene_shadow::ShadowRole;
    use crate::graph::value::{
        DepthOfField, FarPlane, FieldOfView, OrthographicDepth, Projection, Referred, SceneMaps,
        SceneNode,
    };
    use crate::graph::{ColourState, Pixels};
    use crate::par::Threads;
    use crate::request::Resampler;

    fn mat(alpha_mode: AlphaMode) -> Mat<'static> {
        Mat {
            base: [1.0; 3],
            alpha: 0.5,
            textures: Vec::new(),
            base_texture: None,
            maps: Maps::default(),
            shading: &Shading::Unlit,
            alpha_mode,
            faces: Faces::Front,
            receives: true,
        }
    }

    /// A front-facing triangle over the whole of `0..side`, at `depth`.
    fn cover(side: f64, depth: f64, mat: usize) -> Tri {
        Tri {
            mat,
            world: [[0.0; 3]; 3],
            xy: [[0.0, 0.0], [0.0, 2.0 * side], [2.0 * side, 0.0]],
            inv_w: [1.0; 3],
            depth: [depth; 3],
            area: -4.0 * side * side,
            order: mat,
            part: Part::Whole(0),
        }
    }

    /// 2²⁷ tile entries, and 2²⁴ blended samples a tile: `(side, covering
    /// triangles, one in `apart` of those given, samples, mode, refused for)`.
    #[test]
    fn a_views_lists_are_capped_before_they_are_kept() {
        let entries = Some("tiles, more than");
        let blended = Some("blended surfaces cover more than");
        for (name, side, count, apart, samples, mode, refused) in [
            // 65 536 tiles × 2049 triangles is past 2²⁷.
            ("entries", 4096, 2049, 1, 0, AlphaMode::Opaque, entries),
            // 256 pixels × 64 samples × 1024 triangles is exactly 2²⁴.
            (
                "blended at the cap",
                16,
                1024,
                1,
                64,
                AlphaMode::Blend,
                None,
            ),
            (
                "blended past it",
                16,
                1025,
                1,
                64,
                AlphaMode::Blend,
                blended,
            ),
            // Three runs of triangles, none past the cap by itself.
            ("past it in all", 16, 1025, 8, 64, AlphaMode::Blend, blended),
            ("solid keeps none", 16, 1025, 1, 64, AlphaMode::Opaque, None),
        ] {
            let tris: Vec<Tri> = (0..count * apart)
                .map(|k| {
                    let mut t = cover(f64::from(side), 1.0, 0);
                    // The others stand left of the frame.
                    if k % apart != 0 {
                        t.xy = t.xy.map(|[x, y]| [x - 4.0 * f64::from(side), y]);
                    }
                    t
                })
                .collect();
            let rect = Rect::new(0, 0, side, side);
            let tris = Tris::of(vec![tris]);
            let got = binned(&tris, &[mat(mode)], rect, samples, &Threads::Scoped(3), "n");
            let got = got.err().map(|e| e.to_string());
            assert_eq!(got.is_some(), refused.is_some(), "{name}");
            if let (Some(got), Some(why)) = (got, refused) {
                assert!(got.contains("`n.scene`") && got.contains(why), "{name}");
            }
        }
    }

    /// Each tile lists the triangles whose box meets it, its solid ones then
    /// its blended, each in scene order, at any thread count.
    #[test]
    fn a_tiles_list_is_solids_then_blended_at_any_thread_count() {
        // 64 × 48: four tiles by three, the bottom row met by nothing.
        let rect = Rect::new(0, 0, 64, 48);
        // One over eight tiles, then small ones, past four runs' worth.
        let mut tris = vec![cover(1.0, 1.0, 1)];
        tris[0].xy = [[1.0, 1.0], [1.0, 30.0], [62.0, 1.0]];
        tris.extend((0..20_000u32).map(|i| {
            let (x, y) = (f64::from(i * 7 % 61), f64::from(i * 5 % 29));
            let mut t = cover(1.0, 1.0, usize::from(i % 3 == 0));
            t.xy = [[x, y], [x, y + 2.5], [x + 2.5, y]];
            t
        }));
        let mut starts = vec![0u32];
        let mut listed = Vec::new();
        for k in 0..12u32 {
            let (left, top) = (f64::from(k % 4 * 16), f64::from(k / 4 * 16));
            // Material 0 is solid, 1 blended.
            for kind in 0..2 {
                let meets = (0u32..).zip(&tris).filter(|(_, t)| {
                    let [x0, y0, x1, y1] = t.bounds();
                    t.mat == kind && x0 < left + 16.0 && x1 >= left && y0 < top + 16.0 && y1 >= top
                });
                listed.extend(meets.map(|(i, _)| i));
                starts.push(listed.len() as u32);
            }
        }
        assert_eq!(listed.iter().filter(|&&i| i == 0).count(), 8);
        assert_eq!(starts[16], starts[24]);
        let mats = [mat(AlphaMode::Opaque), mat(AlphaMode::Blend)];
        // The triangles come in runs of any length, one of them empty.
        let mut runs: Vec<Vec<Tri>> = tris.chunks(4099).map(<[Tri]>::to_vec).collect();
        runs.insert(1, Vec::new());
        let tris = Tris::of(runs);
        for n in [1, 3, 16] {
            let bins = binned(&tris, &mats, rect, 4, &Threads::Scoped(n), "n").unwrap();
            assert_eq!(bins.starts, starts, "{n} threads");
            assert!(bins.listed == listed, "{n} threads");
        }
    }

    /// `cells × cells` quads over a square of `side`, facing +Z, `z` deep at
    /// its left edge and `z + tilt` at its right.
    fn grid(cells: u32, side: f32, z: f32, tilt: f32) -> MeshGeometry {
        let n = cells + 1;
        let at = |k: u32| k as f32 / cells as f32;
        let uvs: Vec<[f32; 2]> = (0..n * n).map(|k| [at(k % n), at(k / n)]).collect();
        let indices = (0..cells * cells)
            .flat_map(|k| {
                let a = k / cells * n + k % cells;
                [a, a + 1, a + n + 1, a, a + n + 1, a + n]
            })
            .collect();
        MeshGeometry {
            positions: uvs
                .iter()
                .map(|[u, v]| [(u - 0.5) * side, (v - 0.5) * side, z + tilt * u])
                .collect(),
            normals: vec![[0.0, 0.0, 1.0]; uvs.len()],
            uvs,
            second_uvs: Vec::new(),
            indices,
            skin: Vec::new(),
            targets: Vec::new(),
        }
    }

    /// `mesh` twice, solid and then half seen through and mirrored, one unit
    /// apart, both seen from both sides.
    fn two_sheets(mesh: &MeshGeometry) -> SceneValue {
        let material = |alpha_mode| SceneMaterial {
            base_colour: [0.8, 0.6, 0.4],
            alpha: 0.5,
            base_colour_texture: SceneTexture::Untextured,
            maps: SceneMaps {
                metallic_roughness: SceneTexture::Untextured,
                normal: (SceneTexture::Untextured, 1.0),
                occlusion: (SceneTexture::Untextured, 1.0),
                emissive: SceneTexture::Untextured,
            },
            shading: Shading::Unlit,
            alpha_mode,
            faces: Faces::Both,
        };
        let geometry = Arc::new(mesh.clone());
        let node = |material: usize| {
            let mut world = IDENTITY;
            world[14] = material as f64;
            world[0] = if material == 1 { -1.0 } else { 1.0 };
            SceneNode {
                world,
                shadow: ShadowRole::AS_MATERIAL,
                content: SceneContent::Mesh {
                    geometry: geometry.clone(),
                    material,
                },
            }
        };
        SceneValue {
            materials: vec![material(AlphaMode::Opaque), material(AlphaMode::Blend)],
            nodes: vec![node(0), node(1)],
        }
    }

    /// A camera at `(x, 0, 0)` looking down −Z onto 48 × 48, drawing depths
    /// from 1 to `far`.
    fn camera(x: f64, far: f64) -> CameraValue {
        let mut world = IDENTITY;
        world[12] = x;
        CameraValue {
            world,
            projection: Projection::Perspective {
                field_of_view: FieldOfView::VerticalDegrees { degrees: 60.0 },
                near: 1.0,
                far: FarPlane::At { distance: far },
            },
            depth_of_field: DepthOfField::Off,
            frame: Rect::new(0, 0, 48, 48),
        }
    }

    fn on_device(
        scene: &SceneValue,
        camera: &CameraValue,
        rect: Rect,
        threads: u32,
        held: bool,
    ) -> DeviceScene {
        device(
            scene,
            camera,
            rect,
            SamplePattern::Centre,
            Shadows::None,
            Reflections::None,
            Output::Colour,
            false,
            None,
            |_| Held {
                materials: None,
                faces: held,
                maps: false,
                meshes: false,
                tree: None,
            },
            &Threads::Scoped(threads),
            crate::cancel::Cancel::NONE,
            (usize::MAX, u32::MAX),
            None,
            "n",
        )
        .unwrap()
    }

    /// A triangle has one record of [`TRIANGLE_WORDS`] and, whole, no surface
    /// of its own; the table holds every triangle's once, whatever the camera;
    /// the records name the triangles the CPU walks, in scene order; and the
    /// words and the CPU's samples are the same at 1 and 8 threads.
    #[test]
    fn a_view_refers_to_the_scenes_faces_at_any_thread_count() {
        // 72 × 72 × 2 a sheet: past one thread's run.
        let mesh = grid(72, 3.0, -5.0, 1.0);
        let scene = two_sheets(&mesh);
        let all = 2 * 2 * 72 * 72;
        // Nothing is clipped at a far of 9; 4.49 cuts the solid sheet between corners.
        let frame = camera(0.0, 9.0).frame;
        for (name, far) in [("whole", 9.0), ("clipped", 4.49)] {
            let one = on_device(&scene, &camera(0.0, far), frame, 1, false);
            let eight = on_device(&scene, &camera(0.0, far), frame, 8, false);
            let [a, b] = [&one.views[0], &eight.views[0]]
                .map(|v| [&v.head, &v.tail, &v.made, &v.starts, &v.listed]);
            assert!(a == b, "{name}");
            assert!(one.faces == eight.faces, "{name}");
            assert_eq!(one.faces.len(), all * SURFACE_WORDS, "{name}");
            let moved = on_device(&scene, &camera(0.25, far), frame, 8, false);
            assert!(moved.faces == one.faces, "{name}: moved");
            assert!(
                on_device(&scene, &camera(0.25, far), frame, 8, true)
                    .faces
                    .is_empty()
            );
            let words = &one.views[0].head;
            let end = one.views[0].starts.last().copied().unwrap();
            assert!(end > 0, "{name}");
            // Records, then the clipped ones' own surfaces, up to the lists.
            let three = Threads::Scoped(3);
            let mats = gather(&scene, (None, None), &three, |i, d| texels(i, d, &three)).unwrap();
            let view = camera(0.0, far);
            let p = view.projector([0.0, 0.0]).unwrap();
            let (tris, carded) = triangles(&mats.1, &mats.0, &p, view.frame, &three, true);
            let clipped = tris
                .onward(0)
                .filter(|t| matches!(t.part, Part::Clipped(..)))
                .count();
            assert_eq!(clipped > 0, far < 9.0, "{name}");
            // The solid sheet is the card's while the far plane leaves it whole.
            assert_eq!(carded, [far == 9.0, false], "{name}");
            let held = u32::from(far == 9.0) * (all / 2) as u32;
            assert_eq!(one.views[0].counts, [held, tris.len as u32], "{name}");
            assert_eq!(one.views[0].card.is_some(), far == 9.0, "{name}");
            if far == 9.0 {
                assert_eq!(tris.len, all / 2, "{name}");
                // Both sheets' draws are one mesh; the solid one alone is held.
                let meshes = one.meshes.as_ref().unwrap();
                let (vertices, triangles) = (mesh.positions.len(), all / 2);
                assert_eq!(
                    meshes.words.len(),
                    vertices * VERTEX_WORDS + triangles * INDEX_WORDS,
                    "{name}"
                );
                let [a, b, c] = mesh.indices.as_chunks::<3>().0[1];
                let at = vertices * VERTEX_WORDS + INDEX_WORDS;
                assert_eq!(
                    meshes.words[at..at + INDEX_WORDS],
                    [a, b, c, 0, 1],
                    "{name}"
                );
            }
            assert_eq!(
                one.views[0].lists as usize,
                tris.len * TRIANGLE_WORDS + clipped * SURFACE_WORDS,
                "{name}"
            );
            let (records, _) = words.as_chunks::<TRIANGLE_WORDS>();
            let mut own = tris.len * TRIANGLE_WORDS;
            for (i, (t, record)) in tris.onward(0).zip(records).enumerate() {
                let (cut, surface) = match t.part {
                    Part::Whole(number) => (0, number as usize * SURFACE_WORDS),
                    Part::Clipped(..) => {
                        own += SURFACE_WORDS;
                        (2, own - SURFACE_WORDS)
                    }
                };
                // Neither sheet turns its back, the mirrored one neither.
                assert_eq!(
                    (record[0] as usize, record[1], record[17] as usize),
                    (t.mat * MATERIAL_WORDS, cut, surface),
                    "{name}: {i}"
                );
            }
            // The blended sheet is whole here, so record `i` is the scene's
            // triangle `all / 2 + i`: its corners from the mesh, the sheet's
            // transform and the eye at the origin, mirrored, so wound the
            // other way.
            if far == 9.0 {
                for (i, record) in records[..all / 2].iter().enumerate() {
                    assert_eq!(record[18] as usize, all / 2 + i, "{name}");
                    let (sheet, k) = (1, i);
                    let [a, b, c] = mesh.indices.as_chunks::<3>().0[k];
                    let ids = if sheet == 1 { [a, c, b] } else { [a, b, c] };
                    let want: Vec<u32> = ids
                        .iter()
                        .flat_map(|&v| {
                            let [x, y, z] = mesh.positions[v as usize];
                            // `0.0 − x`: a zero stays positive, as a sum gives.
                            let x = if sheet == 1 { 0.0 - x } else { x };
                            [x, y, z + sheet as f32].map(f32::to_bits)
                        })
                        .collect();
                    assert_eq!(record[8..17], want[..], "{name}: {i}");
                }
            }
            let [a, b] = [1, 8].map(|n| {
                let (rgb, alpha) = render(
                    &scene,
                    &camera(0.0, far),
                    Rect::new(0, 0, 48, 48),
                    SamplePattern::RotatedGrid4,
                    Shadows::None,
                    Reflections::None,
                    Output::Colour,
                    None,
                    &Threads::Scoped(n),
                    crate::cancel::Cancel::NONE,
                    None,
                    "n",
                )
                .unwrap();
                rgb.into_iter()
                    .chain(alpha)
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            });
            assert!(a == b, "{name}");
        }
    }

    /// Meshes off each of the six sides of the view, one across each, a box
    /// round the eye and mirrored ones: culling changes no sample, whole or
    /// of a region, in either projection at 1 and 8 threads; and no triangle
    /// is kept of a mesh that cannot be seen, nor any that meets no tile.
    #[test]
    fn culling_keeps_what_can_be_seen() {
        let quad = grid(2, 1.0, 0.0, 0.0);
        // Leans a unit in depth, to cross the near or the far plane.
        let leaning = grid(2, 1.0, 0.0, -1.0);
        let round = Primitive::Box { size: [4.0; 3] }.mesh();
        // The view is ±2.89 wide at a depth of 5 in perspective and ±3 flat,
        // from 1 to 9 deep.
        let cases: [(&str, &MeshGeometry, [f64; 3], f64, bool); 17] = [
            ("in view", &quad, [0.0, 0.0, -5.0], 1.0, true),
            ("off left", &quad, [-6.0, 0.0, -5.0], 1.0, false),
            ("off right", &quad, [6.0, 0.0, -5.0], 1.0, false),
            ("off top", &quad, [0.0, 6.0, -5.0], 1.0, false),
            ("off bottom", &quad, [0.0, -6.0, -5.0], 1.0, false),
            ("before near", &quad, [0.0, 0.0, -0.5], 1.0, false),
            ("behind the eye", &quad, [0.0, 0.0, 5.0], 1.0, false),
            ("beyond far", &quad, [0.0, 0.0, -12.0], 1.0, false),
            ("across left", &quad, [-2.9, 0.0, -5.0], 1.0, true),
            ("across right", &quad, [2.9, 0.0, -5.0], 1.0, true),
            ("across top", &quad, [0.0, 2.9, -5.0], 1.0, true),
            ("across bottom", &quad, [0.0, -2.9, -5.0], 1.0, true),
            ("across near", &leaning, [0.3, 0.2, -0.5], 1.0, true),
            ("across far", &leaning, [1.0, 1.0, -8.5], 1.0, true),
            ("round the eye", &round, [0.0; 3], 1.0, true),
            ("mirrored in view", &leaning, [-1.0, -1.0, -4.0], -1.0, true),
            ("mirrored off", &quad, [6.0, 1.0, -5.0], -1.0, false),
        ];
        let mut scene = two_sheets(&quad);
        scene.nodes = cases
            .iter()
            .map(|&(_, mesh, at, turn, _)| {
                let mut world = IDENTITY;
                world[0] = turn;
                world[12..15].copy_from_slice(&at);
                // The box round the eye is seen through; the rest are solid.
                let material = usize::from(mesh.positions.len() == round.positions.len());
                SceneNode {
                    world,
                    shadow: ShadowRole::AS_MATERIAL,
                    content: SceneContent::Mesh {
                        geometry: Arc::new(mesh.clone()),
                        material,
                    },
                }
            })
            .collect();
        let mut flat = camera(0.0, 9.0);
        flat.projection = Projection::Orthographic {
            height: 6.0,
            depth: OrthographicDepth::Clipped {
                near: 1.0,
                far: 9.0,
            },
        };
        let three = Threads::Scoped(3);
        let (mats, draws) =
            gather(&scene, (None, None), &three, |i, d| texels(i, d, &three)).unwrap();
        for (name, view) in [("perspective", camera(0.0, 9.0)), ("flat", flat)] {
            let p = view.projector([0.0, 0.0]).unwrap();
            let kept = triangles(&draws, &mats, &p, view.frame, &three, false).0;
            for (node, &(case, .., seen)) in cases.iter().enumerate() {
                let any = kept.onward(0).any(|t| t.order == node);
                assert_eq!(any, seen, "{name}: {case}");
            }
            for t in kept.onward(0) {
                assert!(met(view.frame, t.bounds()).is_some(), "{name}");
            }
            for rect in [view.frame, Rect::new(5, 7, 20, 13)] {
                let [a, b] = [false, true].map(|unculled| {
                    UNCULLED.set(unculled);
                    let made = [1, 8].map(|n| {
                        let (rgb, alpha) = render(
                            &scene,
                            &view,
                            rect,
                            SamplePattern::RotatedGrid4,
                            Shadows::None,
                            Reflections::None,
                            Output::Colour,
                            None,
                            &Threads::Scoped(n),
                            crate::cancel::Cancel::NONE,
                            None,
                            "n",
                        )
                        .unwrap();
                        rgb.into_iter()
                            .chain(alpha)
                            .map(f32::to_bits)
                            .collect::<Vec<_>>()
                    });
                    UNCULLED.set(false);
                    made
                });
                assert!(a == b && a[0] == a[1], "{name}: {rect:?}");
                assert!(a[0].iter().any(|&v| v != 0), "{name}: {rect:?}");
            }
        }
    }

    /// The device's walk (a tile's entries, their boxes, then their edges)
    /// covers exactly the samples a triangle's own sides put inside it. The
    /// camera is orthographic, a unit to a pixel, so a corner at `(sx, sy)`
    /// on screen stands at `(sx − 24, 24 − sy)`. No sample lies on an edge.
    #[test]
    fn a_views_entries_cover_what_the_triangle_does() {
        let mut camera = camera(0.0, 9.0);
        camera.projection = Projection::Orthographic {
            height: 48.0,
            depth: OrthographicDepth::Unclipped,
        };
        let cases: [(&str, [[f32; 2]; 3]); 4] = [
            ("across tiles", [[3.3, 2.7], [5.1, 40.4], [37.2, 21.9]]),
            // Its box ends inside a pixel and on a tile's edge.
            ("a sliver", [[15.2, 1.3], [16.0, 1.6], [15.9, 30.7]]),
            (
                "inside a pixel",
                [[20.05, 20.05], [20.1, 20.9], [20.9, 20.1]],
            ),
            (
                "off the frame",
                [[-30.53, -10.51], [10.47, 70.61], [60.52, 12.49]],
            ),
        ];
        for (name, corners) in cases {
            // A vertex no triangle names comes first, so the last is past what
            // the vertex table holds and is worked out where it is read.
            let mut positions = vec![[0.0, 0.0, -5.0]];
            positions.extend(corners.map(|[x, y]| [x - 24.0, 24.0 - y, -5.0]));
            let mesh = MeshGeometry {
                positions,
                normals: vec![[0.0, 0.0, 1.0]; 4],
                uvs: vec![[0.0; 2]; 4],
                second_uvs: Vec::new(),
                indices: vec![1, 2, 3],
                skin: Vec::new(),
                targets: Vec::new(),
            };
            let mut scene = two_sheets(&mesh);
            scene.nodes.truncate(1);
            // A `Mask` is listed by the CPU, as a solid.
            scene.materials[0].alpha_mode = AlphaMode::Mask { cutoff: 0.5 };
            let on = on_device(&scene, &camera, camera.frame, 1, false);
            let view = &on.views[0];
            let words = expanded(view);
            let float = |at: usize| f32::from_bits(words[at]);
            for (y, x) in (0..48u32).flat_map(|y| (0..48u32).map(move |x| (y, x))) {
                let list = view.lists as usize + 2 * (y / 16 * view.across + x / 16) as usize;
                for o in SamplePattern::RotatedGrid4.offsets() {
                    let q = [f64::from(x) + o[0], f64::from(y) + o[1]];
                    // Inside where the sample turns one way round all three.
                    let turns = [0, 1, 2].map(|k| {
                        let [a, b] = [corners[k], corners[(k + 1) % 3]].map(|c| c.map(f64::from));
                        (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
                    });
                    let inside = turns.iter().all(|t| *t > 0.0) || turns.iter().all(|t| *t < 0.0);
                    let d = [(x % 16) as f32 + o[0] as f32, (y % 16) as f32 + o[1] as f32];
                    let covered = (words[list]..words[list + 2]).any(|n| {
                        let e = view.entries as usize + n as usize * ENTRY_WORDS;
                        let held = words[view.boxes as usize + n as usize];
                        let within = |p: u32, from: u32| {
                            p >= (held >> from & 15) && p <= (held >> (from + 4) & 15)
                        };
                        within(x % 16, 0)
                            && within(y % 16, 8)
                            && (0..3).all(|k| {
                                let v = float(e + 4 + 2 * k) * d[0]
                                    + float(e + 5 + 2 * k) * d[1]
                                    + float(e + 1 + k);
                                v > 0.0 || (v == 0.0 && held >> (16 + k) & 1 == 1)
                            })
                    });
                    assert_eq!(covered, inside, "{name}: {q:?}");
                }
            }
        }
    }

    /// `ops/scene_expand.wgsl` in Rust f32: a view's whole buffer.
    fn expanded(view: &DeviceView) -> Vec<u32> {
        let mut words = view.head.clone();
        words.resize(view.len - view.tail.len(), 0);
        words.extend(&view.tail);
        let tiles = view.starts.len() / 2;
        let float = |at: usize| f32::from_bits(view.made[at]);
        for (n, &tri) in view.listed.iter().enumerate() {
            let k = (0..tiles)
                .rfind(|&k| view.starts[2 * k] as usize <= n)
                .unwrap();
            let tile = [k as u32 % view.across, k as u32 / view.across].map(|t| t * TILE);
            let made = MADE_WORDS * tri as usize;
            let flags = view.made[made];
            words[view.boxes as usize + n] = (0..4).fold((flags & 7) << 16, |held, i| {
                let pixel = view.made[made + 1 + i] as i32 - tile[i / 2] as i32;
                held | (pixel.clamp(0, 15) as u32) << (4 * i)
            });
            let entry = view.entries as usize + ENTRY_WORDS * n;
            words[entry] = tri;
            let s = if flags & 8 == 0 { -1.0f32 } else { 1.0 };
            let [qx, qy] = tile.map(|v| [v as f32, 0.0]);
            let neg = |a: [f32; 2]| a.map(|v| -v);
            for e in 0..3 {
                let [a, b] = [1, 2].map(|k| {
                    let at = made + 5 + 4 * ((e + k) % 3);
                    [0, 2].map(|c| [float(at + c), float(at + c + 1)])
                });
                let x = ds::add(b[1], neg(a[1])).map(|v| v * -s);
                let y = ds::add(b[0], neg(a[0])).map(|v| v * s);
                let dx = ds::add(qx, neg(a[0]));
                let dy = ds::add(qy, neg(a[1]));
                words[entry + 1 + e] = ds::add(ds::mul(y, dy), ds::mul(x, dx))[0].to_bits();
                words[entry + 4 + 2 * e] = x[0].to_bits();
                words[entry + 5 + 2 * e] = y[0].to_bits();
            }
        }
        words
    }

    /// A view made to try the entries' arithmetic, and what the CPU's f64
    /// makes of it.
    pub(crate) struct EntryCase {
        pub name: &'static str,
        pub view: DeviceView,
        /// Corners at integer and half pixels: every word is the CPU's.
        exact: bool,
        /// Each entry's box word, triangle, and nine values as f64 has them,
        /// each with the size of the terms it is summed from.
        want: Vec<(u32, u32, [[f64; 2]; 9])>,
    }

    impl EntryCase {
        /// `words`, the view's buffer after its entries are made, against
        /// `Edge::of`'s: each value the CPU's f32, one ulp off it, or within
        /// 1e-13 of its terms.
        pub(crate) fn check(&self, words: &[u32]) {
            let name = self.name;
            for (n, (held, tri, values)) in self.want.iter().enumerate() {
                let at = self.view.entries as usize + ENTRY_WORDS * n;
                assert_eq!(
                    (words[self.view.boxes as usize + n], words[at]),
                    (*held, *tri),
                    "{name}: entry {n}"
                );
                for (k, &[v, size]) in values.iter().enumerate() {
                    let (got, want) = (f32::from_bits(words[at + 1 + k]), v as f32);
                    let near = !self.exact
                        && (got.next_up() == want
                            || got.next_down() == want
                            || (f64::from(got) - v).abs() <= 1e-13 * size);
                    assert!(got == want || near, "{name}: entry {n}.{k}: {got} for {v}");
                }
            }
        }
    }

    /// Scattered, tiny, huge and sliver triangles, and two that share an edge
    /// through pixel centres, seen flat.
    pub(crate) fn entry_cases() -> Vec<EntryCase> {
        let mut seed = 1u32;
        // In `-1..1`, of all of f32's bits.
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 7) as f32 / (1u32 << 24) as f32 - 1.0
        };
        let mut many = |n: usize, shape: &dyn Fn([f32; 6]) -> [[f32; 2]; 3]| {
            (0..n)
                .map(|_| shape(std::array::from_fn(|_| noise())))
                .collect::<Vec<_>>()
        };
        // Corners on screen, in world units from the frame's middle.
        let scattered = many(300, &|r| {
            [[r[0], r[1]], [r[2], r[3]], [r[4], r[5]]].map(|[x, y]| [60.0 * x, 45.0 * y])
        });
        let tiny = many(300, &|r| {
            let at = [40.0 * r[0], 25.0 * r[1]];
            [[0.0, 0.0], [r[2], r[3]], [r[4], r[5]]]
                .map(|[x, y]| [at[0] + 1e-3 * x, at[1] + 1e-3 * y])
        });
        let huge = many(40, &|r| {
            [[r[0], r[1]], [r[2], r[3]], [r[4], r[5]]].map(|[x, y]| [16_000.0 * x, 16_000.0 * y])
        });
        let slivers = many(100, &|r| {
            let a = [50.0 * r[0], 35.0 * r[1]];
            let b = [50.0 * r[2], 35.0 * r[3]];
            let c = [0, 1].map(|i| (a[i] + b[i]) / 2.0 + 1e-3 * r[4 + i]);
            [a, b, c]
        });
        // A unit a pixel, so halves stay halves; the first two share the
        // diagonal of a square.
        let mut halves = vec![
            [[-40.0, -24.0], [-8.0, 8.0], [-40.0, 8.0]],
            [[-40.0, -24.0], [-8.0, -24.0], [-8.0, 8.0]],
        ];
        halves.extend(many(100, &|r| {
            [[r[0], r[1]], [r[2], r[3]], [r[4], r[5]]]
                .map(|[x, y]| [(90.0 * x).round() / 2.0, (60.0 * y).round() / 2.0])
        }));
        let frame = Rect::new(0, 0, 96, 64);
        // A height that is no binary fraction gives coordinates every bit.
        let odd = 61.3;
        [
            ("scattered", scattered.clone(), odd, frame, false),
            ("a region", scattered, odd, Rect::new(5, 7, 50, 40), false),
            ("tiny", tiny, odd, frame, false),
            ("huge", huge, odd, frame, false),
            ("slivers", slivers, odd, frame, false),
            ("halves", halves, 64.0, frame, true),
        ]
        .into_iter()
        .map(|(name, corners, height, rect, exact)| {
            let positions: Vec<[f32; 3]> = corners
                .iter()
                .flatten()
                .map(|&[x, y]| [x, y, -5.0])
                .collect();
            let mesh = MeshGeometry {
                normals: vec![[0.0, 0.0, 1.0]; positions.len()],
                uvs: vec![[0.0; 2]; positions.len()],
                second_uvs: Vec::new(),
                indices: (0..positions.len() as u32).collect(),
                positions,
                skin: Vec::new(),
                targets: Vec::new(),
            };
            let mut scene = two_sheets(&mesh);
            scene.nodes.truncate(1);
            // A `Mask` is listed by the CPU, as a solid.
            scene.materials[0].alpha_mode = AlphaMode::Mask { cutoff: 0.5 };
            let mut camera = camera(0.0, 9.0);
            camera.frame = frame;
            camera.projection = Projection::Orthographic {
                height,
                depth: OrthographicDepth::Unclipped,
            };
            let mut on = on_device(&scene, &camera, rect, 3, false);
            let view = on.views.remove(0);
            let three = Threads::Scoped(3);
            let (mats, draws) =
                gather(&scene, (None, None), &three, |i, d| texels(i, d, &three)).unwrap();
            let p = camera.projector([0.0, 0.0]).unwrap();
            let tris = triangles(&draws, &mats, &p, rect, &three, true).0;
            let bins = binned(&tris, &mats, rect, 0, &three, "n").unwrap();
            assert!(
                view.listed == bins.listed && !bins.listed.is_empty(),
                "{name}"
            );
            let from = [rect.x as f64, rect.y as f64];
            let want = (0..tile_count(rect))
                .flat_map(|k| bins.tile(k).iter().map(move |&i| (k, i)))
                .map(|(k, i)| {
                    let r = tile_rect(rect, k);
                    let corner = [r.x as f64, r.y as f64];
                    let t = &tris[i as usize];
                    let edges = EDGES.map(|e| Edge::of(t, e));
                    let [x0, y0, x1, y1] = t.bounds();
                    let inside =
                        |v: f64, from: f64| (v - from).clamp(0.0, f64::from(TILE - 1)) as u32;
                    let held = inside(x0.floor(), corner[0])
                        | inside(x1.ceil() - 1.0, corner[0]) << 4
                        | inside(y0.floor(), corner[1]) << 8
                        | inside(y1.ceil() - 1.0, corner[1]) << 12
                        | (0..3).fold(0, |bits, k| bits | u32::from(edges[k].owns()) << (16 + k));
                    // What each is summed from, as the device has it: from the
                    // view rectangle's corner.
                    let at = |p: [f64; 2]| [0, 1].map(|c| (p[c] - from[c]).abs());
                    let mut values = [[0.0; 2]; 9];
                    for (k, (e, ends)) in edges.iter().zip(EDGES).enumerate() {
                        let (a, b) = (at(t.xy[ends.0]), at(t.xy[ends.1]));
                        let q = at(corner);
                        let size = e.x.abs() * (q[0] + a[0]) + e.y.abs() * (q[1] + a[1]);
                        values[k] = [e.at(corner), size];
                        values[3 + 2 * k] = [e.x, a[1] + b[1]];
                        values[4 + 2 * k] = [e.y, a[0] + b[0]];
                    }
                    (held, i, values)
                })
                .collect();
            EntryCase {
                name,
                view,
                exact,
                want,
            }
        })
        .collect()
    }

    /// The device's boxes and entries, in Rust f32, are `Edge::of`'s; and on
    /// an edge two triangles share, both give exactly 0 at a pixel's centre.
    #[test]
    fn the_entries_made_in_f32_are_the_cpus() {
        for case in entry_cases() {
            let words = expanded(&case.view);
            case.check(&words);
            if case.name != "halves" {
                continue;
            }
            // The shared diagonal runs through the centre of pixel
            // `(8 + k, 55 - k)`, `k` under 32.
            let mut on_edge = 0;
            for k in 0..32 {
                let (x, y) = (8 + k, 55 - k);
                let list = (y / TILE * case.view.across + x / TILE) as usize;
                let (from, to) = (case.view.starts[2 * list], case.view.starts[2 * list + 2]);
                let d = [x % TILE, y % TILE].map(|v| v as f32 + 0.5);
                for n in from as usize..to as usize {
                    let at = case.view.entries as usize + ENTRY_WORDS * n;
                    let float = |k: usize| f32::from_bits(words[at + k]);
                    if words[at] < 2 {
                        let zero = (0..3).any(|e| {
                            float(4 + 2 * e) * d[0] + float(5 + 2 * e) * d[1] + float(1 + e) == 0.0
                        });
                        assert!(zero, "pixel {x}, {y}: triangle {}", words[at]);
                        on_edge += 1;
                    }
                }
            }
            assert_eq!(on_edge, 64);
        }
    }

    /// A picture two materials read is held, and uploaded, once a reading
    /// (as colour and as numbers).
    #[test]
    fn a_shared_texture_is_held_once() {
        let image = Arc::new(ImageValue::new(
            Rect::new(0, 0, 2, 2),
            3,
            Pixels::Cpu(vec![0.5; 12]),
            None,
            ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        ));
        let texture = || SceneTexture::Image {
            image: image.clone(),
            sampler: TextureSampler {
                resampler: Resampler::Bilinear,
                wrap: [TextureWrap::Repeat; 2],
                coordinates: TextureCoordinates {
                    set: CoordinateSet::First,
                    offset: [0.0; 2],
                    rotate_degrees: 0.0,
                    scale: [1.0; 2],
                },
            },
        };
        let material = || SceneMaterial {
            base_colour: [1.0; 3],
            alpha: 1.0,
            base_colour_texture: texture(),
            maps: SceneMaps {
                metallic_roughness: texture(),
                normal: (SceneTexture::Untextured, 1.0),
                occlusion: (SceneTexture::Untextured, 1.0),
                emissive: SceneTexture::Untextured,
            },
            shading: Shading::Unlit,
            alpha_mode: AlphaMode::Opaque,
            faces: Faces::Front,
        };
        let scene = SceneValue {
            materials: vec![material(), material()],
            nodes: Vec::new(),
        };
        let two = Threads::Scoped(2);
        let (mats, _) = gather(&scene, (None, None), &two, |i, d| texels(i, d, &two)).unwrap();
        for k in 0..2 {
            assert!(Arc::ptr_eq(&mats[0].textures[k].0, &mats[1].textures[k].0));
        }
        let (mats, _) =
            gather(&scene, (None, None), &two, |image, data| Ok((image, data))).unwrap();
        let made = device_materials(&mats, &[], false, &two, usize::MAX, "n").unwrap();
        assert_eq!(
            (made.len, made.words.len()),
            (2 * MATERIAL_WORDS + 2 * 12, made.len)
        );
    }

    /// What the device's kernel is chosen by: whether a material has a texture,
    /// whether any surface is shadowed, and whether any is see-through.
    #[test]
    fn a_scene_states_what_its_kernel_needs() {
        let mesh = grid(2, 1.0, -5.0, 0.0);
        let image = Arc::new(ImageValue::new(
            Rect::new(0, 0, 2, 2),
            3,
            Pixels::Cpu(vec![0.5; 12]),
            None,
            ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        ));
        let solid = || {
            let mut scene = two_sheets(&mesh);
            scene.materials[1].alpha_mode = AlphaMode::Opaque;
            scene
        };
        let mut textured = solid();
        textured.materials[0].base_colour_texture = SceneTexture::Image {
            image,
            sampler: TextureSampler {
                resampler: Resampler::Bilinear,
                wrap: [TextureWrap::Repeat; 2],
                coordinates: TextureCoordinates {
                    set: CoordinateSet::First,
                    offset: [0.0; 2],
                    rotate_degrees: 0.0,
                    scale: [1.0; 2],
                },
            },
        };
        let maps = Shadows::Maps {
            size: 16,
            bias: 0.01,
            softness: 0,
        };
        // (name, scene, shadows, textured, effects, blended)
        let cases = [
            ("solid", solid(), Shadows::None, false, false, false),
            (
                "see-through",
                two_sheets(&mesh),
                Shadows::None,
                false,
                false,
                true,
            ),
            ("shadowed", solid(), maps, false, true, false),
            ("textured", textured, Shadows::None, true, false, false),
        ];
        for (name, scene, shadows, textured, effects, blended) in cases {
            let on = device(
                &scene,
                &camera(0.0, 9.0),
                Rect::new(0, 0, 48, 48),
                SamplePattern::Centre,
                shadows,
                Reflections::None,
                Output::Colour,
                false,
                None,
                |_| Held {
                    materials: None,
                    faces: false,
                    maps: false,
                    meshes: false,
                    tree: None,
                },
                &Threads::Scoped(1),
                crate::cancel::Cancel::NONE,
                (usize::MAX, u32::MAX),
                None,
                "n",
            )
            .unwrap();
            assert_eq!(
                (on.wide, on.textured, on.effects, on.blended),
                (false, textured, effects, blended),
                "{name}"
            );
        }
    }

    /// Every built-in mesh is counter-clockwise from the side its normals
    /// face: what `Faces::Front` keeps, and what a light falls on.
    #[test]
    fn a_built_in_mesh_winds_round_its_normals() {
        let size = [1.0, 2.0, 3.0];
        let made = |p: Primitive| p.mesh();
        for (name, g) in [
            ("image plane", plane_quad(Rect::new(0, 0, 4, 3))),
            (
                "plane",
                made(Primitive::Plane {
                    width: 2.0,
                    height: 1.0,
                }),
            ),
            ("box", made(Primitive::Box { size })),
            (
                "sphere",
                made(Primitive::Sphere {
                    radius: 1.0,
                    segments: 8,
                    rings: 5,
                }),
            ),
            (
                "cylinder",
                made(Primitive::Cylinder {
                    radius: 1.0,
                    height: 2.0,
                    segments: 7,
                }),
            ),
        ] {
            for t in g.indices.as_chunks::<3>().0 {
                let p = |k: usize| g.positions[t[k] as usize].map(f64::from);
                let (a, b) = (sub(p(1), p(0)), sub(p(2), p(0)));
                let face = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                // A pole's quads have one empty half.
                let mean = t.iter().fold([0.0; 3], |s, &i| {
                    let n = g.normals[i as usize].map(f64::from);
                    [0, 1, 2].map(|c| s[c] + n[c])
                });
                assert!(
                    dot(face, face) < 1e-12 || dot(face, mean) > 0.0,
                    "{name}: {t:?}"
                );
            }
        }
    }
}
