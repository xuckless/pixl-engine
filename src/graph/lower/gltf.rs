//! glTF 2.0 as a [`Graph`] of scene nodes (`graph::nodes::scene`).
//!
//! `.gltf` (JSON, its buffers and images embedded as `data:` URIs or
//! handed over by the caller keyed by their URI — PIXL reads no files) and
//! `.glb` (the JSON chunk and the BIN chunk). Parsed with `serde_json` and a
//! small base64 decoder of its own (no dependency added: the `gltf` crate
//! would bring a second JSON model and image decoders the engine has).
//!
//! What comes in: the default scene's node tree (each node a `Transform3`
//! from its TRS, or a `Matrix4` from its `matrix`, chained through
//! `parent`); each mesh primitive as a `SceneMesh` whose triangles go into
//! `meshes` (keyed `mesh<m>/primitive<p>`; triangle strips and fans become
//! triangles; missing normals become flat normals, as the specification
//! asks; `TEXCOORD_0` and `TEXCOORD_1`), its morph targets and their weights,
//! its skin posed by the joints'
//! nodes; the metallic-roughness material's core factors and its five
//! textures (PNG or JPEG decoded by the engine's decoders into `stills` for
//! `Still` nodes: the base colour and emission as sRGB, keyed `image<i>`,
//! the maps as plain numbers, keyed `image<i>/numbers`), each read at its
//! `texCoord` moved by `KHR_texture_transform`; `alphaMode`, `doubleSided`,
//! `KHR_materials_unlit`, `KHR_materials_emissive_strength`; cameras as
//! `Camera` nodes (outputs `camera/<node>`); `KHR_lights_punctual` as
//! `SceneLight`s; and one animation the caller picks, its node TRS channels
//! as `Curve::Keys` on the `Transform3`s and its weights on the meshes (LINEAR and STEP as they are,
//! CUBICSPLINE as Bézier keys; a rotation becomes Euler degrees per key, so
//! between keys it turns by linear Euler angles, not by slerp; of the angles
//! that state a key's rotation, the ones nearest the key before are taken).
//! The output
//! `"scene"` is every node merged.
//!
//! Colours are linear Rec.709 in glTF and are carried into linear PixlRGB.
//! Accessors may be sparse.
//! Everything else (other extensions, texture coordinates past the second,
//! a second set of joints, tangents, points and lines) is
//! named in `skipped`, never dropped silently; an extension the file
//! *requires* and PIXL does not read is refused. Untrusted input: every
//! index and length is checked, buffers are sliced only within their
//! bounds, a picture's size is held to `limits` before it is decoded, and
//! what the file expands to is held to a budget from its size.

use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;

use super::{LowerBuilder, leaf};
use crate::color::{Cicp, cms, pixlrgb};
use crate::error::PixlError;
use crate::graph::curve::{Curve, Interp, Key};
use crate::graph::nodes::comp::matrix4::Matrix4;
use crate::graph::nodes::scene::{
    MaterialMaps, MaterialSpec, ScaledInput, TextureInput,
    camera::Camera,
    scene_light::SceneLight,
    scene_merge::SceneMerge,
    scene_mesh::{MeshSource, SceneMesh, Skin},
};
use crate::graph::nodes::still::Still;
use crate::graph::nodes::transform3::Transform3;
use crate::graph::value::{
    AlphaMode, CoordinateSet, DepthOfField, Faces, FarPlane, FieldOfView, LightKind, LightRange,
    MeshGeometry, MorphTarget, OrthographicDepth, Projection, SceneLight as Light, Shading,
    SkinVertex, TextureCoordinates, TextureSampler, TextureWrap,
};
use crate::graph::{Graph, NodeKind, Rect, Uid};
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::request::{InputFormat, Resampler};
use crate::time::Time;

/// A glTF file as the caller holds it.
pub enum GltfFile<'a> {
    /// A `.gltf`: its JSON, and the bytes of every external buffer and
    /// image by the `uri` the file names (`data:` URIs need no entry).
    Json {
        /// The `.gltf` file's JSON bytes.
        json: &'a [u8],
        /// The bytes of each external buffer and image, by its `uri`.
        external: &'a HashMap<String, Vec<u8>>,
    },
    /// A `.glb`: JSON and BIN chunks in one container.
    Binary(&'a [u8]),
}

/// Which animation becomes curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GltfAnimation {
    /// None: every node at its rest pose.
    None,
    /// `animations[index]`.
    Index(usize),
}

/// What [`graph_from_gltf`] makes.
pub struct GltfImport {
    /// Outputs `"scene"` and `camera/<node index>` per camera node.
    pub graph: Graph,
    /// Base-colour textures for `Resources::stills`, by key.
    pub stills: HashMap<String, Arc<Image>>,
    /// Triangles for `Resources::meshes`, by key.
    pub meshes: HashMap<String, Arc<MeshGeometry>>,
    /// Everything in the file that was not brought in, one line each.
    pub skipped: Vec<String>,
}

// ── The JSON (only what is read; glTF allows extra fields) ────────────────

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Root {
    asset: Asset,
    scene: Option<usize>,
    #[serde(default)]
    scenes: Vec<SceneJ>,
    #[serde(default)]
    nodes: Vec<NodeJ>,
    #[serde(default)]
    meshes: Vec<MeshJ>,
    #[serde(default)]
    accessors: Vec<AccessorJ>,
    #[serde(default)]
    buffer_views: Vec<ViewJ>,
    #[serde(default)]
    buffers: Vec<BufferJ>,
    #[serde(default)]
    materials: Vec<MaterialJ>,
    #[serde(default)]
    textures: Vec<TextureJ>,
    #[serde(default)]
    images: Vec<ImageJ>,
    #[serde(default)]
    samplers: Vec<SamplerJ>,
    #[serde(default)]
    cameras: Vec<CameraJ>,
    #[serde(default)]
    animations: Vec<AnimationJ>,
    #[serde(default)]
    skins: Vec<SkinJ>,
    #[serde(default)]
    extensions_used: Vec<String>,
    #[serde(default)]
    extensions_required: Vec<String>,
    extensions: Option<RootExtensions>,
}

#[derive(Deserialize)]
struct Asset {
    version: String,
}

#[derive(Deserialize)]
struct SceneJ {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Deserialize)]
struct NodeJ {
    #[serde(default)]
    children: Vec<usize>,
    mesh: Option<usize>,
    camera: Option<usize>,
    skin: Option<usize>,
    matrix: Option<[f64; 16]>,
    translation: Option<[f64; 3]>,
    rotation: Option<[f64; 4]>,
    scale: Option<[f64; 3]>,
    #[serde(default)]
    weights: Vec<f64>,
    extensions: Option<NodeExtensions>,
}

#[derive(Deserialize)]
struct NodeExtensions {
    #[serde(rename = "KHR_lights_punctual")]
    lights: Option<LightRef>,
}

#[derive(Deserialize)]
struct LightRef {
    light: usize,
}

#[derive(Deserialize)]
struct MeshJ {
    primitives: Vec<PrimitiveJ>,
    #[serde(default)]
    weights: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SkinJ {
    inverse_bind_matrices: Option<usize>,
    joints: Vec<usize>,
}

#[derive(Deserialize)]
struct PrimitiveJ {
    attributes: HashMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: Option<u32>,
    #[serde(default)]
    targets: Vec<HashMap<String, usize>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct AccessorJ {
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    #[serde(default)]
    normalized: bool,
    count: usize,
    #[serde(rename = "type")]
    kind: String,
    sparse: Option<SparseJ>,
}

/// Elements of an accessor stated over its dense ones (or over zeros).
#[derive(Deserialize)]
struct SparseJ {
    count: usize,
    indices: SparsePartJ,
    values: SparsePartJ,
}

/// Tightly packed data of a sparse accessor. `values` take their accessor's
/// component type and state none.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SparsePartJ {
    buffer_view: usize,
    #[serde(default)]
    byte_offset: usize,
    component_type: Option<u32>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ViewJ {
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BufferJ {
    uri: Option<String>,
    byte_length: usize,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MaterialJ {
    pbr_metallic_roughness: Option<PbrJ>,
    normal_texture: Option<TextureRefJ>,
    occlusion_texture: Option<TextureRefJ>,
    emissive_texture: Option<TextureRefJ>,
    emissive_factor: Option<[f64; 3]>,
    alpha_mode: Option<String>,
    alpha_cutoff: Option<f64>,
    #[serde(default)]
    double_sided: bool,
    #[serde(default)]
    extensions: HashMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PbrJ {
    base_color_factor: Option<[f64; 4]>,
    base_color_texture: Option<TextureRefJ>,
    metallic_factor: Option<f64>,
    roughness_factor: Option<f64>,
    metallic_roughness_texture: Option<TextureRefJ>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TextureRefJ {
    index: usize,
    #[serde(default)]
    tex_coord: usize,
    /// A normal map's.
    scale: Option<f64>,
    /// An occlusion map's.
    strength: Option<f64>,
    extensions: Option<TextureRefExtensions>,
}

#[derive(Deserialize)]
struct TextureRefExtensions {
    #[serde(rename = "KHR_texture_transform")]
    transform: Option<TransformJ>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct TransformJ {
    offset: Option<[f64; 2]>,
    /// Radians.
    rotation: Option<f64>,
    scale: Option<[f64; 2]>,
    tex_coord: Option<usize>,
}

/// `KHR_materials_emissive_strength`.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmissiveStrengthJ {
    emissive_strength: Option<f64>,
}

#[derive(Deserialize)]
struct TextureJ {
    sampler: Option<usize>,
    source: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImageJ {
    uri: Option<String>,
    mime_type: Option<String>,
    buffer_view: Option<usize>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SamplerJ {
    mag_filter: Option<u32>,
    wrap_s: Option<u32>,
    wrap_t: Option<u32>,
}

#[derive(Deserialize)]
struct CameraJ {
    #[serde(rename = "type")]
    kind: String,
    perspective: Option<PerspectiveJ>,
    orthographic: Option<OrthographicJ>,
}

#[derive(Deserialize)]
struct PerspectiveJ {
    yfov: f64,
    znear: f64,
    zfar: Option<f64>,
}

#[derive(Deserialize)]
struct OrthographicJ {
    ymag: f64,
    znear: f64,
    zfar: f64,
}

#[derive(Deserialize)]
struct AnimationJ {
    channels: Vec<ChannelJ>,
    samplers: Vec<AnimSamplerJ>,
}

#[derive(Deserialize)]
struct ChannelJ {
    sampler: usize,
    target: TargetJ,
}

#[derive(Deserialize)]
struct TargetJ {
    node: Option<usize>,
    path: String,
}

#[derive(Deserialize)]
struct AnimSamplerJ {
    input: usize,
    output: usize,
    interpolation: Option<String>,
}

#[derive(Deserialize)]
struct RootExtensions {
    #[serde(rename = "KHR_lights_punctual")]
    lights: Option<LightsJ>,
}

#[derive(Deserialize)]
struct LightsJ {
    lights: Vec<LightJ>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LightJ {
    #[serde(rename = "type")]
    kind: String,
    color: Option<[f64; 3]>,
    intensity: Option<f64>,
    range: Option<f64>,
    spot: Option<SpotJ>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SpotJ {
    inner_cone_angle: Option<f64>,
    outer_cone_angle: Option<f64>,
}

/// The extensions PIXL reads.
const READ_EXTENSIONS: [&str; 4] = [
    "KHR_lights_punctual",
    "KHR_materials_emissive_strength",
    "KHR_materials_unlit",
    "KHR_texture_transform",
];

/// The attributes read off a primitive, and off a morph target.
const ATTRIBUTES: [&str; 6] = [
    "POSITION",
    "NORMAL",
    "TEXCOORD_0",
    "TEXCOORD_1",
    "JOINTS_0",
    "WEIGHTS_0",
];
const TARGET_ATTRIBUTES: [&str; 2] = ["POSITION", "NORMAL"];

/// What an import may make of a file (geometry, morph targets, meshes,
/// animation keys, decoded pictures): accessors and pictures can be named any
/// number of times, so this many bytes per byte of the file, and never less
/// than the floor. Real files expand a few tens of times at most.
const EXPANDED_PER_BYTE: u64 = 64;
const EXPANDED_FLOOR: u64 = 1 << 30;

/// What makes two primitives' triangles the same: mode, indices, attributes,
/// morph targets.
type Shape = (
    u32,
    Option<usize>,
    [Option<usize>; ATTRIBUTES.len()],
    Vec<[Option<usize>; 2]>,
);

/// What makes two `images[]` the same picture: URI, the view's `(buffer,
/// offset, length)`, MIME type.
type Source<'a> = (
    Option<&'a str>,
    Option<(usize, usize, usize)>,
    Option<&'a str>,
);

// ── Bytes ─────────────────────────────────────────────────────────────────

/// Standard base64 (RFC 4648, padding optional, no whitespace).
fn base64(s: &str, field: &str) -> Result<Vec<u8>, PixlError> {
    let s = s.trim_end_matches('=');
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(PixlError::invalid(
                    field,
                    "a data URI's base64 holds a character outside the alphabet",
                ));
            }
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// A URI's bytes: a base64 `data:` URI, or the caller's entry for it.
fn uri_bytes(
    uri: &str,
    external: &HashMap<String, Vec<u8>>,
    field: &str,
) -> Result<Vec<u8>, PixlError> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (_, data) = rest
            .split_once(";base64,")
            .ok_or_else(|| PixlError::invalid(field, "a data URI must be base64 (\";base64,\")"))?;
        return base64(data, field);
    }
    external.get(uri).cloned().ok_or_else(|| {
        PixlError::invalid(
            field,
            format!("the file names {uri:?}; hand its bytes over by that key"),
        )
    })
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..)?.first_chunk().map(|s| u32::from_le_bytes(*s))
}

/// A GLB's JSON chunk and BIN chunk (if any).
fn glb(b: &[u8]) -> Result<(&[u8], Option<&[u8]>), PixlError> {
    let bad = |d: &str| PixlError::invalid("file", format!("not a glTF binary: {d}"));
    if b.get(0..4) != Some(b"glTF") {
        return Err(bad("no glTF magic"));
    }
    if u32_at(b, 4) != Some(2) {
        return Err(bad("container version is not 2"));
    }
    let total = u32_at(b, 8).ok_or_else(|| bad("truncated header"))? as usize;
    let b = b
        .get(..total)
        .ok_or_else(|| bad("shorter than its stated length"))?;
    let (mut at, mut json, mut bin) = (12usize, None, None);
    while at + 8 <= b.len() {
        let len = u32_at(b, at).ok_or_else(|| bad("truncated chunk"))? as usize;
        let kind = u32_at(b, at + 4).ok_or_else(|| bad("truncated chunk"))?;
        let body = b
            .get(at + 8..at.saturating_add(8).saturating_add(len))
            .ok_or_else(|| bad("a chunk runs past the end"))?;
        match kind {
            0x4E4F_534A if json.is_none() => json = Some(body),
            0x004E_4942 if bin.is_none() => bin = Some(body),
            _ => {}
        }
        at = at.saturating_add(8).saturating_add(len);
    }
    Ok((json.ok_or_else(|| bad("no JSON chunk"))?, bin))
}

// ── Accessors ─────────────────────────────────────────────────────────────

struct Doc<'a> {
    root: Root,
    buffers: Vec<Vec<u8>>,
    external: &'a HashMap<String, Vec<u8>>,
}

/// Reads one component from its bytes (`normalized` as glTF maps it).
type ComponentReader = fn(&[u8], bool) -> f64;

fn width_of(kind: &str) -> Option<usize> {
    Some(match kind {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => return None,
    })
}

/// A component type's size in bytes and reader; refused by `field`.
fn component(kind: u32, field: &str) -> Result<(usize, ComponentReader), PixlError> {
    Ok(match kind {
        5120 => (1, |b, n| {
            let v = f64::from(b[0] as i8);
            if n { (v / 127.0).max(-1.0) } else { v }
        }),
        5121 => (1, |b, n| {
            let v = f64::from(b[0]);
            if n { v / 255.0 } else { v }
        }),
        5122 => (2, |b, n| {
            let v = f64::from(i16::from_le_bytes([b[0], b[1]]));
            if n { (v / 32767.0).max(-1.0) } else { v }
        }),
        5123 => (2, |b, n| {
            let v = f64::from(u16::from_le_bytes([b[0], b[1]]));
            if n { v / 65535.0 } else { v }
        }),
        5125 => (4, |b, _| {
            f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        5126 => (4, |b, _| {
            f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        other => {
            return Err(PixlError::invalid(
                field,
                format!("{other} is not a glTF component type"),
            ));
        }
    })
}

/// How an element's bytes are read: `width` components of `size` bytes.
#[derive(Clone, Copy)]
struct Element {
    width: usize,
    size: usize,
    read: ComponentReader,
    normalized: bool,
}

/// `count` elements `stride` apart from `offset` of a view's `bytes`; refused
/// by `field` where they run past it.
fn elements(
    bytes: &[u8],
    offset: usize,
    stride: usize,
    count: usize,
    e: Element,
    field: &str,
) -> Result<Vec<f64>, PixlError> {
    if count > 0 {
        let last = (count - 1)
            .checked_mul(stride)
            .and_then(|o| o.checked_add(offset))
            .and_then(|o| o.checked_add(e.size * e.width));
        if last.is_none_or(|l| l > bytes.len()) {
            return Err(PixlError::invalid(
                field,
                "its elements run past its buffer view",
            ));
        }
    }
    let mut out = Vec::with_capacity(count * e.width);
    for k in 0..count {
        let at = offset + k * stride;
        for c in 0..e.width {
            let o = at + c * e.size;
            out.push((e.read)(&bytes[o..o + e.size], e.normalized));
        }
    }
    Ok(out)
}

impl Doc<'_> {
    /// Buffer view `v` and its bytes, inside its buffer; `field` names what
    /// asks for it.
    fn view(&self, v: usize, field: &str) -> Result<(&ViewJ, &[u8]), PixlError> {
        let view = self
            .root
            .buffer_views
            .get(v)
            .ok_or_else(|| PixlError::invalid(field, "no such buffer view"))?;
        let buf = self.buffers.get(view.buffer).ok_or_else(|| {
            PixlError::invalid(&format!("bufferViews[{v}].buffer"), "no such buffer")
        })?;
        let bytes = view
            .byte_offset
            .checked_add(view.byte_length)
            .and_then(|end| buf.get(view.byte_offset..end))
            .ok_or_else(|| {
                PixlError::invalid(&format!("bufferViews[{v}]"), "runs past its buffer")
            })?;
        Ok((view, bytes))
    }

    /// Accessor `i` as `f64`s, `width` per element (normalised integers
    /// mapped as glTF says), its sparse elements put over its dense ones (or
    /// zeros), every read inside its view and buffer.
    fn floats(&self, i: usize, want: &[usize]) -> Result<(Vec<f64>, usize), PixlError> {
        let field = format!("accessors[{i}]");
        let a = self
            .root
            .accessors
            .get(i)
            .ok_or_else(|| PixlError::invalid(&field, "no such accessor"))?;
        let width = width_of(&a.kind)
            .filter(|w| want.contains(w))
            .ok_or_else(|| {
                PixlError::invalid(
                    &format!("{field}.type"),
                    format!("{} is not what this use takes", a.kind),
                )
            })?;
        let (size, read) = component(a.component_type, &format!("{field}.componentType"))?;
        let element = Element {
            width,
            size,
            read,
            normalized: a.normalized,
        };
        let mut out = match a.buffer_view {
            None => {
                // No view: zeros, as the specification says; held to the
                // file's own size so a forged count cannot allocate.
                let total: usize = self.buffers.iter().map(Vec::len).sum();
                if a.count > total.max(1) {
                    return Err(PixlError::invalid(
                        &format!("{field}.count"),
                        "an accessor without data larger than the file",
                    ));
                }
                vec![0.0; a.count * width]
            }
            Some(v) => {
                let (view, bytes) = self.view(v, &format!("{field}.bufferView"))?;
                let stride = view.byte_stride.unwrap_or(size * width);
                if stride < size * width {
                    return Err(PixlError::invalid(
                        &format!("bufferViews[{v}].byteStride"),
                        "shorter than an element",
                    ));
                }
                elements(bytes, a.byte_offset, stride, a.count, element, &field)?
            }
        };
        if let Some(sparse) = &a.sparse {
            let field = format!("{field}.sparse");
            if sparse.count == 0 || sparse.count > a.count {
                return Err(PixlError::invalid(
                    &format!("{field}.count"),
                    format!("1 to the accessor's {}", a.count),
                ));
            }
            let tight =
                |part: &SparsePartJ, e: Element, field: &str| -> Result<Vec<f64>, PixlError> {
                    let (view, bytes) =
                        self.view(part.buffer_view, &format!("{field}.bufferView"))?;
                    if view.byte_stride.is_some() {
                        return Err(PixlError::invalid(
                            &format!("bufferViews[{}].byteStride", part.buffer_view),
                            "a sparse accessor's data is tightly packed",
                        ));
                    }
                    elements(
                        bytes,
                        part.byte_offset,
                        e.size * e.width,
                        sparse.count,
                        e,
                        field,
                    )
                };
            let kind = format!("{field}.indices.componentType");
            let stated = sparse
                .indices
                .component_type
                .filter(|t| [5121, 5123, 5125].contains(t))
                .ok_or_else(|| {
                    PixlError::invalid(&kind, "indices are integers of type [5121, 5123, 5125]")
                })?;
            let (size, read) = component(stated, &kind)?;
            let index = Element {
                width: 1,
                size,
                read,
                normalized: false,
            };
            let at = tight(&sparse.indices, index, &format!("{field}.indices"))?;
            let values = tight(&sparse.values, element, &format!("{field}.values"))?;
            let mut next = 0;
            for (k, value) in at.iter().zip(values.chunks_exact(width)) {
                // An unsigned integer of at most 32 bits, exact in f64.
                let k = *k as usize;
                if k < next || k >= a.count {
                    return Err(PixlError::invalid(
                        &format!("{field}.indices"),
                        "must increase strictly and stay below the accessor's count",
                    ));
                }
                out[k * width..(k + 1) * width].copy_from_slice(value);
                next = k + 1;
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(PixlError::invalid(
                &field,
                "holds a value that is not finite",
            ));
        }
        Ok((out, width))
    }

    /// Accessor `i`, which holds indices, has one of the unsigned integer
    /// types in `allowed` (a missing one is [`Doc::floats`]'s to refuse).
    fn unsigned(&self, i: usize, allowed: &[u32]) -> Result<(), PixlError> {
        match self.root.accessors.get(i) {
            Some(a) if a.normalized || !allowed.contains(&a.component_type) => {
                Err(PixlError::invalid(
                    &format!("accessors[{i}].componentType"),
                    format!("indices are unnormalised integers of type {allowed:?}"),
                ))
            }
            _ => Ok(()),
        }
    }

    /// The bytes of image `i` (its view or its URI) and its format.
    fn image(&self, i: usize) -> Result<(Vec<u8>, InputFormat), PixlError> {
        let field = format!("images[{i}]");
        let im = self
            .root
            .images
            .get(i)
            .ok_or_else(|| PixlError::invalid(&field, "no such image"))?;
        let bytes = match (&im.uri, im.buffer_view) {
            (Some(uri), _) => uri_bytes(uri, self.external, &format!("{field}.uri"))?,
            (None, Some(v)) => self.view(v, &format!("{field}.bufferView"))?.1.to_vec(),
            (None, None) => {
                return Err(PixlError::invalid(
                    &field,
                    "names neither a uri nor a bufferView",
                ));
            }
        };
        let format = match (im.mime_type.as_deref(), &im.uri) {
            (Some("image/png"), _) => InputFormat::Png,
            (Some("image/jpeg"), _) => InputFormat::Jpeg,
            (None, Some(u))
                if u.to_ascii_lowercase().ends_with(".png") || u.starts_with("data:image/png") =>
            {
                InputFormat::Png
            }
            (None, Some(u))
                if [".jpg", ".jpeg"]
                    .iter()
                    .any(|e| u.to_ascii_lowercase().ends_with(e))
                    || u.starts_with("data:image/jpeg") =>
            {
                InputFormat::Jpeg
            }
            (m, _) => {
                return Err(PixlError::invalid(
                    &format!("{field}.mimeType"),
                    format!("{m:?}: glTF's core images are PNG or JPEG"),
                ));
            }
        };
        Ok((bytes, format))
    }
}

// ── Conversions ───────────────────────────────────────────────────────────

/// Rec.709 primaries: glTF's linear colours.
const REC709_XY: [[f64; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];

fn to_pixlrgb(c: [f64; 3]) -> [f32; 3] {
    let m = pixlrgb::from_primaries(REC709_XY);
    [0, 1, 2].map(|r| (m[r][0] * c[0] + m[r][1] * c[1] + m[r][2] * c[2]) as f32)
}

/// A unit quaternion `(x, y, z, w)` as `Transform3`'s Euler degrees (`R =
/// Rz · Ry · Rx`).
fn euler(q: [f64; 4]) -> [f64; 3] {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(1e-300);
    let [x, y, z, w] = q.map(|v| v / l);
    let r00 = 1.0 - 2.0 * (y * y + z * z);
    let r01 = 2.0 * (x * y - z * w);
    let r10 = 2.0 * (x * y + z * w);
    let r11 = 1.0 - 2.0 * (x * x + z * z);
    let r20 = 2.0 * (x * z - y * w);
    let r21 = 2.0 * (y * z + x * w);
    let r22 = 1.0 - 2.0 * (x * x + y * y);
    let beta = (-r20).clamp(-1.0, 1.0).asin();
    let (alpha, gamma) = if r20.abs() < 1.0 - 1e-9 {
        (r21.atan2(r22), r10.atan2(r00))
    } else {
        (0.0, (-r01).atan2(r11))
    };
    [alpha.to_degrees(), beta.to_degrees(), gamma.to_degrees()]
}

/// Of the Euler angles that state the rotation `[a, b, g]`, the ones nearest
/// `before`: `(a, b, g)` and `(a + 180, 180 − b, g + 180)`, each angle within
/// half a turn; at `b = ±90` only `g ∓ a` is fixed, so `a` may stay.
fn nearest(before: [f64; 3], [a, b, g]: [f64; 3]) -> [f64; 3] {
    let mut ways = vec![[a, b, g], [a + 180.0, 180.0 - b, g + 180.0]];
    if (b.abs() - 90.0).abs() < 0.01 {
        ways.push([before[0], b, g + b.signum() * (before[0] - a)]);
    }
    let away = |w: &[f64; 3]| (0..3).map(|c| (w[c] - before[c]).abs()).sum::<f64>();
    ways.into_iter()
        .map(|w| [0, 1, 2].map(|c| w[c] - 360.0 * ((w[c] - before[c]) / 360.0).round()))
        .min_by(|x, y| away(x).total_cmp(&away(y)))
        .unwrap_or([a, b, g])
}

/// What a texture's samples are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Holds {
    /// sRGB colour, as glTF states of base-colour and emissive textures.
    Colour,
    /// Numbers: normals, occlusion, roughness, metallic.
    Numbers,
}

/// The node graph being built.
struct Build<'a> {
    doc: &'a Doc<'a>,
    b: LowerBuilder,
    frame: Rect,
    limits: Option<&'a Limits>,
    skipped: Vec<String>,
    stills: HashMap<String, Arc<Image>>,
    meshes: HashMap<String, Arc<MeshGeometry>>,
    /// The bytes left of the budget ([`EXPANDED_PER_BYTE`]).
    budget: u64,
    /// Triangles already made, shared by the primitives that name them.
    shapes: HashMap<Shape, Arc<MeshGeometry>>,
    /// The first image of each source.
    sources: HashMap<Source<'a>, usize>,
    /// Still node per decoded image, read as colour or as numbers.
    textures: HashMap<(usize, Holds), Uid>,
    /// Each node's Transform, once it is made.
    poses: HashMap<usize, Uid>,
    /// Skinned meshes, made once every joint is: (node, mesh, skin).
    skinned: Vec<(usize, usize, usize)>,
    /// Curves on the morph weights of a node's mesh.
    weights: HashMap<usize, Vec<crate::graph::ParamCurve>>,
    /// Curves per node index (from the chosen animation).
    curves: HashMap<usize, Vec<crate::graph::ParamCurve>>,
    scenes: Vec<Uid>,
    cameras: Vec<(String, Uid)>,
    visited: Vec<bool>,
}

/// The most nodes deep a glTF tree may nest.
const MAX_DEPTH: usize = 256;

impl<'a> Build<'a> {
    /// `bytes` of the budget, before they are made; refused by `field`.
    fn charge(&mut self, bytes: u64, field: &str) -> Result<(), PixlError> {
        self.budget = self.budget.checked_sub(bytes).ok_or_else(|| {
            PixlError::invalid(
                field,
                "expands to more than 64 bytes per byte of the file (and 1 GiB)",
            )
        })?;
        Ok(())
    }

    fn node(&mut self, i: usize, parent: Option<Uid>, depth: usize) -> Result<(), PixlError> {
        let field = format!("nodes[{i}]");
        let n = self
            .doc
            .root
            .nodes
            .get(i)
            .ok_or_else(|| PixlError::invalid(&field, "no such node"))?;
        if depth > MAX_DEPTH || self.visited[i] {
            return Err(PixlError::invalid(
                &field,
                "the node tree loops or nests past 256 deep",
            ));
        }
        self.visited[i] = true;
        let path = format!("nodes/{i}");
        let from: Vec<(&str, Uid)> = parent.map(|p| ("parent", p)).into_iter().collect();
        let curves = self.curves.remove(&i).unwrap_or_default();
        let transform = match n.matrix {
            Some(m) => {
                if !curves.is_empty() {
                    self.skipped
                        .push(format!("{field}: animation on a node stated by a matrix"));
                }
                self.b.add(
                    &path,
                    NodeKind::Matrix4(Matrix4 { matrix: m }),
                    &from,
                    Vec::new(),
                )
            }
            None => self.b.add(
                &path,
                NodeKind::Transform3(Transform3 {
                    translate: n.translation.unwrap_or([0.0; 3]),
                    rotate: euler(n.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0])),
                    scale: n.scale.unwrap_or([1.0; 3]),
                    anchor: [0.0; 3],
                }),
                &from,
                curves,
            ),
        };
        self.poses.insert(i, transform);
        match (n.mesh, n.skin) {
            (Some(m), Some(s)) => self.skinned.push((i, m, s)),
            (Some(m), None) => self.mesh(i, m, &[("transform", transform)], Skin::AsBound)?,
            (None, _) => {}
        }
        if let Some(c) = n.camera {
            let cam = self.camera(c, transform, &path)?;
            self.cameras.push((format!("camera/{i}"), cam));
        }
        if let Some(l) = n.extensions.as_ref().and_then(|e| e.lights.as_ref()) {
            let light = self.light(l.light)?;
            let u = self.b.add(
                &format!("{path}/light"),
                NodeKind::SceneLight(SceneLight { light }),
                &[("transform", transform)],
                Vec::new(),
            );
            self.scenes.push(u);
        }
        for &c in &n.children {
            self.node(c, Some(transform), depth + 1)?;
        }
        Ok(())
    }

    /// The mesh of node `i`, posed by skin `s`'s joints.
    fn skinned(&mut self, i: usize, m: usize, s: usize) -> Result<(), PixlError> {
        let field = format!("skins[{s}]");
        let skin = self
            .doc
            .root
            .skins
            .get(s)
            .ok_or_else(|| PixlError::invalid(&field, "no such skin"))?;
        // Each posed node holds its joints and their matrices.
        self.charge(256 * skin.joints.len() as u64, &format!("{field}.joints"))?;
        let mut joints = Vec::with_capacity(skin.joints.len());
        for (k, j) in skin.joints.iter().enumerate() {
            let pose = self.poses.get(j).ok_or_else(|| {
                PixlError::invalid(
                    &format!("{field}.joints[{k}]"),
                    format!("node {j} is not in the scene"),
                )
            })?;
            joints.push(("joints", *pose));
        }
        let inverse_bind = match skin.inverse_bind_matrices {
            Some(a) => {
                let (v, _) = self.doc.floats(a, &[16])?;
                v.as_chunks::<16>()
                    .0
                    .iter()
                    .map(|m| std::array::from_fn(|k| m[k]))
                    .collect()
            }
            None => vec![crate::graph::nodes::transform3::IDENTITY; joints.len()],
        };
        if inverse_bind.len() < joints.len() {
            return Err(PixlError::invalid(
                &format!("{field}.inverseBindMatrices"),
                "fewer than the joints",
            ));
        }
        let inverse_bind = inverse_bind[..joints.len()].to_vec();
        self.mesh(i, m, &joints, Skin::Posed { inverse_bind })
    }

    /// Mesh `m` as node `i` draws it, placed by the edges `by`.
    fn mesh(
        &mut self,
        i: usize,
        m: usize,
        by: &[(&str, Uid)],
        skin: Skin,
    ) -> Result<(), PixlError> {
        let curves = self.weights.remove(&i).unwrap_or_default();
        let field = format!("meshes[{m}]");
        let mesh = self
            .doc
            .root
            .meshes
            .get(m)
            .ok_or_else(|| PixlError::invalid(&field, "no such mesh"))?;
        for (p, prim) in mesh.primitives.iter().enumerate() {
            let pf = format!("{field}.primitives[{p}]");
            let key = format!("mesh{m}/primitive{p}");
            for a in prim.attributes.keys() {
                if !ATTRIBUTES.contains(&a.as_str()) {
                    self.skipped.push(format!("{pf}.attributes.{a}: not read"));
                }
            }
            for (k, t) in prim.targets.iter().enumerate() {
                if t.is_empty() {
                    return Err(PixlError::invalid(
                        &format!("{pf}.targets[{k}]"),
                        "a morph target names at least one attribute",
                    ));
                }
                let mut unread: Vec<&String> = t
                    .keys()
                    .filter(|a| !TARGET_ATTRIBUTES.contains(&a.as_str()))
                    .collect();
                unread.sort_unstable();
                for a in unread {
                    self.skipped
                        .push(format!("{pf}.targets[{k}].{a}: not read"));
                }
            }
            if !self.meshes.contains_key(&key) {
                let shape: Shape = (
                    prim.mode.unwrap_or(4),
                    prim.indices,
                    ATTRIBUTES.map(|a| prim.attributes.get(a).copied()),
                    prim.targets
                        .iter()
                        .map(|t| TARGET_ATTRIBUTES.map(|a| t.get(a).copied()))
                        .collect(),
                );
                let g = match self.shapes.get(&shape) {
                    Some(g) => g.clone(),
                    None => {
                        let Some(g) = self.geometry(prim, &pf)? else {
                            continue;
                        };
                        g.check(&pf)?;
                        let g = Arc::new(g);
                        self.shapes.insert(shape, g.clone());
                        g
                    }
                };
                self.meshes.insert(key.clone(), g);
            }
            let (material, textures) = self.material(prim.material)?;
            material.coordinates_on(&self.meshes[&key].second_uvs, &format!("{pf}.material"))?;
            let mut inputs = by.to_vec();
            inputs.extend(textures);
            let count = prim.targets.len();
            // The node and its weights, once per node that draws the mesh.
            self.charge(1024 + 16 * count as u64, &pf)?;
            let own = &self.doc.root.nodes[i].weights;
            let weights = if own.is_empty() { &mesh.weights } else { own };
            let morph = match weights.len() {
                0 => vec![0.0; count],
                n if n == count => weights.clone(),
                n => {
                    return Err(PixlError::invalid(
                        &format!("{pf}.targets"),
                        format!("{count} morph targets for {n} weights"),
                    ));
                }
            };
            if !curves.is_empty() && curves.len() != count {
                return Err(PixlError::invalid(
                    &format!("{pf}.targets"),
                    format!("{count} morph targets, {} of them animated", curves.len()),
                ));
            }
            let u = self.b.add(
                &format!("nodes/{i}/meshes/{m}/{p}"),
                NodeKind::SceneMesh(SceneMesh {
                    geometry: MeshSource::Resource { key },
                    morph,
                    skin: skin.clone(),
                    material,
                }),
                &inputs,
                curves.clone(),
            );
            self.scenes.push(u);
        }
        Ok(())
    }

    /// A primitive's triangles (`None` for points and lines, skipped).
    fn geometry(
        &mut self,
        prim: &PrimitiveJ,
        field: &str,
    ) -> Result<Option<MeshGeometry>, PixlError> {
        let mode = prim.mode.unwrap_or(4);
        if mode < 4 {
            self.skipped
                .push(format!("{field}.mode: points and lines are not drawn"));
            return Ok(None);
        }
        if mode > 6 {
            return Err(PixlError::invalid(
                &format!("{field}.mode"),
                "not a glTF primitive mode",
            ));
        }
        let pos = *prim
            .attributes
            .get("POSITION")
            .ok_or_else(|| PixlError::invalid(&format!("{field}.attributes"), "no POSITION"))?;
        let (positions, _) = self.doc.floats(pos, &[3])?;
        let n = positions.len() / 3;
        let doc = self.doc;
        let counted = |a: Option<&usize>, width: usize| {
            let Some(a) = a else { return Ok(None) };
            let (v, _) = doc.floats(*a, &[width])?;
            if v.len() != n * width {
                return Err(PixlError::invalid(
                    &format!("{field}.attributes"),
                    "attributes of different counts",
                ));
            }
            Ok(Some(v))
        };
        let normals = counted(prim.attributes.get("NORMAL"), 3)?;
        let uvs = counted(prim.attributes.get("TEXCOORD_0"), 2)?;
        let second = counted(prim.attributes.get("TEXCOORD_1"), 2)?;
        let list: Vec<u32> = match prim.indices {
            Some(a) => {
                self.doc.unsigned(a, &[5121, 5123, 5125])?;
                let (v, _) = self.doc.floats(a, &[1])?;
                v.into_iter().map(|i| i as u32).collect()
            }
            None => (0..n as u32).collect(),
        };
        // What the triangles will hold, before they are made: flat normals
        // give every corner its own vertex, and each target is a whole copy.
        let corners = 3 * match mode {
            4 => list.len() / 3,
            _ => list.len().saturating_sub(2),
        };
        let vertices = if normals.is_some() { n } else { n.max(corners) };
        let each = 32
            + if second.is_some() { 8 } else { 0 }
            + if prim.attributes.contains_key("JOINTS_0") {
                24
            } else {
                0
            }
            + 24 * prim.targets.len() as u64;
        let bytes = (vertices as u64)
            .saturating_mul(each)
            .saturating_add(4 * corners as u64);
        if prim.targets.is_empty() {
            self.charge(bytes, field)?;
        } else {
            self.charge(bytes, &format!("{field}.targets"))?;
        }
        let indices: Vec<u32> = match mode {
            4 => list,
            5 => (2..list.len())
                .flat_map(|k| {
                    if k.is_multiple_of(2) {
                        [list[k - 2], list[k - 1], list[k]]
                    } else {
                        [list[k - 1], list[k - 2], list[k]]
                    }
                })
                .collect(),
            _ => (2..list.len())
                .flat_map(|k| [list[0], list[k - 1], list[k]])
                .collect(),
        };
        if let Some(bad) = indices.iter().find(|i| **i as usize >= n) {
            return Err(PixlError::invalid(
                &format!("{field}.indices"),
                format!("index {bad} past {n} vertices"),
            ));
        }
        let v3 = |v: &[f64], i: usize| [v[i * 3] as f32, v[i * 3 + 1] as f32, v[i * 3 + 2] as f32];
        let pair = |v: &[f64], i: usize| [v[i * 2] as f32, v[i * 2 + 1] as f32];
        if let Some(a) = prim.attributes.get("JOINTS_0") {
            self.doc.unsigned(*a, &[5121, 5123])?;
        }
        let joints = counted(prim.attributes.get("JOINTS_0"), 4)?;
        let follow = counted(prim.attributes.get("WEIGHTS_0"), 4)?;
        let skin: Vec<SkinVertex> = match (joints, follow) {
            (Some(j), Some(w)) => (0..n)
                .map(|i| {
                    let w: [f64; 4] = std::array::from_fn(|k| w[i * 4 + k].max(0.0));
                    let whole: f64 = w.iter().sum();
                    SkinVertex {
                        joints: std::array::from_fn(|k| j[i * 4 + k] as u16),
                        weights: w.map(|v| if whole > 0.0 { (v / whole) as f32 } else { 0.0 }),
                    }
                })
                .collect(),
            (None, None) => Vec::new(),
            (Some(_), None) | (None, Some(_)) => {
                return Err(PixlError::invalid(
                    &format!("{field}.attributes"),
                    "JOINTS_0 and WEIGHTS_0 come together",
                ));
            }
        };
        let mut targets = Vec::with_capacity(prim.targets.len());
        for t in &prim.targets {
            let part = |name: &str| {
                Ok::<_, PixlError>(match counted(t.get(name), 3)? {
                    Some(v) => (0..n).map(|i| v3(&v, i)).collect(),
                    None => vec![[0.0f32; 3]; n],
                })
            };
            targets.push(MorphTarget {
                positions: part("POSITION")?,
                normals: part("NORMAL")?,
            });
        }
        Ok(Some(match normals {
            Some(nv) => MeshGeometry {
                skin,
                targets,
                positions: (0..n).map(|i| v3(&positions, i)).collect(),
                normals: (0..n).map(|i| v3(&nv, i)).collect(),
                uvs: (0..n)
                    .map(|i| uvs.as_ref().map_or([0.0; 2], |u| pair(u, i)))
                    .collect(),
                second_uvs: second
                    .as_ref()
                    .map_or_else(Vec::new, |u| (0..n).map(|i| pair(u, i)).collect()),
                indices: indices[..indices.len() / 3 * 3].to_vec(),
            },
            None => {
                // Flat normals: every triangle its own three vertices.
                let mut g = MeshGeometry {
                    positions: Vec::new(),
                    normals: Vec::new(),
                    uvs: Vec::new(),
                    second_uvs: Vec::new(),
                    indices: Vec::new(),
                    skin: Vec::new(),
                    targets: targets
                        .iter()
                        .map(|_| MorphTarget {
                            positions: Vec::new(),
                            normals: Vec::new(),
                        })
                        .collect(),
                };
                for t in indices.as_chunks::<3>().0 {
                    let p = [t[0], t[1], t[2]].map(|i| v3(&positions, i as usize).map(f64::from));
                    let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
                    let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
                    let c = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    let l = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
                    let nrm = if l > 0.0 {
                        c.map(|v| (v / l) as f32)
                    } else {
                        [0.0, 0.0, 1.0]
                    };
                    for &i in t {
                        let i = i as usize;
                        g.positions.push(v3(&positions, i));
                        g.normals.push(nrm);
                        g.uvs.push(uvs.as_ref().map_or([0.0; 2], |u| pair(u, i)));
                        g.second_uvs.extend(second.as_ref().map(|u| pair(u, i)));
                        g.indices.push(g.indices.len() as u32);
                        g.skin.extend(skin.get(i));
                        for (to, from) in g.targets.iter_mut().zip(&targets) {
                            to.positions.push(from.positions[i]);
                            to.normals.push(from.normals[i]);
                        }
                    }
                }
                g
            }
        }))
    }

    /// Texture `t` of `field` as an input and the node's edge to it; one on
    /// coordinates past TEXCOORD_1 is skipped.
    fn textured(
        &mut self,
        t: Option<&TextureRefJ>,
        holds: Holds,
        port: &'static str,
        field: &str,
        edges: &mut Vec<(&'static str, Uid)>,
    ) -> Result<TextureInput, PixlError> {
        let Some(t) = t else {
            return Ok(TextureInput::Untextured);
        };
        let moved = t.extensions.as_ref().and_then(|e| e.transform.as_ref());
        let set = match moved.and_then(|m| m.tex_coord).unwrap_or(t.tex_coord) {
            0 => CoordinateSet::First,
            1 => CoordinateSet::Second,
            past => {
                self.skipped.push(format!(
                    "{field}: texCoord {past} (only TEXCOORD_0 and TEXCOORD_1 are read); untextured"
                ));
                return Ok(TextureInput::Untextured);
            }
        };
        let narrow = |v: [f64; 2]| v.map(|v| v as f32);
        let coordinates = TextureCoordinates {
            set,
            offset: narrow(moved.and_then(|m| m.offset).unwrap_or([0.0; 2])),
            rotate_degrees: moved.and_then(|m| m.rotation).unwrap_or(0.0).to_degrees() as f32,
            scale: narrow(moved.and_then(|m| m.scale).unwrap_or([1.0; 2])),
        };
        let mut numbers = coordinates.offset.iter().chain(&coordinates.scale);
        if !(coordinates.rotate_degrees.is_finite() && numbers.all(|v| v.is_finite())) {
            return Err(PixlError::invalid(
                &format!("{field}.extensions.KHR_texture_transform"),
                "a number too large",
            ));
        }
        let (still, sampler) = self.texture(t.index, holds, coordinates)?;
        edges.push((port, still));
        Ok(TextureInput::Port { sampler })
    }

    /// The material spec and the edges to its textures' Stills (glTF's
    /// default material for `None`).
    #[allow(clippy::type_complexity)]
    fn material(
        &mut self,
        m: Option<usize>,
    ) -> Result<(MaterialSpec, Vec<(&'static str, Uid)>), PixlError> {
        let Some(m) = m else {
            return Ok((
                MaterialSpec {
                    base_colour: [1.0; 3],
                    alpha: 1.0,
                    base_colour_texture: TextureInput::Untextured,
                    maps: MaterialMaps::NONE,
                    shading: Shading::MetallicRoughness {
                        metallic: 1.0,
                        roughness: 1.0,
                        emissive: [0.0; 3],
                    },
                    alpha_mode: AlphaMode::Opaque,
                    faces: Faces::Front,
                },
                Vec::new(),
            ));
        };
        let field = format!("materials[{m}]");
        let mat = self
            .doc
            .root
            .materials
            .get(m)
            .ok_or_else(|| PixlError::invalid(&field, "no such material"))?;
        for e in mat.extensions.keys() {
            if !READ_EXTENSIONS.contains(&e.as_str()) {
                self.skipped
                    .push(format!("{field}.extensions.{e}: not read"));
            }
        }
        let pbr = mat.pbr_metallic_roughness.as_ref();
        let factor = pbr.and_then(|p| p.base_color_factor).unwrap_or([1.0; 4]);
        let unit = |v: f64, f: &str| -> Result<f32, PixlError> {
            if (0.0..=1.0).contains(&v) {
                Ok(v as f32)
            } else {
                Err(PixlError::invalid(
                    &format!("{field}.{f}"),
                    "must be in 0..=1",
                ))
            }
        };
        let glow = mat.emissive_factor.unwrap_or([0.0; 3]);
        for (values, name) in [
            (&factor[..], "pbrMetallicRoughness.baseColorFactor"),
            (&glow[..], "emissiveFactor"),
        ] {
            if values.iter().any(|v| *v < 0.0) {
                return Err(PixlError::invalid(
                    &format!("{field}.{name}"),
                    "must be at least 0",
                ));
            }
        }
        let base = to_pixlrgb([factor[0], factor[1], factor[2]]);
        let strong = format!("{field}.extensions.KHR_materials_emissive_strength.emissiveStrength");
        let strength = match mat.extensions.get("KHR_materials_emissive_strength") {
            Some(v) => EmissiveStrengthJ::deserialize(v)
                .map_err(|e| PixlError::invalid(&strong, e.to_string()))?
                .emissive_strength
                .unwrap_or(1.0),
            None => 1.0,
        };
        let emissive = to_pixlrgb(glow.map(|v| v * strength)).map(|c| c.max(0.0));
        if strength < 0.0 || emissive.iter().any(|c| !c.is_finite()) {
            return Err(PixlError::invalid(
                &strong,
                "at least 0, and finite times the factor",
            ));
        }
        let shading = if mat.extensions.contains_key("KHR_materials_unlit") {
            Shading::Unlit
        } else {
            Shading::MetallicRoughness {
                metallic: unit(
                    pbr.and_then(|p| p.metallic_factor).unwrap_or(1.0),
                    "metallicFactor",
                )?,
                roughness: unit(
                    pbr.and_then(|p| p.roughness_factor).unwrap_or(1.0),
                    "roughnessFactor",
                )?,
                emissive,
            }
        };
        let alpha_mode = match mat.alpha_mode.as_deref().unwrap_or("OPAQUE") {
            "OPAQUE" => AlphaMode::Opaque,
            "MASK" => AlphaMode::Mask {
                cutoff: unit(mat.alpha_cutoff.unwrap_or(0.5), "alphaCutoff")?,
            },
            "BLEND" => AlphaMode::Blend,
            other => {
                return Err(PixlError::invalid(
                    &format!("{field}.alphaMode"),
                    format!("{other:?} is not a glTF alpha mode"),
                ));
            }
        };
        let mut edges = Vec::new();
        let input = self.textured(
            pbr.and_then(|p| p.base_color_texture.as_ref()),
            Holds::Colour,
            "base_colour_texture",
            &format!("{field}.pbrMetallicRoughness.baseColorTexture"),
            &mut edges,
        )?;
        let maps = if shading == Shading::Unlit {
            MaterialMaps::NONE
        } else {
            let scaled = |t: TextureInput, scale: Option<f64>| match t {
                TextureInput::Untextured => ScaledInput::Untextured,
                TextureInput::Port { sampler } => ScaledInput::Port {
                    sampler,
                    scale: scale.unwrap_or(1.0) as f32,
                },
            };
            let steer = self.textured(
                pbr.and_then(|p| p.metallic_roughness_texture.as_ref()),
                Holds::Numbers,
                "metallic_roughness_texture",
                &format!("{field}.pbrMetallicRoughness.metallicRoughnessTexture"),
                &mut edges,
            )?;
            let normal = self.textured(
                mat.normal_texture.as_ref(),
                Holds::Numbers,
                "normal_texture",
                &format!("{field}.normalTexture"),
                &mut edges,
            )?;
            let occlusion = self.textured(
                mat.occlusion_texture.as_ref(),
                Holds::Numbers,
                "occlusion_texture",
                &format!("{field}.occlusionTexture"),
                &mut edges,
            )?;
            let emissive = self.textured(
                mat.emissive_texture.as_ref(),
                Holds::Colour,
                "emissive_texture",
                &format!("{field}.emissiveTexture"),
                &mut edges,
            )?;
            MaterialMaps {
                metallic_roughness: steer,
                normal: scaled(normal, mat.normal_texture.as_ref().and_then(|t| t.scale)),
                occlusion: scaled(
                    occlusion,
                    mat.occlusion_texture.as_ref().and_then(|t| t.strength),
                ),
                emissive,
            }
        };
        Ok((
            MaterialSpec {
                base_colour: base.map(|c| c.max(0.0)),
                alpha: unit(factor[3], "pbrMetallicRoughness.baseColorFactor[3]")?,
                base_colour_texture: input,
                maps,
                shading,
                alpha_mode,
                faces: if mat.double_sided {
                    Faces::Both
                } else {
                    Faces::Front
                },
            },
            edges,
        ))
    }

    /// Texture `t` as a Still node (decoding its image once) and its sampler.
    fn texture(
        &mut self,
        t: usize,
        holds: Holds,
        coordinates: TextureCoordinates,
    ) -> Result<(Uid, TextureSampler), PixlError> {
        let field = format!("textures[{t}]");
        let tex = self
            .doc
            .root
            .textures
            .get(t)
            .ok_or_else(|| PixlError::invalid(&field, "no such texture"))?;
        let src = tex.source.ok_or_else(|| {
            PixlError::invalid(
                &format!("{field}.source"),
                "no image (an extension's image is not read)",
            )
        })?;
        let s = match tex.sampler {
            Some(s) => Some(self.doc.root.samplers.get(s).ok_or_else(|| {
                PixlError::invalid(&format!("{field}.sampler"), "no such sampler")
            })?),
            None => None,
        };
        // A value refused is one the file states, so it has a sampler.
        let unknown = |name: &str, v: u32| {
            PixlError::invalid(
                &format!("samplers[{}].{name}", tex.sampler.unwrap_or_default()),
                format!("{v} is not a glTF sampler value"),
            )
        };
        let wrap = |w: Option<u32>, name: &str| match w.unwrap_or(10497) {
            10497 => Ok(TextureWrap::Repeat),
            33071 => Ok(TextureWrap::ClampToEdge),
            33648 => Ok(TextureWrap::MirroredRepeat),
            v => Err(unknown(name, v)),
        };
        let sampler = TextureSampler {
            resampler: match s.and_then(|s| s.mag_filter) {
                Some(9728) => Resampler::Nearest,
                None | Some(9729) => Resampler::Bilinear,
                Some(v) => return Err(unknown("magFilter", v)),
            },
            wrap: [
                wrap(s.and_then(|s| s.wrap_s), "wrapS")?,
                wrap(s.and_then(|s| s.wrap_t), "wrapT")?,
            ],
            coordinates,
        };
        if let Some(u) = self.textures.get(&(src, holds)) {
            return Ok((*u, sampler));
        }
        // Images of one source are one picture, decoded once.
        let doc: &'a Doc<'a> = self.doc;
        let named = src;
        let src = match doc.root.images.get(src) {
            Some(im) => {
                let view = im
                    .buffer_view
                    .and_then(|v| doc.root.buffer_views.get(v))
                    .map(|v| (v.buffer, v.byte_offset, v.byte_length));
                let source = (im.uri.as_deref(), view, im.mime_type.as_deref());
                *self.sources.entry(source).or_insert(src)
            }
            None => src,
        };
        if let Some(u) = self.textures.get(&(src, holds)).copied() {
            self.textures.insert((named, holds), u);
            return Ok((u, sampler));
        }
        let (bytes, format) = self.doc.image(src)?;
        let f = format!("images[{src}]");
        let mut img = crate::decode::decode_capped(format, &bytes, 1, Cap::new(self.limits, &f))?;
        self.charge(img.data.len() as u64, &f)?;
        // glTF states what a texture holds, whatever the file says.
        let (key, path) = match holds {
            Holds::Colour => {
                img.meta.icc = None;
                img.meta.cicp = Some(Cicp::SRGB);
                (format!("image{src}"), format!("images/{src}"))
            }
            Holds::Numbers => {
                img.meta.icc = Some(cms::pixlrgb_icc(true)?);
                img.meta.cicp = None;
                (
                    format!("image{src}/numbers"),
                    format!("images/{src}/numbers"),
                )
            }
        };
        self.stills.insert(key.clone(), Arc::new(img));
        let u = self
            .b
            .add(&path, NodeKind::Still(Still { key }), &[], Vec::new());
        self.textures.insert((src, holds), u);
        self.textures.insert((named, holds), u);
        Ok((u, sampler))
    }

    fn camera(&mut self, c: usize, transform: Uid, path: &str) -> Result<Uid, PixlError> {
        let field = format!("cameras[{c}]");
        let cam = self
            .doc
            .root
            .cameras
            .get(c)
            .ok_or_else(|| PixlError::invalid(&field, "no such camera"))?;
        let projection = match (cam.kind.as_str(), &cam.perspective, &cam.orthographic) {
            ("perspective", Some(p), _) => Projection::Perspective {
                field_of_view: FieldOfView::VerticalDegrees {
                    degrees: p.yfov.to_degrees(),
                },
                near: p.znear,
                far: match p.zfar {
                    Some(d) => FarPlane::At { distance: d },
                    None => FarPlane::Infinite,
                },
            },
            ("orthographic", _, Some(o)) => Projection::Orthographic {
                height: 2.0 * o.ymag,
                depth: OrthographicDepth::Clipped {
                    near: o.znear,
                    far: o.zfar,
                },
            },
            (k, _, _) => {
                return Err(PixlError::invalid(
                    &format!("{field}.type"),
                    format!("{k:?} without its parameters"),
                ));
            }
        };
        self.skipped.push(format!(
            "{field}: its aspect ratio is not read; the view's height spans the frame {}×{}",
            self.frame.width, self.frame.height
        ));
        Camera::check(&projection, &DepthOfField::Off, self.frame)
            .map_err(|e| crate::graph::under(e, &field))?;
        Ok(self.b.add(
            &format!("{path}/camera"),
            NodeKind::Camera(Camera {
                projection,
                depth_of_field: DepthOfField::Off,
                frame: self.frame,
            }),
            &[("transform", transform)],
            Vec::new(),
        ))
    }

    fn light(&mut self, l: usize) -> Result<Light, PixlError> {
        let field = format!("extensions.KHR_lights_punctual.lights[{l}]");
        let j = self
            .doc
            .root
            .extensions
            .as_ref()
            .and_then(|e| e.lights.as_ref())
            .and_then(|ls| ls.lights.get(l))
            .ok_or_else(|| PixlError::invalid(&field, "no such light"))?;
        let i = j.intensity.unwrap_or(1.0) as f32;
        let range = match j.range {
            Some(d) => LightRange::Window { distance: d as f32 },
            None => LightRange::Unbounded,
        };
        let kind = match j.kind.as_str() {
            "directional" => LightKind::Directional { illuminance_lux: i },
            "point" => LightKind::Point {
                intensity_candela: i,
                range,
            },
            "spot" => {
                let s = j.spot.as_ref();
                LightKind::Spot {
                    intensity_candela: i,
                    range,
                    inner_cone_degrees: s
                        .and_then(|s| s.inner_cone_angle)
                        .unwrap_or(0.0)
                        .to_degrees() as f32,
                    outer_cone_degrees: s
                        .and_then(|s| s.outer_cone_angle)
                        .unwrap_or(std::f64::consts::FRAC_PI_4)
                        .to_degrees() as f32,
                }
            }
            other => {
                return Err(PixlError::invalid(
                    &format!("{field}.type"),
                    format!("{other:?} is not a punctual light"),
                ));
            }
        };
        if j.color.is_some_and(|c| c.iter().any(|v| *v < 0.0)) {
            return Err(PixlError::invalid(
                &format!("{field}.color"),
                "must be at least 0",
            ));
        }
        let light = Light {
            colour: to_pixlrgb(j.color.unwrap_or([1.0; 3])).map(|c| c.max(0.0)),
            kind,
        };
        light.validate(&field)?;
        Ok(light)
    }

    /// Animation `a`'s node TRS channels as curves on their nodes.
    fn animation(&mut self, a: usize) -> Result<(), PixlError> {
        let field = format!("animations[{a}]");
        let anim = self.doc.root.animations.get(a).ok_or_else(|| {
            PixlError::invalid(
                "animation",
                format!("the file has {} animations", self.doc.root.animations.len()),
            )
        })?;
        for (c, ch) in anim.channels.iter().enumerate() {
            let cf = format!("{field}.channels[{c}]");
            let Some(node) = ch.target.node else {
                self.skipped.push(format!("{cf}: no target node"));
                continue;
            };
            let (prefix, width) = match ch.target.path.as_str() {
                "translation" => ("/translate", 3),
                "rotation" => ("/rotate", 4),
                "scale" => ("/scale", 3),
                "weights" => {
                    let count = self
                        .doc
                        .root
                        .nodes
                        .get(node)
                        .and_then(|n| self.doc.root.meshes.get(n.mesh?))
                        .and_then(|m| m.primitives.first())
                        .map_or(0, |p| p.targets.len());
                    if count == 0 {
                        self.skipped
                            .push(format!("{cf}: its node has no morph targets"));
                        continue;
                    }
                    ("/morph", count)
                }
                other => {
                    self.skipped
                        .push(format!("{cf}: the {other} path is not read"));
                    continue;
                }
            };
            let s = anim
                .samplers
                .get(ch.sampler)
                .ok_or_else(|| PixlError::invalid(&format!("{cf}.sampler"), "no such sampler"))?;
            let interp = s.interpolation.as_deref().unwrap_or("LINEAR");
            if !["LINEAR", "STEP", "CUBICSPLINE"].contains(&interp) {
                return Err(PixlError::invalid(
                    &format!("{field}.samplers[{}].interpolation", ch.sampler),
                    format!("{interp:?} is not a glTF interpolation"),
                ));
            }
            let (times, _) = self.doc.floats(s.input, &[1])?;
            // Weights are scalars, a run of them a key.
            let element = if prefix == "/morph" { 1 } else { width };
            let (values, _) = self.doc.floats(s.output, &[element])?;
            let cubic = interp == "CUBICSPLINE";
            let per_key = if cubic { 3 } else { 1 };
            if values.len() != times.len() * width * per_key {
                return Err(PixlError::invalid(
                    &format!("{cf}.sampler"),
                    "output count does not match the input times",
                ));
            }
            if times.array_windows().any(|[a, b]| b <= a) || times.iter().any(|t| *t < 0.0) {
                return Err(PixlError::invalid(
                    &format!("{cf}.sampler"),
                    "key times must be at least 0 and increase",
                ));
            }
            let at: Vec<Time> = times.iter().map(|t| Time::from_seconds_f64(*t)).collect();
            if at.array_windows().any(|[a, b]| b <= a) {
                return Err(PixlError::invalid(
                    &format!("{cf}.sampler"),
                    "two keys closer than a microsecond",
                ));
            }
            // Per key: (value, in-tangent, out-tangent) in the node's own numbers.
            let value_of = |k: usize, slot: usize| -> Vec<f64> {
                let o = (k * per_key + slot) * width;
                values[o..o + width].to_vec()
            };
            let main = usize::from(cubic);
            let mut rows: Vec<Vec<f64>> = (0..times.len()).map(|k| value_of(k, main)).collect();
            let turns = prefix == "/rotate";
            if turns {
                rows = rows
                    .iter()
                    .map(|q| euler([q[0], q[1], q[2], q[3]]).to_vec())
                    .collect();
                for k in 1..rows.len() {
                    let three = |r: &[f64]| [r[0], r[1], r[2]];
                    rows[k] = nearest(three(&rows[k - 1]), three(&rows[k])).to_vec();
                }
                if cubic {
                    self.skipped.push(format!("{cf}: a cubic-spline rotation is read as linear Euler angles between its keys"));
                }
            }
            let comps = if turns { 3 } else { width };
            // Channels may share a sampler's keys; each holds its own.
            self.charge(128 * (comps * times.len()) as u64, &cf)?;
            let curves = if prefix == "/morph" {
                &mut self.weights
            } else {
                &mut self.curves
            };
            let entry = curves.entry(node).or_default();
            #[allow(clippy::needless_range_loop)] // c indexes rows and tangents alike
            for c in 0..comps {
                let keys = (0..times.len())
                    .map(|k| {
                        let interp = match (interp, turns) {
                            ("STEP", _) => Interp::Step,
                            ("CUBICSPLINE", false) if k + 1 < times.len() => {
                                let dt = times[k + 1] - times[k];
                                Interp::Bezier {
                                    out: [dt / 3.0, value_of(k, 2)[c] * dt / 3.0],
                                    in_: [-dt / 3.0, -value_of(k + 1, 0)[c] * dt / 3.0],
                                }
                            }
                            _ => Interp::Linear,
                        };
                        Key {
                            at: at[k],
                            value: rows[k][c],
                            interp,
                        }
                    })
                    .collect();
                entry.push(leaf(&format!("{prefix}/{c}"), Curve::Keys(keys)));
            }
        }
        Ok(())
    }
}

/// `file` as a graph: outputs `"scene"` and one `camera/<node>` per camera
/// node, cameras filling `frame`. `animation` picks the animation turned
/// into curves. Ids derive from `namespace`. Refusals name the file's
/// fields (`accessors[3]`, `materials[0].alphaMode`).
pub fn graph_from_gltf(
    file: GltfFile,
    frame: Rect,
    animation: GltfAnimation,
    namespace: Uid,
    limits: Option<&Limits>,
) -> Result<GltfImport, PixlError> {
    let empty = HashMap::new();
    let (json, bin, external) = match file {
        GltfFile::Json { json, external } => (json, None, external),
        GltfFile::Binary(b) => {
            let (j, bin) = glb(b)?;
            (j, bin, &empty)
        }
    };
    let root: Root = serde_json::from_slice(json)
        .map_err(|e| PixlError::invalid("file", format!("not glTF JSON: {e}")))?;
    if !root.asset.version.starts_with("2.") {
        return Err(PixlError::invalid(
            "asset.version",
            format!("{:?}: only glTF 2.x is read", root.asset.version),
        ));
    }
    if let Some(e) = root
        .extensions_required
        .iter()
        .find(|e| !READ_EXTENSIONS.contains(&e.as_str()))
    {
        return Err(PixlError::invalid(
            "extensionsRequired",
            format!("{e} is required and PIXL does not read it"),
        ));
    }
    let skipped: Vec<String> = root
        .extensions_used
        .iter()
        .filter(|e| !READ_EXTENSIONS.contains(&e.as_str()))
        .map(|e| format!("extensionsUsed: {e} is not read"))
        .collect();
    let mut buffers = Vec::with_capacity(root.buffers.len());
    for (i, b) in root.buffers.iter().enumerate() {
        let field = format!("buffers[{i}]");
        let bytes = match (&b.uri, i, bin) {
            (Some(uri), _, _) => uri_bytes(uri, external, &format!("{field}.uri"))?,
            (None, 0, Some(bin)) => bin.to_vec(),
            (None, _, _) => return Err(PixlError::invalid(&field, "no uri and no GLB BIN chunk")),
        };
        if bytes.len() < b.byte_length {
            return Err(PixlError::invalid(
                &format!("{field}.byteLength"),
                "longer than its data",
            ));
        }
        buffers.push(bytes);
    }
    let size = json.len()
        + buffers.iter().map(Vec::len).sum::<usize>()
        + external.values().map(Vec::len).sum::<usize>();
    let doc = Doc {
        root,
        buffers,
        external,
    };
    let mut build = Build {
        doc: &doc,
        b: LowerBuilder::new(namespace),
        frame,
        limits,
        skipped,
        stills: HashMap::new(),
        meshes: HashMap::new(),
        budget: (size as u64)
            .saturating_mul(EXPANDED_PER_BYTE)
            .max(EXPANDED_FLOOR),
        shapes: HashMap::new(),
        sources: HashMap::new(),
        textures: HashMap::new(),
        poses: HashMap::new(),
        skinned: Vec::new(),
        weights: HashMap::new(),
        curves: HashMap::new(),
        scenes: Vec::new(),
        cameras: Vec::new(),
        visited: vec![false; doc.root.nodes.len()],
    };
    match animation {
        GltfAnimation::None => {}
        GltfAnimation::Index(a) => build.animation(a)?,
    }
    let roots: Vec<usize> = match (doc.root.scene, doc.root.scenes.first()) {
        (Some(s), _) => doc
            .root
            .scenes
            .get(s)
            .ok_or_else(|| PixlError::invalid("scene", "no such scene"))?
            .nodes
            .clone(),
        (None, Some(s)) => s.nodes.clone(),
        (None, None) => Vec::new(),
    };
    for r in roots {
        build.node(r, None, 0)?;
    }
    for (i, m, s) in std::mem::take(&mut build.skinned) {
        build.skinned(i, m, s)?;
    }
    let mut left: Vec<usize> = build
        .curves
        .keys()
        .chain(build.weights.keys())
        .copied()
        .collect();
    left.sort_unstable();
    left.dedup();
    for n in left {
        build
            .skipped
            .push(format!("animation: node {n} is not in the scene"));
    }
    let inputs: Vec<(&str, Uid)> = build.scenes.iter().map(|u| ("scenes", *u)).collect();
    let scene = build.b.add(
        "scene",
        NodeKind::SceneMerge(SceneMerge {}),
        &inputs,
        Vec::new(),
    );
    let mut outputs: Vec<(&str, Uid)> = vec![("scene", scene)];
    let cameras = std::mem::take(&mut build.cameras);
    outputs.extend(cameras.iter().map(|(n, u)| (n.as_str(), *u)));
    Ok(GltfImport {
        graph: build.b.finish(&outputs),
        stills: build.stills,
        meshes: build.meshes,
        skipped: build.skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// glTF turns a LINEAR rotation by slerp; about one axis that is the
    /// angle halfway, which the Euler keys' midpoint must be too.
    #[test]
    fn euler_keys_turn_the_way_the_rotation_does() {
        // Rz · Ry · Rx of Euler degrees.
        let matrix = |[a, b, g]: [f64; 3]| {
            let [(sa, ca), (sb, cb), (sg, cg)] = [a, b, g].map(|d| d.to_radians().sin_cos());
            [
                cg * cb,
                cg * sb * sa - sg * ca,
                cg * sb * ca + sg * sa,
                sg * cb,
                sg * sb * sa + cg * ca,
                sg * sb * ca - cg * sa,
                -sb,
                cb * sa,
                cb * ca,
            ]
        };
        for (axis, keys) in [
            (1, &[45.0, 135.0][..]),
            (1, &[0.0, 170.0]),
            (1, &[80.0, 100.0]),
            (1, &[45.0, 90.0, 135.0, 270.0, 360.0]),
            (0, &[60.0, 120.0]),
            (2, &[170.0, 190.0]),
        ] {
            let mut rows: Vec<[f64; 3]> = Vec::new();
            for degrees in keys {
                let half = f64::to_radians(*degrees) / 2.0;
                let mut q = [0.0, 0.0, 0.0, half.cos()];
                q[axis] = half.sin();
                let e = euler(q);
                rows.push(rows.last().map_or(e, |before| nearest(*before, e)));
            }
            for (k, pair) in rows.windows(2).enumerate() {
                let got = matrix([0, 1, 2].map(|c| (pair[0][c] + pair[1][c]) / 2.0));
                let mut want = [0.0; 3];
                want[axis] = (keys[k] + keys[k + 1]) / 2.0;
                for (a, b) in got.iter().zip(matrix(want)) {
                    assert!(
                        (a - b).abs() < 1e-6,
                        "axis {axis}, {keys:?} at {k}: {pair:?}"
                    );
                }
            }
        }
    }
}
