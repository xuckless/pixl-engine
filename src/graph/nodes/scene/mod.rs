//! Everything has a third dimension (S9): scenes, cameras, lights and their
//! renderer. A 2D layer is the `z = 0` case: `SceneImagePlane` puts a
//! picture into a scene in the canvas frame every 2D pose uses, and
//! `SceneRender` of one unlit image plane is exactly `Place` through the
//! same camera (`docs/engine/scene.md`).
//!
//! World space is right-handed, +Y up, a camera looking down its −Z (glTF's
//! frame). The canvas frame (x right, y down, z into the screen) is the
//! world turned half a turn about X (`value::CANVAS_TO_WORLD`).
//!
//! Building: `SceneMesh`, `SceneImagePlane`, `SceneExtrude`, `SceneLight`,
//! `SceneMerge`, `SceneTransform`. Seeing: `Camera`, `SceneRender`,
//! `SceneDepth`. The maths: `primitives` (built-in meshes), `extrude`
//! (filled paths to solids), `raster` (the deterministic rasteriser),
//! `shade` (glTF's BRDF), `shadow` and `reflections` (what a light and a
//! mirroring surface see).

pub mod camera;
pub mod deform;
pub mod environment;
pub mod extrude;
mod flatness;
pub mod primitives;
pub mod raster;
pub mod reflections;
pub mod scene_depth;
pub mod scene_environment;
pub mod scene_extrude;
pub mod scene_image_plane;
pub mod scene_light;
pub mod scene_merge;
pub mod scene_mesh;
pub mod scene_render;
pub mod scene_shadow;
pub mod scene_transform;
pub mod shade;
pub mod shadow;

use std::borrow::Cow;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use self::scene_shadow::ShadowRole;
use super::transform3::IDENTITY;
use crate::error::PixlError;
use crate::graph::value::{
    AlphaMode, CameraValue, CoordinateSet, Faces, SceneContent, SceneMaps, SceneMaterial,
    SceneNode, SceneTexture, SceneValue, Shading, TextureSampler,
};
use crate::graph::{Arity, ImageValue, Inputs, PlanCx, PortSpec, Value, ValueType};
use crate::par;
use crate::request::Resampler;
use crate::warp;

/// A material as a node states it: [`SceneMaterial`] with its texture as a
/// port rather than a picture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaterialSpec {
    /// Linear PixlRGB, finite, at least 0.
    pub base_colour: [f32; 3],
    /// `0..=1`.
    pub alpha: f32,
    /// The base colour's texture.
    pub base_colour_texture: TextureInput,
    /// The textures that steer roughness, metalness, normals, occlusion and emission.
    pub maps: MaterialMaps,
    /// Unlit, or lit by the metallic-roughness model; `Unlit` takes no maps.
    pub shading: Shading,
    /// How alpha covers what is behind.
    pub alpha_mode: AlphaMode,
    /// Which sides of each triangle are drawn.
    pub faces: Faces,
}

/// glTF's other textures, each on the node's port of its name. A normal,
/// occlusion or metallic-roughness map holds numbers: bring it in stated as
/// linear PixlRGB, so nothing converts it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaterialMaps {
    /// Green multiplies the roughness, blue the metallic.
    pub metallic_roughness: TextureInput,
    /// A tangent-space normal map, green up.
    pub normal: ScaledInput,
    /// Red: how much of the light from all round arrives.
    pub occlusion: ScaledInput,
    /// Multiplies the shading's `emissive`; its colour.
    pub emissive: TextureInput,
}

impl MaterialMaps {
    /// No map at all.
    pub const NONE: MaterialMaps = MaterialMaps {
        metallic_roughness: TextureInput::Untextured,
        normal: ScaledInput::Untextured,
        occlusion: ScaledInput::Untextured,
        emissive: TextureInput::Untextured,
    };
}

/// Where a material's texture comes from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum TextureInput {
    /// No texture: the port must have no edge.
    Untextured,
    /// The picture on the node's port of the texture's name (which must
    /// have an edge), read with `sampler`.
    Port {
        /// How the picture is read.
        sampler: TextureSampler,
    },
}

/// A [`TextureInput`] with a strength.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ScaledInput {
    /// No texture: the port must have no edge; the scale is not used.
    Untextured,
    /// `scale` is glTF's: a normal's x and y times it (any finite number);
    /// an occlusion's `strength`, `0..=1`.
    Port {
        /// How the picture is read.
        sampler: TextureSampler,
        /// The strength, in the units the variant states.
        scale: f32,
    },
}

impl ScaledInput {
    /// The texture and its scale (1 where there is none).
    fn parts(self) -> (TextureInput, f32) {
        match self {
            ScaledInput::Untextured => (TextureInput::Untextured, 1.0),
            ScaledInput::Port { sampler, scale } => (TextureInput::Port { sampler }, scale),
        }
    }
}

/// The texture ports of a node with a material, in the order
/// [`MaterialSpec::material`] reads them.
pub(crate) fn texture_ports() -> impl Iterator<Item = PortSpec> {
    TEXTURES
        .iter()
        .map(|name| PortSpec::new(name, ValueType::Image, Arity::Optional))
}

const TEXTURES: [&str; 5] = [
    "base_colour_texture",
    "metallic_roughness_texture",
    "normal_texture",
    "occlusion_texture",
    "emissive_texture",
];

impl MaterialSpec {
    /// Refuse the numbers, by field under `field`.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        let f = |leaf: &str| format!("{field}.{leaf}");
        if self.base_colour.iter().any(|c| !c.is_finite() || *c < 0.0) {
            return Err(PixlError::invalid(
                &f("base_colour"),
                "each channel finite and at least 0",
            ));
        }
        if !(0.0..=1.0).contains(&self.alpha) {
            return Err(PixlError::invalid(&f("alpha"), "must be in 0..=1"));
        }
        let (_, bend) = self.maps.normal.parts();
        let (_, strength) = self.maps.occlusion.parts();
        for (texture, leaf) in self.textures() {
            if let TextureInput::Port { sampler } = texture {
                validate_resampler(sampler.resampler, &f(&format!("{leaf}.sampler.resampler")))?;
                let c = sampler.coordinates;
                let mut numbers = c.offset.iter().chain(&c.scale).chain([&c.rotate_degrees]);
                if !numbers.all(|v| v.is_finite()) {
                    return Err(PixlError::invalid(
                        &f(&format!("{leaf}.sampler.coordinates")),
                        "every number must be finite",
                    ));
                }
            }
        }
        if !bend.is_finite() {
            return Err(PixlError::invalid(
                &f("maps.normal.scale"),
                "must be finite",
            ));
        }
        if !(0.0..=1.0).contains(&strength) {
            return Err(PixlError::invalid(
                &f("maps.occlusion.scale"),
                "must be in 0..=1",
            ));
        }
        if self.shading == Shading::Unlit && self.maps != MaterialMaps::NONE {
            return Err(PixlError::invalid(
                &f("maps"),
                "an Unlit surface shows its base colour only; state MetallicRoughness or no maps",
            ));
        }
        validate_shading(&self.shading, &f("shading"))?;
        match self.alpha_mode {
            AlphaMode::Opaque | AlphaMode::Blend => {}
            AlphaMode::Mask { cutoff } => {
                if !(0.0..=1.0).contains(&cutoff) {
                    return Err(PixlError::invalid(
                        &f("alpha_mode.cutoff"),
                        "must be in 0..=1",
                    ));
                }
            }
        }
        Ok(())
    }

    /// The textures as stated, with their fields, in [`TEXTURES`]' order.
    fn textures(&self) -> [(TextureInput, &'static str); 5] {
        [
            (self.base_colour_texture, "base_colour_texture"),
            (self.maps.metallic_roughness, "maps.metallic_roughness"),
            (self.maps.normal.parts().0, "maps.normal"),
            (self.maps.occlusion.parts().0, "maps.occlusion"),
            (self.maps.emissive, "maps.emissive"),
        ]
    }

    /// Refused by its field: a texture read at a set of coordinates the
    /// mesh does not have.
    pub(crate) fn coordinates_on(
        &self,
        second_uvs: &[[f32; 2]],
        field: &str,
    ) -> Result<(), PixlError> {
        for (texture, leaf) in self.textures() {
            if let TextureInput::Port { sampler } = texture
                && sampler.coordinates.set == CoordinateSet::Second
                && second_uvs.is_empty()
            {
                return Err(PixlError::invalid(
                    &format!("{field}.{leaf}"),
                    "read at the Second coordinates, which the mesh does not have",
                ));
            }
        }
        Ok(())
    }

    /// The scene's material on a mesh with `second_uvs`, with the textures on
    /// [`texture_ports`], the first of them the node's port `port`; a missing
    /// or extra edge is refused by `field`, and [`Self::coordinates_on`]'s by
    /// its own.
    pub(crate) fn material(
        &self,
        inputs: &Inputs,
        port: usize,
        second_uvs: &[[f32; 2]],
        field: &str,
    ) -> Result<SceneMaterial, PixlError> {
        self.coordinates_on(second_uvs, field)?;
        let texture =
            |k: usize, stated: TextureInput, leaf: &str| match (stated, inputs.image(port + k)) {
                (TextureInput::Untextured, None) => Ok(SceneTexture::Untextured),
                (TextureInput::Port { sampler }, Some(image)) => Ok(SceneTexture::Image {
                    image: image.clone(),
                    sampler,
                }),
                (TextureInput::Untextured, Some(_)) => Err(PixlError::invalid(
                    &format!("{field}.{leaf}"),
                    format!(
                        "Untextured, but the {} port has an edge; state Port or remove the edge",
                        TEXTURES[k]
                    ),
                )),
                (TextureInput::Port { .. }, None) => Err(PixlError::invalid(
                    &format!("{field}.{leaf}"),
                    format!("Port, but the {} port has no edge", TEXTURES[k]),
                )),
            };
        let base_colour_texture = texture(0, self.base_colour_texture, "base_colour_texture")?;
        let (normal, bend) = self.maps.normal.parts();
        let (occlusion, strength) = self.maps.occlusion.parts();
        let maps = SceneMaps {
            metallic_roughness: texture(
                1,
                self.maps.metallic_roughness,
                "maps.metallic_roughness",
            )?,
            normal: (texture(2, normal, "maps.normal")?, bend),
            occlusion: (texture(3, occlusion, "maps.occlusion")?, strength),
            emissive: texture(4, self.maps.emissive, "maps.emissive")?,
        };
        Ok(SceneMaterial {
            base_colour: self.base_colour,
            alpha: self.alpha,
            base_colour_texture,
            maps,
            shading: self.shading,
            alpha_mode: self.alpha_mode,
            faces: self.faces,
        })
    }
}

/// A kernel the sampler has (not `Ai`).
pub(crate) fn validate_resampler(r: Resampler, field: &str) -> Result<(), PixlError> {
    if warp::support_of(r).is_none() && r != Resampler::Nearest {
        return Err(PixlError::invalid(
            field,
            "Ai is a model; state Nearest, Bilinear, CatmullRom or Lanczos3",
        ));
    }
    Ok(())
}

/// Metallic and roughness in `0..=1`, emissive finite and at least 0.
pub(crate) fn validate_shading(s: &Shading, field: &str) -> Result<(), PixlError> {
    match *s {
        Shading::Unlit => Ok(()),
        Shading::MetallicRoughness {
            metallic,
            roughness,
            emissive,
        } => {
            if !(0.0..=1.0).contains(&metallic) {
                return Err(PixlError::invalid(
                    &format!("{field}.metallic"),
                    "must be in 0..=1",
                ));
            }
            if !(0.0..=1.0).contains(&roughness) {
                return Err(PixlError::invalid(
                    &format!("{field}.roughness"),
                    "must be in 0..=1",
                ));
            }
            if emissive.iter().any(|c| !c.is_finite() || *c < 0.0) {
                return Err(PixlError::invalid(
                    &format!("{field}.emissive"),
                    "each channel finite and at least 0",
                ));
            }
            Ok(())
        }
    }
}

/// The Transform on `port`, or the identity when the (optional) port has
/// no edge: the node's content sits at the world origin.
pub(crate) fn placement(inputs: &Inputs, port: usize) -> [f64; 16] {
    inputs.transform(port).unwrap_or(IDENTITY)
}

/// A scene of one node with at most one material.
pub(crate) fn one_node(
    world: [f64; 16],
    content: SceneContent,
    materials: Vec<SceneMaterial>,
) -> Value {
    Value::Scene(Arc::new(SceneValue {
        materials,
        nodes: vec![SceneNode {
            world,
            content,
            shadow: ShadowRole::AS_MATERIAL,
        }],
    }))
}

/// The scene on `port` (every scene node's input is a Scene).
pub(crate) fn scene_on<'a>(inputs: &Inputs<'a>, port: usize) -> Option<&'a Arc<SceneValue>> {
    match inputs.one(port) {
        Some(Value::Scene(s)) => Some(s),
        _ => None,
    }
}

/// The camera on `port` at plan time (a parameter value), its frame at the
/// render's scale.
pub(crate) fn camera_at(cx: &PlanCx, port: usize) -> Result<CameraValue, PixlError> {
    let camera = super::place::camera_on(cx, port)
        .ok_or_else(|| PixlError::invariant("camera", "no camera value on the camera port"))?;
    Ok(CameraValue {
        frame: camera.frame.scaled(cx.scale),
        ..CameraValue::clone(camera)
    })
}

/// An image's texels as the sampler reads them: colour premultiplied by
/// alpha (when there is alpha), on the picture's own grid from `(0, 0)`.
/// What needs no premultiplying is the picture's own samples.
pub(crate) struct Texels<'a> {
    pub colour: Cow<'a, [f32]>,
    pub alpha: Option<&'a [f32]>,
    pub ch: usize,
    pub width: u32,
    pub height: u32,
}

impl<'a> Texels<'a> {
    /// A map's numbers as they are, any alpha ignored.
    pub(crate) fn data(img: &'a ImageValue) -> Result<Texels<'a>, PixlError> {
        Ok(Texels {
            colour: Cow::Borrowed(img.rgb.cpu()?),
            alpha: None,
            ch: img.channels as usize,
            width: img.rect.width,
            height: img.rect.height,
        })
    }

    pub(crate) fn of(img: &'a ImageValue, threads: &par::Threads) -> Result<Texels<'a>, PixlError> {
        let ch = img.channels as usize;
        let rgb = img.rgb.cpu()?;
        let (colour, alpha) = match &img.alpha {
            Some(a) => {
                let a = a.cpu()?;
                let mut colour = vec![0.0; rgb.len()];
                par::for_each_run_min(
                    &mut colour,
                    ch,
                    par::MIN_UNITS_PER_RUN,
                    threads,
                    |first, run| {
                        for (k, to) in (first..).zip(run.chunks_exact_mut(ch)) {
                            for (to, v) in to.iter_mut().zip(&rgb[k * ch..][..ch]) {
                                *to = v * a[k];
                            }
                        }
                    },
                );
                (Cow::Owned(colour), Some(a))
            }
            None => (Cow::Borrowed(rgb), None),
        };
        Ok(Texels {
            colour,
            alpha,
            ch,
            width: img.rect.width,
            height: img.rect.height,
        })
    }

    pub(crate) fn source(&self) -> warp::WarpSource<'_> {
        warp::WarpSource {
            colour: &self.colour,
            alpha: self.alpha,
            ch: self.ch,
            rect: crate::color::mask::MaskBounds {
                x: 0,
                y: 0,
                width: self.width,
                height: self.height,
            },
            canvas: (self.width, self.height),
        }
    }
}
