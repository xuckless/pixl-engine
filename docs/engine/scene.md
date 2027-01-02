# Scenes, cameras and lights (`src/graph/nodes/scene/`, S9)

Everything has a third dimension: a 2D layer is the `z = 0`, identity case
of the 3D path. Scenes are graph values (`Value::Scene`), cameras are
parameter values (`Value::Camera`, planned before their consumers, like a
Transform), and one renderer draws them on the CPU.

## Coordinates and units

- **World**: right-handed, **+Y up**, a camera looking down its local
  **−Z** (glTF's frame). Units are the caller's (metres from a glTF file;
  canvas pixels for a comp's layers).
- **Canvas frame**: x right, y down, z into the screen, in pixels: the frame
  every 2D pose (`Transform3`, a comp layer's chain) is stated in. It is the
  world turned half a turn about X: canvas `(x, y, z)` is world
  `(x, −y, −z)` (`value::CANVAS_TO_WORLD = diag(1, −1, −1, 1)`).
- **Light**: glTF's units. Directional lights in lux, point and spot lights
  in candela (inverse square; `LightRange::Window` is the range window of
  `KHR_lights_punctual`, `clamp(1 − (d/distance)⁴, 0, 1)`),
  ambient light in cd/m² of radiance. A radiance in cd/m² is divided by 203
  (1.0 = SDR white). Emission is stated in output units (1.0 = SDR white).
  `SceneRender.exposure_stops` scales everything by `2^stops`.
- **Colour**: every colour is linear PixlRGB (a glTF file's linear Rec.709
  is carried over on import; its base-colour textures are sRGB, stated).

## The camera (one type)

`Camera { projection, depth_of_field, frame }` with a `transform` port
(camera → world) makes `CameraValue`. `Projection::Orthographic { height,
depth: Unclipped | Clipped { near, far } }` (`height` world units span the
frame's height) or `Perspective { field_of_view: VerticalDegrees { degrees }
| Lens { focal_length_mm, sensor_height_mm }, near, far: Infinite | At {
distance } }`. `DepthOfField::Off | ThinLens { aperture_diameter,
focus_distance, samples }` (perspective only: `samples` pinhole views from a
fixed golden-angle spiral over the aperture, sheared so the focus plane
holds still, averaged). The view's centre is the `frame`'s centre.

`Place` takes the same value on its optional `camera` port (no camera: the
canvas frame's `(x, y)` is the output pixel, as before). Through a camera
the layer's canvas-frame pose is carried into the world and projected; a
pixel whose plane point lies outside `near..far` is transparent; a thin lens
is refused (`Place` is a pinhole; draw through `SceneRender`).

**The camera that frames the canvas** (`w × h`): orthographic, `height = h`,
`frame = (0, 0, w, h)`, at the world point `(w/2, −h/2, 0)` with no
rotation, depth `Unclipped`. Through it the canvas-frame point `(u, v, 0)`
lands on pixel `(u, v)` exactly (the homography is the identity matrix, so
`Place` is a wire there).

## Nodes

| Kind | Ports → out | Payload | Reach / exact | Replaces |
|---|---|---|---|---|
| `Camera` | transform → Camera | projection, depth_of_field, frame | — | `comp::Camera { focal_px, position }`, `place::Projection` |
| `SceneMesh` | transform?, joints (variadic), the material's textures → Scene | geometry (`Primitive(Plane \| Box \| Sphere \| Cylinder)` with its tessellation, or `Resource { key }` in `Resources::meshes`), morph (a weight per target), skin (`AsBound \| Posed { inverse_bind }`), material (`MaterialSpec`) | — | `value::Mesh` |
| `SceneImagePlane` | image, transform → Scene | resampler, opacity, shading | — (the image comes whole) | a 2D layer in 3D |
| `SceneEnvironment` | image, transform? → Scene | brightness, background (`Hidden \| Shown`) | — (the image comes whole) | — |
| `SceneExtrude` | geometry, transform?, the material's textures → Scene | depth, bevel (`None`, `Round { radius, segments }`, `Chamfer { size }`), sides (`Flat`, `Smooth { max_degrees }`), material, flatness (`None`, or pixels) | — | extruded text and shapes |
| `SceneLight` | transform? → Scene | light (`SceneLight { colour, kind }`) | — | `value::Light` |
| `SceneMerge` | scenes (variadic) → Scene | — | — (a wire with one input) | — |
| `SceneTransform` | scene, transform → Scene | — | — (a wire at the identity) | a scene's parent |
| `SceneShadow` | scene → Scene | shadow (`ShadowRole { casts: AsMaterial \| Nothing \| Where { cutoff }, receives }`), given to every node | — (a wire at `AsMaterial`, received) | — |
| `SceneRender` | scene, camera → Image | antialiasing, shadows (`None`, `Maps { size, bias, softness }`), reflections (`None`, `Traced { samples, max_roughness, bias }`), exposure_stops, colour | extent = the camera's frame; exact | the comp camera's 2.5D parallax |
| `SceneDepth` | scene, camera → Plane(Depth) | empty_depth | extent = the camera's frame; exact | — |

`MaterialSpec { base_colour, alpha, base_colour_texture: Untextured | Port {
sampler: TextureSampler { resampler, wrap: [ClampToEdge | Repeat |
MirroredRepeat; 2], coordinates } }, maps: { metallic_roughness, normal, occlusion,
emissive }, shading: Unlit | MetallicRoughness { metallic,
roughness, emissive }, alpha_mode: Opaque | Mask { cutoff } | Blend, faces:
Front | Both }` is glTF's metallic-roughness model; anything more
(transmission, clearcoat …) does not exist here. The ports are
`base_colour_texture`, `metallic_roughness_texture` (green the roughness,
blue the metal), `normal_texture` (tangent space, its frame from the texture
coordinates), `occlusion_texture` (red) and `emissive_texture`; a port's edge
must match the spec (`Port` with an edge, `Untextured` without), refused by
the material's field. A map is numbers: its picture is stated linear PixlRGB,
so nothing converts them.

**Texture coordinates.** A mesh has one set (`uvs`) and may have a second
(`second_uvs`, one a vertex or empty). `TextureCoordinates { set: First |
Second, offset, rotate_degrees, scale }` says which a texture reads and moves
it first, scaled, turned and then offset, before the wrap. `v` runs down, and a
positive turn is counter-clockwise as seen on the picture: `u' = cos·u +
sin·v`, `v' = −sin·u + cos·v`. A normal map's tangent frame follows its own
moved coordinates. `Second` on a mesh without the set is refused by the
texture's field (`material.maps.normal`); built-in primitives, extruded paths
and simulations have one set.

**Shape.** Morph targets are weighed in first, then the skeleton: edge `k` on
`joints` is joint `k`'s Transform now, and a vertex follows up to four. A posed
mesh takes no `transform`.

A `SceneImagePlane`'s pixel `(u, v)` is the canvas-frame point `(u, v, 0)`
under its `transform`, so a comp layer's pose places it exactly as `Place`
does. It is drawn from both sides and composites by its alpha (`Blend`).
`SceneExtrude` fills the path exactly (fill rule, holes by winding, the
components' `PathOp`s; an inverted path is refused by `geometry`) and builds
the solid in the frame `(x, −y, z)` of the path's pixels: front cap at
`z = 0` facing +Z, back at `z = −depth`, flat-shaded or with facets that meet
at `max_degrees` or less shaded as one curve, planar texture
coordinates over the path's box; a bevel is applied front and back (at most
half the depth) by mitred insets of the boundary loops, so a bevel wider than
a stroke of the outline folds (not detected). One connected part of a path is
refused by `geometry` past 20 000 flattened edges, or past 40 000 pieces where
its edges cross. Text: `TextShape →
TextLayout → GlyphOutlines → SceneExtrude`. A `flatness` states how far, in the path's
pixels, a chord may lie from its curve (`n = ⌈√(3M / 4·flatness)⌉` chords of a
cubic, `M` the larger second difference of its control points; at most 2^18 in a
path, refused by `flatness`); `None` cuts the outline as a fill does, chords of
about two pixels. A glyph's later contours are
`PathOp::Join`, so its counters (the hole in an "o") stay open, in 2D and
extruded alike.

## The renderer (`raster.rs`, `shade.rs`)

The CPU oracle, deterministic: per lens point, every mesh and plane is moved
into view space, clipped against near and far, projected, culled by its
`faces` (a world or skin matrix with a negative determinant reverses its
triangles' winding, as glTF says), and binned into 16 × 16 tiles (runs of
triangles each list their own, into one list a view); tiles run in parallel
through `crate::par`, inside each the solid triangles and then the blended,
each in scene order, so the bytes are the same at any thread count and a region
is the full render cut. Per coverage sample
(`SamplePattern::Centre`, `OrderedGrid { per_side }`, `RotatedGrid4`) a
z-buffer keeps the nearest `Opaque`/`Mask` fragment (equal depths keep the
earlier triangle); `Blend` fragments in front of it are **sorted per sample,
back to front by depth (equal depths in scene order)** and composited over
it, so transparent surfaces that pass through each other intersect correctly.
Interpolation is perspective-correct. Textures are read through the engine's
one sampler (`warp::PointSampler`, the per-pixel body of `warp::warp`), its
kernel widened by the fragment's screen derivatives; `Repeat` wraps the
coordinate and the taps clamp at the edge (a seam filters as clamped).
Shading is glTF's BRDF (Lambert + GGX, Smith height-correlated visibility,
Schlick Fresnel, F0 0.04; `α = roughness²` floored at 10⁻³); an ambient
light lights the diffuse term only. An environment lights both: its diffuse
part is nine spherical harmonics, its mirrored part the panorama blurred to a
ladder of roughnesses, weighed by a fitted split sum; occlusion dims ambient
and environment light only. A pixel is the mean of its samples
(premultiplied), the mean over lens points for a thin lens; nothing drawn is
transparent black. The output is 3-channel linear PixlRGB with alpha, its
`ColourState` the payload's; a value past the stated headroom (past 1.0 when
`headroom_nits` is `None`) is refused by `colour.headroom_nits` with the
peak it reached.

**Background** (`EnvironmentBackground::Shown`): every coverage sample and
lens point reads the panorama's sharp map along its own world ray
(perspective: through the lens point's sheared centre; orthographic: the view
direction) and lays it behind everything, alpha 1; several shown environments
add. A `SceneDeep` keeps it as a solid fragment at depth `f32::MAX`, so
flattening is still the render. `SceneDepth` ignores it. `Hidden` ones only
light.

**Reflections** (`reflections.rs`): with `Reflections::Traced`, a
`MetallicRoughness` fragment no rougher than `max_roughness` mirrors, in place
of the environments' blurred maps, the mean of `samples` rays (`1..=256`; one
at roughness 0): half vectors of GGX (`α = roughness²`) round the mirror
direction, on a golden-angle pattern that is the same at every pixel, each ray
weighed by its cosine to that direction and counting nothing under the
surface. With nothing to meet this converges to the integral the blurred maps
are made by. A ray starts `bias` world units off the surface along its normal
and composites what it meets front to back (`Blend` by its alpha, `Mask` by
its cutoff) down to the first solid surface; past them it sees every
environment's sharp map, shown or hidden. A hit is shaded as a fragment, with
the lights, shadow maps, environments and textures (read at their own texels),
and is not traced again: one bounce. `Faces::Front` is not met from behind.
The mirrored light takes the split sum's fit and the occlusion as the
environments' does, so a scene with none reflects too; the diffuse part is as
before. Rays meet every triangle in the world, unclipped, through a tree of
boxes built once a render and halved by count, with Woop's watertight test (a
shared edge is one triangle's; equal distances go to the earlier triangle), so
neither the tree's order nor the thread count changes a sample. The GPU's
points are all relative to one origin, the camera's eye (a flat view's first
corner).

**What a view cannot see is not prepared.** A mesh whose box (its positions',
found once a render, one pass over them) lies wholly past one plane of a view
(left, right, top or bottom of the asked region's tiles, a pixel out; near;
far) is not projected, and a triangle whose screen box meets no tile of the
region gets no record and no list entry. The planes are asked in view space,
widened far past what rounding moves a point by, so the picture is the one
drawn with nothing left out. Each light's map culls by its own square.
Reflections meet every triangle, and the ball the shadow maps are fitted to
holds every mesh, whatever the camera sees. The 2^24 cap counts the scene's
triangles, seen or not; the tile lists and what a device binds count only
those kept.

**The card finds, the kernel decides** (GPU, `SceneRender`). A draw of an
`Opaque` material whose box lies wholly between the near and far planes is not
walked by the host at all: the device projects its vertices in double-single
(`ops/scene_points.wgsl`, the CPU's point to about 2^-45), writes each
triangle's record (`ops/scene_records.wgsl`) and draws them with its own
rasteriser (`src/gpu/card.rs`, `ops/scene_card.wgsl`), into triangle numbers.
Four samples (`RotatedGrid4`, `OrderedGrid` 2, and each four of a larger grid)
are one pass into a four-sample target (`Rg16Uint`, the number's halves): the
fragment runs a sample, each testing its own at the pattern's place and writing
its own depth, and `scene_card_spread.wgsl` lays the four planes. The hardware
asks about sample `s` at its standard position, so each triangle is grown by the
farthest a pattern place lies from its standard position (none for
`RotatedGrid4`) besides the margin below; a device must have the standard
positions (WebGPU's; Vulkan's `standardSampleLocations`). Fewer than four are a
pass each, with the view shifted so that the sample lies on the pixel's centre.
The hardware snaps corners to 1/256 pixel, so it decides
nothing: each triangle is drawn inside one slightly larger (by 1/64 pixel and a
2^-20 of its farthest coordinate; a thin or small one inside a long thin one),
and the fragment tests the exact sample with the tile entries' own edges and
writes the kernel's own depth (`ops/scene_solid.wgsl`, one code for both). What
stays is the nearest triangle that covers the sample, whatever its size; of
equal f32 depths the earlier. The kernel shades it after walking the lists,
which hold every other draw: `Mask`, `Blend`, and what meets a plane. It is one
rule by what a draw is, with no option. The meshes
(4 words a vertex, 5 a triangle) are kept as the table below says; a lens point
takes 31 words a triangle and 9 a vertex, and four samples' planes of numbers
(the region's size, rows of a multiple of 64) in the scratch. Where the region
is more than the device's texture side, every triangle is listed.
`SceneDepth` keeps the host's path.

**A shadow map's casters by the card** (GPU). Where a map is no larger than the
device's texture side, and its numbers fit the scratch after the maps, each map
is a view like the camera's: the same meshes, a table of draws of its own that
says which the card draws (an `Opaque` caster whose box lies wholly between the
map's near and far planes, seen or not by the camera), one pass at the texels'
centres by the exact edges whatever `HardwareEdges` states. The map's kernel
works each texel's depth out from the triangle found, by the formula a listed
one has, and joins it with its own lists (`Mask` casters, and what meets a
plane): the nearest of both. Nothing is done on the host for a triangle of such
a caster. Two triangles of one depth give that depth, whichever is kept. The
card compares `(depth - from) * scale` in `Depth32Float`: exact in a
perspective map (`from` 0, `scale` a power of two); in a directional light's
flat one `from` is the nearest box, and of two triangles within one f32 step of
`depth - from` of each other the earlier is kept, so a texel may hold the
farther by that step. A flat camera view is the same.

**A map's kernel** (GPU) keeps depths and shades nothing, so it has a build of
its own (`Build::Depth`, also `SceneDepth`'s): the walk of the solid triangles,
with a mask's textures, and none of the surfaces', lights' or rays' code. A
scene with a texture read by a filter wider than bilinear takes the shading
builds, as before. Where a texel's tile lists no triangle, it is the scene's
empty depth, or, where the card marked it, the depth from that triangle's
edges, weights and three depths; nothing else of the record is read. The kernel
is dispatched over the tiles that the casters' boxes reach in the light's view
(`raster::covered`: all of them where a box reaches behind a perspective near
plane), and one pass writes the empty depth to every texel outside them
(`ops/scene_fill.wgsl`). The same bits.

**A pixel's sum is resolved where it is summed** (GPU). The samples are added in
the output itself, and the last dispatch of the last lens point divides by
alpha, applies the exposure and counts the peak (`scene_write`): no buffer of
sums and no pass after. A render of more than one dispatch (more than four
samples where the card draws, or several lens points) keeps the sum in the
output between them; where a dispatch is submitted in parts, each pixel is still
one thread's. A `Composite` in Normal, in linear light, with no mask, of a
changed `SceneRender` read by nothing else over an opaque `Solid` is not run:
that last dispatch lays the scene on the colour, by `source_over`'s own sum,
and neither the `Solid`, nor the composite, is a pass ("laid by the scene's own
pass", "laid on the colour under it"). The bits are those of the composite run
apart. A placed plane is composed as ever.

**Shaded once a triangle** (`FastPath::ShadeOnce`, GPU). Where several of a
pixel's four samples see one opaque or masked triangle, it is shaded once, at
the middle of those samples (the pixel's centre where all four see it), and
each of them takes that value; coverage, depth and the mask's test stay a
sample's, so edges are as fine as the exact path's. Blended surfaces in front
and the background behind are shaded a sample as ever. It differs where
something changes within a pixel inside one triangle: a highlight, a normal map
or a texture finer than a pixel, a shadow's edge. With more than four samples
each four share theirs. With `HardwareEdges` stated too and `RotatedGrid4`, the
card also finds all four samples in one pass, by its own edges at its standard
positions, which are that pattern's.

**Textures from halved levels** (`FastPath::MipTextures`, GPU). Each texture a
material filters is halved, in linear light and premultiplied, each level the
mean of four texels of the one before down to one texel (an odd side drops its
last), after the materials in their buffer (`scene_mips.wgsl`, a dispatch a
level). They are made when the materials are and kept with them under the
scene's key, not under the texture's own: a scene that changes makes them
again. A fragment reads the two levels about `log2` of the larger of its two
scales, bilinearly, and mixes them; magnified, that is a bilinear read whatever
the filter. A `Nearest` texture and a reflection's rays read as ever. A third
more texel words count toward what one buffer binds.

**What a frame prepares.** The host's work for a view (project, clip, cull,
bin, write the words) runs on the caller's threads, in runs numbered through
in scene order and never joined into one list. Each vertex of a draw is
projected once a view, then read by its triangles (a mesh with more vertices
than its triangles have corners works out those past that number where they
are read, so the table stays within the triangles' cap). Nothing is allocated
for a triangle the near and far planes leave whole; the CPU renderer shares
the projecting and binning. A view's record is 19 words a triangle (the last
its number in the scene, which settles equal depths). Normals
and texture points hold no camera: the CPU makes them once a render, for every
view and the reflections' tree, and the device has them once in a table of 21
words a triangle, which a whole triangle's record refers to (a clipped one
carries its own). A tile list's entry is 11
words: the triangle; its box of pixels in the tile, so a pixel outside it reads
no more, and which edges it owns; its edges' values at the tile's corner and
their slopes, so coverage is settled before the record is read. The box was
chosen over smaller tiles: one word, and the tiles, the CPU's samples and the
refusals stay as they were. **The device makes the entries**
(`ops/scene_expand.wgsl`, one thread an entry, which finds its tile by a binary
search of the starts): the host writes the view's buffer but for them, and
beside it 17 words a triangle (its owned edges and side, decided in f64; its
pixel box; its screen corners from the view rectangle's corner as
double-singles), the starts and the listed triangle numbers. A value at a
tile's corner is within 1e-13 of the size of its terms of f64's, so its f32 word
is the CPU's or one ulp off, and a corner at an integer or half pixel gives the
CPU's words exactly. One device dispatch takes all of a lens point's
coverage samples. A texture drawn at about its own size or larger (bilinear,
not widened) is read by its four texels with no loop, and a nearest one works
out no footprint. Corners stay with each view, relative to its origin: f32
holds what is near the eye, which one fixed origin would not do for a camera
far from it. A tile's solid triangles are listed apart from its blended ones,
so a pixel walks the blended list only for what is blended. **One walk a
sample.** For each sample the walk keeps the entries that cover it in front of
its solid fragment in a list of 16 (entry and depth, in the thread's own
memory), sorted as they are found (nearer first, of equal depths the later
entry in front), then lays them front to back until nothing shows through.
Where more cover it, the 16 are laid and the list is walked again for what
lies behind the last, so any number of layers is drawn. The edges are read
once a sample, not once for the four: lists for four samples are 128 words a
thread, which would spill, and the words read again are the cache's. A tile's
entries are not split or reordered by box: their order settles equal depths,
and a box is one word.

**What an edit keeps.** With a `RenderCache`, what no camera is in is kept,
each table by what it is made from and nothing else, so a scene that changed
makes again only what reads the change:

| Kept | By | Made again when |
|---|---|---|
| A mesh's triangles, as its shape gives them (host) | the primitive or the request's mesh, `morph`, the joints' poses | those change; not for a move, a colour |
| Each mesh's normals and texture points (host) | its triangles, the turning and scaling part of its transform | it turns, scales or changes shape |
| The faces' table (device) | every mesh's of those, in order | one of them; it is then put together from the meshes' and sent whole |
| The card's meshes (device) | each mesh, whether it is mirrored and whether it is opaque | a mesh added, removed, reshaped, mirrored or changed to or from `Opaque`; no transform is in them |
| Shadow maps (host and device) | their `size`, the ball round the scene, how each light throws, each mesh, its transform, faces and what it casts (for a `Mask`, its alpha and picture) | a caster or a light moves; not for a colour, a light's strength, exposure |
| The reflections' tree (host) | each mesh, its transform, its material's number | a mesh moves or changes shape |
| The materials' buffer: records, textures, environments (device) | every material's numbers and samplers, its pictures, the environments and how they stand | a material, picture or environment changes; with traced reflections it is made every frame, the tree following it in the one buffer |

Each mesh's box, as its points lie and as its turning and scaling part puts
them, is kept by the mesh and that part (host), so the ball the maps are fitted
to walks no point of a mesh that only moved; adding the move to that box gives
the box of the moved points to the bit.

Held shadow maps run no kernel: the encoder copies them to the start of the
node's scratch before its first dispatch, and copies new ones out to be kept.
A map whose key differs from the last render's, as that one's did from the one
before, is not copied out: the node keeps the key it last asked for in the
caller's cache, and keeps the maps the second time in a row it asks for one, so
a scene that comes to rest after a drag draws them once more.
The kernel cannot bind the held buffer instead: its three read sources are the
materials, the view and the faces' table, and it reads the maps in the scratch,
where the card's planes also lie. A view that lists no triangle (the card draws
it whole) bins nothing and has no `scene_expand`. After a
four-sample card pass, what lays its numbers into the planes opens the compute
pass the kernel joins.

The tree's words are written relative to the view's origin every frame. A move
that only translates a mesh sends no table: its transform reaches the card in
the view's own table. A view's projection, clipping, culling and binning, and a
shadow map's, are for all its meshes together and are made again whenever they
are needed at all; the meshes the card draws are the device's work alone.

**Pictures made on the device stay there.** A picture that reaches a
`SceneRender` or `SceneDepth` placed on the GPU only through `SceneImagePlane`,
`SceneMerge` and `SceneTransform` is not read back: the scene holds it where it
lies and a kernel (`scene_texels`) copies its texels into the materials' buffer,
premultiplied as the host's are. It is decided when the render is planned
(`Op::pictures`): a scene that is an output, or that any other node reads (a
`SceneRender` on the CPU, `SceneDeep`), holds host pixels, and its cache key is
apart from the one that holds the device's. A mesh's textures and a panorama are
read on the host. The materials' buffer is refused by `scene` before it is made
where it is more than one GPU buffer binds.

**Working memory** is bounded, refused by the node's `scene`: at most 2^24
triangles to draw, 2^27 entries in one view's tile lists, and 2^24 samples
under blended surfaces' boxes in one tile; on the device, a view whose words
are more than a GPU word counts. A texture is held and uploaded once however
many materials read it.

**Shadows** (`shadow.rs`): `Shadows::Maps` draws the scene's depth from each
light through the same rasteriser: one map over the whole scene for a
directional light, one over a spot's cone (six past 60°), six for a point.
`Opaque` and `Mask` surfaces block; `Blend` ones do not (`SceneShadow` states
otherwise for a scene's nodes: nothing, or wherever alpha is at least a cutoff,
and whether the lights' shadows fall on them; a shadow map draws such a node
with a copy of its material in that alpha mode). A surface is lifted
along its normal by the stated bias and a texel before it is asked. All of a
render's maps are held to `limits.max_pixels` together, refused by
`shadows.Maps.size` before one is drawn. **GPU**:
both nodes have a kernel (`src/gpu/scene.rs`; graph.md "The GPU executor").
The shadow maps are drawn on the device first; every map of a material and
every environment is read there. The environment's nine numbers and blurred
maps are worked out once, on the CPU, by `SceneEnvironment`.
**Motion blur**: a `ShutterIntegrate` over the render.

`SceneDepth` runs the visibility half (a pixel-centre sample through the
lens centre; blended surfaces write no depth) and writes the view depth along
−Z, `empty_depth` where nothing is. It shares the maths with `SceneRender`,
not a buffer: the visibility pass is the cheap part.

## The 2D identity (rule)

**A scene that is one unlit image plane, seen through a pinhole camera, is
`Place`**: `SceneRender` draws it with `Place`'s homography and sampler (the
same transparent edge, the same kernel widening), whatever its sample
pattern, then applies the plane's opacity and the exposure (each a no-op at
1). Through the camera that frames the canvas at the identity pose the
homography is the identity matrix and the output is the picture's own
samples, cut. The scene is not a plan-time value, so `SceneRender` decides
this when the scene arrives rather than as a plan wire; `Place` with the
same camera is a plan-time wire.

## Comps: `LayerOrdering`

`Comp::ordering` is stated, no default. `Painter` is the `Composite` chain
in list order (depth never reorders). `DepthSorted` makes every painting
layer a `SceneImagePlane` (unlit, its opacity curve on the plane) at its
world pose (`depth` read as the canvas-frame z), merges them, renders one
`SceneRender` (`RotatedGrid4`, display-referred SDR) through the comp's
camera, or without one through the camera that frames the canvas, and
composites it over the canvas. When a layer has a matte, a mask, a blend or a
shutter of its own, each plane is instead a `SceneDeep`, then `DeepShutter`
(its shutter) and `DeepLayer` (its blend, and its matte and mask as one
plane), and one `DeepMerge` and `DeepFlatten` composite them by depth over the
canvas. A blend meets whatever is behind the layer at each sample; a
`Dissolve` is refused. A mask that reads a picture reads the canvas, since no
layer has one backdrop.

The comp camera lowers to a `Camera`: perspective, vertical field of view
`2·atan(h / (2·focal_px))`, near `focal_px / 1000`, no far plane, its eye at
the canvas-frame point `(w/2 + x, h/2 + y, z − focal_px)` (`position =
(x, y, z)`), so the canvas plane is seen at magnification 1.

**Moving, turning, focusing, switching.** `rotation_degrees` turns the camera
about the canvas axes through its eye (`Rz · Ry · Rx`). `depth_of_field` is the
`Camera` node's, lengths in canvas pixels; a thin lens needs `DepthSorted`, and
a layer drawn by itself (a matte, mask, blend or shutter) refuses it as
`SceneDeep` does. `animation` moves the focal length, position, rotation,
aperture and focus by tracks. `CompOptions::cuts` (`{ at, camera }`, at most
15, times increasing) switch cameras: a node's number that differs is the
expression `time < t₁ ? … : …` over each camera's own. Every camera has a lens
of the same samples, or none does (a lens cannot be switched as a number).

**A layer in space** (`CompLayer::space`, each field optional). `depth` and
`tilt_degrees` (about canvas X and Y) over time, and `transform4` as keys,
element by element (affine in every key; it states the whole pose, so not with
depth or tilt). `shading` is the plane's `Shading`: `MetallicRoughness` takes
the scene's light. `shadow` is its `ShadowRole`; a plane is `Blend`, so it
casts only where `casts` is `Where { cutoff }`.

**Things of the scene as layers** (`CompKind`): `Light` (the scene's
`SceneLight`, shining into the screen at the identity pose), `Mesh` (the
`SceneMesh` payload: a built-in shape or `Resources::meshes[key]`, its +Y up
the canvas, its units canvas pixels, its textures `Untextured` since a comp
wires none) and `Extrude { outline: Path | Text, solid }` (the `SceneExtrude`
payload; the front face where the 2D path would be). Each is posed as a layer
is (parents, animation, expressions, `space`); its world pose is `C · pose · C`.
Opacity, matte, motion blur and `space.shading` are refused on them, as is one
as a matte source.

**Shadows** are cast where `CompOptions::shadows` states the maps. Lights,
solids, `shading`, `shadow` and a lens need `DepthSorted` and are refused by
field under `Painter`. Where a layer has a matte, mask, blend or shutter, each
plane and solid is drawn by itself under all the lights, so `shadows` is
refused. Layers that cut through one another are drawn intersecting under
`DepthSorted`. Lottie export refuses `space` and the three new kinds.

## glTF 2.0 import (`src/graph/lower/gltf.rs`)

`graph_from_gltf(GltfFile::Json { json, external } | Binary(glb), frame,
animation: None | Index(i), namespace, limits) -> GltfImport { graph,
stills, meshes, skipped }`. `serde_json` and a small base64 decoder (no
crate added: `gltf` would bring a second JSON model and its own image
decoders). Brought in: the default scene's node tree (`Transform3` from TRS,
the rotation as Z·Y·X Euler degrees, or `Matrix4`), every triangle primitive
(strips and fans converted; flat normals where none are given) as a
`SceneMesh` over `Resources::meshes["mesh<m>/primitive<p>"]`, the material's
core factors, `alphaMode`, `doubleSided`, `KHR_materials_unlit` and its five
textures (PNG/JPEG through the engine's decoders, held to `limits`: base
colour and emission stated sRGB, as `Still` over `stills["image<i>"]`, the
maps stated linear PixlRGB, over `stills["image<i>/numbers"]`; sampler
`magFilter` NEAREST → Nearest, LINEAR or none → Bilinear; wraps as stated;
`TEXCOORD_0` and `TEXCOORD_1`, a texture's `texCoord` choosing, and
`KHR_texture_transform` (whose `texCoord` overrides) as the sampler's
`coordinates`; `KHR_materials_emissive_strength` multiplies the emissive
factor), sparse accessors wherever an accessor is used, cameras
(`Camera`, outputs `camera/<node>`), `KHR_lights_punctual`, skins (the joints'
`Transform3`s on the mesh's `joints` port), morph targets, and the chosen
animation's TRS and weight channels as `Curve::Keys` (LINEAR, STEP; CUBICSPLINE as
Bézier keys; a rotation's keys as Euler degrees, of the two sets that state
a key the one nearest the key before, linear between keys). Output `"scene"` is everything merged. Listed in `skipped`, never
silent: texture coordinates past the second, a second set of joints, tangents, unknown extensions and attributes, points and lines, a
camera's aspect ratio, a cubic rotation read linearly. Refused by field:
an extension the file requires and PIXL does not read, a material that reads
`TEXCOORD_1` on a primitive without it, sparse data that is empty, more than
its accessor, out of order or past it, or in a view with a stride,
any index or length outside its buffer, a non-finite number, indices that are
not unsigned integers, an interpolation, wrap or `magFilter` glTF does not
name, a negative colour factor, an empty morph target, and a file that expands
(triangles, morph targets, meshes, keys, decoded pictures) past 64 bytes per
byte of its own, or 1 GiB if that is more. Primitives that name the same
accessors share their triangles; images of one URI or byte range are decoded
once.

## Simulations (F3, `src/graph/nodes/sim/`)

`Particles`, `Cloth` and `Fluid`
each answer a `Scene`, so `SceneRender`, `SceneDepth` and `SceneDeep` draw
them like anything else.

- **Time.** `SimClock { start, step, keep_every }`. The state at `t` is that of
  the last whole step at or before it, computed from the first state: the same
  time is the same scene in whatever order times are asked, at any thread
  count. At most 100 000 steps.
- **State** lives in the caller's `RenderCache`, inside its budget: the state
  asked for and every `keep_every`th. Without a cache every render runs from the
  start. A state is found by a key over the payload and every pose read up to
  it, so an edit never meets an old state.
- **Parameters** are those at the time rendered, for the whole run: a curve on
  one makes another simulation at every frame. What moves is the `transform`
  port, read at every step.
- **Randomness** is keyed by the stated seed and the particle's number.
- No GPU kernel for the simulation itself: a scene is not a raster value, the
  solvers are Gauss–Seidel sweeps and keyed `f64` steps whose order is the
  result, and a state must be the same whoever asks for it. Their pictures are
  drawn by `SceneRender`'s kernel.

| Kind | Ports | What it does |
|---|---|---|
| `Particles` | transform?, camera?, base_colour_texture? | an emitter (point, ball, box, disc; burst and rate), forces, colliders, a life (size, colour, alpha); small solids, or squares facing the `camera` |
| `Cloth` | transform?, base_colour_texture? | a sheet of points under XPBD in small steps; pins follow `transform`; no self-collision |
| `Fluid` | transform?, camera? | smoke and flame on a staggered grid, up to 2^26 cells; one cell deep is 2D; drawn as slices across the axis the camera looks along; liquids with a surface are not simulated |

A birth past `max_particles` is counted, not made. A fluid whose numbers
overflow is refused by `clock.step`.

Forces: `Gravity`, `Wind` (drag), `Attract`, `Vortex`, `Turbulence`. A stated
acceleration, velocity or strength is within ±1e9, a stated place within ±1e12.
Colliders: `Plane`, `Ball`, `Room`; they do not move. A particle's colour and
alpha move in 32 steps over its life (a material each); its size is smooth.

## Deep pictures (F4, `src/graph/nodes/deep/`)

A `Deep` value keeps, for every
coverage sample of every pixel, each fragment seen through it: depth along the
camera's −Z, straight colour, alpha, and the blend it meets what is behind it
with. Pictures made apart then interleave in depth.

| Kind | Ports → out | What it does |
|---|---|---|
| `SceneDeep` | scene, camera → Deep | `SceneRender`'s fragments, down to the first solid one. A thin lens is refused |
| `DeepFromImage` | image, depth? → Deep | a picture at one depth, or at a Depth plane's |
| `DeepMerge` | deep (variadic) → Deep | interleaves by depth; equal depths keep the edges' order |
| `DeepHoldout` | deep, holdout → Deep | cuts out what the holdout hides, and leaves the holdout out |
| `DeepLayer` | deep, mask? → Deep | a blend, an opacity, a mask; opacity and mask scale what each fragment adds to the flattened layer |
| `DeepShutter` | deep → Deep | the mean over a shutter, fragments at their own depths; those at one depth under one blend are one |
| `DeepFlatten` | deep, under? → Image | composites, over `under` when there is one |

- `DeepFlatten(SceneDeep)` is `SceneRender` bit for bit at exposure 0 (the
  scene of one placed plane aside).
- Pictures meet only on one `SamplePattern`; another is refused.
- A fragment is a point in depth; a volume is as many as it has slices.
- At most 2^28 fragments a picture, refused while they are gathered and before
  the picture is made; at most 2^29 coverage samples, refused before anything.
- `DeepFlatten` has a GPU kernel (`gpu::scene::deep_flatten`): the fragments go
  up as one list with each sample's start, and every sample composites its own.
  The other deep kinds make a `Deep` value, which is not a raster and is always
  the CPU's: their work is sorting and counting lists of unknown length.

## Not yet

A second bounce, and refraction.
