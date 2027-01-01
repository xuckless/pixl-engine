# Lens, upright, retouch, framing and regions

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

### Lens corrections (`src/lens.rs`, `src/warp.rs`)

`ConvertRequest::lens: Option<LensCorrection { distortion, lateral_ca,
vignetting, outside, resampler, flat_field }>`. The engine decides nothing about
the lens: the caller names each model with its coefficients, evaluated for this
shot, and PIXL applies exactly that. The maths is on the types.

- **Models.** Distortion `Poly3 { k1 }` (`r_d = r(1 − k1 + k1 r²)`), `Poly5`,
  `PtLens` (Lensfun), `Rectilinear(WarpRectilinear)` and `RectilinearPlanes {
  red, green, blue }` (DNG 1.7, radial + tangential, per plane; `lateral_ca`
  refused beside it), `Fisheye`, `WarpFisheye` and `WarpFisheyePlanes`.
  Lateral CA relative to green: `Scale { red, blue }`, Lensfun `Poly3` TCA,
  `Rectilinear`, in the planes its required `planes: ChannelPlanes` names.
  Vignetting `g = 1 + Σ k[i] r^(2i+2)` (1–5 terms), `apply: Divide | Multiply`
  (the sources disagree), `at: Source | Corrected` (a DNG `FixVignetteRadial`
  after its warp is `Corrected`). Every model maps the corrected position to the
  distorted one (the inverse map a resample needs; nothing is inverted).
  `amount` `0..=2` scales each displacement (`q + a(D(q) − q)`) or gain (`1 +
  a(g − 1)`).
- **Fisheye**: `Fisheye { projection, focal, polynomial }`: `θ =
  atan(r/f)`, `r_f = f g(θ)` with `Equidistant` θ, `Equisolid` 2 sin(θ/2),
  `Orthographic` sin θ, `Stereographic` 2 tan(θ/2), `Thoby { k1, k2 }` k1
  sin(k2 θ); then Lensfun's `polynomial` on `r_f`. A `Radial` with an analytic
  slope, so the exact 1D fold check covers it; a projection that turns back
  (Thoby past `k2 θ = 90°`) is refused by `lens.distortion.model`. `focal > 0`,
  Thoby `k1, k2 > 0`.
- **DNG's WarpFisheye**: `WarpFisheye { kr0,
  kr1, kr2, kr3 }` is the spec's `r_d = kr0 θ + kr1 θ³ + kr2 θ⁵ + kr3 θ⁷`, `θ =
  atan r`, exactly; `WarpFisheyePlanes` one set per plane (refused beside
  `lateral_ca` and on grey). Without `kr3` it equals the Equidistant fisheye + Poly5 at scale `1/kr0` (3e-14 px at `kr0 = 1`, unit test).
- **`Distortion::scale`** (every model, `0.1..=10`, the user's
  choice): `q' = C + (q − C)/scale` before the model. At exactly 1 the point is
  `q` itself, so a render without it is byte-identical; below 1 shows more of
  the field, corners to `outside`. `moves()` is true for any scale ≠ 1, even at
  amount 0.
- **Flat-field** (`flat_field: Option<FlatField { plane: RasterRef,
  resampler, apply: Divide | Multiply, full_scale, amount, planes }>`): a
  caller's gain plane (a flat shot, or a camera's gain grid), read at plan time
  (`lens::plan_flat`): an 8/16-bit grey or RGB raster in any `RasterRef`
  format (PNG, TIFF, JPEG XL, as grading.md's Rasters; two or four channels
  refused by `….plane.<variant>`; RGB on a grey picture refused),
  aspect-checked as a mask raster (`check_aspect_ref`, `….plane`), resized to
  the canvas with the named kernel, × `full_scale` (`(0, 64]`, so gains above 1
  fit), `g = 1 + amount (p − 1)`; a `g ≤ 1e-6` anywhere is refused by
  `….plane`, naming the pixel. Applied first in the lens stage, on the
  sensor's light, before source vignetting and the warp, each source pixel by
  its own canvas position (a region is the full cut). An RGB plane gains each channel in the
  planes `planes` names; a grey one every channel alike. Amount 0 is nothing
  to do.
- **Geometry.** Each model states `LensGeometry { centre (fractions), unit:
  HalfShorterSide | HalfDiagonal | FarthestCorner | Focal { x, y } }` (Focal as
  fractions of the longer side); no default, because sources normalise
  differently.
- **Where.** The `LensCorrection` node sits after `Enhance` and before
  `Retouch`, the colour policy's operator, the grade and framing (the user's
  decision: lens before the grade; transform ∘ straighten ∘ crop is one
  resample after it). It works on the graph's linear PixlRGB image; under
  `ToneMap` the operator node runs after it (item 31). Everything after sees
  the **lens-corrected frame**: `frame_width`/`frame_height`, masks, framing,
  regions, every normalised coordinate.
- **Outside** (`framing::Outside`): a pixel is outside when any channel's point
  lies > ½ px outside the picture. `Crop`: the largest canvas-centred rectangle
  at the canvas's aspect with every pixel inside (one exact scan); the frame
  shrinks. `Transparent`: alpha × `clamp(½ − d, 0, 1)` (green's point), colour
  repeating the edge; needs alpha (`pixel.channels`). `Refuse`: refused by
  `lens.outside` if any pixel is outside. `outside` and `resampler` are
  required exactly when distortion or CA is stated.
- **The warp** (`warp.rs`, shared with straighten): a point per channel; with
  alpha each channel gathers `(Cα, α)` at its own point and divides by its own
  α, output α green's. Taps widen by the local minification `f = ‖∇p‖` when
  `f > 1 + 1e-6` (weights `K(d/f)`, capped at 8×, refused above by
  `lens.distortion`); at `f ≤ 1` the taps are straighten's, bit for bit (item
  33). **The sampler** (`lens::Sampler`, item 61) reuses green's
  boundary points between neighbouring pixels (three evaluations a pixel
  instead of five); byte for byte what it was
  (`the_sampler_is_positions_and_scale_at_bit_for_bit`), and a quarter to two
  fifths faster (24 MP, Poly3 Lanczos 3.34 → 2.66 s). Tabulated kernel weights
  would change bytes, so they were not taken.
- **Lateral CA runs in the source's own primaries** (item 32): channels warped
  apart move into the source's linear primaries (`cms::primaries_to_working`;
  PQ/HLG: the CICP primaries; identity for an applied gain map), warp, and move
  back (in PixlRGB, sRGB's green is half of red: shifting red would drag green).
  An ICC profile that is not matrix/TRC names no primaries: refused by
  `lens.lateral_ca`.
- **Whose planes: `ChannelPlanes { Frame, Camera }`** (option 1; item 32). `LateralCa::planes` and `FlatField::planes` are required.
  `Frame` is the source's own primaries (a developed RAW's rendered ones), . `Camera`
  is a developed RAW's camera planes, where Lensfun's TCA is calibrated: the
  develop hands its camera → frame matrix to the lens stage
  (`Meta::camera_planes`, `metadata::CameraPlanes { to_frame, clipped_pixels
  }`: Scene's camera → working, Develop's `to_srgb`), `planes → working = M ·
  to_frame` (`CameraPlanes::to_working`); white balance is a per-plane gain, so
  it commutes. Refused by `lens.lateral_ca.planes` / `lens.flat_field.planes`
  on a source with none (anything but a RAW from Develop or Scene; an embedded
  preview; a monochrome sensor), identity or not; `lens_frame` takes it at its
  word (`SourceCamera::Unread`). **DNG's per-plane warps** always run in the
  camera's planes when the source has them (the source's primaries otherwise).
  `lens::plan` keeps a camera per stage (`LensPlan::warp_camera`,
  `flat_camera`); the line names the planes, and for Develop the pixels its
  highlight rule changed after the matrix (not exactly invertible; 1 540 on the
  CR2). `tests/dng.rs`: three WarpRectilinear planes in Scene put each camera
  plane within 6.7e-4 px of the spec's point; an RGB flat-field in `Camera` is
  `C · diag(1/g) · C⁻¹` within 1e-5.
  - **Why a field** (`tests/fringe.rs`'s ignored measurement, six camera
    RAWs, Develop, Lanczos3): PIXL's own loop — the `LateralCa` analysis's
    fit, then `lateral_ca` — left less CA in `Frame` than in `Camera`,
    measured in the camera's planes too (residual red/blue px, uncorrected
    → `Frame` → `Camera`: CR2 0.81/0.16 → 0.20/0.16 → 0.33/0.16, Df
    0.66/0.24 → 0.36/0.16 → 0.41/0.17, LX7 and E-410 level, two with
    little CA the same). The cause is not found; it is parked.
- **Plan-time checks** (`lens::plan`, in the `LensCorrection` node's plan
  before pixels move): a radial model folding (exact in 1D, out to the farthest
  corner over the scale), any map folding on a 4-px grid (`det J ≤ 0`),
  minification over the cap, a vignetting gain ≤ 0, `Refuse` with pixels
  outside, a `Crop` that keeps nothing. Identity coefficients (or amount 0)
  plan to nothing: byte for byte the conversion without `lens`, reported
  "identity".
- **Region.** A region is a rectangle of the lens frame; the node's reach is
  `LensPlan::source_rect` (every tap of every channel of every context pixel)
  and the graph plan cuts its input to that rectangle; the warp clamps taps to
  the canvas, so a region is the full render cut, byte for byte (`Transparent`
  and CA included). An `Enhance` chain's reach follows too.
- **Elsewhere.** `ImageAnalysis` runs on the graph image, so its chain can
  include `LensCorrection` before it; `lens_frame` is still the plan's report
  without pixels (a host's "constrain crop"); `dng_lens_correction` is a DNG's
  OpcodeList3 as a `LensCorrection`
  ([below](dng.md#opcodelist3-as-a-lenscorrection-srcdnglensrs)).
- **Refused:** a non-finite value, a centre outside `0..=1`, CA or planes on
  grey, `Transparent` without alpha, folds, over-minification, `lens` on the
  bitstream copies and RAW → DNG, with `Resampler::Ai` (`lens correction with
  the ai resampler`); `….distortion.scale` outside `0.1..=10`; the flat-field's
  `amount` outside `0..=2`, `full_scale` outside `(0, 64]`, an `Ai` resampler, a
  plane of another aspect or a gain ≤ 0. CLI `--lens-fisheye
  <projection>,<focal>`, `--lens-scale`, `--flat-field <png>[,divide|multiply[,<full
  scale>]]`, `--lens-planes frame|camera`.
- **Measured** (`tests/lens.rs`): a coordinate scene distorted by each model
  comes back within 0.057 px (Poly3, Poly5, PtLens, Rectilinear with
  tangential terms), 0.102 px for the fisheye projections, 0.132 px for
  WarpFisheye; lateral CA leaves red and blue within 0.0015 of green; a tone map
  with vignetting equals the tone map of the gained PQ master within 5 codes of
  65535; a flat-field from a quarter-size plane divides a lit picture back to
  flat within 1.2e-4 inside; a region through a flat-field and a barrel warp is
  the full render cut, byte for byte.

### Upright (`src/upright.rs`, `src/lines.rs`)

The upright analysis is the graph's `ImageAnalysis { analysis: Upright { mode:
Level | Vertical | Full, focal } }` node (`Measurement(UprightReport)`) — pure
and advisory. It reads its input image as the frame a file call would have
decoded, oriented and lens-corrected: a graph image of linear PixlRGB, whole
at the canvas origin, SDR (`inputs` refuses an HDR image). Its display luma is
resized to a longest side of 1024 (Lanczos3), and LSD run on it (`lines.rs`:
von Gioi et al., IPOL 2012, from the paper, without its refinement step).
Segments ≥ 1.5% of that side within 35° of vertical/horizontal are candidates.
A vanishing point per family: every pair of the 80 longest proposes one, scored
by the length of lines within 1.5° (first best on ties), refitted twice by least
squares. `Level`: weighted median roll. `Vertical`: `vertical = atan(−u_z/u_y)`,
then the roll; yaw 0. `Full`: the rotation with rows `e_x, e_y = u, e_z`, split
into `R_z R_x R_y`, refused unless the families are within 15° of square in the
scene (road lanes converge like verticals). A mode the lines cannot support is
refused (`Unsupported "upright"`, naming what was found) — never answered with
less; angles past the `Transform` ranges likewise. `Vertical` has no
cross-check (it suggests a 27.9° pitch on the road JPEG); real-photo judgement
is still to come. `upright_from_lines(lines, w, h, focal)` is the guided free
function: lines within 45° of vertical should be vertical, else horizontal; ≥ 2
of each → full, ≥ 2 verticals → pitch + roll, ≥ 2 horizontals → yaw + roll,
else roll (mean); one of a kind beside ≥ 2 of the other is refused by `lines`;
exact to 2e-3°. `tests/upright.rs` (synthetic facade): Full within 0.05°, Level
0.002°; the same at any thread count. `upright_from_lines` and `framing_crop`
remain free functions.

### Retouch (`src/retouch/`)

`ConvertRequest::retouch: Option<Retouch { space: GradeSpace, steps }>`,
`RetouchStep::{Clone(Spot), Heal(Spot), Patch { spot, feather }, Move { shape,
offset, feather }, Fill(ContentFill), Remove(AiRemove), RedEye(RedEye),
PetEye(PetEye)}`; maths on the types in `retouch/mod.rs`. The `Retouch` graph
node runs after `LensCorrection` and before the colour policy's operator and
the grade on the linear PixlRGB image; its reach is exact (below).
- **Geometry** is the masks': positions fractions of the (lens) frame, radii
  and feathers fractions of the shorter side. `Spot { shape: Circle { centre,
  radius } | Stroke { points, radius } | Polygon { points }` (a lasso: `3..=4096`
  frame-fraction points, closed, non-zero fill; every vertex must be inside the
  frame — refused by `….shape.points[i].x`, unlike a circle disc which may run
  off the edge), `source_offset, feather: Feather, opacity }`;
  `Ellipse { centre, radius_x, radius_y, rotate_degrees }` for
  `RedEye { pupils, feather, desaturate, darken }` / `PetEye { pupils, feather,
  amount, pupil_level, catchlights }`. Shapes become pixel-space polygons
  (`mask_raster::rasterise_pixels`; a circle of `R` px is its inscribed polygon
  with `max(16, ⌈π/arccos(1 − 1/64R)⌉)` vertices, a stroke a union of capsules
  under NonZero) with the masks' exact feather over the shape's box grown by
  `4r + 1`, so `w` is the same in a region and the full frame. The source offset
  is rounded to whole pixels, and the source (plus a one-pixel ring for a heal)
  must lie inside the frame (`retouch.steps[i].source_offset`).
- **A refine**: `refine: Option<Refine>` on `Spot`, `ContentFill`,
  `AiRemove`, `RedEye` and `PetEye` (the pupils, not the catchlights), refused
  by `retouch.steps[i].refine.<Method>.<field>`, runs after the feather (shape
  → feather → refine → opacity), reading the picture as the step receives it,
  in `space` (a grey picture as three equal channels). With `b` the method's
  bound (`mask_run::refine_bound`), the support grows by `b` and the coverage
  is made and refined over the shape's box grown by `4 · feather + 1 + 2b` —
  the plan's rectangle, the same in every render — then cut to the support;
  a refined step reads that rectangle too. The solver has no bound of its own:
  here it selects at most `⌈3 σ_s⌉` past the feathered shape, the stated rule.
  So a region of a refined retouch is the full render cut at any thread count
  (`a_region_with_refined_holes_is_the_full_render_cut_at_any_thread_count`,
  all four methods), the source and a fill's or remove's context follow the
  grown support, and the `HealSource` analysis's `refine` moves the ring past
  it.
  `a_refined_hole_snaps_to_the_pictures_edge`: a clone crossing a hard edge by
  6 px, snapped with EdgeSnap 0.05, leaves the far side's every sample.
- **A refine can select nothing**: EdgeSnap where the shape's
  core is narrower than twice its distance (inside seeds are the plane
  shrunk by `d`: a disc of radius `R` with feather `f` has none once `d ≥ R −
  f`, so the band floods from outside), Matting where no known pixel lies
  inside (a small spot on flat content can solve to 0). The step is then an
  identity (item 15: no sample touched) reported `ran: true`, `pixels: 0`,
  `bounds: None`, `heal: None` (a remove's `remove: None`, and its model is
  not even loaded), its line ending "the refine selected
  nothing, so the step changed nothing". A heal no longer refuses it ("the
  heal covers the whole frame" was wrong: the coverage was empty), and
  nothing else (a plain heal, a narrower snap) is run in its place: a host
  that wants a plain heal states `refine: None`, and reads `pixels == 0` to
  offer it. The heal's refusal by `retouch.steps[i]` stays for a coverage
  with no ring around it at all (the spot takes in the whole frame), and
  for a heal with no refine whose coverage is empty: only a refine's
  selecting nothing is an identity (`step.refine.is_some()` guards the arm).
  `tests/retouch.rs`,
  `a_heal_whose_refine_selects_nothing_is_an_identity_step_reported_with_no_pixels`
  (EdgeSnap 0.05 on a 4.8 px disc; at 1 and 8 threads).
- **Every step** writes `in + w (r − in)` in `space` only where `w > 0`, `r` at
  `w = 1`, and keeps a pixel's bits when its value did not change. Clone at `w =
  1` writes the source's working-space value with no move through `space`.
  Alpha untouched. Identities (opacity 0, an offset rounding to 0 px, amounts 0)
  do not run and say why.
- **Catchlights** (the user's choice: a list on the frame).
  `PetEye::catchlights: Vec<Catchlight { centre, radius, level, feather }>`,
  0–32, each a disc planned as a spot's circle; one pass in `space` (pupil fill
  by `w`, then each catchlight `v + c (level − v)`), painted where the caller
  put it; `level` `0..=16` (above 1 reaches headroom in an HDR pipeline). An
  empty list changes no byte. `StepPlan::writes` decides
  whether a region needs the step
  (`a_region_with_catchlights_is_the_full_render_cut_at_any_thread_count`).
  Refused by `….catchlights` (more than 32), `….catchlights[k].centre.x`,
  `.radius`, `.level`, `.feather.radius`. CLI `--catchlight
  cx,cy,r[,level,feather]` after a `--pet-eye`.
- **Heal** (`retouch/heal.rs`): `r = source + m`, `m` harmonic on `w > 0`, `m =
  dest − source` on the 4-adjacent ring, Neumann at the frame's edge; started
  from a row/column interpolation of the ring, then conjugate gradients in
  `f64` (the flexible form, each channel its own α and β) preconditioned by one
  geometric multigrid V(2,2) cycle in `f32`, its residual scaled by each
  channel's largest (red-black Gauss–Seidel, mirrored after the correction; a
  coarse cell is solved only when all four of its cells are — item 34; the
  coarsest takes 32 sweeps), to a largest `|r|/a` of 1e-11, at most 60 cycles
  (`HealReport { ring_pixels, cycles, residual, converged }`). Unbroken rows
  are walked as slices. With a render cache the levels' shape is kept under
  the spot's rasterised mask, its box and the frame's edges, so a spot moved
  without changing them only solves; no solved value is kept, and the bits are
  the same with or without it.
  Thread-invariant: dot products are summed over fixed blocks. One set of scoped workers
  (`par::with_team`) serves the whole solve, waiting between passes; a pass
  under 4096 cells a worker stays on the calling thread. A caller's
  `Threads::Pool` does not run it: a pool's job must not wait.
- **Patch** (Photoshop's Patch, Normal mode; `Patch { spot, feather }`): the
  heal arm whole (same membrane, `HealReport`), the difference being
  destination feathering only — `feather` (0–0.5 of the shorter side) is added
  to `spot.feather`'s radius, so the membrane domain and blend extend into the
  surroundings past the spot; the sum past 0.5 is refused by `….feather`.
- **Move** (Photoshop's Content-Aware Move; `Move { shape, offset, feather }`):
  snapshot the picture, clone-copy the shape to the displaced shape
  (destination support incl. feather reach inside the frame, refused by
  `….offset`), then rebuild the origin with the fill machinery (patch 7,
  5 rounds, seed 1, stated on the type) over that intermediate picture —
  an overlapping destination is partly rebuilt with the origin. Reports as a
  Fill (`FillReport`, so `loss.synthesised` is set); reads the whole frame.
- **Fill** (`retouch/fill.rs`, `ContentFill { shape, feather, opacity,
  source_area: Option<SpotShape>, patch (odd 3–15), iterations (1–50), seed }`):
  `source_area` restricts patch candidates to centres whose whole patch lies
  inside the shape at every level (refused by `….source_area` when none
  remains); `None` is the whole frame. PatchMatch completion (Wexler 2007 +
  Barnes 2009) in `space`, blended by `w`. A pyramid (≤ 12 levels) halved while
  the hole's box is longer than `2 × patch` and the next level keeps a shorter
  side ≥ `4 × patch`; the coarsest level starts from the heal membrane; each
  round searches (propagation, random search) then votes weighted
  `exp(−d/2σ²)`, `σ²` the median per-sample distance. Thread invariance (item
  36): 64 px tiles in scan order, every random draw SplitMix64 of `(seed, level,
  round, pixel, try)`. Reads the whole frame. `FillReport { levels,
  hole_pixels, mean_distance }`; `loss.synthesised` set (not by clone, heal,
  patch or the eyes; a move's origin fill does). Refused: patch even or out of range (`….patch`), iterations out of
  range (`….iterations`), a hole leaving no patch-sized source (`….shape`).
- **Remove** (`retouch/remove.rs`, `AiRemove { shape, feather, opacity, context
  (0–4), model: InpainterRef }`; an ONNX model needs `enhance` — `NotImplemented`
  otherwise, after the fields are checked): the crop is the support grown by `context × its
  longer side`, then for a fixed grid to the grid's aspect and at least its size
  (a small hole 1:1, never enlarged — item 38), kept in the frame
  (`remove_crop`, the step's `reads`, so a region is exact); moved into the
  model's space (`ModelMoves`: sRGB), clipped and
  counted, onto the grid (`ai::grid::geometry`), the mask a grid pixel covering
  any hole pixel, one run, back, clamped, blended as every step. Refused:
  `mask.hole == mask.keep`, the mask named as the image, an `Ai` resampler,
  context out of range, the graph (see Models), an HDR pipeline with headroom
  (`Unsupported "ai remove on an hdr pipeline"`). `RemoveReport` (crop, grid,
  content, hole grid pixels, clips, load/run ms); `loss.synthesised` set. The
  session is built per call (LaMa: 3.0 s load, 1.4 s run on 8 CPU threads).
- **Regions** (item 35): `RetouchGeometry::needs(C)` walks the steps backwards;
  a step whose support touches what is needed runs and adds what it reads
  (support ∪ source, with the ring for a heal). The `Retouch` node's reach is
  that input rectangle; the graph plan decodes the upstream chain over it
  (through the lens's `source_rect`), the node evaluates in a `RetouchStage`
  over that window, and cuts its output to the asked rectangle. An input that
  covers more (another reader of the same node widened it) is cut to that
  rectangle first. Steps a region does not need report `ran: false`.
- **The kept picture** (with a `RenderCache`): a step reads the picture as the
  steps before it left it, so the picture after `k` steps depends only on the
  input, the space, those steps and the rectangle. A render keeps one: the one
  before the first step that changed since the node's last render, keyed by
  the input's key and those `k` steps, in the cache's budget. The next render
  starts from the longest kept one that covers what it needs; the steps in it
  report `ran: false` ("in the picture the cache kept"). It is kept only when
  every step writing inside its rectangle ran, and is checked for numbers that
  are not finite like an output. On a device it stays on the device. The first
  render keeps none, so the second dab still runs every step; after that a
  dab runs the last step and the new one. The input's key holds the input's
  rectangle: a region whose needed rectangle grows starts from the input.
  Without a cache nothing changes, and the samples never differ.
- **Lasso and ring**: `suggest_heal_source` takes "inside" by the non-zero
  rule, as the spot is filled.
- **Refused**: a key a step or a shape does not have; numbers by field (`retouch.steps`, `….shape.radius`,
  `….shape.points[i].x`, `….opacity`, …), a source outside the frame, red eye on
  grey (`Unsupported`, naming the step), a PQ/HLG `space` in an SDR pipeline
  (`retouch.space`), `Resampler::Ai`, the bitstream copies and RAW → DNG; a
  PQ/HLG source without `hdr` (`hdr`).
- **`ImageAnalysis { analysis: HealSource { shape, feather, refine, score:
  Difference | Texture } }`** — pure on its input image (a graph image of
  linear PixlRGB, whole, at the origin, SDR). On the frame as sRGB values: a
  ring outside the shape past the feather's reach + 1 (and the refine's bound);
  candidates at `k × (e + reach)`, `k` ∈ {2, 2.5, 3, 4}, 32 angles, dropped when
  they leave the frame or overlap the spot; mean squared difference over the
  ring (`Texture`: each ring's per-channel mean off), lowest wins.
- **Tested** (`tests/retouch.rs`): a clone is the source's samples exactly and
  everything past the edge bit-identical; a heal gives back a blemished ramp to
  1 code in 16 bits (a clone misses by > 0.1); a wire healed along a stroke and
  a heal at the frame edge, 1 code; red eye and pet eye to their formulas; a
  region = the full render cut with chained steps whose sources lie outside the
  context, through a lens too; 1 = 7 threads; a planted heal source found
  exactly; cancel between steps; a fill continues a periodic pattern exactly,
  reproducibly per seed. 24 MP, 8 threads: a 320 px fill +0.89 s, a 400 px heal
  +1.0 s (MEASURE cycles and time; plain SOR took 2881 sweeps).

### Framing and regions

`ConvertRequest::framing` (`src/framing.rs`) is three steps in a fixed order:
**orientation** straight after decode (the eight EXIF orientations, exact —
everything after sees the oriented frame), then the **grade**, then
**straighten and crop** before any resize. With `framing` present an EXIF
orientation tag in the output is rewritten to 1 in place
(`metadata::reset_orientation`, one SHORT) and
`FramingReport::exif_orientation_reset` says so; without `framing` the tag
travels verbatim.

The geometry is stated on `Framing`: canvas = the oriented, lens-corrected
frame; the picture is **transformed** (`transform`, a homography — Upright) and
then turned (positive degrees clockwise about `(W/2, H/2)`); crop edges are
`round(fraction × side)`; output pixel `(i, j)` samples the picture at `H⁻¹(c +
R(−θ)(q − c))` — one map, one resample — with the named kernel (`Nearest`,
`Bilinear`, `CatmullRom` = Keys a = −½, `Lanczos3`) at exact distances, per-axis
weights normalised, taps past the edge clamped, in linear light with alpha
premultiplied, widened where the map shrinks the picture (never for a rotation
alone). At 0° with no (or an identity) transform nothing is resampled: the crop
is exact on the integer and float paths alike.

**`Transform { vertical, horizontal, rotate, focal, aspect, scale, offset }`**
(on the type): a camera turned about its optical centre, `d' = R_z(rotate)
R_x(vertical) R_y(horizontal) (p − c, f)` with `f = focal × diagonal`, projected
back, then stretched `2^(±aspect/2)`, scaled and moved (offset in fractions of W
and H). `vertical > 0` spreads the top, `horizontal > 0` the right, `rotate >
0` is clockwise. Ranges ±80°, ±80°, ±45°, focal 0.05–20, aspect ±1, scale
0.1–10, offset ±1, refused by `framing.transform.<name>`. Inverted in f64 at
plan time.

**`outside: Option<Outside>`** is required exactly when the framing rotates or
transforms (identity transform or not) and refused otherwise (a crop-only
preset stays valid). A canvas point has no picture when its picture point is
more than ½ px outside or behind the transform's horizon (`w ≤ 0`); that set is
convex, so a rectangle's corners decide it. `Refuse`: the corners of `crop` (or
the canvas) must fit — `framing.crop`, or `framing.transform` past the horizon;
a rotation without a crop is refused by `framing.crop` at validate. `Crop`: the
largest rectangle inside the stated crop (or canvas), about its centre and at
its aspect, by bisection with pixel-rounded edges — `framing_crop` returns it.
`Transparent`: alpha × `clamp(½ − d, 0, 1)`, needs alpha (`pixel.channels`). A
minification past 8× (4-px grid) is refused by `framing.transform`.
The `Framing` graph node builds a `FramingPlan` when it plans an extent or a
reach: the plan holds the map, the kept rectangle and the report (`transform`,
`outside`, `outside_pixels`, `max_minification`) and `source_rect(out)` is
every tap the warp reads (from the inverse map and `warp::tap_span`). Its
`apply` is the one warp for picture and inspection plane.

`ConvertRequest::region` (a graph render's `roi`) renders a rectangle of the
output frame and no other: **there is no caller margin**. The graph plans each
node backwards by its own reach ([graph.md](graph.md#planning-order-planrs)):
a pointwise op reads its output rectangle, a spatial op grows its input by its
stated reach, a measuring op asks the whole input, and a node whose reach is
exact gives the full render cut. A mask is evaluated over what its node
reaches in frame coordinates; where a window stops short of the frame's edge a
feather or key blur averages the taps it has; at the frame's own edges
`FeatherEdge` applies (`Zero` for a key). A qualifier's `blur_radius` is
checked against the frame at plan time (`….key.blur_radius`, ≤ half the shorter
side). `Region.margin` is refused by `region.margin` (the graph finds the
context itself; graph.md). `MaskReport.bounds`/`ran_over` are frame pixels;
coverage fractions are of the evaluated window. Refused with `Resampler::Ai`,
and out of the frame (`region`).

**A region of a framed photo** (the user decided it is measured in the
framed output): with a straighten, transform or crop, `region` is a rectangle of
the kept crop's own pixels. `Framing`'s reach is `FramingPlan::source_rect(out)`;
the graph decodes and grades only the rectangle that reach asks for, and the
node warps it with the full render's sample points (`FramedRegion { source,
out }`). A region is the full framed render cut, byte for byte, for every
kernel × Crop/Transparent/Refuse, a crop alone, through a lens, a keystone and
an inspection plane (`tests/framing.rs`, `tests/transform.rs`).

`ConvertRequest::inspect` outputs a plane instead of the picture (the graph's
`inspect` output from `InspectPlane` / `GradeProbe`), framed, cut to the
region and resized like the picture; one grey channel, rounded once. Requires
`metadata: strip_all()`, `dither: None`, a sink that takes one channel
(PNG/TIFF/JPEG/JXL; WebP/AVIF refused); `pixel.channels` None or 1. The planes:

- **`LayerMask { layer }`, `GroupMask { layer, group }`** — a layer's mask or
  the `group`-th `Masked` op of a layer counted stage by stage, evaluated where
  the grade evaluates it (the layer's or group's input). **Any colour policy**
  : the plane is evaluated
  on the layer's input of the pipeline the request states, so under a `ToneMap`
  a Range mask keys the tone-mapped picture the grade sees, and an HDR
  `ToneMap`'s plane goes into any one-channel sink (it is never PQ). Test:
  `tests/hdr.rs` `a_mask_plane_under_a_tone_map_is_the_one_the_picture_applied`
  (a hard luma band: the picture moves exactly where the plane is full; the
  HDR-working plane differs; 1 thread = 4).
- **`QualifierKey { layer, qualifier }`** — the `qualifier`-th
  `Qualifier` of the layer, counted in evaluation order with a group's own ops
  in their place: `key_weight` on the op's input in its stage's space, inverted,
  blurred (`grade_run::qualifier_key`, which `apply_qualifier` applies the
  correction through), before the correction and its smoothing, never
  multiplied by a group's or the layer's mask. The group that holds the wanted
  key runs over the whole buffer instead of its crop (the same pixels: its ops
  sum exactly; every other group keeps its crop, a skipped one's qualifiers
  still counted, `grade_run::qualifiers_in`), and a group holding it that
  selects nothing, or a layer that is off or masked to nothing, is run on a
  copy for the plane alone. A region is the
  full key cut (the blur's reach is the op's stated reach). Tests:
  `tests/inspect.rs` (leading its layer it is the Range mask's plane, after a
  hue shift the shifted key, within one 8-bit code; inside a corner, empty or
  transparent group the lone qualifier's key byte for byte; region = cut,
  1 thread = 4 = 7).
- **`GamutWarning { to, intent, black_point_compensation, scale }`** — soft proofing: `clamp(ΔE00 / scale, 0, 1)` per pixel, measured on the
  working buffer the egress receives (after grade, framing, resize, output
  sharpening, overlays), with ΔE00 between the pixel's CIELAB (D50) and that
  of what `to` makes of it (`cms::gamut_distance`: out with `intent` and
  BPC, every device channel held to its range 0..1 or CMYK 0..100 %, back
  relative colorimetric, absolute when `intent` is). A grey picture is its
  neutral, alpha is ignored. `inspected` names the largest ΔE00 and the
  pixels at or past `scale`. Refused: `inspect.scale` (not positive and
  finite), `inspect.to` (PQ/HLG, not an RGB/CMYK/grey profile, an invalid
  ICC; `cms::proof_target`, also called by validation), `inspect` on an HDR
  render (`hdr`, `Expand`, `Master`, an HDR `ToneMap`/`Assign`) — all before
  a byte is read, except **an HDR source under `Preserve`**, which is only
  known after the source node decodes it (still by `inspect`). Tests:
  `tests/inspect.rs` (P3 green ≥ 1 ΔE00 outside sRGB and 0 against P3, a grey
  0; region = cut; 1 thread = 4; an sRGB ICC = the built-in within a code; a
  grey ICC holds the grey, none of the green; every intent × BPC on sRGB, the
  colorimetric ones bring the grey back). **Untested:** a CMYK profile (the
  0..100 % branch) and a perceptual table that moves in-gamut colours (a
  matrix-shaper has none: every intent is its matrix) — no fixture holds
  either.
- **`Beside { mask: MaskProbe, depth }`** — the picture under a
  normal render's rules (colour, metadata, dither, channels, sink, the output
  checks), byte for byte the render with `inspect: None`, and the plane
  output as `RenderReport::outputs`'s `beside` entry (`PlaneImage` →
  the render's framing and resize; the plane is F32 only, refused by
  `inspect.depth`; graph.md). The grade runs to the end with the probe beside
  it (the plane is the `GradeProbe` plane); the plane is framed and resized
  to the picture's size with the request's kernel, clamped and rounded once
  into `depth`. Refused by `inspect.mask` (no grade; a layer without a mask)
  and `inspect.mask.layer`/`.group`/`.qualifier`, by `inspect.mask` on the GPU
  (it runs no masks), and with `Resampler::Ai`. Tests: `tests/inspect.rs` (seven probes,
  among them a disabled layer's: picture = the plain render, plane = the
  inspection's, byte for byte; a cropped group of a sharpen and local
  contrast holding the key, the 16-bit picture byte for byte; region, crop
  and three resizes — linear and after the egress, Lanczos3, bilinear,
  Catmull-Rom — as the inspection's; under `Master` through a region, and
  with an SDR look, the plane is the picture's size and the full plane cut;
  F32 rounds nothing; 1 thread = 4).
- **`Headroom`** is the HDR plane (see Colour); **`GradeInput`** the GPU
  frame (`pixel.channels` is honoured: `Some(4)`
  adds an opaque alpha, `Some(3)` drops one, either expands grey;
  `tests/grade_input.rs`).

Refusals common to the mask planes: `inspect` (no grade; a layer without a
mask; the GPU), `inspect.layer`, `inspect.group` and `inspect.qualifier` past
the layer's count (checked before a pixel moves; the run keeps a backstop).

**The eyedropper.** `white_balance_from_pixel(rgb, space)`
(`src/color/white_balance.rs`, `white_balance_from_pixel`) is pure and
advisory: the `WhiteBalance` under which one colour the caller calls neutral
becomes `R = G = B`. `rgb` is stated in a `GradeSpace` (encoded values of a
preview's space; linear PixlRGB for `LinearWorking` — the `Linear` measurement
domain's `channel_mean`, so grey-world is this call on the means; a PQ/HLG signal; a
log space's code values, taken back to light by its way out — the
`WhiteBalance` op itself is refused in a log stage, the eyedropper is not). The
op adapts its white to `W₀ = white_xyz(6504, 0)` by Bradford and the working
white is D65 (~1e-4 off), so the white asked for is `ρ(W₀) ⊙ ρ(p) ⊘ ρ(D65)` in
cone space (`grade_run::BRADFORD`), named by `temperature_tint`. Refused:
`rgb.*` non-finite, `rgb` black or neutral under no white the op can name (±0.1
Δuv), `space` grey; a cast whose undoing lies past 25 000 K is refused by name
rather than clamped. Tests: a pixel lit by a white comes back as that white in
every space (within 2e-3·T); the op under the result makes the pixel neutral to
1e-4; grey world balances back within 1e-3 (the white-balance tests).

`probe` fills `SourceInfo::as_shot_white` for a RAW: neutral = 1 / the camera's
multipliers (LibRaw's `cam_mul`, a DNG's AsShotNeutral), XYZ = inverse(the
camera's matrix at the white's own temperature) · neutral — `raw_scene::as_shot`,
the white `RawMode::Scene` develops with: matrices weighted in inverse
temperature (the DNG SDK's way), iterated until the temperature settles to 0.01
K — then CIE xy, then `grade_run::temperature_tint` (the numeric inverse of the
`WhiteBalance` op's `white_xyz`). `None` for no recorded WB, no usable
three-colour matrix (missing, 4×3, singular), or a white outside 1667–25000 K /
±0.1 Δuv. `raw_test.CR2`: 5739 K, tint −0.0013. Stating it back as
`RawWhiteBalance::Stated` develops as `AsShot` does (multipliers within 1e-3).
Beside it `SourceInfo::camera_profile` is the colour that white was found
through ([The camera's colour](raw.md#the-cameras-colour-srcrawprofilers)).
