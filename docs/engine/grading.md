# Colour grading, masks, overlays, output sharpening, additive colour, edges

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Colour grading

In the graph a grade lowers to `GradeOps` nodes (one per stage, layers through `LayerMix` with blend, opacity and mask: colour only, alpha passes through); `grade_run`'s `GradeReport` and `MaskReport` remain internal executor reports, and the `GradeOps` node currently does not copy them into `NodeReport.detail`. `ConvertRequest::grade` is a caller-supplied look: an ordered list of
**layers**, each with a mask, an opacity and a blend, and each an ordered list
of **stages** that are themselves ordered lists of **operations** run in a
colour space the caller names. It is orthogonal to `ColourPolicy` — the policy
decides the output's *description*, the grade moves the *pixels* — so
`Preserve` + grade keeps the source's tag and changes the samples under it,
`ConvertTo` + grade runs source → linear → grade → target, and `Assign` + grade
reads and writes through the assigned space (the caller's statement about what
the pixels are). A look with no masking is one layer over the whole frame; the
host owns layer management, PIXL only combines them.

```rust
Grade { layers: vec![
  GradeLayer { name: "base".into(), enabled: true, opacity: 1.0,
               mask: None, blend: Blend::NORMAL, stages: vec![
    GradeStage { space: GradeSpace::LinearWorking, ops: vec![           // physics
        GradeOp::WhiteBalance(WhiteBalance { temperature_kelvin: 5600.0, tint: 0.002 }),
        GradeOp::Primary(Primary { exposure: 0.3, ..Primary::IDENTITY }),
    ]},
    GradeStage { space: GradeSpace::Encoded { space: ColourSpaceRef::Srgb,   // the look
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false }, ops: vec![
        GradeOp::Tone(Tone { highlights: -0.4, shadows: 0.3, whites: 0.0, blacks: -0.1 }),
        GradeOp::Curves(Curves { master: Some(curve), ..all None }),
        GradeOp::HslBands(HslBands { blue: BandAdjust { hue: 0.0, saturation: 0.3, luminance: -0.1 }, .. }),
        GradeOp::Vibrance(Vibrance { amount: 0.4, skin_protection: 0.8 }),
        GradeOp::Qualifier { key: HslKey { hue: Some(KeyBand { centre: 220.0, width: 60.0, softness: 20.0 }),
                                           saturation: None, luma: None, blur_radius: 3, invert: false },
                             correction: Primary { saturation: 1.3, ..Primary::IDENTITY } },
        GradeOp::Cdl(Cdl { slope, offset, power, saturation }),
        GradeOp::Lut { lut: LutRef::Path("film.cube".into()), amount: 0.8,
                       out_of_domain: OutOfDomain::Clamp },
        GradeOp::Denoise(Denoise { luminance: 0.6, luminance_detail: 0.5, colour: 0.8, colour_detail: 0.5, reach: 0.03 }),
        GradeOp::Masked { mask: Mask { .. }, opacity: 1.0,               // a local adjustment
                          ops: vec![GradeOp::Primary(..)] },
    ]},
  ]},
  GradeLayer { name: "sky".into(), enabled: true, opacity: 0.8,
               mask: Some(Mask { components: vec![
                   MaskComponent { shape: MaskShape::Polygon(sky), mode: MaskMode::Add,
                                   opacity: 1.0, invert: false,
                                   feather: Feather { radius: 0.01, edge: FeatherEdge::Zero } },
                   MaskComponent { shape: MaskShape::Polygon(steeple), mode: MaskMode::Subtract, .. },
               ], invert: false, space: None }),
               blend: Blend { mode: BlendMode::Multiply,
                              space: GradeSpace::Encoded { space: ColourSpaceRef::Srgb, .. } },
               stages: vec![ .. ] },
]}
```

**Layers.** Sequential: layer *n* runs on what *n − 1* produced, so two layers
that each add a stop add two stops. The composite is written out on
`GradeLayer` and is the whole of it:

```text
b = stages(in);  c = blend.mode(in, b) in blend.space;  w = opacity × mask
out = in  if w == 0     (bit-identical)
    = c   if w == 1     (the layer exactly, with no lerp to round it)
    = in + w × (c − in)
```

`enabled: false` and `opacity: 0.0` do not run the stages and leave the pixels
bit-identical, but the layer is still *planned* — an unreadable `.cube` inside a
disabled layer is still an `Io` error, so toggling it never changes whether a
request is valid. Both appear in `GradeReport::layers` with `applied: false`, as
does a layer whose mask selected nothing.

**Blend modes** are the full Photoshop set (27, `grade::BLEND_MODES`; formulas
and menu order adapted from PhotoCraft's `crates/color/src/blend.rs`, per the
public W3C/PDF definitions with Photoshop's variants), per channel — except
the six whole-colour modes (`Hue`, `Saturation`, `Color`, `Luminosity`,
`DarkerColor`, `LighterColor`), which blend a triple and are refused on a
one-channel image — on the values in `blend.space` (`Multiply` on
scene-linear light is not `Multiply` on sRGB code values; an `Encoded { Srgb }`
blend matches a compositing application). `Add` is Linear Dodge under its
earlier name. `Dissolve` selects the source per pixel by an index hash below
the pixel's weight (region-stable; in a grade layer, a `Composite`, a
`LayerMix` and an `Adjustment` alike, the index the pixel's place in the
frame). Any-range: `Normal`, `Dissolve`, `Darken`,
`Multiply`, `LinearBurn`, `DarkerColor`, `Lighten`, `Add`, `LighterColor`,
`Difference`, `Subtract`, `Divide`. Display-range (`0..=1`): `Screen`,
`ColorBurn`, `ColorDodge`, `Overlay`, `SoftLight`, `HardLight`, `VividLight`,
`LinearLight`, `PinLight`, `HardMix`, `Exclusion` and the four
hue/saturation/colour/luminosity modes; where values can
leave it is stated, not clamped quietly:
- **refused** by name where values exceed 1 by design: the linear spaces
  (`LinearWorking`, `Encoded { LinearSrgb }`, at `validate`);
- **on the effects' tone scale** in an SDR `Encoded` space of an HDR
  pipeline with headroom (`HdrScale::has_headroom`: the master,
  Preserve/Assign + `hdr`, `Expand`; `grade_run::plan_blend`): each channel's
  linear light as `PQ⁻¹(v × white) / PQ⁻¹(effects peak)`, the formula, and
  back, inputs clamped and counted (a caller's ICC profile names no primaries
  and is refused there);
- **allowed** in `Rec2100Pq`/`Hlg` (signal `0..=1`);
- **clamped and counted** in `clamped_samples` in an SDR `Encoded` space of an
  SDR pipeline (only where `w > 0`, an integer sum per run; ulp-level
  round-trip excursions count too).
`Blend::NORMAL` costs no transform at all.

**Spaces.** `LinearWorking` is PIXL's scene-linear PixlRGB (no transform; the
place for exposure and white balance; values may exceed 1.0). `Encoded {
space, intent, black_point_compensation }` is any `ColourSpaceRef`, entered and
left with float moves built once at plan time (`cms::SpaceMove`): analytic for
the seven built-in RGB spaces (`Srgb`, `LinearSrgb`, `DisplayP3`, `AdobeRgb`,
`Rec2020`, `PixlRgb`, `LinearPixlRgb` — Little CMS's float matrix-shaper
pipeline in Rust, bit-identical, item 21), a Little CMS transform for a
caller's ICC profile. It is where `.cube` LUTs, curves and the Lightroom-style
panels belong. Nothing is clipped on the way in (pure-gamma spaces send a
negative to 0; sRGB and P3 carry one through their linear toe); the output
clips. An `Encoded` stage in `Rec2100Pq`/`Rec2100Hlg` is entered by the
transfer function (working × white → nits → signal) and needs an HDR pipeline's
white (a PQ/HLG source with `hdr`, a `ToneMap`, an `Expand`); in an SDR
conversion it is refused by name. It is where an HDR `.cube` LUT or *the* PQ
tone curve belongs (`0..=1` = 0–10 000 cd/m²).

**Curves above 1.** A tonal curve (`master`, RGB, `luma_vs_saturation`) may
place points above `x = 1` where the stage's values exceed 1 by design (a
linear stage, or an SDR `Encoded` stage of a headroom pipeline), checked in
`plan_op` and refused by point elsewhere (`….master.points[i].x`); hue curves
stay in `0..=1`; no `x` is negative. The spline is flat past its last point, so
a curve ending at `x = 1` clips a linear stage's highlights (documented on
`Curves`). Stages move between spaces without touching an integer, so pixels
are quantised **once**, at the output depth.

### One walk for a run of pointwise ops (`grade_run::walk`)

Consecutive ops that read only the pixel they write (LUTs, Primary, Tone
without a base, white balance, vibrance, the primaries and curves, HSL bands,
CDL, density, levels, threshold, posterize, gradient map, selective colour,
add colour, fill, log wheels, channel mixer) run as one walk on the processor:
each thread takes 256 KB of samples, which its second-level cache holds,
through every op and that op's sanity check before it touches the next 256 KB.
The samples, clamp counts and report lines are the ops' one at a time. A
refusal names the earliest op in the chain that made a bad sample, with its
first such sample and their count over the whole buffer, whichever chunk found
it. Cancel is looked at between chunks. A qualifier, a masked group, a
smoothed op and every op that reads past its pixel ends the run.

### Log spaces and log wheels

**A log stage** is `Encoded { space: AcesCct |
DavinciIntermediate | PixlLog, .. }`, entered from the working space and left
for it by the published formulas in `src/color/log.rs` (no profile;
`intent` and `black_point_compensation` change nothing):

| space | primaries, white | curve | 18% grey | white |
|---|---|---|---|---|
| `AcesCct` | AP1, the ACES white (Bradford from D65) | ACEScct, S-2016-001 (linear toe ≤ 0.0078125; out stops at 65504) | 0.4135884 | 0.5547945 |
| `DavinciIntermediate` | DaVinci Wide Gamut, D65 | DaVinci Intermediate (linear toe ≤ 0.00262409) | 0.336043 | 0.513837 |
| `PixlLog` | PixlRGB (no matrix) | `sign(x)·ln(1 + 64·abs(x))/ln(513)`, the models' log, unclamped | 0.405 | 0.669 |
| `Camera(..)` | the camera's, D65 | Apple Log, S-Log3, V-Log, LogC3, LogC4, Canon Log 3 ([colour.md](colour.md#the-camera-logs-srccolorcamera_logrs)) | by curve | by curve |

Per pixel: one matrix in `f64`, the curve in `f64`, one rounding to `f32`
(and the reverse out). A neutral stays neutral. A log space holds either
channel count (`ColourSpaceRef::holds_channels`): on a single-channel image
(`pixel.channels: 1`) the one linear value goes through the curve alone, so
a grey picture takes a log stage, a log blend space and a log mask key; its
luma is the one channel. The stage's luma weights
are the space's own `Y` row at its white (AP1 0.2722/0.6741/0.0537). A log
space is neither linear nor display-referred
(`GradeSpace::is_display_referred` is false, `is_log` true): curve points
may sit above 1; `WhiteBalance` is refused (no linear light), and so are a
parametric curve, a paint-overlay vignette and the display-range blend
modes (`Screen`, `Overlay`, `HardLight`, `SoftLight`; `Unsupported` with
the operation "display-referred operation in a log space" or "blend mode
in a log space", the detail "a log encoding, whose white is not 1.0"). `Primary.contrast_pivot` is then a
log pivot (0.4135884 is ACEScct's grey). A mask may key in a log space, a
blend may run in one (the modes defined at any range), and `AddColour`/`Fill`
may state their colour in one. The eyedropper
(`white_balance_from_pixel`) takes a pixel stated in a log space and
returns the working-space `WhiteBalance` that neutralises it (the pixel is
taken back to linear light by the way out; the op itself then runs in a
linear stage). No file is written in a log space: `colour.to`
and `sdr.to` refuse one by field. A GPU placement runs a log stage on the
device, held to the GPU parity bars (`TOLERANCES`, `src/gpu/spec.rs`). A log
stage of identity ops is a round trip
within a few `f32` steps, not the identity: the moves run, as in any
`Encoded` stage.

**`LogWheels`** (E74; `effects::log_wheels`) — shadow, midtone, highlight
and offset RGB, `low_range`, `high_range`, `transition`, `smoothing`. With
`y` the stage's luma over its own values (unclamped, no tone scale in any
pipeline), `w_s = 1 − S(low − t, low + t, y)`, `w_h = S(high − t, high + t,
y)` (smoothstep; a step at `t = 0`), and per channel

```text
Δ = offset + midtone + w_s (shadow − midtone) + w_h (highlight − midtone)
v = v + Δ          (a zero Δ is skipped, so −0.0 stays)
```

which is `offset + w_s shadow + w_m midtone + w_h highlight` with `w_m = 1 −
w_s − w_h`, written so that **equal wheels are an offset bit for bit**
(a stated partition of
unity, matched to Resolve by eye — Resolve's maths is unpublished). The
weights sum to 1, so no tone moves twice or is missed (the three-qualifier
workaround's flaw). Refused by field: a non-finite value, `transition < 0`,
`low + t > high − t` (named `….high_range`), a non-neutral wheel on one
channel; refused by the stage's `space` in linear light (`LinearWorking`,
`Encoded { LinearSrgb | LinearPixlRgb | LinearDisplayP3 }`; operation "log
wheels in linear light"); accepted in every other `Encoded` stage, meant for
a log one. Every field at zero is the identity, bit-identical. Pointwise and
position-free (reach 0): a region is the full render cut at any thread
count. `smoothing` as `ColourGrade`'s (luminance and chroma), taken over the
stage's encoded values: in a log stage its "gain in stops" is `log2` of
the ratio of encoded lumas and its guide `log2(max(Y, 2^−12))` of the
encoded luma, so the constants act on log code values, not on light
(strength 0 is the op's own bytes; any strength is the same at every
thread count). Tests:
`effects::tests` (identity, equal wheels = offset, the shadow wheel's
reach, the partition, the step, threads), `grade_run::log_space_tests`,
`tests/log_space.rs`.

**Operations** and their exact maths are on the types in `src/color/grade.rs`;
`src/color/grade_run.rs` is the code, `src/color/lut.rs` the parser,
`src/color/denoise.rs` the wavelet, `src/color/detail.rs` and
`src/color/effects.rs` the detail and effects ops. In brief:
- `Primary`: exposure → lift/gain → gamma → contrast about a pivot →
  saturation → hue, in that order. Below 0 the gamma curve is
  the identity (a negative sample passes through, continuous at
  0); the hue shift rotates the pixel's in-gamut colour and adds the part
  below 0 back unrotated (a rotation has no gain), so a hue change does not
  rotate the out-of-gamut part. Neither floors or counts anything. `Tone`: four smoothstep bands on the
  stage's luma. `WhiteBalance`: Bradford from the named illuminant (daylight
  locus from 4000 K, Kim et al.'s Planckian below; each published piece is
  shifted to meet its neighbour at 2222 K, 4000 K and 7000 K, so the slider
  has no step, proofs/pixlrgb `Joins.lean`) to D65, so 6504 K
  / tint 0 is exactly the identity; refused outside a linear-light stage.
  `GainBalance`: the same temperature and tint as one gain
  per channel on the stage's values as they stand — a grading panel's
  Temp/Tint, which sits with the primaries after the display transform.
  `g_c = D_c / W_c`, `W` the stated white and `D` 6504 K / tint 0 (the
  `WhiteBalance` locus, both at `Y = 1`) in the stage's linear RGB from its
  primaries; `hold_luminance` divides by `L · g` (`L` the primaries'
  luminance row) so a grey keeps its luma. Any stage whose primaries PIXL
  knows (refused on a caller's ICC profile and on one channel; a white
  outside the stage's primaries, e.g. 1667 K in sRGB, refused at plan by
  `….temperature_kelvin` or `….tint`); in an
  encoded stage the gain multiplies the encoded value, so the stated
  white comes out near neutral, not exactly. The bytes are a gain-only
  `Primary`'s with the reported gains (`grade_run.rs::
  a_gain_balance_neutralises_its_white_with_one_gain_per_channel`); the
  report line prints the gains. The host maps its slider units to Kelvin
  and Δuv; the engine owns the Kelvin → gain maths.
  `Vibrance`: saturation weighted toward the least saturated, a hue bump
  protecting skin; decided on the pixel's in-gamut colour, applied to the
  signed sample about its own luma (a channel below 0 passes
  through, scaled like the others, never floored). `Curves`: monotone cubic (Fritsch–Carlson);
  `refine_saturation` mixes in a luminance-ratio result `f(0) + v × (f(y) −
  f(0)) / y` (`None` or 1 is the plain curve bit for bit). The hue curves decide the hue on the in-gamut colour; `hue_vs_saturation`
  scales the signed sample about its own luma, `hue_vs_hue` rotates the
  in-gamut part as Primary's hue shift does. Also `saturation_vs_saturation` ( `x` the HSV saturation, `0..=1`, `y` a
  multiplier scaled about luma) and `hue_vs_luma` (periodic, `y` in
  stops, every channel `× 2^(y × smoothstep(0, 0.25, s))`, so a neutral is
  untouched and in a linear stage hue and saturation are kept — classic
  HslBands' luminance rule). The four read one key, the in-gamut HSV hue
  and saturation after the tonal curves, and run hue→sat, sat→sat,
  hue→hue, hue→luma (hue→luma follows the hue the pixel had). Flat at
  their identities (0 stops, ×1) they are dropped at plan time. A `y` so
  large that `2^y` overflows is left to the float check (`Invariant`).
  `LumaPrimary`: one lift/gamma/gain (`Primary`'s steps 2
  and 3) applied as `refine_saturation`'s luminance move, `v = m_lr + (1 −
  mix) × (m_pc − m_lr)` — `mix` 1 moves luminance alone (a grading panel's
  Y ring), 0 is per channel, bit for bit the `Primary` with that value on
  each channel; luma held at 1e-6 and counted; one channel runs per
  channel. Place it beside the `Primary` it goes with. `HslBands`:
  Lightroom's eight bands, periodic piecewise-linear in hue, weighted by
  saturation, in HSV on the pixel's in-gamut colour. **The part below 0, which HSV cannot hold, is added back scaled by the band's
  luminance gain — a hue or saturation change acts on the in-gamut part and
  does not rotate the out-of-gamut part.** `Cdl`: the ASC formula, Rec.709 luma by specification.
  `Qualifier`: hue/saturation/luma bands with a smoothstep ramp, the mask
  box-blurred three times, a `Primary` through it. `Lut`: a `.cube`, 3D
  tetrahedral or 1D, with a named `out_of_domain`. `Denoise`: luminance and two
  chroma differences, each through a B3-spline à trous wavelet of `K` levels,
  `K` the fewest whose blurs reach `reach × min(w, h)` (`2 × (2^K − 1)` px,
  1 to 10), so a preview and its export denoise the same structures. Noise
  is *measured, separably*: `σ_k(x) = A(x) × r_k`. The **shape** `r_k` is
  each band's σ over the finest band's on the frame's flattest 32 px tiles
  (the 10 %, at least 16, by median `|d_0|`), never rising across bands (a
  coarse band reading higher is shading; one 24 MP RAW's coarsest read 4× its
  neighbour) — so demosaic-correlated noise is read where it lies. The
  **amplitude** `A` is the finest band's σ per brightness bin: up to 8 bins
  of equal tile count by the plane's *key* (the luminance for `L`, a chroma
  plane's own channel, a single channel itself), each read on its own
  flattest 10 % (at least 8), held to 1.5 × its neighbours' (texture in a
  bin's flattest tiles), interpolated per pixel at the key's 17 × 17 box
  mean — so shot noise is read where the signal puts it (a bright red sofa
  is no longer thresholded at the dark tiles' σ). Coarse bands are never
  read per bin: a textured bin's coarse bands read its texture (the 8-bit
  tree bins in `tests/grading.rs`). Every band is shrunk by the
  non-negative garrote at `(3 − 2.5 × detail) × A(x) × r_k`, blended by
  strength. **Near white, a clamped or compressed highlight reads less
  noise and is denoised less — by measurement, not a fault** (a 24 MP RAW's top two bins read half the mid-tones'). The line prints `K`, the reach in
  pixels, each plane's shape and bins, and every held value as `(read r)`.
  `tests/denoise_export.rs` holds a preview and its export to the
  same noise, and the bright sofa's 1:1 drop to the dark tee's.
- `Sharpen`: unsharp mask on luminance, Gaussian σ = `radius` *pixels*,
  `⌈3σ⌉` taps a side, halo limiter `h / √(1 + (h/T)²)` with `T = 0.02 ×
  50^detail`, gated by `smoothstep(0.5t, 1.5t, |∇G₁(L)|)`, `t = 0.05 ×
  masking`. `LocalContrast`: a self-guided filter base (box radius
  `round(radius × shorter side)`, ε = 0.01), `amount × w_mid × detail` with
  `w_mid = 1 − midtones × (1 − 4l(1 − l))`. `Dehaze` (v2): He/Sun/Tang's dark
  channel; `A` the mean colour of the 0.1% largest dark-channel pixels (exact
  selection, pixel order), transmission `1 − 0.95 × min-patch min_c(I)/Y_A`
  (against `A`'s luminance: a neutral light) refined by the fast guided
  filter on `L` (radius 4r, ε = 1e-2: smooth across small subjects, `s = r`),
  floored at 0.1; each channel recovered about its own box mean `M` over 4r,
  `(I − M)/t + M`, held in `[min(0, I), max(1, I)]` by an exponential toe and
  shoulder 0.04 wide (`detail::dehaze_hold`); a negative amount lays a
  uniform veil `t' = 1 − 0.5|amount|` of `A`'s colour. **v2 restores local
  contrast and keeps each region's level; a uniform veil over the whole
  frame is not subtracted** (on purpose, 2026-10-07).
  v1 (about `A`
  itself, ε 1e-4) turned a pink sea green, darkened it ×3 and
  inverted small dark subjects (D0–D3);
  `tests/smoothing.rs::dehaze_v2_keeps_a_hazy_sea` (every run) and
  `dehaze_v2_keeps_the_owners_sea` (by hand).
- `Vignette`: `× 2^(2 × amount × f)`, `f` a smoothstep on a superellipse
  distance fitted to a caller-placed rotated rectangle. Three styles
  (`VignetteStyle`): `Exposure { highlights }` is Highlight Priority, the
  gain with `highlights` reducing a darkening on bright pixels;
  `ColourPriority` is the gain unprotected, a darkening
  `Exposure { highlights: 0 }`'s bits, a lightening held per pixel at
  `m = min(2^e, max(1, 1/max_c v_c))` so every channel scales alike and none
  is pushed through white (a colour already at or past white is not
  lightened; the report counts the pixels held); a lightening is refused by
  `style` in a pipeline with headroom, where white is not where values stop
  (`colour_priority_keeps_hue_and_stops_a_lightening_at_white`). `PaintOverlay` mixes toward black or
  white `v + |amount| × f × (t − v)`, refused where values exceed 1 (a linear
  stage at `validate`, a headroom SDR stage at plan). `Grain`: quintic value
  noise on a lattice of `size × shorter side` pixels over the *frame*,
  SplitMix64 of `(seed, lattice point)`, a second octave 2.5× coarser by
  `roughness`, `amount × 0.1 × n × w(l)` on luminance, `w` the stated
  `response` (E43; `Midtones` = `4l(1 − l)`), plus an optional
  colour grain (below). `ColourGrade`:
  `l^(2^−balance)` split at 1/3 and 2/3 with crossovers `0.05 + 0.28 ×
  blending`; each wheel adds `0.2 × saturation` × its hue's zero-luminance tint
  plus `0.2 × luminance`, so tints never move luminance. `ChannelMixer`: a 3 ×
  3 per pixel. `ParametricCurve`: four region sliders over three splits into a
  monotone master curve, identity outside `0..=1`, refused in a linear
  stage. Its `reach` is required: `HalfGap` moves a point by
  `a × ½ min(gap)`, never crossing;
  `Range(r)`, `r` in `(0, 0.5]`, moves it by `a × r`, held into `[previous
  point, 1]` so the curve stays monotone and pinned (0.25 is a 17-point
  slider curve's reach; at the default splits `Range(0.0625)` is
  `HalfGap` for shadows and highlights, `Range(0.125)` for darks and
  lights). Lightroom's Point Color
  is a `Qualifier`, its Calibration a `ChannelMixer` plus a `ColourGrade`
  shadows wheel — no new op.
- Every identity value leaves a sample bit-identical (item 15). Anything the
  maths cannot take (a negative before an HSV round trip or a CDL power, a LUT
  input outside its domain) is clamped and **counted** in
  `GradeReport::clamped_samples`; `qualifier_coverage` says what each key
  selected.

**`GradeOp::PerceptualHsl(HslBands)`** (`src/color/perceptual.rs`,
the maths on `PerceptualHsl`: "30% increase in green
might not work exactly as 30 percent in red"). Beside `HslBands`, which
stays bit for bit for saved presets, the same eight bands in ICtCp, the hue
rule of the display tone map and the gamut compression (Oklch was offered
and not chosen). The stage's values go to linear light (its own way back),
to ICtCp at white = 203 cd/m² in every stage, and back:
- hue `h = atan2(Cp, Ct)`, eight periodic piecewise-linear bands;
  weighted by chroma, a smoothstep to full at `CHROMA_FULL` (0.0574), so
  neutrals are untouched;
- `h += hue`, `C ×= 1 + saturation × scale` (a negative slider unscaled, so
  −1 is grey in every band), `I` as linear light `× 2^(luminance ×
  scale)`; a pixel the bands leave keeps its bits;
- any stage, SDR or HDR (ICtCp holds headroom); refused on grey.
- **Final** (2026-10-04, from the review page
  by eye): the centres (Lightroom's named hues
  at HSV s 0.75 v 0.85 in sRGB, in ICtCp: red 102.7°, orange 143.8°,
  yellow 171.1°, green 191.0°, aqua 265.9°, blue 335.0°, purple 4.2°,
  magenta 38.2°) and the per-band scales (`SATURATION_SCALE`,
  `LUMINANCE_SCALE`: the same ΔE2000 for `+0.3` in every band, 27 reference
  colours a band).
- Measured, ΔE2000 of a +30 saturation step, red … magenta: `HslBands` in
  sRGB 2.26–7.88 (3.5× spread), in linear PixlRGB 5.13–32.2 (6.3×), ICtCp
  unscaled 3.88–6.87 (1.8×), calibrated 4.19 in every band. Presets carry
  it as a new variant; the CLI through `--grade`.

### Looks: halation, bloom, film grain, density

Playroom's look catalog waited on four things its sliders cannot make. The
maths is on each type (`grade.rs`) and in the file named; all four are CPU
only (the GPU executor refuses any op it has no kernel for, by the op's
field path, `grade.layers[L].stages[S].ops[O]`;
`gpu::tests::the_looks_are_refused_on_the_gpu_by_the_ops_field`).

**`GradeOp::Halation`** (E41) and **`GradeOp::Bloom`** (E42), one kernel
(`src/color/glow.rs`): three exact box means of radius `r` (`detail::box_means`,
fixed point, the three in one walk), `r = max(1, round(√(σ² + ¼) − ½))` for `σ = radius × the
frame's shorter side` — the `r` whose `√(r(r + 1))` is nearest `σ`.
- Halation: `e = smoothstep(threshold, threshold + softness, l) × max(L, 0)`
  (one plane), `v_c += amount × c_c × B³(e)`, `c` the caller's colour moved
  into the stage's space as `AddColour`'s is.
- Bloom: `s_c = k × v_c`, `k = 1` for `BloomSource::All` and the same knee for
  `Highlights { threshold, softness }`; `All` mixes `v_c = (1 − amount) v_c +
  amount × c_c × B³(s_c)` (a flat field under a white `c` keeps its level),
  `Highlights` adds `v_c += amount × c_c × B³(s_c)`. A channel at a time,
  after a knee plane read from the input: three planes at most.
- **Linear or encoded**: in a linear stage the glow
  is light (`e` is linear luminance, a highlight 4× white glows 4×); in an
  encoded stage the same arithmetic runs on encoded values, an editor's
  blurred-copy Add/mix. Nothing is clamped either way. `l` is the effects'
  tone (clamped luminance in SDR, PQ's scale with headroom).
- **Reach `3r`**, counted by `PlannedOp::reach` and the `GradeOps` node's
  reach: a region whose upstream context covers that reach is the full render
  cut (the graph plans the context by each node's reach;
  [graph.md](graph.md#planning-order-planrs)); a masked group pads its crop
  by it. `amount` 0 returns before it allocates; a sample whose addend is 0
  keeps its bits.
- Tests: `glow::tests` (a dot's halo sums to its excitation in its colour, a
  flat field keeps its level, a step spreads monotone and stops at the
  reach, threads, a sub-window with its reach is the frame cut),
  `tests/looks.rs` (both stages through `convert`, identities, threads).

**`Grain`** (both fields required). `response:
GrainResponse` is `Midtones` (`4l(1 − l)`) or `Curve(Curve)` (`x`
the tone in `0..=1`, `y` the weight in `0..=2`, a monotone cubic flat past
the ends). `chroma: ChromaGrain { amount 0..=1, size 1..=4 }` adds two more
noises (each built as the luminance one, from its own two streams of the
seed, on cells `size ×` the luminance cell) along `a = unit((1,0,0) − luma_r
(1,1,1))` and `b`, the unit part of `(0,0,1) − luma_b (1,1,1)` orthogonal to
`a`: both in the plane `Σ luma_i v_i = 0`, so the colour grain adds no
luminance. `v_c += chroma.amount × 0.1 × w × (n_a a_c + n_b b_c)`. A colour
grain is refused on one channel (`….chroma.amount`). `Midtones` with
`chroma.amount` 0 is the colourless grain's arithmetic, so its bytes
(`effects::tests::the_midtone_grain_without_colour_is_0_20s_to_the_bit`,
against the old loop transcribed). Playroom's premise "one strength
everywhere" was wrong: the grain was always midtone-weighted.

**`GradeOp::Density`** (`perceptual::PlannedDensity`): in ICtCp as
PerceptualHsl, `I` moved as linear light by `2^(−amount × d(h) × min(C /
0.25, 1))`, `d(h)` the eight `DensityBands` blended between PerceptualHsl's
centres; `Ct, Cp` kept, so a colour reads denser, not greyer. One stop at
`amount` 1 for an sRGB primary's chroma (`DENSITY_CHROMA` 0.25; aqua's
primary reaches only 0.08), half a stop at half of it. The scale is
absolute, the same at every hue, so a saturated aqua takes about a third of
the stated stops; to darken every hue alike a host lowers the other bands
(a band weight is at most 1). Above white `I` moves the same way: the PQ
closed forms carry no clamp at their top, so past 10 000 cd/m² they are the
curve's analytic continuation, still increasing and each other's inverse,
and a highlight at 100× white loses the stated stops
(`perceptual::tests::density_holds_its_stops_above_white_and_past_pqs_top`).
A chroma below `1e-4`
(`DENSITY_NEUTRAL`: a grey to rounding) keeps its bits; a pixel outside
Rec.2020's LMS cone is left and counted. Any stage; refused on grey. The
hue swap beyond ±30° needed nothing: `BandAdjust.hue` takes ±180° and
`Curves.hue_vs_hue` any offset; Playroom's limit was its own slider
scaling (`tests/looks.rs::a_hue_swap_beyond_thirty_degrees_is_already_there`:
red to green by its band, blue to yellow by a 180° turn of the blue and aqua
bands, red to green in ICtCp hue by PerceptualHsl, and every hue turned 150°
by a flat `hue_vs_hue`).

### Photoshop's tonal and blur ops (the eight)

Eight ops from Photoshop's Image > Adjustments and Filter menus, the maths
on each type (`grade.rs`), the spatial three in `src/color/detail.rs`. All
eight are CPU-only: the GPU executor refuses each non-identity one by its
op field (`grade.layers[L].stages[S].ops[O]`), as it refuses the looks
above; an identity among them (`Levels` at 0/1/1, `SelectiveColour` with
every delta 0, `MotionBlur` at distance 0) dispatches nothing
(`gpu::tests::the_photoshop_ops_are_refused_on_the_gpu_by_the_ops_field`).

- `Levels { black, white, gamma }`: per channel,
  `t = clamp((v − black)/(white − black), 0, 1)`, `out = t^(1/γ)` —
  Photoshop's gamma divides into the exponent. A sample outside
  `[black, white]` clamps and counts. `black < white` (refused by `white`),
  `gamma > 0`, all finite. Display-referred: refused in a linear or log
  stage (`validate_op`, as a parametric curve is). At 0/1/1 the identity,
  bit-identical even above 1.
- `Threshold { level }`: `out = 1` where the stage's luma (unclamped, as
  the Qualifier reads it) is `≥ level`, else `0`, every channel alike; a
  pixel at exactly the level is white. `level` in `0..=1`. Display-only.
- `Posterize { levels }`: per channel
  `k = min(levels − 1, floor(clamp(v, 0, 1) × levels))`,
  `out = k/(levels − 1)` — so 2 levels map 0.49 → 0 and 0.51 → 1, and 1.0
  to 1. A sample outside `0..=1` clamps and counts; `levels < 2` refused by
  `levels`. Display-only. (`grade_run` tests hold it through an `Srgb`
  encoded stage.)
- `GradientMap { stops }`: the stage's luma, clamped to `0..=1` (counted),
  through a piecewise-linear colour gradient in the stage's own values.
  At least two `GradientStop { position, colour }`s, first at 0, last at
  1, positions strictly increasing — refused by `stops[i].position`, never
  guessed. Display-only; on one channel the stops must be neutral.
- `SelectiveColour { adjustments, relative }`: PIXL states its own weights
  (Photoshop's are unpublished and the engine makes no silent choice), on
  the type and in `grade_run::selective_weights`. The pixel is clamped to
  `0..=1` (counted) and read as CMYK (`k = 1 − max`, the other three
  scaled); the nine family weights partition the pixel — hue families
  share `max(c, m, y)`, split by the middle CMYK channel over the largest
  in the pixel's sector (Reds↔Yellows, Reds↔Magentas, Yellows↔Greens,
  Greens↔Cyans, Cyans↔Blues, Blues↔Magentas), achromatic families share
  the rest by `k` triangles (Whites `max(1−2k, 0)`, Neutrals
  `1−|2k−1|`, Blacks `max(2k−1, 0)`) — so pure red is wholly Reds, mid
  grey wholly Neutrals. Absolute adds `w × delta` to each CMYK channel;
  Relative adds `w × delta × channel` (a channel at 0 does not move);
  the result clamps to `0..=1` (counted) and converts back
  (`r = (1−c)(1−k)`). Deltas in `−1..=1`; several adjustments for one
  family add; an empty list is refused. Display-only, refused on grey.
- `GaussianBlur { sigma }`: separable Gaussian, `⌈3σ⌉` taps a side,
  mirrored edges, sums in `f64` rounded once a pass — so a constant frame
  is bit-identical and a region at the reach `⌈3σ⌉` is the full render
  cut. `sigma` takes Sharpen's radius bounds, `0.5..=3.0` px. Any stage.
- `MotionBlur { distance, angle_degrees }`: the average of
  `max(1, ceil(distance))` bilinear taps at offsets `−distance/2 …
  +distance/2` along the angle (0 = +x, toward +y down the frame),
  mirrored edges; reach `⌈distance/2⌉ + 1`. `distance` `0..=1000` px
  (past that, `ceil(distance)` taps a pixel is the refusal's reason);
  angle any finite value; distance 0 (or under 1, one tap) is the identity.
  Any stage.
- `HighPass { sigma }`: `out_c = v_c − Gaussian_σ(v)_c + 0.5` per channel,
  nothing clamped; a constant frame comes out at exactly 0.5. `sigma` as
  `GaussianBlur`'s. Any stage.

Tests: `grade_run::tests` — `photoshop_tonal_ops_apply_their_stated_formulas`
(midpoint gamma `0.25^(1/2) = 0.5`, the threshold boundary, posterize steps,
gradient endpoints and midpoint), `selective_colour_weights_partition_and_apply_by_hand`
(the partition sums to 1; Reds cyan +100% on red → black, a relative delta
on a zero channel does nothing), `photoshop_ops_validate_by_field_and_refuse_display_spaces`,
`photoshop_identities_leave_every_sample_bit_identical`,
`posterize_runs_in_an_srgb_stage_as_documented`,
`gaussian_blur_of_a_constant_frame_is_bit_identical_and_high_pass_is_the_pedestal`,
`motion_blur_taps_average_and_a_single_tap_is_exact`, and
`the_blur_ops_are_thread_free_and_their_region_is_the_full_render_cut`
(the three spatial reaches, plan and request agreeing).

**Order in the convert pipeline is fixed** (`graph_from_convert_request`):
source (`DecodeFile` / `RawDecode`+`RawDevelop` / `JpegReconstruct` /
`RawEmbeddedPreview` / `MasterCacheSource`; ingest splits alpha and moves to
linear PixlRGB) → `Enhance` → `LensCorrection` → `Retouch` → the policy's
operator or the master's look (`ToneMap` / `Expand` / `MasterLook`) → grade
(`GradeOps` / mask nodes / `Composite`) → `Framing` → `Resample` in linear
light → output sharpening (`GradeOps` with one `Sharpen`) → overlays
(`Still` → `Transform3` → `Place` → `Composite`) → `Measure` → `EncodeFile` /
`EncodeGainMapFile` / `MasterCacheSink`, with an `sdr` rendition as the
`ToneMap` → `GradeOps` chain before its sink ([graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs)).
The grade runs before the resample because a look is per pixel and a qualifier
mask should be derived at full resolution (so a downscale blends graded
neighbours). The graph's `Resample` always runs in linear light, so the
grade's result is resampled in light and rounded once at the sink.

**Dither** is a top-level field because every float egress is a quantiser:
`Dither::None` rounds exactly as lcms2 always has (item 13), `TriangularNoise {
seed }` stops the transform one step short and rounds in `src/color/dither.rs`
with index-seeded TPDF noise, reproducible for a seed, never dithering alpha.
Refused on the integer paths rather than silently ignored.

**Refusals**, each by name: a grade on the three bitstream copies and on RAW →
DNG (`validate`); with `Resampler::Ai` (`validate`, and again in `run_ai`); on a
PQ/HLG source under `Preserve` without `hdr` (`color::hdr_working_for`, at
validation and the source node's ingest; under `ToneMap` the grade runs after
the tone map with the target peak at 1.0, under `Expand` before the
expansion); a `Rec2100`
stage in an SDR conversion (`grade_run::plan`); an empty grade or stage; any
number out of range or non-finite; a key with no bands; `WhiteBalance` outside
linear light; on a single-channel image everything that needs hue or
saturation (a 3D LUT, chroma in `Primary`/`Cdl`, hue/saturation key bands,
`WhiteBalance`, `Vibrance`, `HslBands`, `PerceptualHsl`, per-channel or hue
curves, `Dehaze`, a `ColourGrade` wheel with non-zero saturation,
`ChannelMixer`, `Density`, a colour grain, a halation or bloom colour that is
not neutral) — a 1D shaper, the master curve, tone, sharpening, local
contrast, vignette, grain and the per-channel parts of a primary with equal
components run on grey. `.cube` files are read when a `GradeOps` node plans (a
grade operation's plan, before any pixel moves), so an unreadable path is an
`Io` error before any pixel enters the working space; a malformed one is
`InvalidRequest` with the line number. With a render cache the parsed table is
kept under the file's path, length and modification time (or the inline text),
and the file is read again only when one of those changes.

**Where a pixel is, and how far a radius reaches, are frame questions.** Every
executor gets a `Window` (the buffer's rectangle in the frame). Fractional radii
(`LocalContrast`, `Dehaze`, `Grain`'s size) are fractions of the frame's
shorter side, and `Vignette`/`Grain` compute positions as frame pixels, so a
region render and a cropped masked group give a positional op exactly the
full-frame value (`effects::tests::a_sub_window_gets_exactly_the_values_the_full_frame_gets`).
The spatial ops stop at the buffer's edge; their sums are exact, so `Sharpen` and
`LocalContrast` give a region the full render cut once its margin covers their
reach (`detail::sharpen_reach`, `local_contrast_reach` = `2 × round(radius ×
shorter side)`, `glow::halation_reach`/`bloom_reach` = `3r`). `Dehaze` measures `A` over the buffer it is shown and stays
buffer-dependent. **The graph plans a region by each node's reach** (Pass
129's reach contract, now `Op::reach`): the reaches of ops, stages and layers
run one after another add along the run; a mask beside its ops asks the wider;
an op that measures what it is shown (`Denoise`, `Dehaze`) has
`Reach::Whole` (its grade node marks `exact: false`) and names itself through
`Reach::measured` in the planner. Once a render cache holds what it measured,
a part asks only for its window ([graph.md](graph.md), "What a grade measures
is measured once"; `grade_run::measuring`). A region has no caller margin: the plan
computes the rectangle each node needs ([graph.md](graph.md#planning-order-planrs),
item 19, item 82). The detail and effects constants are set for
display-referred values: run them in an `Encoded` stage. Above 1.0 (on each
type): `Tone` adds a constant offset past white; `Sharpen`'s absolute knee
sharpens highlights relatively less; `LocalContrast`'s and `Grain`'s weights,
`ColourGrade`'s ranges and `Vignette`'s protection read luminance clamped to
`0..=1` in an SDR pipeline and on PQ's scale in a headroom pipeline (below);
`Dehaze`'s `A` can be a specular highlight; `ChannelMixer` is linear; a `Lut`
does what its `out_of_domain` names.

**Effects above white** (
`grade_run::ToneScale`). In an HDR pipeline with headroom (the master,
Preserve/Assign + `hdr`, `Expand`) the four tonal weights read, per pixel, `l =
clamp(PQ⁻¹(Y × white) / PQ⁻¹(peak), 0, 1)`, `Y` the working luminance whatever
the stage's space (`grade_run::tone_plane`), `peak` =
`HdrScale::effects_peak_nits`: 1000 cd/m² in the master
(`master::EFFECTS_PEAK_NITS`, BT.2408's reference display), the stated
`peak_nits` otherwise. White sits at 0.77 of the master's scale. It is a
function of the pixel alone (a region is still the full cut; the headroom flag
never changes it). An SDR pipeline (and a tone map's, and `sdr.grade`) keeps
the clamp bit for bit. The line ends "tones on PQ's scale to … cd/m²". E.g.
grain and clarity at 2× white weigh 0 in an SDR stage and 0.45 in the master.
`tests/master.rs::grain_carries_on_above_white_in_the_master`.

**A LUT outside its domain** (`OutOfDomain`, maths on the type):
`Clamp` is the table as it was, bit for bit
(`clamp_is_the_lut_as_it_was_bit_for_bit`), clamps counted; `ScaleHeadroom` is
`m × T(v / m)` with `m = max(1, max_c v_c / DOMAIN_MAX_c)`, per pixel, channel
ratios kept, the table itself at and below white (refused by
`….out_of_domain` for a domain whose top is not above 0; below the domain it
clamps and counts); `ExtendSlope` continues the edge cell's interpolant
(tetrahedral for a cube, linear for a shaper). The line names the rule and
counts. `tests/grading.rs`: a PQ frame at MaxCLL 405.8 through an `x^0.9` cube
comes out at 203.0 / 406.1 / 382.5.

**The box mean is exact** (`detail::box_mean`): samples clamped to
`±2^28` (the guided filter's squares of ±16384) on a `2^48` fixed-point grid, `i128` running sums, the mean rounded
once to `f32`, so a mean is a function of its taps alone (an `f64` running sum carries a passed highlight's rounding into dim means). Every caller uses it:
the guided filters, `segment`'s Guided planes, JPEG `LumaGuided`. `BOX_F64`
(`cfg(test)`) keeps the `f64` sums as the reference.

**A chain of box means is one walk** (`detail::box_walk`): local contrast's
guided filter, bloom and halation's three boxes and the mask's feather read
their plane once. Each thread's run of rows goes row by row through the rows
pass, the running column sums and the step between two means, holding
`2r + 1` rows a pass; it also walks the `r` rows a pass beyond each end of
its run. Those rows are the walk's only memory besides the output, kept
within 512 MiB over all runs (one run may need more, and then it is the only
one). The sums are the same integers, so the bytes are those of one plane a
pass.

Tests: `tests/grading.rs` (a swapping LUT swaps, an identity LUT within a code,
a blue key leaves skin alone, grade and conversion compose in order, a 16-bit
source graded to 8 bits rounded once against an `f64` reference, dither cuts a
shallow ramp's banding 4× and reproduces for a seed, noise reduction measures
added noise and halves the error); `tests/detail.rs` and `tests/effects.rs`
(each detail/effect op does what it says on crops of the photograph; every op
bit-identical at 1 and 7 threads; every identity returns before allocating
anything but its report line, counted by a per-thread allocator).

### Adjustment smoothing (`src/color/smoothing.rs`)

`smoothing: Option<AdjustmentSmoothing { radius, strength }>` sits on
Dehaze, HslBands and PerceptualHsl (one `HslBands` type), Tone, Qualifier,
ColourGrade, LogWheels and Vibrance. `None`, or `strength` 0, is the
op's own bytes.

**Why.** Two reports were measured.
- A strong dehaze turns a hazy sea's flat water into blotches. Dehaze's 1/t
  multiplies chroma: 44–51× its luminance-only effect at the blotch scale.
- Darker blue/aqua turns clouds into blocks. Classic HSL's weight and band
  follow noisy, block-quantised chroma, so its per-pixel gain varies
  thousands of times more than a tone curve's.

The fix smooths the op's change where the picture is flat, not the picture.

**The field** (maths on `AdjustmentSmoothing`). The op runs `in → out` in
its stage. Its change becomes a field of the input:

- `ℓ = log2(max(Y_out, 1e-6) / max(Y_in, 1e-6))`: the luminance gain in
  stops, with `Y` the stage's luma.
- `Δc_k = out_k − in_k · 2^ℓ`: what the gain does not explain, per channel.
- Re-applied as `out'_k = in_k · 2^ℓ' + Δc'_k`.

**Why the remainder is defined against `in·2^ℓ`** (and not as an opponent
`c − Y` delta):
- It is exact under the floor. Unsmoothed, `in·2^ℓ + (out − in·2^ℓ)` is
  `out` within a few `f32` ulps (`an_unsmoothed_field_is_the_ops_output`,
  4 ulps), even where `Y_in` or `Y_out` sat at the floor and `2^ℓ` is not
  their true ratio.
- A pure brightness change leaves no remainder, so smoothing it changes no
  colour.

**Three ways, fixed per op** (`smoothing::Parts`, named in the line):

| ops | what is smoothed | ε at strength 1 |
|---|---|---|
| Tone, Qualifier, ColourGrade, LogWheels, Vibrance | `ℓ` and `Δc`, by the fast guided filter guided by `log2(max(Y_in, 2^−12))` | `SMOOTHING_LUMA_EPSILON` 0.002 for `ℓ`, `SMOOTHING_CHROMA_EPSILON` 0.032 for `Δc`, stops² of the guide |
| Dehaze | `Δc` only, the same guide; then **held** in each sample's input range by Dehaze's toe and shoulder (`detail::dehaze_hold`) | 0.032 |
| HslBands, PerceptualHsl | **the decision**: the op runs on a copy whose opponent chroma (`v_k − Y`, luma kept) is smoothed by the fast guided filter guided by itself, and its field against that copy goes onto the input unsmoothed | `SMOOTHING_DECISION_EPSILON` 1e-3, the stage's units² |

Each ε is `strength²` times its constant: one slider.
The box radius is `radius × the shorter side`. Where the guide
is flat the filter's slope goes to 0 and the field is averaged; across an
edge it goes to 1 and the field is kept.

- **The luminance guide**, not a chromaticity guide: a strong dehaze's
  blotches are its exact linear response to the input's block-quantised
  chromaticity, so a chromaticity guide keeps them (run 1b: ×3.8–5.7 the
  luminance-only result, against ×1.0).
- **Dehaze smooths `Δc` only:** its luminance change is the local contrast
  asked for. Smoothing `ℓ` softened small subjects (run 1e: edge sharpness
  0.76, against 1.00 chroma only), and its blotches are chroma (×1.11 the
  luminance-only result with `Δc` alone). The hold exists because a
  smoothed `Δc` lands past the op's own (1.1–1.6% of a sea photo out of
  `[0, 1]`, run D3; 0% held). R3 swept ε_c on Dehaze v2: every value took
  the sea's blotches to 18% and its cloud blocks to 11–13%; 0.032 is the
  smallest that keeps the horizon (H5c).
- **HSL decides on smoothed chroma** (run R4, G2): its gain jumps at a hue
  edge the luma guide cannot see (run 2: an orange balloon took the blue
  sky's darkening, −64 → −18 codes, sharpness 0.498). Guiding by the op's
  own `ℓ` (G1) could not keep the step and lose the blocks at one ε: the
  blocks are as large as small hue decisions. Deciding on clean chroma: the
  subjects' sharpness 0.947, the balloon 100%, a hue step exact with no
  edge shift, T3 1.22 / 1.01 against perceptual's 4.48 / 3.78, a sky photo's cloud spots 24.5 → 0.0 per MP and its gain-field noise 82 → 6
  centistops².
- **Intended: under blue −1 a grey cloud stays
  grey and only the sky darkens.** Noise had made near-neutral pixels read
  slightly blue, so the unsmoothed op darkened a cloud's grey in speckles;
  decided on clean chroma, those pixels are grey and left alone. A cloud's
  grey parts come out lighter than unsmoothed. That is the speckle's mean
  gone, not a new effect.
- A pixel the decision leaves alone is the input bit for bit.

**The floor.** A pixel whose `Y_in` or `Y_out` lies below 1e-6 (deep shadow,
or a channel the op took to 0) is counted in the op's report line ("N at the
floor"), as the engine counts every clamp. Only Dehaze's field
reaches the floor; every other op takes such a pixel as near zero (below). The gain is taken against the
floor, so nothing is Inf or NaN (the float checks).

**A pixel with a negative channel** (a wider source's saturated
colours in a Display P3 stage). `in_k · 2^ℓ` carries `in_k / Y_in`, which is
at most `1/w_k` only while no channel is negative; with mixed signs `Y_in`
cancels to 0 or below, the floor made `ℓ` about 16 stops and `Δc` about 1e4,
and the filter spread both a reach wide as blobs of colour (a photo of a tree: 157 359 loud pixels of 994 708; every one of the 2 722 sources had a negative
channel). So, where the **input** has a channel below 0, and nowhere else:
- Tone, Qualifier, ColourGrade, LogWheels, Vibrance and Dehaze take **ℓ = 0**: the op's
  whole change is remainder, `Δc = out − in`, bounded by the op; the guide
  reads `log2(max(Σ w_k·|v_k|, 2^−12))`;
- HslBands and PerceptualHsl (the decision's field against its copy) take
  both lumas as `Σ w_k·|v_k|`, so a band's gain stays a gain and
  `|in_k| / Ŷ_in ≤ 1/w_k`.
- the decision copy (`smooth_chroma`) uses the same luma rule as `field` and
  `transfer`: its opponent chroma is taken about `Σ w_k·|v_k|` at such a
  pixel. About the signed luma, which cancels, one plane's chroma was small
  beside the others' and the filter shrank it near an edge, moving the copy's
  hue (1.5° and a 1.7% gain on a band's ramp at the gradient's seam).

Every other pixel is the arithmetic above, bit for bit, whatever the output's
sign; a frame without a negative input is today's bytes. Negatives pass
through: nothing here, nor in Vibrance or HslBands (whose own clamps went in
the same pass), floors one, so Full HDR's gamut step sees the colour. The line
adds ", N with a negative channel (…)" when N > 0. Tests:
`a_pixel_with_no_negative_input_keeps_its_field`,
`a_negative_input_has_a_bounded_field`,
`the_decision_copy_reads_negatives_by_their_magnitudes`,
`negatives_are_regional_and_thread_free` (`smoothing.rs`);
`negative_samples_smooth_as_the_floored_gradient_does`,
`a_dark_tree_against_the_sky_keeps_its_colours` (`tests/smoothing.rs`).

**A pixel near zero, and the hold** (E63). Tone is an additive offset,
so Shadows or Blacks below 0 take dark and mid pixels to 0 or past it from
a positive input. There `ℓ` was about −17 stops (`Y_out` at the floor)
beside neighbours at −1; the fast guided filter is not a convex mean, and
its fit against the log-luma guide extrapolated `ℓ'` to large positive gains
on the non-dark pixels around such a band. Those were multiplied up to white
(to the ceiling under a `Master`): 798 whitened pixels on a test photo at Shadows −1, 19 019 at Blacks −1, more at −0.1 than at −1, because more pixels
landed just above 0 where the ratio is extreme but not floored. Two rules,
each the frame's (exact under a region and at any thread count):
- **Near zero.** Where the input has no channel below 0 (or, in
  `transfer`, at any pixel) but the output has a channel below 0, or
  `Y_in` or `Y_out` lies below 2^−12 of the stage's white, or the luma
  moved by more than **4 stops** (`NEAR_STOPS`) either way, the pixel takes
  `ℓ = 0` and its whole change as remainder, `Δc = out − in` (against the
  copy in `transfer`), bounded by the op. Unsmoothed it is the op's output
  as before. Tone, Qualifier, ColourGrade, Vibrance (`ℓ` filtered) and
  HslBands, PerceptualHsl (the decision's transfer, where a huge ratio at a
  near-black pixel multiplied the input's own chroma noise into the cyan
  specks E53 found in dark hair) take it. Dehaze is out of scope by
  design (`Site::Kept`): it filters only `Δc`, already held in each
  sample's input range by `dehaze_hold`, never `ℓ`, so there is no gain to
  extrapolate; it keeps its arithmetic and its bytes
  (`e63_a_smoothed_dehaze_on_the_dark_ramp_stays_clean`).
- **The hold.** The filtered `ℓ'` is kept inside the least and greatest `ℓ`
  over the filter's own footprint: the frame-anchored cells of `s × s`
  pixels the filter lays, `±(2 r_s + 1)` cells about the pixel's (it
  interpolates two cells, each a box mean of box means `r_s` cells about
  it). That square lies within `reach` of the pixel, so a padded window
  holds it at the frame's range. The smoothing can no longer give a pixel a
  gain that no pixel it read asked for. `Δc'` is not held: measured on the
  dark ramp, holding it moved nothing further.
On the dark ramp (`a_smoothed_tone_never_whitens_a_dark_ramp`, its bar: no
sample more than 1/16 above the larger of its input and the op's output
under Shadows −0.1, −1 or Blacks −1, nothing whitened under those or Shadows
+1), a transcription of the field, the filter and the hold (f64, written
before the batch's one test run) gave samples of 46–82 (the input under 1.2)
and up to 67 of 6 144 pixels whitened before, and 0.044 and none after. Every pixel
the rules do not catch, and where the hold does not bind, is the arithmetic
above, bit for bit. Hosts: a smoothed Tone (Shadows and Blacks either sign)
and a smoothed Color Mixer (HslBands) may be sent again; no host rule on
their ranges is needed. Tests: `a_near_zero_output_takes_its_change_as_remainder`,
`a_smoothed_tone_never_whitens_a_dark_ramp`,
`the_hold_is_the_footprints_range_regional_and_thread_free`,
`a_pixel_with_no_negative_input_keeps_its_field` (`smoothing.rs`);
`tests/smoothing_e63.rs` (E63's minimal grade and E53's repros as
synthetic fixtures, whitened and newly garish pixels 0, SDR; Full HDR
through a `Master` into a 200 / 1600 nit display in
`e63_full_hdr_a_smoothed_tone_never_whitens`, whitened 0; and, by hand,
`e53_e63_on_playrooms_photos` on three RAWs read from
`PIXL_E53_RAWS`).

**The line** states the way, the radius in pixels, the strength, the ε,
the share of pixels moved (by more than 1/256; for the decision, the share
the op changed) and the floor count; Dehaze's adds "held in the input's
range". It adds ", N near zero (…)" and ", N with the smoothed gain held in
its footprint's range" when N > 0 (E63).

**Identities, regions, threads.**
- An op that changed nothing, bit for bit, is not smoothed (item 15).
- The reach is the op's plus `fast_guided_reach(r)`
  (`PlannedOp::Smoothed`), so a region or a masked group's crop is the full
  render cut.
- The filter's sums are exact, so 1 thread = 7.

**Cost and the drag** (a host rule, 2026-10-07: ≤ 100 ms per grade
op on the M1 8 GB). Measured on Linux at 2560 px, 8 threads
(`--cpus=8`), the stage's ingest and egress included: classic HSL bare 84–102
ms, smoothed 247–280 ms (about 2.6–3.3×). A host renders without smoothing
while a slider drags and once with it on release; the engine has no switch
for this.
- **The stage's transforms are not the op.** A stage in an encoded space is
  entered and left once (`enter_stage`/`leave_stage`), and from a
  P3-tagged 16-bit proxy that move costs more than the op: HslBands at
  2560 px, bare, 86.8 ms P3-tagged against 16 ms untagged on Linux
  (`--cpus=8`), 222 ms against 17 ms on an M2 Pro (smoothed, untagged:
  158 ms; `tests/mac_timing.rs`, 2026-10-07). A second op in the
  same stage does not pay the move again.
- **So a drag renders from a working-space draft** (untagged or PixlRGB
  float, the grade in `LinearWorking`), where an op pays only itself. The
  17 ms is that case: a stage in an encoded space (Playroom's look stage is
  `Encoded` Display P3) pays its way in and out on any draft.

**Classic HSL's luminance is in stops**.
- It is `v · 2^(k · L · w)`, as PerceptualHsl's already is. `v · (1 + L · w)` would not do: it at −1 took a fully weighted colour (a
  pale-blue sky, s ≈ 0.42) to black.
- `k` = `HSL_LUMINANCE_STOPS` = 1 (+1 is ×2). Chosen by eye on 2026-10-07: k = 2's look was liked and
  its noise was not; smoothed, k = 2's cloud noise was a quarter of k = 1's
  unsmoothed, but one synthetic cloud bar (T3, q75) missed by 1.3%, and k = 1 smoothed was kept.

**Tests** (`tests/smoothing.rs`): `smoothing_takes_the_blotches_and_blocks_out`
(the synthetic sea ≤ 4.5× its luminance-only result, from R3; T3),
`smoothing_keeps_a_hue_step` (≤ 0.02), `smoothed_hsl_keeps_coloured_subjects`
(sharpness ≥ 0.9, the balloon ≥ 90%), `no_smoothing_is_the_ops_own_bytes`,
`smoothing_is_regional_and_thread_free`; by hand on private photos,
`dehaze_v2_keeps_the_owners_sea` and `smoothed_hsl_keeps_the_owners_clouds`.
The calibration runs are numbered 1–1e, 2, R3, R4 and R4b.

### Tone's base (`Tone.base`: a guided filter or a local Laplacian)

`base: Option<ToneBase>`, `ToneBase::{Guided(GuidedBase { radius, epsilon }),
LocalLaplacian(LocalLaplacianBase { radius, sigma, spacing })}`, every field
required, refused by `….base.<Method>.<field>`. Both stay selectable until a comparison by eye decides. The local Laplacian is below the
guided base's section.

**The guided base is provisional, a stopgap.** Seen by eye: `base` spills or
halos around large colour blobs, while today's Tone loses fine detail (the
branches on the beach photo). So it ships as a temporary fix, with
correctness tests only; no more measurement is spent on it.

**Recommended: radius 0.005, ε 0.01.** That's a quarter of the radius T0
measured (0.02), so a halo stays narrow while twigs and branches stay
texture. **This radius is not measured**; the figures below are radius 0.02.

`base: Some(ToneBase::Guided(GuidedBase { radius, epsilon }))` on `Tone`
(a bare `{ radius, epsilon }` is refused at deserialize).
`None` is the op as it always ran.

**Why.** Tone adds `delta(l)` to every channel, with `l` the pixel's luma.
Inside a band's ramp, texture's contrast is scaled by `1 + ∂delta/∂l`:
under highlights −1 at `l` = 0.6 that is 0.25, so a bright textured area
loses three quarters of its local contrast. With a base the weights read
`b`, the luma smoothed by an edge-keeping filter, so texture smaller than
the base's radius moves with one `delta` and keeps its contrast, while a
large edge stays in `b` and gets no halo.

**The maths.** `b` = the frame-anchored fast guided filter
(`detail::fast_guided`) of the stage's luma plane `l`, guided by itself,
box radius `round(radius × shorter side)` px, `ε = epsilon`; then
`v_c += delta(b)` per pixel, with `delta` Tone's own formula. `l` is the
luma the weights read without a base: in the stage's own values, so encoded
in an `Encoded` stage (Playroom's look, Lightroom's place for these bands)
and linear in `LinearWorking`. No log transform: under encoded-luma weights
a log₂ base would put a second curve on the luma (2026-10-07).

- **Bounds:** `radius` `0.001..=0.1` of the shorter side, `epsilon`
  `1e-4..=1` in luma²; refused by `….base.Guided.radius`,
  `….base.Guided.epsilon`.
- **`epsilon` is absolute.** In a linear stage, shadow edges differ by
  little and smooth across more easily; T0 measured both stages.
- **Identity:** all four bands at 0 skip the op whatever `base` is.
- **Reach:** `fast_guided_reach(radius_px)`, so a region and a masked group
  are exact.
- **With `smoothing`:** the base decides `delta`; smoothing then filters the
  op's change as before.
- **Report:** `"…; weights from a guided base (radius 10 px, ε 0.0100)"`.
- **Memory:** two planes of one sample a pixel beside the buffer.

Tests (`tests/tone_base.rs`): bands at 0 leave the bytes whatever the base;
no base is the formula and its line; threads 1, 3, 8 and with smoothing;
a region (encoded, linear, a masked group) is the full render cut; the
masked group's inside is the whole-frame op; refusals by field; a Tone without `base` reads with `base: None`. T0 measured texture kept, the halo and the
cost per op in an `Encoded` P3 stage and a `LinearWorking` one; its ignored
test was removed once the figures below were recorded.

**T0 (2026-10-07).** In an encoded P3 stage, texture
kept goes from 0.03–0.74 to 0.95–1.0 in a highlights ramp, and from 0.20–0.33
to 0.48–0.85 on three real photos. The cost is about 12 ms an op at
2560 × 1707. But a halo beside a large edge stays above 2% of the output's
step at every ε tried: 79.6% at ε 0.01, 13.7% at 0.0003, on a 0.6 / 0.15
step. A blend toward the pixel's own weights near an edge was tried on a
grid declared beforehand and changed nothing (the filter's smear is the
size of texture's own deviation), so it isn't in the code.

**The local Laplacian base** (`src/color/laplacian.rs`; design
§4). `b` is the local Laplacian filter of the same luma plane `l` (Paris,
Hasinoff & Kautz 2011, in Aubry et al.'s fast form, 2014), then `v_c +=
delta(b)` as above.
- **The remap** at each level `γ_j = j × spacing` (every integer `j`):
  Aubry et al.'s at α = −1, a constant: with `d = i − γ`, `r(i) = i −
  d·exp(−d² / 2σ²)`. Detail within `sigma` of `γ` is flattened; a step well
  past `sigma` passes through. Paris, Hasinoff & Kautz's piecewise remap
  (`r = γ + d·(|d|/σ)³` within σ, `r = i` past it; α = 4, β = 1) was tried
  too, and did worse on both of 106b's figures below (halo 11.82% against
  9.97%, texture kept 0.909 against 0.931), so it isn't kept. Each output Laplacian coefficient is `(1 − a)·L^j + a·L^{j+1}`
  around the luma's Gaussian value there (`t = G_k / spacing`, `j = ⌊t⌋`, `a
  = t − j`); the pyramid collapses onto the luma's own coarsest level.
- **Nothing is measured.** Only the levels some `G_k` falls between are
  built (`⌊min l / spacing⌋ ..= ⌊max l / spacing⌋ + 1`), ascending, so no
  value depends on which were built and no held measurement is needed.
- **The pyramid** is frame-anchored (level `k`'s samples at multiples of
  `2^k` in frame pixels), the 5-tap binomial for REDUCE and EXPAND, each
  dividing by the weights of the taps the buffer has (the feather's rule).
  Every sum in index order, per element, so 1 thread = N.
- **Depth and reach:** `n = max(1, round(log2(radius × shorter side)))`,
  fixed by the frame, never a region; reach `6 · 2ⁿ` px (the collapse can
  differ within `4 · 2ⁿ − 4` of a buffer's edge). A region at that margin
  is the full render cut, and a masked group pads by it. A buffer too small
  to hold a sample of some level stops its pyramid at the level before
  (the line says `depth m of n`); it is then short of its reach anyway.
- **Bounds:** `radius` `0.001..=0.1`, `sigma` `0.01..=1` in the stage's
  luma, `spacing` `sigma / 8..=sigma` (coarser sampling aliases); refused
  by `….base.LocalLaplacian.<field>`. Structural only: no picture is ever
  refused for its range.
- **Cost:** linear in the levels built, which is the luma's range over
  `spacing`. An encoded SDR stage spans about `0..=1`, so `spacing` 0.05
  builds about 21 levels. **A `LinearWorking` stage with headroom spans
  more and builds more;** a host that wants speed there sets a larger
  `spacing`. Memory is constant in the levels: the luma's Gaussian pyramid,
  the output's Laplacian pyramid and one level's pyramid, about 5 luma
  planes × 4/3. The time per level at 24 MP was measured.
- **Report:** `"…; weights from a local Laplacian base (depth 5 of 5, 32
  px, σ 0.1, spacing 0.05; <N> levels over luma <lo>..<hi>)"`: the levels
  built and the luma's range.
- **On the GPU:** the same base on a GPU session, a
  straight f32 transcription (`src/gpu/laplacian.{rs,wgsl}`) held to this
  CPU reference by the parity bar; the guided base is refused there by
  `….base`. The lattices are this file's (`laplacian::grids`); the luma's
  range comes back mid-render as ordered bits (exact), and the levels are
  planned from it as here, so the line is the CPU's. Its scratch is 4.5
  floats a pixel of the render's rectangle (78.7 MB at a 2560 × 1707
  proxy, 432 MB at 24 MP), made at the frame's first render with a base and
  held with the frame. About `1 + 4n` dispatches a level plus `4n + 4`
  (`n` the depth): ≈ 600 at the proxy. `src/gpu/laplacian.rs`'s tests run
  the dispatch plan through a Rust emulation of each kernel and hold it to
  this file's `base` exactly.
- **106b's bars, recorded as figures** (2026-10-11; at the
  strip's numbers radius 0.05, σ 0.1, spacing 0.05, in an encoded P3
  stage, Tone highlights −1 and shadows +1):
  - **Halo** beside the 0.6 / 0.15 step, as a share of the *output's*
    step: **9.97%** (the guided base 79.8%; the bar was 2%).
  - **Texture kept** on the highlights ramp: **0.931** (the plain op
    0.251; the bar was 0.95).
  - **The finding: 106b's 2% bar, divided by the output's step under this
    look, can't be met by any base that smooths near an edge.** The look
    crushes the step (0.6 →
    about 0.482, 0.15 → about 0.400, an output step of about 0.082 against
    the input's 0.45), so 2% of the output's step asks the base to be
    exact within about 0.4% of the input step at the edge. A 1-D check
    (pure Python, the same pyramid) found the fast scheme converging to the
    direct local Laplacian (identical to four decimals at spacing 0.002),
    and the direct filter itself off by 1.95% of the input step at the edge
    (Paris's remap 2.33%): the method's own, not the implementation's.
  - The tests (`the_local_laplacian_halos_less_than_the_guided_base`,
    `the_local_laplacian_keeps_more_texture_than_the_plain_op`) hold the
    relations and print the figures; the look is judged by eye.

### Masks

A mask says *where* a layer or a `GradeOp::Masked` group applies: an ordered
list of components, each a shape and a way of combining with what the ones
before it selected, resolved into one `f32` coverage plane the size of the
frame. `src/color/mask.rs` is the model, `mask_run.rs` the executor,
`mask_raster.rs` the polygon fill and the feather.

**Geometry is normalised, and that is the whole point** (item 17). Polygon
coordinates are fractions of the frame (`(0,0)` the top-left corner of the
first pixel, `(1,1)` the bottom-right corner of the last, axes scaled
independently) and a feather radius is a fraction of the frame's *shorter
side*, so the same mask selects the same region on a preview and on the
export, and a saved look means the same thing on a file of another size.
Coordinates outside `0.0..=1.0` are refused: clip the shape first.

**The algebra**, stated on `MaskMode` — algebraic forms, not `max`/`min`,
because `min(m, 1 − c)` would leave a half-selected pixel untouched by a
half-strength eraser:

```text
Add        m ← m + c − m·c        the union
Subtract   m ← m · (1 − c)        the hide tool
Intersect  m ← m · c
```

The plane starts empty, so a first component that is not `Add` is refused by
name. Each component runs **shape → smooth → feather → refine → contrast →
shift → invert → opacity → mode** (Photoshop's Select and Mask order); inverting after the edge controls makes a feathered `Subtract` an eraser
with a soft edge. `Mask::edge: Option<MaskEdge>` runs the same edge controls
(grow → smooth → feather → refine → contrast → shift) once more on the whole mask,
after the algebra and before `Mask::invert`, as Photoshop applies them to the
whole selection: growing a mask with a gap in it closes the gap, where growing
each component would widen it
(`the_whole_masks_edge_runs_after_the_algebra_and_before_its_invert`).

**Components.** `Polygon` (multi-contour, `NonZero` or `EvenOdd`, all contours
in one edge list so the rule decides holes *across* them), `Range` (the
qualifier's `HslKey`), `Raster` (an 8- or 16-bit greyscale raster, read and
resampled at plan time, then closed to `0..=1`: Catmull-Rom and Lanczos
overshoot; any size at the frame's aspect, a full-frame one is not
resampled at all), `Strokes` (below), `Wand` (below), `Edges` (below, in Edges and defringe).

**Magic wand** (`MaskShape::Wand(WandKey { seed: [x, y], tolerance, contiguous })`;
maths on `WandKey`). Photoshop's wand: the seed pixel's colour, read in
`Mask::space` exactly as a `Range` reads it (so the space is required), and
every pixel within an RMS per-channel distance of it — `tolerance 1` admits
everything in a display-encoded space, `0` exact colour only. Contiguous is
a 4-connected flood from the seed through pixels within tolerance **of the
seed colour**, not neighbour-chaining (`a_wand_grows_from_the_seed_colour_not_from_its_neighbours`);
the wand's own edge is hard, then the component's controls apply. The seed
is frame fractions (`⌊x × width⌋`, clamped to the last pixel), each
`0..=1`, refused by field (`….shape.Wand.seed[0]`, `….tolerance`). A wand
**measures the frame** — seed colour and flood are global — so its reach is
`usize::MAX` and `Reach::measured` names it (`….shape.Wand`); its full-frame
plane is made on the first full-frame evaluation, cached in the plan, and
cut to any later window exactly (item 19), at any thread count. Before any
full render a window is flooded within itself and selects nothing if it
holds no seed pixel
(`a_wand_cut_from_its_cached_plane_is_the_full_render_cut`,
`a_wand_selects_the_seed_colour_contiguous_or_everywhere`).

**Brush strokes** (`MaskShape::Strokes(BrushStrokes)`;
`src/color/mask_stroke.rs`, maths on `BrushStrokes`). A brush as vectors,
rasterised at the frame's own size, so a stroke painted on a proxy is as
sharp on the export. `BrushStrokes { strokes: [BrushStroke { dabs: [Dab { x,
y, radius, pressure }], softness, flow }] }`, every field required:
- Lightroom's model: **flow per stroke**, a stroke never building up over
  itself (the max over its segments), **strokes combined by screen** in order
  (`m ← m + c·(1 − m)`, `MaskMode::Add`'s algebra), **pressure a per-dab flow
  scale**. A stroke is the segments between consecutive dabs (a one-dab
  stroke is the dab), each a capsule whose radius and pressure run linearly
  from dab to dab; `ρ` is the distance to the segment's nearest point over
  the radius there. Falloff 1 inside `(1 − softness)·r`, smoothstep to 0 at
  `r`; softness 0 is a hard edge sampled at pixel centres (feather the
  component to soften it). An eraser is a `Subtract` component.
- Dabs in frame fractions (`−1..=2`, a stroke may run off), radius `(0, 1]`
  of the shorter side, softness, flow and pressure `0..=1`; refused by field
  (`….shape.Strokes.strokes[0].dabs[3].radius`). At most 100 000 dabs a
  component (`BrushStrokes::MAX_DABS`), and refused at plan time by
  `….Strokes.strokes` when the segments' boxes add up to more than 256 frames
  (`MAX_COVER`; resolution-free, so a proxy and the export agree): a stroke
  set that dense is a picture, a `Raster` plane's job.
- A pure function of position in `f64`: reach 0, a region is the full render
  cut, any thread count the same, no `Mask::space`. Segments are binned into
  64 px tiles of the frame's grid (a box grown by the larger radius + 1 px),
  so a pixel reads only the segments that can reach it; the binned render is
  the direct sum bit for bit
  (`the_binned_render_is_the_direct_sum_over_any_window_and_threads`), a hard
  dab covers its disc to 1/256, flow and pressure scale it, a stroke at flow
  0.5 never passes 0.5 and a second screens to 0.75
  (`mask_stroke.rs` tests; `tests/masking.rs`
  `brush_strokes_are_the_same_at_any_thread_count_and_a_region_is_the_full_render_cut`,
  `a_brush_stroke_that_cannot_be_painted_is_refused_by_its_field`).
- The report line: `strokes: N strokes, M dabs, segments cover F frames,
  at WxH`.

**Raster mask planes** are the graph's `MaskRaster` node (a `MaskShape::Raster`
lowered by `mask_to_nodes`): it reads the `RasterRef`, checks aspect, resamples
to the frame on the render's threads and clamps to `0..=1`. There is no
caller-prepared plane object or prepared-plane request field in the graph-era
surface.

**Rasters** (`RasterRef`). One
reader, `mask_run::read_raster_image`, serves every raster a request carries
(a mask's plane, a depth map, an overlay, a flat-field), so each takes
`Png`/`PngBytes`, `Tiff`/`TiffBytes` and `Jxl`/`JxlBytes`. The variant names
the format and is never sniffed into another: other bytes are refused by the
variant's field (`….source.TiffBytes`, "name the variant of the format they
are"). Every format reads 8- or 16-bit integer samples exactly as stored, a
code over its maximum, so the same pixels as a PNG, an uncompressed or
LZW/Deflate TIFF or a lossless JPEG XL make the same render, bit for bit. A
float sample (a float TIFF or JPEG XL) is refused by the variant's field (a
float has no full scale to map onto `0..=1`), and so is a TIFF that chains a
second page or is a RAW container (a `DNGVersion`, `SubIFDs` or a
reduced-resolution `NewSubfileType` in its first directory): which picture
is the plane is not PIXL's to pick. The TIFF's header is read once, `limits`
first, then the page and container checks. A file of the named format the
decoder cannot read (cut short, an animated or 16-bit-float JPEG XL, a TIFF
layout PIXL does not read) is refused by the variant's field too, never as
the decoder's own `Decode`/`Unsupported`; `TooLarge` and `Io` keep their
own. The caller's
own checks are unchanged (a mask is one channel, an overlay's item 79 and
HDR refusals, a flat-field's grey or RGB), worded for the format in hand.
The graph's raster nodes read through the same reader;  `tests/raster_formats.rs`: every variant
through all four readers matches the PNG; the refusals (float TIFF and JPEG
XL, two pages, a RAW container, a cut file in each format, `limits` before
the page check).

**Gradients and a depth range** (maths on the types). These read no
picture pixels (no `Mask::space`), so a region is the full render cut and 1
thread = 7 by construction:
- **The gradients**, analytic in `f64` at each pixel centre in frame pixels
  (`Gradient::at`); coverage `ramp(clamp(u, 0, 1))`, `Ramp` = `Linear |
  Smoothstep`, named. `LinearGradient { from, to, ramp }`: `u = 1 − t`, `t`
  the projection onto from → to in pixels (perpendicular on screen).
  `BidirectionalGradient { from, centre, to, ramp }` (ACR 18.4): full on the
  centre's line, 0 at `from` and `to`; the centre's projection must lie
  strictly in `(0, 1)`, checked at plan time (`….centre`).
  `RadialGradient { centre, radii, rotation, feather, ramp }`: radii fractions
  of the shorter side, clockwise rotation, feather inward from the drawn
  ellipse (`u = (1 − d)/feather`; 0 is a hard `d ≤ 1`). Points in `−1..=2`,
  radii in `(0, 4]`.
- **`DepthRange { depth: DepthSource::Raster(RasterRef), quantity: Depth |
  Disparity, near, far, softness, resampler }`**: 1 in the band, smoothstep
  ramps `softness` wide in the map's 0–1 units; `near ≤ far` for depth, `near ≥
  far` for disparity (`….near`); keyed on **the map's own pixels, then the
  coverage resampled** (resampling the map first outlines a subject in a
  mid-range band: `a_depth_range_is_keyed_before_it_is_resampled`); errors name
  `….DepthRange.depth.Raster`. `Auxiliary` (an iPhone's map) is not built.

**Refine** (`MaskComponent::refine` and `MaskEdge::refine`: `Option<Refine>`, four methods; maths on each type). After the feather,
the plane is snapped to the picture's edges, read in `Mask::space` (so the
space is required), and closed to `0..=1`. `Refine` is an enum, every field
required, refused by field (`….refine.EdgeSnap.distance`):

| Method | What it does | Output | Reach |
|---|---|---|---|
| `Guided(GuidedRefine { radius, epsilon, guide })` | He & Sun's fast guided filter, by the luminance (`RefineGuide::Luma`) or the three channels with their 3×3 covariance (`Colour`, `detail::fast_guided_colour`, same cells) | soft | `fast_guided_reach(r)` |
| `EdgeSnap { distance }` | a marker-controlled watershed: seeds where the disc of `d` px is all selected (or none), Meyer's flood of the band by the colour Scharr gradient, first come first served on a tie, one thread | hard | `usize::MAX` |
| `BilateralSolver { sigma_spatial, sigma_luma, sigma_chroma, lambda, iterations }` | Barron & Poole on a hashed 5-D grid, nearest splat and slice, confidence `|2c − 1|`, bistochastised, Jacobi-PCG for exactly `iterations` rounds | soft | `usize::MAX` |
| `Matting { band, epsilon, iterations }` | Levin's closed form on the band `band` px either side of the 0.5 contour, 3×3 windows, CG for exactly `iterations` rounds with the rest held | soft | `usize::MAX` |

- **The guided filter is not a segmentation:** across the picture's edge the
  plane keeps the share of that side the shape took in (pick a radius about
  three times the shape's error, trim the rest with the shift;
  `refine_pulls_a_rough_edge_onto_the_pictures`). The colour guide holds an
  edge between two colours of one luminance that the luma guide smooths
  across (`a_colour_guide_holds_an_edge_the_luminance_cannot_see`). Its reach
  joins `feather_support`, so a region at that margin is the full plane cut
  (`a_refined_mask_over_a_window_is_the_frames_beyond_its_reach`, both
  guides; `a_refined_mask_over_a_region_is_the_full_plane_cut`).
  `tests/masking.rs`: a 1/16-resolution sky plane misses the sky by 0.307 in
  its unsure band, refined by under 0.21.
- **EdgeSnap** puts a hard edge on the strongest colour edge within `d` of
  the plane's; a part (or a gap) narrower than `2d` has no seed and goes; a
  band pixel no seed reaches keeps `c ≥ 0.5`
  (`edge_snap_moves_a_hard_edge_onto_the_strongest_colour_edge_within_its_distance`).
  Soften it with `Mask::edge`'s feather.
- **The solver**'s output is constant over a vertex's pixels: a flat stretch
  can step `σ_s` apart where the colour gives no edge
  (`the_solver_follows_the_pictures_regions`). Memory is a vertex per pixel
  at worst (fine sigmas on a noisy picture).
- **Matting** recovers a soft edge's alpha across the band, `α F + (1 − α)
  B` to within 0.1 (`matting_recovers_a_soft_edges_alpha_across_the_band`);
  its cost is the band's area, the rest of the frame none.
- **The three whole-frame methods have no margin.** What one pixel comes to
  can depend on any other, so their reach is whole-frame: the graph's
  `PlaneRefine` node has `Reach::Whole` (the grade planner's `usize::MAX`),
  and `Reach::measured` names each by field. A masked group's mask is
  evaluated over the whole buffer before the group is cropped, so the group's
  crop is still its mask's support; an enclosing group padded by it runs on
  the whole frame. **A host drags with `Guided` (or no refine) and applies
  the others on release, from a proxy-size plane.**
- **Holding a whole-frame refine** is the graph's cache pin: `PlaneRefine`
  computes the whole frame and cuts, so its result is an ordinary `Value`
  (`PlaneValue`) the caller can keep and `RenderCache::pin(uid, value)` stands
  for that node's output in every render. Pinning changes no sample; a
  re-pin changes the key, so everything downstream recomputes
  ([graph.md](graph.md#cache-cachers)). 
- Every method is the same on any thread count, its output finite and in
  `0..=1` (`every_refine_is_the_same_on_any_thread_count_finite_and_in_range`):
  the floods and splats run on one thread in index order, every other step
  per element, every sum in `f64` in a fixed order; the solves run every
  round they are given (`the_solves_run_every_round_they_are_given`).
- **The cost** (`refine_methods_at_24_mp_and_a_proxy`, ignored; 8 threads,
  over the shape's own 113 ms at 24 MP and 4 ms at 1.5 MP): Guided luma +43 /
  +10 ms, Guided colour +106 / +42, EdgeSnap 0.005 +500 / +28, the solver
  (0.004, 25 rounds) +888 / +91, matting (band 0.005, 100 rounds) +980 / +70.
- **On COCO-Stuff** (16 images from a set of 300, 4 a class; the
  building's input is the truth at 1/16, a proxy plane): every method lifts the
  sky (boundary F 0.309 → 0.400–0.463, IoU +0.02) and vegetation (0.347 →
  0.481–0.542, IoU +0.02–0.03), EdgeSnap the most; on people Guided colour,
  the solver and matting pass by a little, Guided luma and EdgeSnap miss on
  boundary F; on the building proxy every method misses (IoU −0.010 to
  −0.045), mostly on one picture of thin fragments.
- **Everywhere a mask enters** (the request: "per mask,
  segmentation mask, brush, and pretty much everything else"): every grade
  mask (above); every retouch step's hole and the eye steps' pupils
  (`refine` on `Spot`, `ContentFill`, `AiRemove`, `RedEye`, `PetEye`, and on
  the `HealSource` analysis for its ring; geometry.md, Retouch);
  `ImageAnalysisKind::Segment`'s planes (`SegmentFrame::refine`;
  enhance-ai.md). A prompt-segment or concept plane, or a `faces` outline, is
  refined where it is used, in a `MaskComponent` (those analyses never see
  the frame's colour); a refined plane as a file is `convert` with
  `Inspect::LayerMask` or a `PlaneRefine` output. `MaskMeasure` reads a plane
  as wired (refined upstream if the caller wires it that way). The shared
  entry is `mask_run::refine_plane`; `mask_run::refine_bound` is how far a
  method can select past a plane's support (the guided reach, EdgeSnap's
  distance + 1, matting's band + 2, the solver's `⌈3 σ_s⌉`).
- `contract` (a `(2k + 1)²` square minimum or maximum) is Shift Edge's.

**The edge controls** ("Photoshop style masks"; maths on
`MaskComponent`'s fields, `mask_raster::{smooth, contrast, shift}`). Each is
required, `0` its identity, which touches no sample (item 15):
- **Grow** (`MaskEdge::grow` only, `−0.5..=0.5` of the shorter side): dilate
  (positive) or erode (negative) the whole selection by the square of
  half-side `round(|grow| × shorter)` px — the exact result of that many
  repeated 3×3 passes, done as one horizontal and one vertical
  sliding-window pass (`mask_raster::grow`), so it costs one pass at any
  radius and is bit-identical at any thread count. Square metric: corners
  stay square. Outside the frame counts as unselected (a shrunk full
  selection opens a border of `r` px); outside a region window the taps are
  left out. Reach `r`. It runs first, before the smooth
  (`grow_is_the_repeated_3x3_square_at_any_thread_count`,
  `the_whole_masks_grow_expands_and_shrinks_the_selection`).
- **Smooth** (`0..=0.05` of the shorter side, `s` px): the feather's three box
  passes of radius `s`, taps beyond the buffer left out (it never makes an edge
  where the picture stops), then `1/2 + (g − 1/2)·σ√(2π)` clamped, `σ² =
  s(s + 1)`: the blurred plane's half level with the edge put back about a
  pixel wide. A staircase's stairs, a lasso's wobble and a model plane's speckle
  go; it re-hardens a soft edge, which is why it runs before the feather
  (`smooth_takes_the_stairs_out_and_keeps_the_edge_hard`). Reach `3s`.
- **Contrast** (`0..=1`): `1/2 + (c − 1/2)/(1 − t)` clamped; `1` is a step at one
  half. Per sample, reach 0
  (`contrast_narrows_a_feathered_edge_about_its_middle`).
- **Shift Edge** (`−0.05..=0.05` of the shorter side, positive outward; `d`
  px to 1/256 px, `n = ⌊d⌋`, `f = d − n`): `A + f·(B − A)`, `A` and `B` the
  maximum (growing) or minimum (shrinking) over the flat discs of radius `n`
  and `n + 1`. Round corners, a diagonal moved as far as a straight edge, a
  soft profile moved rigidly, and the coverage continuous in `d`. Each disc is
  its rows' spans, two reads of the source row's sparse table (`RowTables`, a
  ring of `2(n + 1) + 1` rows per run), exact; reach `n + 1` (`n` when `f =
  0`) (`shift_moves_the_edge_by_its_pixels_round_and_continuously`).
- Reaches add along the run (item 82): a component's `feather_support` is its
  shape's reach plus `3s + 3·feather + refine + shift` (saturating: a
  whole-frame refine or a wand makes it `usize::MAX`); the whole mask's edge
  adds its grow's radius first, adds its own to the widest component's
  (`support_of` feeds the mask nodes' reach). Over a window holding that reach
  every control is the frame's bit for bit, at any thread count
  (`every_edge_control_over_a_window_is_the_frames_at_any_thread_count`).
- `MaskReport::edge` is the whole mask's line; a component's line names each
  control that is not at its identity.
- Decontaminate colours (Photoshop's edge colour clean-up) is not built.


**The fast guided filter** (`detail::fast_guided`, the user's choices), He & Sun's, shared by Refine and Dehaze: `s = max(1, ⌊r/4⌋)`, coarse
radius `max(1, round(r/s))`; cells are `s × s` squares on **frame** multiples of
`s` (means in `f64`, row-major); `guided_coefficients` on the cells, `a` and `b`
bilinear between cell centres, `q = â·I + b̂` at full resolution. Beyond
`fast_guided_reach(r) = s(2·coarse + 3)` from a window's inner edges `q` is the
frame's bit for bit
(`the_fast_guided_filter_over_a_window_is_the_frames_beyond_its_reach`); at `s
= 1` it is the plain guided filter. Dehaze looks moved (mean ~two codes;
Playroom bumps its recipe version); `DEHAZE_FULL_GUIDE` (`cfg(test)`)
keeps the full filter as the reference. At 24 MP the fast one took +187 MB and
264 ms against +575 MB and 593 ms (`dehaze_peak_memory_at_24_mp`, ignored, run
run alone; before v2 and the in-place passes).

**Dehaze's memory, the same bits.** v2 held three frame-sized
planes at its peak (the transmission, a channel and the box mean's scratch;
before that the dark channel and the minimum's transposed scratch, then the
transmission and a luminance plane). Now: the dark channel measured for `A`
is reused as the transmission (`1/Y_A` is positive and rounding monotone, so
the patch minimum of `min_c v/Y_A` is the dark channel's, divided: the same
bits up to the sign of a zero, which `1 − ω·0` does not see); the minimum
filter runs in place (rows a line at a time, columns 16 at a time gathered
into lines; exact, so the transposing form's bits); the guided filter reads
its guide, the luminance, from the pixels (`fast_guided_by`: the same sums
as the plane); and the recovery's box mean is banded: the horizontal pass a
band of 64 rows ahead into a ring of `min(h, 64 + 2·4r + 1)` rows, the
vertical running sums carried down the frame per column — the integer sums
`box_columns` takes, so every `M_c` is the same `f32`. The peak is one plane
(the transmission) plus the ring: about 1.2–1.5 planes against three
(`reference::dehaze_planes`, test-only and called by the tests directly —
no switch in the production path — keeps the planes as the reference;
`dehaze_without_its_planes_writes_the_same_bits` holds the bits over frames
shorter and taller than the ring, regions at odd offsets, values outside
`0..=1`, a held light and any thread count;
`the_minimum_in_place_is_the_transposing_minimum`). The 24 MP figure is
`dehaze_peak_memory_at_24_mp` (now `full`, `planes`, `lean`), run by hand
run alone; **not yet run**: the 1.2–1.5 planes is an estimate from the allocations until it is.

**`Mask::space`** is required exactly when a component reads pixels (`Range`,
`Wand`, `Edges`, a refine) and refused otherwise — "blue" is different numbers in
scene-linear PixlRGB and in sRGB. A
`Masked` op's mask states it too. The key reads the picture in that space
whatever space the group's stage stands in: the stage's values are taken back
to the working space first (until 2026-12-22 a group in an encoded stage moved
its already encoded values, and selected other pixels than the same mask on a
layer).

**A mask is evaluated on the layer's *input*** (item 16) — the pixels as the
layer received them, and for a `Masked` group the stage's values as the group
begins. A key has to select what the caller saw; a layer that shifts hue would
otherwise move its own selection.

**The rasteriser** (`mask_raster.rs`) is a scanline fill over 16 sub-scanlines
per pixel row: exact in x, quantised to `1/16` in y, so a pixel wholly inside is
exactly `1.0`, wholly outside exactly `0.0`, and a rectangle on pixel boundaries
is exact — which lets masked grades be compared byte for byte with unmasked
ones. **The feather sums exactly**: three box passes per axis in fixed point
(`i64` over 2^28, one rounding per pass), so a sample is a function of its taps
alone (not of where the line began, the thread count, or frame versus region);
within 1e-6 of the running-`f32` filter (kept as a test reference); values
below `1e-6` snap to zero, so a plane's support is exactly the filter's reach.

**Memory.** One `f32` plane per mask plus one scratch plane (two `i32` planes
while a feather runs, one luminance plane while a luma-guided refine does,
three interleaved colour planes while any other refine does, plus the method's
own: EdgeSnap's band labels and gradient, the solver's grid, matting's
per-window inverses over the band), never a second image; a `Range` component transforms a 64 K-pixel window at a time. A layer
that needs its input kept borrows the one scratch buffer `run` owns, so N layers
cost one extra image. A `Masked` group crops to its mask's measured support,
**padded by its ops' reaches added** (`PlannedOp::reach`, item 82; sound because every
spatial op sums exactly, item 18):
`a_group_with_a_spatial_operation_crops_by_its_reach_and_changes_nothing`.
`Denoise` and `Dehaze` measure what they are shown (reach `usize::MAX`), so they
keep a group on the whole frame. `MaskReport::ran_over` says which rectangle
the work covered.

**A group crops on the device too** (`grading.rs`), by the same
`MaskPlan::work_rect` and the same added reaches (`grade_run::group_reach`):
the rectangle is cut out of the picture, the ops run on it as
`window.sub(rect)`, and it is mixed back through the mask's plane; nothing
outside it is written. The plane is made on the device, too late to size the
dispatches, so its support is not measured: `MaskPlan::marks` bounds it from
what the shapes state (a polygon's points, a gradient's ramp, the brush's
segments, a raster's or a depth map's own non-zero samples, which the device
uploads as they are), grown by the edge controls. A key, a wand, edges, a
refine and any inversion mark the whole frame, so such a group is cut only
where an `Intersect` with a bounded shape holds it in. The rectangle is never
smaller than the CPU's and may be larger
(`what_a_mask_marks_holds_every_pixel_it_selects`;
`tests/gpu.rs::a_masked_group_runs_where_its_mask_is_and_gives_the_whole_canvass_bytes`).
The mask's own plane is still made over the whole picture, and a masked layer
is not cropped on the device.

**A masked layer crops too** ( `LayerPlan::work_rect` in
`grade_run.rs`). A layer with a mask runs its stages, its composite and the
guard's steps only over its mask's exact support grown by its stages' reaches
added (stages and ops one after another), by the group's rule
(`MaskPlan::work_rect`, cropped below 70% of the buffer): the rectangle is
cut out, the stages run on it as `window.sub(rect)`, it is composited against
the input's same rectangle with the plane's, and written back; nothing
outside it is read or written, and no full-frame scratch copy is made. Outside
the support the composite's weight is exactly 0, so those samples are the
input's whether the stages saw them or not; inside, every op has its window,
so the bytes are the whole-frame run's
(`a_masked_layer_runs_over_its_support_and_keeps_the_whole_frames_bytes`:
through Multiply in sRGB, opacity, a feathered mask, the master's guard and a
group inside, at 1 and 8 threads and over a window;
`tests/masking.rs::a_masked_layer_runs_over_its_support_and_writes_the_whole_frames_bytes`).
The guard's record of the rectangle's pixels is cut from the frame's, kept
as the stages move it, and the step after the composite runs over the
rectangle against the input's cut record; its bits are pasted back into the
frame's record (`paste_bits`). Outside the rectangle every sample is the
input and every marked pixel a colour (a pull lands on the range's edge
within `GUARD_TOLERANCE_XY`), so the whole buffer's step would pull nothing
there. What is still whole-frame under `Master`: the guard's record itself,
made once per grade by the first guarded layer (one pass), and the sanity
check after the composite (`checks.pixels`, a read-only pass). A measuring op
(Denoise, Dehaze; `usize::MAX`) keeps the layer on the whole frame, and so do
`Inspect::GroupMask` (its plane is the output) and `Inspect::LayerMask`
(`an_inspected_masked_layer_runs_over_the_whole_frame`, `tests/inspect.rs`). Reported: `GradeLayerReport::mask.ran_over` is the rectangle (the
whole frame or window when not cropped); `clamped_samples`,
`qualifier_coverage` and the stage steps' `guarded_pixels` count over it, as a
group's always have (a sample the mask discards is not counted; the
composite's clamps count only the pixels it reaches either way).

### Overlays

`ConvertRequest::overlays` (`src/color/overlay.rs`) composites pictures — a
watermark, a logo, a caption the host rendered — onto the output. Each is read,
decoded (any `RasterRef` format, above), colour-resolved like a source
(PQ/HLG refused), taken to linear light
and fitted at plan time; its rectangle is normalised to the *output* (`x₀ =
round(x × W)`, width `round(width × W)`, height from the aspect) and must lie
inside it. In the graph each overlay lowers to `Still` (in
`Resources::stills`; untagged is sRGB) → `Transform3` → `Place` → `Composite`
in output pixels, after framing, the resize and output sharpening
([graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs)), so it
is never resampled with the picture and never graded; linear resampling is
unconditional. Coverage is `opacity × α`; the blend is a layer blend
(`plan_blend`, its range rules, `grade_run::blended`); without output alpha
`Cb + αs(B − Cb)`, with it W3C source-over-with-blend. In an HDR pipeline the
picture's 1.0 is the working white. Grey on colour is three equal channels;
colour on grey is refused. Refused on the bitstream copies, RAW → DNG, with
`inspect`, a `region` or `Resampler::Ai`, and an empty list. The overlay
composite node's line is in `RenderReport::nodes`. `tests/overlay.rs`.

### Output sharpening

`ConvertRequest::output_sharpen: Option<OutputSharpen { space: GradeSpace,
sharpen: Sharpen }>` lowers to a `GradeOps` node with one `Sharpen` op after
framing and `Resample`, before overlays and the sink, so a watermark is never
sharpened and the result rounds once at the sink ([graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs)).
Its line is the node's `NodeReport.detail` (radius in output pixels). Refused:
`region`, `inspect`, `Resampler::Ai` (`Unsupported "output sharpening"`), the
bitstream copies and RAW → DNG. Amount 0 does not enter the stage at all, so
it is byte-identical to `None` on the same float path (the sRGB round
trip from PixlRGB is not the identity in `f32`). `tests/output_sharpen.rs`:
after a 4× downscale it raises fine detail > 1.3×.

### Additive colour (`GradeOp::AddColour`, `GradeOp::Fill`)

`AddColour { colour: Rgb, space: ColourSpaceRef, amount }` (maths on the type):
`v_c + amount × c_c`, `c` moved at plan time out of `space` into linear working
(relative, no BPC; PQ/HLG through its transfer at the pipeline's white) and into
the stage's space as the stage enters it (`grade_run::colour_for_stage`). The
stage decides what adding means: light in `LinearWorking` (unbounded; headroom
in an HDR pipeline), a lift of code values in an `Encoded` stage. A mask places
it (`v + w a c`), so outside a mask is bit-identical; a zero addend is skipped
(−0.0); amount 0 or black is the identity. The line states the luminance added
(`amount × Y(c)`). `Fill { colour, space }` sets every sample to the colour —
the other input of a layer's blend (Multiply filter, Screen wash, SoftLight
tint), or paint through a `Masked` group. Refused: a negative or non-finite
component or amount (`….colour.r`, `….amount`), a coloured colour on one channel
(`….colour`: at validate when `pixel.channels` says grey, at plan otherwise), an
HDR `space` or stage outside an HDR pipeline (`Unsupported "colour in an hdr
space"`). A skin complement `(0, R − G, R − B)` neutralises exactly in the
stage's own space (`Encoded`) or in `LinearSrgb` (`LinearWorking`), not when
taken on code values and added in light (`tests/additive.rs`). No luma weight:
a `Range` mask on luma does it. CLI `--add-color r,g,b,a`.

### Edges, defringe, lateral CA measured (`mask.rs`, `effects.rs`, `src/lateral_ca.rs`)

**`MaskShape::Edges(EdgeKey { sigma, low, high })`**: coverage `smoothstep(low,
high, e)`, `e = √(2π) σ |∇(G_σ ∗ L)|` (`σ = sigma × shorter side` px, central
differences, mirrored edges; `detail::edge_plane`). The factor makes `e` a
luminance step's own height at any resolution (`tests/fringe.rs` holds a 0.5
step at two resolutions), so `low`/`high` are step heights. `L` is the
luminance in `Mask::space`, so it needs the space. Ranges: sigma 0.0001–0.05, 0
≤ low ≤ high ≤ 10. A region is exact with a margin of `⌈3σ⌉ + 1` px (added to
`feather_support`).

**`GradeOp::Defringe { purple, green: FringeBand { hue: KeyBand, amount },
edges: EdgeKey }`** (`effects::defringe`): `d = E × max(purple.amount × H_p,
green.amount × H_g)`, `v_c = L + (1 − d)(v_c − L)` — luminance kept, chroma
reduced; `d = 0` is bit-identical. `PlannedOp::reach = edge_reach(σ_px)`.
Refused on grey. A purple object's own rim against grey is defringed (as
Lightroom's); green catches foliage edges, which is why hosts default it to 0.

**`ImageAnalysis { analysis: LateralCa { geometry: LensGeometry, model: Scale
| Poly3, planes: ChannelPlanes } }`** — pure on its input graph image (linear
PixlRGB, whole, at the origin, SDR; an HDR image is refused by `inputs`).
Measured where `LensCorrection` applies CA: the *uncorrected* picture in the
planes `planes` names (stated in the answer). `Frame`: the graph image's own
primaries (PixlRGB; a developed RAW on Develop or EmbeddedPreview; Scene refused
by `raw`). `Camera`: a developed RAW's camera planes carried on the
image (`ImagePlanes::Camera`), Develop and Scene; refused by `planes` on any
image in `ImagePlanes::Frame`. Non-matrix ICC, HDR, grey and an applied gain map
are refused either way.
Method: radial edges on a grid of green's gradient (top 20 000), red and blue
cross-correlated along the radius (±2.5 px in quarter pixels, ≥ 0.8, parabola
refined); `Scale` fits `s = (k − 1) r`, `Poly3` fits `s/R = (v − 1)ρ + cρ² +
bρ³` (refused for an anisotropic `Focal` unit); refitted once without `3 ×
1.4826 × MAD` outliers. Measured: a planted 1.002/0.9985 comes back
1.002024/0.998462; the CR2's red 1.501 → 0.397 px in `Frame`.
