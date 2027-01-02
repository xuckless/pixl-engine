# The checks between stages, and the NaN-source audit

What PIXL guarantees about the numbers in its float pass, what checks it,
and every place a non-finite value could come from with what was done about it. The audit was made by reading the code on dev 27df207 (two
audits, one of `src/color/` and one of everything else, plus a hand check
of the rows marked ✓); its line numbers are 27df207's.

## The contract

- **Every sample a graph makes is a number.** After every graph node (on the
  CPU and on the GPU), and after every op of a grade inside a `GradeOps` node,
  `src/sanity.rs` looks at the value once: the value covers its planned
  rectangle exactly, every sample finite, every alpha and coverage in `0..=1`,
  and scalars/transforms finite. A failure refuses the render with
  `PixlError::Invariant { stage, detail }` and nothing is written; `stage`
  names `nodes[<uid>]` (or `grade` for a grade op).
- **The detail names the first bad sample**, by run order, so it is the
  same at any thread count: `"+inf at pixel (x, y) channel c; n sample(s)
  not finite"`. When a grade op made it, the detail leads with the op's
  field: `grade.layers[0].stages[1].ops[2]: …` (a masked group's op
  `….ops[2].ops[0]`, the SDR rendition's `sdr.grade.…`, a layer's
  composite `grade.layers[0]`). A host maps that path to its own layer and
  op list.
- **Each check that ran is a `CheckReport`** in a render's `checks`
  (`RenderReport::checks`, so `ConvertGraphReport::render.checks` for
  `convert`): `stage` (the node field `nodes[<uid>]`, or `grade`), `op` (the
  grade field path above, `None` outside the grade), `samples`, `check_us`
  (microseconds, the one µs field in a report). On the GPU the check runs on
  the device ("On a GPU session", below) and its counters are read before any
  readback and at the end.
- **A check never changes a sample.** One read-only pass on `par`: each
  run of samples is folded whole, with no early leaving (the largest of the
  bits without their sign; for `0..=1`, both compares, false for NaN), which
  vectorises; only a run with a hit is searched for its first bad sample.
- **Cost (S1, 2026-10-07, 24 MP, `--cpus=8`, 8 threads, median of 3,
  a six-op grade):** 1.54% (Develop → JPEG), 1.89% (Scene → Master → F16),
  1.78% (JPEG → JPEG) of the convert's wall time, against a 3% budget set
  before it was measured. Checking per stage only was 0.41 / 0.94 / 0.52%;
  per op fits, so per op shipped and there is no stage-only mode or
  bisect. `tests/sanity_cost.rs` (ignored) measures it again.
- **The cost is per check, not per op's work** (the flame-graph audit,
  2026-10-08, pinned, 8 threads): about 7 ms a check at 24 MP (7 × 72 M
  samples in 49 ms, about 41 GB/s, so the check runs at memory speed). A
  grade of cheap ops shows the same milliseconds as a larger share: S1's
  look 2.24%, `sanity_cost.rs`' six-op grade 1.64%. A grade of only cheap
  ops could come near the 3% bar.
- **On a GPU session the check runs on the device** ([graph.md](graph.md),
  "The GPU executor") on each wanted output and each value a CPU node reads
  back (on every node when validation is on), and on a cached value not yet
  checked, in the first render that reads it: one kernel reads the node's
  buffer for the first sample that isn't a number (its index by `atomicMin`,
  so the same on every run), and a failure is `Invariant` naming the node,
  the pixel and the channel. Inside a grade node the ops run back to back, so
  the op that made it is not named; the same render on the CPU names it. The
  parity bar holds each kernel to the CPU's op as well; it is extra to the check, not instead of it.
- **Files hold numbers.** A float file (TIFF, JXL, a master cache, a
  DNG's raster) that holds a NaN or an infinity is refused at its first
  bad sample (`Decode`), never zeroed or clamped for the caller.
- **A host rule:** catch `Invariant`, keep the user's edit, and tell them
  which adjustment produced pixels that are not numbers; never retry with
  the op dropped ([integration.md](../integration.md)).

`tests/sanity.rs` holds it: every op at both ends of its range (and
Playroom's saved values past them) on a frame of −0, a subnormal, 1e-8,
4, 1e4 and ordinary values, through SDR, the master and HDR, ends finite
or refused; an infinity is named by the op's field; the checks are
reported and the same at any thread count; the file refusals.

## How the audit was decided

**Tiers:**
- **T1:** reachable with a legal request or a well-formed file. Fixed, each by a stated clamp or a refusal by field.
- **T2:** an op or request parameter checked only for finiteness, where a
  finite but extreme value overflows. **No bound was added** (2026-10-07:
   refuse only what is already broken today). A saved Playroom
  look must never become a refusal, and Playroom saves values past every
  bound the plan proposed: contrast down to −0.2
  (`compile.ts:1161`, unclamped), mixer coefficients up to 28 696
  (`compile.ts:358–403`, the mixer's scaled calibration), and custom
  layers carry free JSON into saved projects (`EngineReport.tsx:76–115`;
  `recipe.ts:616` loads it unclamped). **A T2 row is covered by the
  per-op check**: an extreme value that overflows is refused as
  `Invariant` naming its op, and the host rules (HR-0.18-6 onward) ask
  Playroom to stop saving such values.
- **T3:** reachable only with sample values far outside any picture (|v| ≳
  1e19, or near f32::MAX). Not fixed in place: the stage check refuses it
  as `Invariant`, which is what the check is for.

**The enhance chain** needs no row of its own: a model step's input is
clipped into `0..=1` (`clamp_unit`, counted in `input_clipped`), its
output clamped into `0..=1` with NaN → 0 (`output_clamped`), and the
stage's ingest and egress checks surround it. The step's report also counts what the model answered that was not a number
(`ModelStepReport::non_finite`, row E1).

## Files: non-finite data accepted silently

| # | file:line | source | trigger | tier | done |
|---|---|---|---|---|---|
| F1 | decode/tiff.rs:72 ✓ | float TIFF samples kept as they are | NaN/±Inf in the file | T1 | refused (`Decode`, first bad pixel and channel, the count) |
| F2 | decode/jxl.rs:184, 401 | float JXL samples | same | T1 | refused, as F1 |
| F3 | decode/jxl.rs:648 | `intensity_target > 0` only | +Inf in the file | T1 | a non-finite `intensity_target` refused; a finite one kept as before |
| F4 | dng/read.rs:1701, 1796 | f16/fp24/f32 DNG tile samples | NaN/±Inf | T1 | refused on the assembled raster (`Decode`, format `Raw`) |
| F5 | dng/read.rs:1001–1083 | BlackLevel/WhiteLevel as FLOAT/DOUBLE: `max` drops NaN, so `range` = +Inf passes | NaN/±Inf levels | T1 | any level or delta not finite in f32 refused, naming the tag |
| F6 | dng/read.rs:1091 → raw_scene.rs:662 | BlackLevelDelta: `w − b` = Inf − Inf, or 0 in f32 | huge deltas; `check_levels` missed delta rows and columns | T1 | `check_levels` takes each position's worst delta row and column |
| F7 | dng/read.rs:752 | `normalise` ran before `check_levels` (OpcodeList2 path) | F5/F6 with OpcodeList2 | T1 | `check_levels` before `normalise`, and before the DNG writer scales |
| F8 | master_cache.rs:261, 427 | cache pixels and nits not checked | a damaged or edited cache | T1 | pixels as F2 (the cache is read through the JXL reader); non-finite nits make the record damaged |
| F9 | dng/read.rs:337 | BaselineExposure non-finite | file | T1 | read as none (0) |
| F10 | enhance/jpeg.rs:945 | DQT step 0, so `wk` = Inf and Inf·0 = NaN | an invalid JPEG | T1 | refused (`Decode`): T.81 does not allow a step of 0 |
| F11 | ai/embedding.rs:417, 432 | embedding tensors not checked | NaN bytes | T1 | refused at parse, naming the tensor and index |

## RAW and DNG

| # | file:line | source | trigger | tier | done |
|---|---|---|---|---|---|
| R1 | raw/develop.rs:121 | Develop's 3-colour matrix had no `is_finite` (Scene's has) | a ForwardMatrix row summing to 0, a singular inverse | T1 | refused (`raw.calibrate`) |
| R2 | raw/profile.rs:487 | `v·D50/sum` with sum 0 | DNG ForwardMatrix | T1 | caught by R1's check on the made matrix (and Scene's own) |
| R3 | raw/develop.rs:154, raw_scene.rs:295 | multiplier ratio overflows f32 | neutral `[1e30, 1, 1e-30]` | T1 | refused (`raw.white_balance`) on a multiplier not finite and positive |
| R4 | raw_scene.rs:131 | `n = (x − .332)/(.1858 − y)`, so 0/0 or −∞ + ∞ | y = .1858 exactly | T1 | McCamy at its epicentre takes the end the cubic heads for (1000 K or 50 000 K); no refusal |
| R5 | raw/develop.rs:404, 257 (the 94b knee) | NaN counted as a highlight change | upstream NaN | T1 | no change: every way in now holds numbers, and the ingest check runs after |
| R6 | raw/develop.rs:236 | `clamp … as u16`, NaN → 0 | uncalibrated path plus upstream NaN | T1 | the audit's line was wrong: Develop casts to u16 before the colour pipeline, so the ingest check cannot see it; covered by R1 and R3 upstream |
| R7 | raw_scene.rs:403–420, 492 | Clip lets NaN through | upstream | T1 | check |
| R8 | raw/look.rs:577 | non-finite pixel skipped silently | Lift on +Inf | T3 | check |
| R9 | raw/exif.rs:222–237 | `1/shutter as u32` saturates | subnormal shutter | T1 | a value whose rational would not fit a u32 is left out |
| R10 | dng/opcode.rs:657, 899, 994, 1029 | `x·gain` → −Inf | gain/scale near f32::MAX | T2 | no bound; the ingest check refuses it |
| R11 | dng/lens.rs:298, 333, 488, 511 | f64 → f32 Inf; 1×1 area gives m = 0 | OpcodeList3 coefficients; a degenerate area | T1 | the opcode is left out (optional) or refused (required), stated in its line |
| R12 | dng/write.rs:133–160, 752, 787 | `to_srational` non-finite → 0/1, saturates | bad levels on Encode::Dng | T1 | `check_levels` first; every matrix, neutral and level must be a rational a DNG holds, or `Encode` refuses naming the tag |
| R13 | raw_scene.rs:532, bands.rs:519–631 | overflow near f32::MAX | R3-sized multipliers only | T3 | fixed upstream by R3 |
| R14 | demosaic/* | divisors guarded; NaN input spreads | upstream NaN | — | check |

## Gain maps

| # | file:line | source | trigger | tier | done |
|---|---|---|---|---|---|
| G1 | gainmap/mod.rs:85–109 | `check()` had no magnitude bound | a tmap with `gain_map_max` past ~128 stops | T1 | every read map's gains and headrooms within ±64 stops (`READ_STOPS_MAX`), else `Metadata`. 64, not the 32 proposed: a file-side bound, and no file in the corpus is near either |
| G2 | gainmap/apple.rs:48–60 | Apple metadata never went through `check()` | maker48 negative, XMP headroom 3.4e38 | T1 | through G1's `check()` |
| G3 | request.rs:2967 | `gain_map.headroom_stops` has no upper bound | request | T2 | no bound; the gain map check refuses a broken map |
| G4 | gainmap/write.rs:185–204 | NaN master pixel becomes min gain | upstream NaN | T1 | check (the egress check runs before `make`) |
| G5 | gainmap/write.rs:241 | ceiling ≤ 0 makes the span NaN | upstream only | T1 | the made map's `check()` refuses it (`Invariant`, stage `gain map`) |
| G6 | gainmap/iso.rs:163–196 | `(v·1e6) as i32`: gamma < 5e-7 written as 0, > 2147.48 saturated | `encode.gain_map.gamma` | T1 | refused outside 0.000001–2147, the range ISO 21496-1 stores (narrower than 0.01–100 would have refused saved values) |
| G7 | encode/jxl.rs:309, heif.rs:362, png.rs:126 | Inf peak → Inf / 65535 / u32::MAX in clli, cLLI, intensity_target | F3/F8 | T1 | no sink guard: every source of a written peak is now finite — (1) a JXL `intensity_target` is refused when not finite (F3); (2) a cache's nits make it damaged (F8); (3) HEIF's clli and PNG's cLLI are integers on read; (4) the request's `hdr.peak_nits` is validated finite |

## Geometry, retouch, analysis

| # | file:line | source | trigger | tier | done |
|---|---|---|---|---|---|
| L1 | lens.rs:517, 804 | `RadiusUnit::Focal` with no lower bound | x = 1e-40 | T2 | no bound; L3's NaN-aware checks refuse the result |
| L2 | lens.rs:1308, 1874 | `g` = +Inf passes the plan check | huge k | T2 | no bound; check |
| L3 | lens.rs:1783, 1817 | `det <= 0` and `max` NaN-blind | huge positions | T1 | `!(slope > 0)`, `!(det > 0)` fold; a NaN stretch is infinite (refused as minification) |
| L4 | lens.rs:2144 | `det.abs() < 1e-12` passes NaN | degenerate camera planes | T1 | `!(det.abs() >= 1e-12)` |
| L5 | lens.rs:1286, warp.rs:83–323 | NaN position | from L3 | T1 | fixed by L3 |
| L6 | warp.rs:395, resize.rs:573 | unpremultiply by alpha > f32::EPSILON | lobes leave alpha near 1e-7 | T1 | divided only from 1/65535 (`UNPREMULTIPLY_FLOOR`); below, colour 0. **Not counted:** below 1/65535 the alpha is 0 at every integer depth, so no output shows the colour |
| L7 | upright.rs:356–367, 420 | 0/0 angles; `NaN.abs() > 80` is false | a fitted ray (±1,0,0) | T1 | NaN-aware bound: refused as beyond what a Transform takes |
| L8 | upright.rs:841, retouch/suggest.rs | NaN survives `clamp` | upstream NaN | T1 | check |
| L9 | lateral_ca.rs:470–510, 260 | `total_cmp` ranks NaN highest; Inf coefficient | NaN profile; L1 | T1 | a non-finite correlation is 0; a fit not finite in f32 refused (`geometry`) |
| L10 | retouch/mod.rs:1503 → heal.rs:451 | one NaN ring pixel makes a spot NaN | upstream NaN | T1 | check |
| L11 | retouch/fill.rs:280–713 | f32 SSD overflow | \|d\| ≳ 1.8e19 | T3 | check |
| L12 | measurement code | NaN binned as black; NaN stats | upstream NaN | T1 | a graph node's output is checked after the node (`Invariant` naming `nodes[<uid>]`), so a `Measure`/`ImageAnalysis` node never sees a non-finite sample |
| L13 | ai/frame.rs:569, concept.rs:855, prompt.rs:945 | ±Inf logits; NaN scores, NaN IoU | a model's answer | T1 | refused (`Model`, stage `run`), naming the tensor and index |

## Colour and grade (`src/color/`)

| # | file:line | source | trigger | tier | done |
|---|---|---|---|---|---|
| C1 | smoothing.rs:317 ✓ | `ℓ` uncapped, so g = Inf | wide gamut, tiny luma, big op | T1 | ℓ held at ±64 stops, counted with `floored` |
| C2 | smoothing.rs:323, 343, 210 | 0·Inf, Inf − Inf | from C1, C3 | T1 | the filtered ℓ′ held at ±64 too (the filter is not a convex mean) |
| C3 | smoothing.rs:89 | ε underflows: 0/0 in a flat cell | `smoothing.strength` ≲ 2e-3 | T2→T1 | ε floored at 1e-8 (`EPS_MIN`); no refusal |
| C4 | smoothing.rs:400 | `dehaze_hold` passes NaN | from C2 | T1 | fixed by C1 |
| C5 | detail.rs:866 ✓ | `box_fixed` clamps ±2^28, uncounted | \|I\| > 16384 in a guided filter | T1 | **not counted**: a count is a branch in the box mean's innermost loop. The limit was ±16384, which the filter's squares passed at \|I\| > 128 (an exposure push reaches it); ±2^28 is that squared |
| C6 | detail.rs:487 ✓ | `ya` not floored; PixlRGB's blue weight is negative | a blue atmospheric light | T1 | `ya` below `DEHAZE_MIN_LIGHT`: nothing done, said in the line |
| C7 | detail.rs:573 | `t` at the 0.1 floor uncounted | dense haze | T1 | counted in the line ("held there at n px") |
| C8 | denoise.rs:757 ✓ | the key's i64 sums overflow at \|key\| ≳ 3e10 | an HDR key | T1 | the key held at ±2^14 (`KEY_LIMIT`); the op's line counts the pixels past it; unit test at 1e12 |
| C9 | grade_run.rs:2168, 2605, 2746 | `2^exposure`, Inf at ≥ 128 | finite-only | T2 | covered by the per-op check, no bound |
| C10 | grade_run.rs:2608–2629 | lift/gain, gamma, contrast, saturation overflow | finite-only | T2 | covered by the per-op check, no bound (Playroom's contrast −0.2 stays legal) |
| C11 | grade_run.rs:3148, 3167; grade.rs:976 | spline Δx subnormal; **ParametricCurve splits 1.4e-45 / 1−2⁻²⁴ give 0/0** | legal values | T1 | refused: control points closer than 1e-6 (`CURVE_DX_MIN`), and splits whose points come that close. 1e-6, not the 1e-4 proposed: Playroom spaces points 1e-4 apart, and 35% of its pairs are below f32(1e-4); no bound on `y` |
| C12 | grade_run.rs `luminance_move` | refine `(s(y) − f0)/y`, y → 0⁺ (and `LumaPrimary`'s, the same function) | negative blue luma | T1 | y floored at 1e-6, counted in `clamped_samples` |
| C13 | grade_run.rs:3336, 3342, 2439, 2398 | CDL, mixer rows, AddColour unbounded | finite-only | T2 | covered by the per-op check, no bound (Playroom's mixer saves up to 28 696) |
| C14 | effects.rs:221–272 | Vignette centre/half_size overflow | finite-only | T2 | covered by the per-op check, no bound |
| C15 | hdr.rs:94–202 | HLG γ ≤ 0 below ~2.2 nits | `hdr.peak_nits` in (0, 10 000] | T1 | γ held at ≥ 0.5 (`HLG_GAMMA_MIN`), the formula's value at about 21.5 nits; nothing changes above that. No refusal: a peak from a file's clli or a typed export peak must not become one |
| C16 | hdr.rs:125 | subnormal yd: gain 0, so c/0 | yd ≲ 7e-43 nits | T1 | yd below the least normal f32 is black; not counted (no output shows it) |
| C17 | hdr.rs:397, 458 | Hable Inf/Inf at x > 4.8e19 | extreme | T3 | check |
| C18 | perceptual.rs:148 | `pq_nits` denominator ≤ 0 for ICtCp ≳ 1.99 | extreme | T3 | check |
| C19 | pixlrgb.rs:303 | the step guard's `after` left NaN | upstream NaN | T1 | zeroed, as `clip` does |
| C19g | gpu/guard.wgsl | the step guard on a GPU session | upstream NaN | — | left as it is, uncounted, for the final `grade (gpu)` check to refuse: on the CPU the op's own check refuses a NaN before the guard sees it, so zeroing it on the device would render what the CPU refuses. The guard's decision (colour or not) runs in double-single (about 48 bits), the CPU's f64 decision but within about 1e-14 of the tolerance line; its pull is f32 |
| C20 | lut.rs:378, 448 | subnormal domain range: inv = Inf | a .cube DOMAIN | T1 | a domain narrower than 1e-6 refused (`lut`, `DOMAIN_MIN_RANGE`) |
| C21 | lut.rs:415–710 | ScaleHeadroom tiny DOMAIN_MAX; ExtendSlope `t` unclamped | .cube | T1 | DOMAIN_MAX below 1e-6 refused for ScaleHeadroom; ExtendSlope's `t` held at ±2^14 domains (already counted in `beyond`) |
| C22 | cms.rs:1313, 1358 | out-of-segment → −1e22 (lcms parity) | r > 1e16 | T3 | check |
| C23 | dither.rs:43–75 ✓ | NaN → code 0; F32 written as is | upstream NaN | T1 | check (egress checks before `quantise`; the F32 output is checked) |
| C24 | hdr.rs, denoise.rs, detail.rs, master.rs | overflow near f32::MAX only | extreme | T3 | check |
| C25 | encode/pixels.rs:41 | F16 of \|v\| > 65504 → ±Inf | unbounded F32 | T1 | refused (`encode.sample`), naming the pixel and channel |
| C26 | smoothing.rs `field` | `in_k / Y_in` unbounded once `Y_in` cancels (mixed signs): ℓ ≈ 16 stops at the floor, `Δc` ≈ 1e4, finite but spread a reach wide as blobs | a wider source's saturated colour in a P3 stage | T1 | at an input with a channel below 0, `apply` takes ℓ = 0 (`Δc = out − in`, the guide `Σ w·\|v\|`), `transfer` measures both lumas as `Σ w·\|v\|`, and the Decision copy (`smooth_chroma`) takes its chroma about the same; counted in the line ("N with a negative channel"); every other pixel bit for bit |
| C26b | smoothing.rs `field`, `apply` | a pixel near zero (an additive op takes `Y_out` to 0 from a positive input: Tone's Shadows/Blacks, a negative lift): ℓ ≈ −17 stops beside −1; the guided filter's fit, not a convex mean, extrapolated `ℓ'` to about +5 stops on the pixels around it (gains of 26–31, Playroom's measure), finite but white (E63: 798–19 019 whitened pixels on a test photo) | Tone, ColourGrade, Qualifier with Shadows/Blacks/lift below 0; a lift from near black | T1 | E63: at an output channel below 0, a luma below 2^−12 or a change past 4 stops, `apply` (ℓ filtered) and `transfer` take ℓ = 0 (`Δc = out − in`); the filtered `ℓ'` is held in the range of `ℓ` over the filter's footprint (frame-anchored cells, inside `reach`); counted in the line ("N near zero", "N with the smoothed gain held"); Dehaze (ℓ never filtered) unchanged |
| C27 | grade_run.rs `apply_vibrance`, `apply_hsl_bands` | clamped their input at 0 for the HSV read (counted in `clamped_samples`), so the out-of-gamut part was lost before Full HDR's gamut step, and a smoothed op handed it back | negative input | T1 | the clamp removed. Both decide on the in-gamut copy; Vibrance scales the signed sample about its luma, HslBands adds `gain · min(v_k, 0)` back. Nothing is floored, so nothing is counted |
| C29 | glow.rs `halation`, `bloom` (E41, E42) | a huge excitation or picture through three box means | an HDR highlight or a float source's 1e4 | T1 | the box mean's samples are held at ±2^28 (C5), so the glow is at most `amount × c × 2^28`: finite. The knee's `smoothstep` at `softness` 0 is a step, never 0/0. Covered by the per-op check; `tests/sanity.rs` runs both at their range ends |
| C30 | effects.rs `grain` (E43) | a stated response curve's weight; the colour axes' `unit` | a curve with `y` past 2; a luma whose axis has length 0 | T1 | `y` refused outside `0..=2` (`….response.Curve.points[i].y`), the curve monotone between points, so `w` stays in `0..=2`; an axis of length 0 (no RGB luma does that) is taken as 0, never divided by |
| C31 | perceptual.rs `PlannedDensity::apply` (E44) | `pq_nits(i) × 2^(−stops)`, `stops` within ±1 | extreme, as C18 | T3 | as PerceptualHsl: a non-finite result leaves the pixel as it was; a chroma below 1e-4 is not moved |
| C28 | grade_run.rs `apply_primary` (gamma, hue shift), `apply_curves` (hue curves) | the hue steps clamped their input at 0 for the HSV round trip, and the gamma floored a negative before its power (both counted in `clamped_samples`) | negative input, or a negative made earlier in the op (saturation, contrast) | T1 | the hue steps rotate the in-gamut copy and add the part below 0 back (`rotate_in_gamut`); `hue_vs_saturation` scales the signed sample; the gamma is the identity below 0. `Ctx::clamp_non_negative` is gone. NaN-free: no power or HSV read sees a negative |
| C29 | grade_run.rs `apply_curves` (`hue_vs_luma`, 0.21.0, E71) | `2^(y·w)` overflows to ∞ for a finite `y` ≳ 128 stops | finite-only | T2 | covered by the per-op check, no bound (as C9) |
| C30 | grade_run.rs `apply_luma_primary`, `gain_balance_gains` | lift/gain/gamma overflow (as C10); a gain balance's white outside the stage's primaries (sRGB at 1667 K: blue −0.07) would make a negative or infinite gain | finite-only; legal Kelvin and tint | T2 / T1 | lift/gain/gamma: covered by the per-op check, no bound. The gain balance: refused at plan by `….temperature_kelvin` (or `….tint` when the untinted white is inside) when a channel of the stated white is ≤ 1e-6 |

## Enhance

| # | file:line | source | trigger | tier | done |
|---|---|---|---|---|---|
| E1 | ai/runtime.rs, ai/mod.rs `unpack` | a model's NaN or ±Inf output became 0 or a bound, counted only with the overshoot | a model misbehaving on a picture | T1 | `ModelStepReport::non_finite` counts them (also in `output_clamped`); `ModelStepReport` covers model and upscale steps |

Already safe (no row): the masks (gradients, rasteriser, Refine at ε ≥
1e-6, depth); the overlay's `/a_out`; white balance; `cms::invert`; the
master's guards and `final_guard`; PQ and ToneScale; HSL in stops (gain
[0.5, 2]); the 94b knee itself; the Dehaze toe; the denoise garrote and
shape; framing; the flat-field gain.
