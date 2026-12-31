# Grade ops

Up: [index](index.md). Related: [masks](masks.md), [GPU](gpu.md), [regions and inspection](regions-inspect.md).
Full docs: docs/engine/grading.md (every op's maths), the doc comment on each type in src/color/grade.rs (ranges, identities). Examples: tests/grading.rs, tests/effects.rs, tests/looks.rs, tests/log_space.rs, tests/additive.rs.

Every panel of a RAW converter is an op already, with its maths stated and its identity bit-exact. Find the op below before writing any per-pixel code.

## The op set

Use: `GradeOp` (src/color/grade.rs), `Primary`, `LumaPrimary`, `Tone`, `WhiteBalance`, `GainBalance`, `Vibrance`, `Curves`, `ParametricCurve`, `CurveReach`, `HslBands`, `Cdl`, `Denoise`, `Sharpen`, `LocalContrast`, `Dehaze`, `Vignette`, `Grain`, `Halation`, `Bloom`, `Density`, `ColorGrade`, `LogWheels`, `ChannelMixer`, `Defringe`, `AddColor`, `Fill` (src/color/grade.rs; most are typed in bindings/node/types.d.ts).

Each op is `{ Name: { ...fields } }`. State every field, a nullable one as `null`; only `Curves` lets an unused curve be left out (types.d.ts marks them optional).

| Op | What | Fields that matter |
|---|---|---|
| `Primary` | exposure, lift/gamma/gain per channel, contrast, saturation, hue | `exposure` (stops in a linear stage only), `contrast_pivot` (0.18 linear, about 0.435 sRGB) |
| `LumaPrimary` | master (Y) lift/gamma/gain with a luminance mix | `mix` 1 moves luminance only, 0 is per channel |
| `WhiteBalance` | temperature and tint as a chromatic adaptation | `temperature_kelvin` 1667–25000, `tint` ±0.1; linear stage only |
| `GainBalance` | Temp/Tint as per-channel gains on encoded values | `hold_luminance` |
| `Tone` | highlights, shadows, whites, blacks | `base` (texture-keeping, below), `smoothing` |
| `Curves` | master, RGB, hue/sat/luma curves | each curve `{ points: [{ x, y }] }` or null; all null is refused |
| `ParametricCurve` | four region sliders over three splits | `reach` required: `'HalfGap'` or `{ Range: r }` |
| `HslBands` | Lightroom's eight-band HSL | per band `{ hue, saturation, luminance }`, `smoothing` |
| `PerceptualHsl` | the same bands in ICtCp, even steps across hues | takes the `HslBands` record |
| `Vibrance` | saturation weighted to muted colours | `skin_protection` |
| `Qualifier` | key by hue/sat/luma, apply a `Primary` through it (Point Color) | `key` (`HslKey`), `correction`, `smoothing` |
| `ColorGrade` | shadow/midtone/highlight/global wheels | `blending`, `balance`; run in an `Encoded` stage |
| `LogWheels` | shadow/midtone/highlight/offset RGB offsets | `low_range`, `high_range`, `transition`; refused in linear light, meant for a log stage |
| `Cdl` | ASC CDL slope, offset, power, saturation | as the ASC specifies |
| `ChannelMixer` | 3 × 3 matrix (mixer, calibration primaries) | rows `red`, `green`, `blue` as `Rgb` |
| `Lut` | a `.cube` 1D or 3D LUT | `lut` (`{ Path }` or `{ Cube: text }`), `amount` 0–1, `out_of_domain` |
| `Denoise` | wavelet luminance and colour noise reduction | `reach` (fraction of the shorter side; 0.03 recommended) |
| `Sharpen` | capture sharpening on luminance | `radius` in pixels 0.5–3, `masking` (0.5 for RAW default) |
| `LocalContrast` | clarity (coarse) or texture (fine) | `radius` fraction of the shorter side; run in an `Encoded` stage |
| `Dehaze` | dark-channel haze removal (negative adds haze) | `radius` fraction of the shorter side; measures what it sees |
| `Vignette` | placed vignette, post-crop by `centre`/`half_size` | `style`: `{ Exposure: { highlights } }`, `'ColorPriority'`, `'PaintOverlay'` |
| `Grain` | seeded film grain | `seed`, `response`, `chroma` (both required) |
| `Halation` | coloured glow round highlights | `threshold`, `radius`, `color` in `space` |
| `Bloom` | diffusion (`'All'`) or glow (`{ Highlights }`) | `source` |
| `Density` | colour darkened by its chroma per band | `bands`, `amount` |
| `Defringe` | purple and green edge fringes pulled to grey | `purple`, `green` (`FringeBand`), `edges` (`EdgeKey`) |
| `AddColor` | `v + amount × c`, added light or a lift | `color` in `space`, `amount` ≥ 0 |
| `Fill` | every sample set to a colour, for a blend or a masked group | `color` in `space` |
| `Masked` | ops through a mask inside the stage | `mask`, `opacity`, `ops` (no nested `Masked`) |

```js
const srgb = { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } }
const ops = [
  { Curves: { master: { points: [{ x: 0, y: 0 }, { x: 0.25, y: 0.2 }, { x: 0.75, y: 0.8 }, { x: 1, y: 1 }] } } },
  { Lut: { lut: { Path: '/abs/path/film.cube' }, amount: 0.8, out_of_domain: 'Clamp' } },
  { Sharpen: { amount: 0.8, radius: 1, detail: 0.25, masking: 0.5 } },
  { Denoise: { luminance: 0.6, luminance_detail: 0.5, color: 0.6, color_detail: 0.5, reach: 0.03 } },
]
const stage = { space: srgb, ops }
```

Traps:
- `Sharpen.radius` is in pixels; every other spatial size (`Denoise.reach`, `LocalContrast.radius`, `Dehaze.radius`, `Halation.radius`, smoothing) is a fraction of the shorter side. On a proxy, scale the radius yourself; below 0.5 px it is refused, so show that op as left out of the preview and render the 1:1 view from the full frame (docs/integration.md 4.6).
- An op at its identity touches no sample and says so in its report line. Don't remove a zeroed slider from the request to "save work"; leave it.
- `Denoise` and `Dehaze` measure the buffer they are shown: a tile reads the whole frame for it; to hold it steady in a drag, [pin it](regions-inspect.md#pinned-measurements-for-drags).
- A `Lut` built for `0..=1` meets values above 1 in a linear stage or HDR headroom: `out_of_domain` (`'Clamp'`, `'ScaleHeadroom'`, `'ExtendSlope'`) is the answer, stated every time. `amount` above 1 is refused.
- A tonal curve may put points above `x = 1` only where values exceed 1 by design (a linear stage, a headroom pipeline); the spline is flat past its last point, so a curve ending at `x = 1` clips a linear stage.
- `Qualifier`'s correction is a `Primary`. For HSL bands, curves or a LUT through a key, put the same `HslKey` in a `{ Range }` mask on a `Masked` group: [masks](masks.md).
- `AddColor` takes no negative colour: to neutralise a cast, add its complement stated in the stage's own space (or `LinearSrgb` for a linear stage), never sRGB code values added as light.
- A `Masked` group may not hold another `Masked`: nest with a second layer.
- The looks (`Halation`, `Bloom`, `Density`, `Grain` by tone) and most ops have no GPU kernel: [GPU](gpu.md).

## Smoothing and Tone's base

Use: `AdjustmentSmoothing`, `ToneBase` (bindings/node/types.d.ts).

`smoothing: { radius, strength }` on `Dehaze`, `HslBands`/`PerceptualHsl`, `Tone`, `Qualifier`, `ColorGrade`, `LogWheels` and `Vibrance` smooths the op's change where the picture is flat (never the picture). `Tone.base` makes the bands read an edge-keeping smoothed luma so texture keeps its contrast: `{ LocalLaplacian: { radius, sigma, spacing } }` (recommended: 0.05, 0.1, 0.05) or the cheaper `{ Guided: { radius, epsilon } }`.

```js
const tone = { Tone: { highlights: -1, shadows: 1, whites: 0, blacks: 0,
  smoothing: { radius: 0.01, strength: 1 },
  base: { LocalLaplacian: { radius: 0.05, sigma: 0.1, spacing: 0.05 } } } }
// While a slider drags: the same op with smoothing: null (and base: null on a slow device); with them on release.
```

Traps:
- Smoothing costs about 2.6 to 3.3 times the bare op. Drag without it, render once with it on release.
- The 0.19 `base: { radius, epsilon }` is refused: wrap it as `{ Guided: { ... } }`.
