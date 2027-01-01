# What you can build with PIXL

<sub>[README](../../README.md) · [What you can build](what-you-can-build.md) · [How it works](how-it-works.md) · [Using it](using-it.md) · [Bring your own codec](bring-your-own-codec.md) · [Measured](measured.md) · [Topic docs](../engine/)</sub>

Moved from the README on 2026-11-23, word for word; the API has grown since some of it was written, and [surface.md](../engine/surface.md) is the current contract.

## 🗜️ A storage optimiser — "free up 40 GB on your phone"

The engine converts between every modern codec, so the app can re-encode a photo
library into something smaller. The interesting part is that **it refuses to tell
you which is smaller** — because that depends on the photo, and guessing wrong
costs a user their memories.

Here is one real 8 MB JPEG from the test fixtures, run through every sink the
engine has:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../sizes-dark.svg">
  <img alt="One 8.04 MB JPEG re-encoded eight ways: AVIF 2.58 MB, WebP 3.26 MB, JPEG XL distance 1 5.53 MB, JPEG XL repack 6.55 MB, HEIC 9.66 MB (x265; PIXL has no HEIC sink), JPEG XL lossless 22.93 MB, PNG 38.70 MB, TIFF 56.06 MB" src="../sizes-light.svg">
</picture>

Three things worth noticing, all of which are your app's problem and not the
engine's:

- **AVIF saved 68%. HEIC made it 20% bigger. They were not the same
  picture.** Both were asked for "quality 60 to 80-ish", and a quality number
  means something different in every encoder. Scored against the source
  (SSIMULACRA2, 100 is identical), that AVIF is 70 and that HEIC is 90: one
  threw a lot away, the other almost nothing. At the *same* quality AV1
  through aom and HEVC through x265 are about the same size on photographs
  (4–10% smaller by one metric, level to 7% larger by another) and AV1 is
  10–20% smaller on screen captures ([measured below](measured.md#avif-measured)). A storage
  optimiser that compares quality numbers across codecs will either grow a
  user's library or quietly soften it. (PIXL writes no HEIC, only reads it; the bar is there for the comparison.)
- **The lossless sinks exploded** — up to 7× the original. That is correct: a JPEG
  is already lossy-compressed, and storing its decoded pixels losslessly costs
  more than the JPEG did. PIXL does it without comment because you asked.
- **JPEG XL repack is the free lunch.** 19% smaller, `0.33 s`, and
  **byte-for-byte reversible** — the original JPEG can be reconstructed exactly,
  bit for bit. No quality loss, ever, because no pixel is decoded. It is the one
  conversion a storage optimiser can apply without a conversation.

```rust
// 19% off every JPEG in the library, fully undoable
convert(ConvertRequest {
    source: Source::Path("IMG_0042.jpg".into()),
    sink:   Sink::Path("IMG_0042.jxl".into()),
    input:  InputFormat::Jpeg,
    encode: Encode::JxlJpegRepack { effort: 7, threads: 8 },
    ..
})?;
```

And to decide whether a *re-encode* is worth it, `suggest_encode` tells you how
the file was made in the first place, so you can compare like with like:

```
$ pixl suggest photo.jpg
jpeg        quality=None subsampling=Yuv420 progressive=false dri=375 components=3
suggest     unsupported: suggest_encode — this JPEG's quantisation tables are not a
            scaling of the Annex K standard tables, so no libjpeg quality reproduces
            them. Set encode.quality yourself in Encode::Jpeg { quality: <yours>,
            subsampling: Subsampling::Yuv420, optimize: true }
```

Even the refusal is useful: it tells you everything the file *does* say and hands
you the literal to fill in.

---

## 🎞️ A Lightroom alternative — sliders, looks, presets

`ConvertRequest::grade` is a full colourist's toolkit: an ordered list of
**stages**, each running an ordered list of **operations** in a colour space you
name.

The operations will look familiar to anyone who has used a photo editor:

| Operation | What a user would call it |
|---|---|
| `WhiteBalance` | the temperature and tint sliders |
| `GainBalance` | a grading panel's Temp/Tint: the same Kelvin and tint as one gain per channel, in an encoded stage beside the primaries |
| `Primary` | exposure, lift/gain/gamma, contrast, saturation, hue |
| `LumaPrimary` | a grading panel's master (Y) lift/gamma/gain moving luminance alone, and its luminance mix |
| `Tone` | highlights / shadows / whites / blacks |
| `Curves` | the curves panel — master and per channel, with refine saturation; hue vs hue, hue vs saturation, hue vs luminance, luminance vs saturation and saturation vs saturation |
| `ParametricCurve` | the region curve: shadows / darks / lights / highlights over three splits, with a stated reach |
| `HslBands` | the eight-colour HSL panel |
| `Vibrance` | vibrance, with skin protection |
| `Qualifier` | "select this colour and only change that" |
| `Cdl` | the ASC CDL, for anyone coming from film |
| `Lut` | a `.cube` film look at any strength; `out_of_domain` says what a value past the table's range gets — clamped, scaled under it and back (`ScaleHeadroom`, which keeps HDR highlights), or the table's slope carried on |
| `Denoise` | the Detail panel: luminance / colour noise reduction, each with a detail slider |
| `Sharpen` | the Detail panel's sharpening: amount, radius, detail, masking |
| `LocalContrast` | clarity (coarse radius) and texture (fine radius) |
| `Dehaze` | dehaze — and, negative, add haze; the transmission is refined by a fast guided filter (+187 MB at 24 MP, where the full one took +575 MB) |
| `Vignette` | post-crop vignetting, fitted to your crop: a gain with highlight priority, or a paint overlay |
| `Grain` | film grain: amount, size, roughness, and a seed so it reproduces |
| `ColourGrade` | the colour-grading wheels: shadows, midtones, highlights, global, blending, balance |
| `ChannelMixer` | the channel mixer, and a calibration panel's primaries (its shadow tint is a `ColourGrade` shadows wheel) |
| `Defringe` | the Lens panel's defringe: purple and green amounts and hue ranges, on edges only |
| `AddColour` | add light of a colour you name — a gel, a glow, a coloured wash, or the complement that neutralises a cast — placed by a mask |
| `Fill` | a flat colour for a layer's blend: a Multiply filter, a Screen wash, a Soft-light tint, or paint through a mask |

Point Color is a `Qualifier`: the colour you sampled is the key's centres, its range
is the bands' width and softness, and the shift is the correction.

**Watermarks.** `overlays` composites pictures you rendered (a logo, a caption) onto
the output, after the crop and the resize, so they are sharp at any export size:
placed in fractions of the output, at an opacity, with a blend mode, over or under
the output's own alpha. PIXL renders no text and chooses no position.

**Output sharpening.** A grade runs at the frame's size, so a 4× downscale
averages its sharpening away. `output_sharpen` runs the same `Sharpen` maths
once more on the *resized* picture — radius in output pixels, in the space you
name, before the watermark goes on — so an export sized for a screen or a
print is sharpened for that size, and still rounded once. Screen, matte and
glossy are your presets over its four numbers.

Two things make this more than a filter stack:

**Stages name their own colour space.** Exposure and white balance are physics —
they belong in linear light, where doubling a number means doubling the photons.
Contrast and curves are a *look* — they are defined on the encoded values a
display shows. PIXL lets you put each operation where it actually belongs:

```rust
GradeLayer { name: "base".into(), enabled: true, opacity: 1.0,
             mask: None, blend: Blend::NORMAL, stages: vec![
    // physics
    GradeStage { space: GradeSpace::LinearWorking, ops: vec![
        GradeOp::WhiteBalance(WhiteBalance { temperature_kelvin: 7000.0, tint: -0.002 }),
        GradeOp::Primary(Primary { exposure: 0.18, ..Primary::IDENTITY }),
    ]},
    // the look
    GradeStage { space: GradeSpace::Encoded { space: ColourSpaceRef::Srgb, .. }, ops: vec![
        GradeOp::Tone(Tone { highlights: -0.5, shadows: 0.4, whites: 0.1, blacks: -0.1 }),
        GradeOp::Vibrance(Vibrance { amount: 0.4, skin_protection: 0.8 }),
        GradeOp::Lut { lut: LutRef::Path("film.cube".into()), amount: 0.8,
                       out_of_domain: OutOfDomain::Clamp },
    ]},
]}
```

**However many stages you stack, the pixels are rounded to integers exactly
once** — at the very end, at the output depth. Ten operations do not cost ten
roundings. The report says so, every time, so you can prove it rather than hope.

### Masks and layers

A grade is a list of **layers**, each with a mask, an opacity and a blend mode.
Your application owns the layer list and the UI that draws the shapes; PIXL
combines them and hands back one image.

```rust
Grade { layers: vec![
    base,                                   // the look above, over the whole frame
    GradeLayer {
        name: "sky".into(), enabled: true, opacity: 0.8,
        mask: Some(Mask { components: vec![
            // Everything inside this outline …
            MaskComponent { shape: MaskShape::Polygon(sky), mode: MaskMode::Add,
                            feather: Feather { radius: 0.01, edge: FeatherEdge::Zero },
                            opacity: 1.0, invert: false },
            // … except the steeple poking into it.
            MaskComponent { shape: MaskShape::Polygon(steeple), mode: MaskMode::Subtract, .. },
        ], invert: false, space: None }),
        blend: Blend { mode: BlendMode::Multiply,
                       space: GradeSpace::Encoded { space: ColourSpaceRef::Srgb, .. } },
        stages: vec![ .. ],
    },
]}
```

`Subtract` is the hide tool: it takes the effect back off wherever it covers,
at whatever strength it covers with. `enabled: false` leaves the pixels
untouched but still validates and still reports, so a toggle in your UI can
never turn a working request into a failing one.

**A mask's geometry is normalised** — polygon points are fractions of the
frame, a feather radius a fraction of its shorter side. Draw a shape on a
1600-pixel preview and it selects the same region of the 6000-pixel original,
with the same softness. A saved look means the same thing on the next
photograph. You never rescale a mask, which is a rescale that is easy to get
wrong.

Masks combine polygons, colour/luminance ranges (the same key the `Qualifier`
op uses) and greyscale bitmaps your brush tool paints, with add, subtract and
intersect. The report says what each one actually selected — its coverage, its
weighted coverage and its bounding box — so a mask that found nothing can be
told from one that worked.

```
$ pixl convert in.jpg out.jpg --input jpeg --encode jpeg --color srgb \
    --mask-polygon "0.08,0.12 0.52,0.08 0.6,0.7 0.12,0.8" --mask-feather 0.015 \
    --mask-subtract --mask-polygon "0.2,0.3 0.36,0.3 0.36,0.55 0.2,0.55" \
    --saturation 0.0 --exposure -0.8
  layer "flags": applied, normal, opacity 1.00, 1046ms
    mask: coverage 31.3% (weighted 23.6%), bounds 1585x972 at 178,64
      polygon: 1 contour, 4 points, non-zero, feather 0.0150 (60 px, zero edge), add
      polygon: 1 contour, 4 points, non-zero, feather 0.0150 (60 px, zero edge), subtract
```

**Gradients** are mask shapes too, computed at each pixel from where the
pixel is, so they are exact at any resolution and need no bitmap:

- `LinearGradient { from, to, ramp }`: full on `from`'s side, none past `to`.
- `RadialGradient { centre, radii, rotation, feather, ramp }`: full inside
  the ellipse, fading inward from its edge by `feather` (Lightroom's
  radial).
- `BidirectionalGradient { from, centre, to, ramp }`: full on the centre
  line and none at `from` and at `to`, each side its own width (Camera
  Raw's bidirectional gradient).

`ramp` is `Linear` or `Smoothstep`, stated every time. The lines run
perpendicular on screen, radii are fractions of the shorter side (so a circle
is round on any frame), and points may lie up to a frame outside the
picture, for a sky gradient that starts above it.

**A depth range** selects a band of a depth map you hand over:
`DepthRange { depth: DepthSource::Raster(png), quantity: Depth | Disparity,
near, far, softness, resampler }`, in the map's own 0–1 units. The map is
usually a depth model's answer (`ImageAnalysis` of kind `Segment`), at the frame's aspect. The band
is picked out on the map's own pixels before anything is resampled. Without
that, the edge between a near subject and a far background, which passes
through every depth in between, would put a thin outline into a mid-range
band.

```
$ pixl convert in.jpg out.jpg --input jpeg --encode jpeg --color srgb \
    --mask-linear 0.5,0.0,0.5,0.6 --mask-subtract --mask-depth depth.png 0.0,0.2,0.05 \
    --exposure -1.0
      linear gradient: (0.5000, 0.0000) → (0.5000, 0.6000), 2400 px, smoothstep, …, add
      depth range: raster 518x346 → 6000x4000 (bilinear), depth 0.0000–0.2000, softness 0.0500, …, subtract
```

**Refine** snaps a component's edge to the picture's: `MaskComponent::refine:
Some(Refine { radius, epsilon, contract })` runs a guided filter of the
component's plane by the luminance (in `Mask::space`, which it then needs),
after the feather, and then shrinks (`contract > 0`) or grows it. A rough
brush, a coarse model plane or a noisy colour range takes the picture's
outline. On the photograph, a sky plane at a sixteenth of the resolution
misses the real sky by 0.31 on average where it is unsure, and refined at
0.02 by under 0.21. It is a smoothing that follows edges, not a
segmentation: pick a radius about three times the shape's error. A refined
mask over a region is the full render cut once the margin covers its reach.

### "Select Subject": a mask from a model

`segment()` runs a segmentation model once over the photograph and hands back
a mask the size of the frame: a 16-bit greyscale PNG, ready to be passed back
to `convert` as a raster mask component, so a grade can apply to the subject,
or to everything but it. Everything about the model is stated: its colour
space, the grid it is shown and how the frame is fitted to it, the scaling it
was trained with, which output planes mean what. Coarse model output can be
**guided** back to full resolution by the photograph's own edges, so a
320×320 answer lands on the subject's real outline at 24 megapixels.

U²-Netp ships (Apache-2.0). On a ball pasted onto the test photograph it
finds it at IoU 0.995 in 180 ms on 8 CPU threads. U²-Net (0.997, 380 ms, 38
times the size) was retired on 2026-10-04; the run below is with it, and
U²-Netp's report has the same shape.

```
$ pixl segment road.jpg mask --input jpeg --ai-model u2net.onnx \
    --ai-runtime libonnxruntime.so --guided 0.02:0.001 --threads 8 --ai-threads 8
u2net.onnx: 6000×4000 frame, grid 320×320 (content 320×320 at 0,0), sRGB, 0–1 on Cpu, ONNX Runtime 1.28.2
  clipped on the way in 59298, divisor Some(1.0); decode 115 ms, load 247 ms, model 167 ms, planes 164 ms
  subject (1959[0]): coverage 0.95%, raw 0.0000–0.1398, clamped 125834 → mask-subject.png
```

That is the test photograph, a forest road with no subject in it, and `raw` —
the model's answer before it is stretched to full range — says so: a maximum
of 0.14. The pasted ball comes back from 0 to 1. Name `bounds_at` and each
plane also reports the rectangle holding everything at or above that
coverage — the box to hand the next model.

### "Select by box": SAM 2.1

A prompt segmenter takes a box or clicks and answers with the thing inside.
SAM 2.1 Hiera-Tiny ships (Apache-2.0) as two models, and PIXL runs them as two
steps: an `ImageAnalysis` node of kind `PromptEmbedding` runs the heavy encoder
once per frame (0.8 s on 8 CPU threads) and hands back a `PromptEmbedding` you
keep; `segment_prompt` takes it with a box, foreground and background clicks, or the previous
answer, and runs only the decoder — 12 ms. Redrawing a box is one decoder
run, so it can follow the pointer.

```rust
// embedding: the output of ImageAnalysis { PromptEmbedding { encoder, guide: true } }
let found = segment_prompt(PromptSegmentRequest {
    embedding: Some(embedding.clone()),
    decoder,                                  // names the encoder it pairs with, by SHA-256
    prompt: Prompt { rect: Some(CropRect { x: 0.45, y: 0.33, width: 0.36, height: 0.53 }),
                     points: vec![], mask_input: None },
    candidates: Candidates::HighestPredictedIou,   // or All, or Index(n): no default
    activation: Activation::Sigmoid,
    upsample: PlaneUpsample::Guided { radius: 0.01, epsilon: 1e-3 },
    sessions: vec![decoder_session.clone()],  // loaded once; see ModelSession
    /* … every other field */
})?;
```

The box and clicks are fractions of the frame and the planes are the frame's
size, so the answer is a raster mask as it stands. Each candidate carries the
decoder's own quality estimate and its raw logits, which go back as
`mask_input` to refine the selection with another click. The embedding
records what made it — the encoder's SHA-256, the frame, the grid — and a
decoder from another encoder is refused. `to_bytes()` and `from_bytes()` keep
it on disk. On the pasted ball a box finds it at IoU 0.994 (0.996 guided);
a box on the sky selects the sky between the branches.

```
$ pixl embed road.jpg road.emb --input jpeg --encoder sam2.1_hiera_tiny.encoder.onnx \
    --ai-runtime libonnxruntime.so --guide --threads 8 --ai-threads 8
$ pixl prompt road.emb sky --decoder sam2.1_hiera_tiny.decoder.onnx \
    --ai-runtime libonnxruntime.so --rect 0.3,0,0.3,0.4 --bounds 0.5 --repeat 5
  decode 1: 136 ms (decoder 18 ms, planes 117 ms, waited Some(0) ms)
  …
  candidate 2 (predicted IoU 0.892): coverage 6.06%, logits -27.12–8.65 on 256×256, bounds 2261×1779 at 1550,0 …
```

Most of those 136 ms is the plane: brought to 24 megapixels and written as a
PNG. While a box is being dragged the mask is wanted at the preview's size,
not the photograph's, so say so: `plane_longest: Some(2048)` makes the planes
2048 px on their longer side, the frame's aspect kept (still a raster mask
for the frame), bounds still in the frame's pixels. On the road photograph a
box then costs 26–40 ms, median 29 (`--plane-longest 2048`); a guided preview
plane, which follows the photograph's own luminance at that size, 59–68 ms.

### Keeping a model loaded

Every call that names a model loads it, runs it and lets it go — SAM's
encoder takes almost a second to load, DRUNet a quarter. A `ModelSession` is the model loaded
once, by you: `ModelSession::load(model_ref)`, then put it in a request's
`sessions`. Any model of the request whose `ModelRef` equals the session's
exactly runs on it, and its report says `model_load_ms: 0` and how long it
waited; a session no model matches is refused, so a typo is an error, not a
second load. One call runs on a session at a time — others queue — and the
output is byte for byte what a fresh load gives.

### A runtime of your own

ONNX Runtime is one way to run a model. Implement `ModelRuntime` (its tensors, and
"run these, give back those"), make its session with `ModelSession::client(id,
version, runtime)`, name it in the request as `ModelRef::Client { id, version }`,
and every model feature runs on it, in a build with no ONNX Runtime at all. PIXL
still does the tiling, the colour, the masks and the checks
([Port A](../engine/model-ports.md#port-a-modelruntime)).

### Framing, 1:1 regions and looking at a mask

`framing` turns, straightens and crops — in a fixed order around the grade,
so a mask drawn on the photo stays on its subject whatever the crop does:

```rust
framing: Some(Framing {
    orientation: Orientation::Rotate90,      // the file's EXIF value, composed with the user's turns
    rotate_degrees: 2.5,                     // straighten, clockwise, about the frame's centre
    rotate_resampler: Resampler::Lanczos3,
    crop: Some(CropRect { x: 0.05, y: 0.04, width: 0.9, height: 0.92 }),  // of the straightened canvas
    transform: Some(Transform {              // Upright: a camera turned about its optical centre
        vertical: 9.0, horizontal: -5.0, rotate: 1.5,   // degrees: pitch, yaw, roll
        focal: 0.9,                          // focal length / frame diagonal (35 mm eq. / 43.27)
        aspect: 0.0, scale: 1.0, offset: Point { x: 0.0, y: 0.0 },
    }),
    outside: Some(Outside::Crop),            // corners with no picture: Crop | Transparent | Refuse
}),
```

Orientation happens right after decoding and is exact; everything after it —
the grade, every mask — sees the upright frame. The perspective transform,
the straighten and the crop happen after the grade, in linear light, as
**one** resample: a keystoned facade and a tilted horizon are corrected
together. Where the picture no longer reaches the corners, you name what
happens — `Crop` keeps the largest clean rectangle (`framing_crop` tells you
which), `Transparent` clears them, `Refuse` refuses a crop that reaches
them. Where the transform squeezes the picture the kernel widens with it, so
fine detail averages instead of aliasing. With framing stated, an EXIF
orientation tag is rewritten to 1 (that one value, nothing else in the
block) because the pixels are now upright.

`ImageAnalysis` of kind `Upright` reads the picture's straight lines (a line segment
detector, then a robust vanishing point per family) and answers `Level`
(roll), `Vertical` (pitch and roll) or `Full` (pitch, yaw and roll) as a
`Transform` — on a synthetic facade shot 9° up, 5° to the side and 1.5°
tilted it answers within 0.05°. A mode the lines cannot support is refused,
never answered with a lesser one. `upright_from_lines` is the guided
version: the lines the user draws, made vertical or horizontal, exactly and
without pixels, fast enough to run while they drag.

`region` renders just a rectangle of the frame — the 1:1 view of an editor —
with a margin of context around it. On a straightened, transformed or
cropped photo the rectangle is of what framing outputs, which is what the
editor shows: PIXL works out which part of the frame the warp reads for it,
grades that with its margin, and warps exactly as the full render does, so
the region is the full framed render, cut, byte for byte, for every kernel
and `Outside` mode and through a lens. Masks are still evaluated in whole-frame
coordinates, so a region of a masked grade is the full render, cut, byte for
byte (the tests say so). So are sharpening and local contrast once the margin
covers their reach (local contrast's is twice its radius): their sums are
exact, so a pixel whose window lies in the context gets the frame's value.
Noise reduction and dehaze measure what they are shown, and a region can
differ there at any margin. `inspect` outputs a mask's coverage plane instead of
the picture, evaluated exactly where the grade evaluates it, so the red
overlay an editor draws is the selection the grade used.

For a RAW, `probe` reports the white the camera balanced for
(`as_shot_white`: xy, Kelvin and tint in the `WhiteBalance` op's own model),
so an app can show `5739 K` on its temperature slider and mean it — and hand
the same numbers back as `RawWhiteBalance::Stated` to develop as the camera
did.

### Lens corrections — your numbers, applied exactly

PIXL never recognises a lens, reads a database or switches a correction on.
Your app looks the shot up (Lensfun, an Adobe LCP, a DNG's own opcodes —
`probe` reports the lens make, model, focal length, aperture and focus
distance the file records) and sends the models with their coefficients,
already evaluated for this shot:

```rust
lens: Some(LensCorrection {
    distortion: Some(Distortion {
        model: DistortionModel::PtLens { a: 0.012, b: -0.041, c: 0.006 },  // Lensfun, as stated
        geometry: LensGeometry { centre: Point { x: 0.5, y: 0.5 }, unit: RadiusUnit::HalfShorterSide },
        amount: 1.0,                                   // Lightroom's slider, 0–2
        scale: 1.0,                                    // below 1 shows more of the field
    }),
    lateral_ca: Some(LateralCa {
        model: LateralCaModel::Scale { red: 1.0004, blue: 0.9993 },
        geometry: LensGeometry { centre: Point { x: 0.5, y: 0.5 }, unit: RadiusUnit::HalfDiagonal },
        amount: 1.0,
    }),
    vignetting: Some(Vignetting {
        k: vec![0.61, -0.22, 0.05], apply: VignettingApply::Divide, at: VignettingAt::Source,
        geometry: LensGeometry { centre: Point { x: 0.5, y: 0.5 }, unit: RadiusUnit::HalfDiagonal },
        amount: 1.0,
    }),
    outside: Some(Outside::Crop),                      // or Transparent, or Refuse
    resampler: Some(Resampler::Lanczos3),
    flat_field: None,                                  // a gain plane from a flat shot
}),
```

The correction runs straight after orientation, in linear light, before the
grade — optics before looks — so masks, crops and regions are all fractions
of the *corrected* frame. Every model says where its `r = 1` is
(`HalfShorterSide`, `HalfDiagonal`, `FarthestCorner`, or an LCP's `Focal`),
because the sources disagree. Lateral CA moves the picture's *own* red and
blue — an sRGB file's, not the working space's. A barrel correction leaves
corners with no picture behind them, and you name what happens there: `Crop`
keeps the largest clean rectangle (and `lens_frame` tells you which, before
you ask), `Transparent` keeps the frame and makes them transparent,
`Refuse` refuses. Coefficients at their identity resample nothing — the
output is byte for byte what it was without `lens`. On synthetic scenes
distorted by each model, the correction hands every pixel back within 0.06
px. On a 24 MP photo at 8 threads a Lanczos distortion correction adds
1.6 s to the 1.0 s a float conversion takes anyway (0.5 s with bilinear),
and distortion, lateral CA and vignetting together 3.5 s.

**A fisheye** is made rectilinear: `DistortionModel::Fisheye { projection,
focal, polynomial }`. The projection is equidistant, equisolid,
orthographic, stereographic or Thoby; `focal` is the focal length in the
geometry's unit; `polynomial` is Lensfun's own on top. Defishing keeps the
centre's scale, so pass `Distortion::scale` below 1 to bring the periphery
into the frame; corners with no picture behind them then go to `outside`.
Each projection hands a scene back within 0.1 px.

**A flat-field** is a gain plane you made from a flat shot (or a camera's
gain grid), grey or per channel, at any size of the picture's aspect:
`FlatField { plane, resampler, apply: Divide | Multiply, full_scale, amount
}`. It is applied to the light the sensor recorded, before the warp. A
quarter-size falloff divides a lit picture back to flat within 2e-4.

`ImageAnalysis` of kind `LateralCa` is "Remove Chromatic Aberration" as a measurement:
red's and blue's radial shift from green, measured on the picture's edges
to a fraction of a pixel and fitted to a `Scale` or Lensfun's `Poly3` —
ready to put in `lens.lateral_ca`. On a synthetic chart with red magnified
1.002× it answers 1.00202; on the test CR2 it finds red 2.4 px out at the
corners. **Defringe** (`GradeOp::Defringe`) takes out the *longitudinal*
kind — purple and green fringes on high-contrast edges — keyed on an edge
measure × a hue band and pulled toward grey by the amounts you name; and
`MaskShape::Edges` puts the same edge measure into any mask.

### Retouching — clone, heal, fill, AI remove, red eye, placed by you

`ConvertRequest::retouch` is Lightroom's spot healing as a list of steps you
place: `Clone` and `Heal` (a circle or a brush stroke, a source offset, a
feather, an opacity), `Fill` (content-aware: the same shapes, rebuilt from
the rest of the frame), `RedEye` and `PetEye` (ellipses on the pupils, with
the amounts; a pet eye also takes `catchlights`, small soft discs you place
and painted after the pupil is filled, because a filled pupil without its
reflection looks dead). It runs after the lens and before the grade, so every look and
mask sees the retouched picture. Positions are fractions of the frame and
radii fractions of its shorter side, as masks are, and the source offset is
rounded to whole pixels, so a clone copies the source's samples exactly.

```rust
retouch: Some(Retouch {
    space: GradeSpace::Encoded { space: ColourSpaceRef::Srgb, intent: RenderingIntent::RelativeColorimetric,
                                 black_point_compensation: false },
    steps: vec![
        RetouchStep::Heal(Spot {
            shape: SpotShape::Circle { centre: Point { x: 0.41, y: 0.37 }, radius: 0.012 },
            source_offset: Point { x: 0.03, y: 0.0 },       // from 3% of the width to the right
            feather: Feather { radius: 0.004, edge: FeatherEdge::Extend },
            opacity: 1.0,
        }),
        RetouchStep::RedEye(RedEye { pupils: vec![/* two ellipses */], feather: Feather::NONE,
                                     desaturate: 1.0, darken: 0.3 }),
    ],
}),
```

**Heal** copies the source's texture and takes its colour from the spot's
own surroundings: the difference between the two on the ring of pixels
around the spot is spread across it as a harmonic membrane (a Poisson blend),
solved by multigrid to a stated tolerance. On a gradient with a blemish, a
heal from a brighter part of the same gradient gives back the gradient to
within one 16-bit code, and a clone from the same place does not; a 400 px
heal on a 24 MP photo costs about a second. No step finds anything on its
own — no blemish, no face, no eye. `ImageAnalysis` of kind `HealSource` measures
candidate sources around a spot on the ring that has to match and hands back the best
as a `source_offset`, for you to show or move. A region renders exactly as
the full frame would even when a spot's source lies outside it: PIXL decodes
what the steps that reach the region need, and skips the rest.

**Fill** needs no source: the hole is rebuilt from patches of the rest of the
frame — PatchMatch completion on an image pyramid, started from the heal's
membrane, with the patch size, the rounds per level and the seed yours. The
same seed on the same frame is the same fill at any thread count, and a
region with a fill in it is still the full render cut (it decodes the whole
frame to get there). A dark object on a periodic pattern comes back as the
pattern exactly; on the 24 MP photo an 80 px fill costs 0.4 s and a 320 px
one 0.9 s on 8 threads. `loss.synthesised` says a fill invented pixels; a
clone or a heal is your edit of pixels the file has, and does not.

**Remove** (with the `enhance` feature) hands the hole to an inpainting
model you name, described like any other PIXL model: its file, runtime and
provider, both tensors, and — because models disagree — which mask value
means "fill". PIXL shows it a crop around the hole (`context` sets how much;
a fixed-size model sees a small hole at its own scale, never enlarged),
takes its answer back, keeps only the hole and blends it with the feather.
A synthetic model that fills with a known colour proves the plumbing
exactly: the colour lands in the hole and nothing else moves, the stated
polarity is the one sent, and a region is the full render cut. MI-GAN is
how it is tested, and it is in the model roster as `migan-512`: PIXL's
own export of Picsart's MIT weights, which is what the model policy goes
by (it was trained on Places2, whose terms are non-commercial). On a
photograph with an object pasted in it leaves a mean error of 0.046
against the clean picture (content-aware fill 0.051), and the whole
conversion takes 0.4 s on 8 CPU threads. It replaced LaMa (2026-10-04):
the same quality at a twelfth of the time and a seventh of the size.

### The "Auto" button — numbers, not a decision

Every photo app has an Auto button. PIXL will not press it, but its
`Measure` node hands back exactly the numbers such a button is made of, in one
pass over the pixels. The `pixl` example prints them:

```
$ pixl analyze photo.png --stride 4
luma        mean 0.4043  stddev 0.2371
percentiles p0.1=0.0240  p1=0.0894  p5=0.1383  p50=0.3347  p95=0.9179  p99=0.9432
red         mean 0.4293  clipped low 0.08%  high 0.00%  grey-world gain 0.9418
green       mean 0.4034  clipped low 0.16%  high 0.00%  grey-world gain 1.0021
blue        mean 0.3392  clipped low 0.64%  high 0.02%  grey-world gain 1.1918
saturation  mean 0.3254, 33 neutral pixels
luma hist   |      .:-=++****#*+++++=======-:::..                  .:.-+=-   |
time        decode 11 ms, analyze 1 ms
```

That blue gain of `1.19` is the engine telling you this overcast photo is cool.
Whether to act on it is your app's rule, not the engine's — and because it is
yours, you can tune it, A/B it, and explain it. When you do: hand the `Linear`
channel means (or a pixel the user clicked, in the space you sampled it from)
to `white_balance_from_pixel`, and it returns the exact temperature and tint
under which that colour is neutral, on the same two sliders `WhiteBalance`
takes. It never applies them itself.

An HDR (PQ/HLG) file is measured in linear light as `convert` grades it: 1.0
is its reference white, and the histograms span up to its peak (`range_max`),
so highlights above white are visible rather than piled into the top bin. A
measurement can also estimate the noise per plane (`noise: true`), with the
same estimator the denoiser uses. It cannot yet be weighted by a mask.

**The preview's histogram, from the render.** `measure` on a `convert` request
returns the statistics as the render's `measure` output, with no second call.
`at: Output` reads the values handed to the encoder, in the output's own
encoding: what a histogram panel shows, and the render's rather than a lossy
codec's. `at: Working` reads the float buffer before it is clipped and rounded,
in linear light, which is where an HDR edit's headroom shows. On a graph, the
`Measure` node takes any image, after a lens or a grade alike.

**A stale preview can be dropped.** Put a `CancelToken` on the request and
call `cancel()` from anywhere when a slider moves on; the call stops at its
next check (between stages, grade operations, reconstruction iterations and
model tiles — never inside a codec) with `PixlError::Cancelled`, and writes
nothing. A graph render and `benchmark` take one too, and a cancel also stops the model that is running: SAM's
encoder, cancelled halfway through its 0.9 s, returns within 30 ms. 

### Presets are just JSON

A whole look serialises to text and back:

```rust
let json: String = serde_json::to_string(&look)?;     // save the user's preset
let look: Grade  = serde_json::from_str(&json)?;      // load it on another device
```

---

## 🎨 A colour-accurate pipeline — print, web delivery, brand colour

This is the part most image libraries get wrong, quietly.

A photo from a modern phone is usually **Display P3**, a wider range of colours
than the sRGB the web assumes. There are two very different things you can do
with it, and they look almost identical until they don't:

| Policy | What happens to the pixels | What the file says it is |
|---|---|---|
| `Preserve` | nothing | whatever the source said |
| `Assign { to }` | **nothing** | re-labelled as `to` |
| `ConvertTo { to, intent, bpc, gamut }` | **transformed** through Little CMS, clipped, or first compressed toward `to`'s primaries by the master's gamut compression | `to` |
| `ToneMap { .. }` | HDR brought down to SDR | `to` |
| `Master { headroom, peak, ceiling }` | the built-in path: into linear light, out as SDR or HDR (below) | Display P3, or Rec.2100 PQ |

`Assign` is for files that lie about themselves. `ConvertTo` is for actually
moving between spaces. Confusing the two is how brand colours drift and how
skin tones go grey — and it is exactly what a library that "just converts to
sRGB" does when it rewrites the tag without touching the samples.

PIXL makes you say which, and the report says which happened:

```
colour: sRGB (source IccProfile, converted)  icc=true cicp=true
```

Colour is resolved in a stated order — **embedded ICC profile → CICP code points
→ the format's documented default** — and `probe` tells you which of the three
answered, so your app can distinguish "this file says sRGB" from "nothing said,
so we assumed sRGB."

---

## 📷 A RAW workflow or an archival tool

A RAW file is not an image. It is a grid of single-colour sensor readings, and
turning it into a picture is a series of choices. PIXL refuses to make any of
them for you: `request.raw` is **required** for a RAW source, and forbidden
otherwise.

Same file, three legitimate answers — and PIXL will not guess between them:

- **Develop in linear light** — physically correct numbers, and the right input
  to a colour conversion or an exposure change. It looks wrong on a screen
  because a screen is not linear.
- **Develop with the sRGB curve** — the demosaicked frame, neutrally rendered.
- **The embedded preview** — the JPEG the camera already wrote. Twice as fast,
  and it matches what the photographer saw on the camera's screen. But its size
  and its rendering are the camera's call, not yours.

`Develop`'s six toggles are its only knobs, and each does one thing: scaling,
the white balance (on the mosaic), the demosaic, the crop, the camera's colour
matrix and the sRGB curve. It runs `Scene`'s pipeline, below, and clamps — so
where nothing clips the two agree to one code of 65 535. Without `calibrate`
the frame is the camera's own RGB, which is no colour space: PIXL then asks you
to `Assign` it a name rather than tag it sRGB. It develops every filter array
the readers state: Bayer through PPG, Fuji's X-Trans through Markesteijn, and a
four-colour sensor (CYGM, RGBE) through its 4 × 3 matrix.

**`RawMode::Scene`** is PIXL's own develop, for editing into headroom. LibRaw (or,
for a DNG, PIXL's own reader) only decodes the file; everything after is PIXL's. The black level comes off per
photosite position and noise below it stays negative, so the shadows' mean is
not lifted. The white balance is applied to the mosaic, and the highlight step
runs there too. The demosaic is PIXL's own, on your threads: Lin's PPG for a
Bayer sensor in any phase, Markesteijn's for Fuji's X-Trans. A DNG's two matrices
are interpolated at the white's temperature, as the DNG specification does (a
camera format has LibRaw's one, Adobe's D65 matrix). The
frame comes out as **32-bit float linear PixlRGB, unclamped** (PIXL's own working
space, described by its ICC profile; see `docs/pixlrgb/`), where 1.0 is sensor
clip of the first channel to clip. What happens to clipped photosites is named, with
no default:

| `Highlights` | What it does | Headroom it keeps |
|---|---|---|
| `Clip` | clamps at 1.0, blown areas neutral | none |
| `Unclipped` | the white-balanced values as they are | the most, magenta where green clipped |
| `Blend` | dcraw's `-H 2`: unclipped brightness, clipped colour | fades to white above 1.0 |
| `InpaintOpposed` | darktable's: rebuilds a clipped channel from the other two | where they say so |

On the CR2 with its white level lowered to clip 1.7 M photosites, `Clip` stays
at Y 1.06, the others reach Y 2.2, and `Blend`'s highlights carry 0.004 of the
chroma `Unclipped`'s do. The float frame goes anywhere a pixel goes. TIFF writes
and reads it as 32-bit float (`pixel.depth: F32`), and every other sink needs a
`pixel.depth` it can take. `ConvertReport::raw` names the decoder, the white, the
matrix weights (the Pentax DNG: A 0.896 + D65 0.104 at 3028 K), the multipliers
and what the highlight step changed. Graded above 1.0 and placed into PQ with `ColourPolicy::Expand`,
a RAW becomes an HDR photograph: the CR2 lifted a stop reaches 368 cd/m² with
SDR white at 203, rounded once, with nothing clipped on the way — and goes out
through every HDR container PIXL writes (PQ or HLG in PNG, JXL and AVIF;
an UltraHDR JPEG or a HEIF gain map beside an SDR rendition; a float TIFF),
each read back to the same master.

**Big sensors, small previews.** Both develops run in bands and write each band
straight to its upright place, so a 102 MP medium-format RAW develops in
**under 1.5 GB** (4.9 s on 8 threads) — the frame itself is 1.2 GB of float.
`RawResolution::Cell` develops **at half size** (a third for X-Trans): one
pixel per cell of the colour filter array, each colour the mean of its
photosites, no demosaic — 0.5 GB and 3.4 s for that 102 MP file, the RAW's
full range for a preview.

For archives, **RAW → DNG** is lossless and fast, through PIXL's own DNG writer:
the 35.6 MB Canon CR2 above becomes a **28.3 MB DNG in 0.31 s**, the sensor
mosaic bit-for-bit (read back by PIXL and by LibRaw, at every lossless-JPEG
predictor), the camera's own EXIF beside it and its MakerNote where DNG keeps
one. Ask for it and the original file travels inside, compressed, and comes back
byte for byte; a preview and a thumbnail come from PIXL's own `Develop`. A DNG
made from a DNG keeps its source's colour profile and opcode lists verbatim, and
refuses a crop or a rescale that would make those opcodes lie.

And the other way, **a rendered frame as a linear DNG** (`Encode::LinearDng`):
every edit baked in, 16-bit or 32-bit float, in the primaries the frame is in —
for a raw editor that wants to take it from there. A float frame's headroom is
kept exactly, stated as BaselineExposure.

Formats read: every camera LibRaw 0.22.2 reads — CR2, CR3, NEF, ARW, RAF, RW2,
ORF, PEF and more — and **DNG through PIXL's own reader**, written from the DNG
1.7.1 specification: every compression DNG defines (lossless and lossy JPEG,
deflate with floating-point samples, JPEG XL), its levels, colour matrices and
calibration exactly as the specification computes them, Apple ProRAW included.
On every DNG LibRaw can also read, the two agree sample for sample. A frame comes
out upright (the camera's orientation turns the pixels; the EXIF written with
them says nothing more, and every other call sees that same upright frame), a
damaged or cut-short file is an error and never a crash — or a frame made of
stale bytes — and what PIXL will not develop (a Foveon or SuperCCD sensor, a
file holding several frames, such as dual pixel RAW: each frame goes to a DNG
of its own instead) is refused by name. LibRaw and PIXL's DNG reader are fuzzed
under AddressSanitizer in CI. Nothing outputs RAW. A 24 MP CR2 decodes and
develops in 0.6 s on 8 threads, a 16 MP X-Trans RAF in 0.75 s.

---

## 🌈 An HDR delivery tool

HDR photos and videos carry brightness information a normal screen cannot show.
Squashing it down is called tone mapping, and there is no correct answer — only
answers that suit different content.

PIXL will not choose. An HDR source bound for a normal output is **refused**
unless you explicitly ask for tone mapping:

```
error: unsupported: hdr → sdr — the source uses PQ (SMPTE ST 2084); a
standard-dynamic-range output needs ColourPolicy::ToneMap, which names the
operator and both peaks. Otherwise request an HDR-capable sink (JXL, AVIF,
PNG), or assign an SDR colour space with ColourPolicy::Assign if the
pixels are not really HDR.
```

When you do ask, you name the operator, what the file was mastered to, what your
output's white means, and what to do with colours that do not fit. Here is what
each operator actually does, measured by pushing a calibrated brightness ramp
through this engine and reading the output back:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../tonemap-dark.svg">
  <img alt="Measured transfer curves for four tone-mapping operators — Clip, BT.2390, Reinhard and Hable — plotting scene luminance against output code value" src="../tonemap-light.svg">
</picture>

- **Clip** throws away everything above your target. Hard, fast, and exactly
  right when you know the content does not exceed it.
- **BT.2390** is the broadcast standard's roll-off — it holds onto detail up to
  the peak you declared, then eases into white.
- **Reinhard** and **Hable** are gentler and film-like: they trade overall
  brightness for highlight detail, which is why both curves sit lower everywhere.

Nothing here is a default. `source_peak` can be read from the file's own
mastering metadata, but **most HDR files don't record it** — in which case PIXL
returns an error rather than inventing a number.

An HDR source going into an HDR-capable output (AVIF, JPEG XL, PNG) stays
HDR untouched. The other three directions are just as explicit:

- **Grade an HDR file and keep it HDR.** Add `hdr: Some(HdrWorking {
  reference_white_nits: 203.0, peak_nits: 1000.0, limit: HdrLimit::Clip })`
  to the request: the pixels are decoded to nits, the reference white becomes
  `1.0` in the working space (so the highlights sit above it, unclipped, and
  `exposure: 1.0` means one stop over that white), the grade runs, and the
  result is re-encoded as PQ or HLG. `limit` says what happens to whatever
  the grade pushed past the peak: a hard `Clip`, or a BT.2390 `Rolloff {
  knee_nits, source_max_nits }` that starts bending at the knee and lands
  exactly on the peak. A grade stage can name `Rec2100Pq` as its space to run
  an HDR `.cube` LUT or a PQ tone curve on encoded values. An ordinary
  `0..=1` look in an sRGB stage meets the headroom too: with `out_of_domain:
  ScaleHeadroom` it keeps it (the PQ fixture lifted a stop keeps its 406
  cd/m² through an `x^0.9` cube, where `Clamp` flattens it to 203). PQ/HLG the engine
  computes is written at 16 bits or refused: 8 bits band across 10 000 cd/m².
- **See the headroom.** `inspect: Some(Inspect::Headroom { stops: 2.0 })`
  outputs, instead of the picture, a grey plane that is black at and below
  white and full scale two stops above it — measured on exactly the pixels
  the export would encode.
- **Put an SDR photo into an HDR container.** `ColourPolicy::Expand { to:
  Rec2100Pq, operator: Linear { sdr_white_nits: 203.0 }, peak_nits: 1000.0,
  limit: HdrLimit::Clip }` places SDR white at 203 cd/m² and invents nothing
  above it — the honest way
  to intercut graphics and photos with HDR footage. `ExpandOperator::Bt2446A`
  is the ITU-R BT.2446-1 Method A expansion, verbatim, for footage that should
  be brightened to a 1000 cd/m² peak.
- **Remaster between HDR spaces.** `ToneMap { to: Rec2100Hlg, .. }` or a
  4000-nit PQ master brought to a 1000-nit one with BT.2390.
- **Preview an HDR edit on an SDR screen.** Add `sdr: Some(SdrRendition { to:
  Srgb, operator: Bt2390, source_peak_nits: 1000.0, target_peak_nits: 203.0,
  .. })` to the export request, and nothing else changes: the grade runs on
  the HDR master exactly as it does for the export, and the master is taken
  down to SDR last, at the egress. So the preview *is* the export, rendered
  for a normal display. It equals a tone map of the exported PQ file to
  within one code value. `SdrRendition::grade` is a look for that SDR
  rendition alone (Lightroom's "Preview for SDR display"), and never touches
  the master.
- **Hand the pixels straight to a screen.** `Encode::Pixels { sample: U8 |
  U16 | F16 | F32 }` returns the samples with no container: interleaved,
  little-endian, with no PNG to encode and decode per preview frame. Their
  colour description (ICC and/or CICP, and MaxCLL/MaxFALL for PQ) comes back
  in `ConvertReport::pixels`. That is why it goes to `Sink::Bytes` only: a
  file on disk would outlive its description.
- **Open and write gain-map photos.** An iPhone HEIC, an Android UltraHDR
  JPEG or an Apple JPEG is an SDR picture plus a map that lifts it to HDR.
  `probe` says which kind a file has (ISO 21496-1, Adobe's `hdrgm` XMP or
  Apple's legacy map). A request on such a file must say which picture it
  means:
  - `gain_map: Some(GainMapMode::Base)` for the SDR picture as stored;
  - `GainMapMode::Apply { headroom_stops, signal: Rec2100Pq }` for the HDR
    one, as a display with that much headroom shows it. It then behaves like
    any PQ master: `hdr` says what its white is, and `Preserve`, `ToneMap`
    and `sdr` all work on it.

  Writing is the other half. With `sdr` set over an HDR master, `gain_map:
  Some(GainMapEncode { .. })` on `Encode::Jpeg` or `Avif` (AVIF needs the `libheif` feature) writes the
  SDR rendition as the base, with the map that lifts it back to the master:
  an UltraHDR JPEG, or a HEIF with a `tmap` item. Read back, a q100 JPEG with
  a full-size three-channel map comes within a mean of 0.9 ten-bit PQ codes
  of the master.

- **Or take the one built-in path.** `ColourPolicy::Master { headroom, peak,
  ceiling }` is where PIXL's own numbers live (`src/color/master.rs`), and the
  report states each one it used. Every source enters linear light with 1.0
  at 203 cd/m²: an SDR file at its white, PQ through its EOTF, HLG at a
  1000 cd/m² display, a gain-map photo at its full headroom. The egress
  measures the picture's highlight peak (the 99.9th percentile of its
  luminance) before it decides what to write:
  - `headroom: false` writes Display P3 with its ICC profile to every
    output. Whatever a grade lifted above white rolls into it along BT.2390's
    knee, and a photo with nothing above white is its plain conversion to
    Display P3, byte for byte.
  - `headroom: true` holds the master to `ceiling` (its own peak, or a number
    of nits) and writes 16-bit PQ to JXL and PNG, a Display P3 base with a
    half-size three-channel gain map to AVIF and JPEG, and linear floats to a
    float sink. Flipping the flag changes only the headroom: the base is the
    flag-off picture.

  You still state the encode: quality, depth, chroma and speed are yours.

Whatever the direction, the output's content light level (MaxCLL/MaxFALL) is
**measured on the pixels that were written**, reported, and put in the file
where the container has a place for it — never copied from a source that
described different pixels.

---

## 🔍 An upscaler

`Resampler::Ai` enlarges an image with a super-resolution model you supply,
instead of a resampling kernel. You describe the model; PIXL checks the
description against the graph before any pixel is sent. The description is:

- which file and which ONNX Runtime build;
- the execution provider and its options: CPU, CoreML (compute units, format,
  GPU precision), CUDA or DirectML;
- the session's threads, graph optimisation and determinism;
- each tensor's name, layout (NCHW/NHWC), channel order (RGB/BGR), element
  type (f32/f16) and value range;
- whether the model takes any size or one fixed size;
- the encoding the model should see:
  - **sRGB**: what most models were trained on. Colour outside sRGB is
    clipped, and the report counts how many samples were.
  - **the file's own encoding**: a Display P3 photo keeps its colour. On the
    P3 test fixture, sRGB would have clipped 9% of the samples.

The engine cuts the image into tiles with context on every side. Neighbouring
tiles are cross-faded over the middle of their shared margin, with weights
that sum to exactly one. Each tile is checked against the model's declared
factor.

A provider your runtime cannot register is an **error, never a silent CPU
run**. An ONNX model without the `enhance` feature returns `NotImplemented`
rather than quietly falling back to Lanczos. A previous engine shipped exactly
that silent fallback, and an upscaler that was not upscaling went unnoticed
for months. Hence the rule.

| Measured on the test fixture, CPU | Model | Lanczos3 |
|---|---|---|
| Real-ESRGAN x2plus, SSIM against the original (retired 2026-10-07; a ×2 is now SPAN ×4 then Lanczos3 down) | **0.952** | 0.943 |
| realesr-general-x4v3 at ×4, SSIM against the original | **0.893** | 0.841 |
| 480×210 → 1920×840 (general-x4v3, 8 threads) | 0.49 s | — |

These models are GAN-trained, so their PSNR is *lower* than Lanczos3's (they
trade pixel-exactness for sharpness); the report never hides that. Two more
checks:

- **Parity with the reference runtime.** PIXL's output matches Microsoft's own
  Python onnxruntime on the same input to within one code value, and only 4 of
  1.2 million samples differ at all.
- **Tiling.** Tiled output agrees with a single pass at 64–71 dB.

---

## 🪄 AI enhance: denoise, deblur, restore, before the grade

`ConvertRequest::enhance` is a chain of steps that runs before anything else
touches the picture. It takes three kinds of step:

- a JPEG reconstruction (below);
- **restoring models** (×1): a denoiser, a deblurrer, a compression-artifact
  remover;
- **upscaling models** (×s): Lightroom's Super Resolution. The grade, masks,
  crops and the output size all see the enlarged frame.

Each model step is described the same way as the upscaler. On top of that it
takes a `strength` to blend its answer with its input, and any extra inputs
the model needs. Those can be a noise-level plane for DRUNet or a quality
number for FBCNN, either stated outright or **measured** on the frame with
the same noise estimator `Measure` reports.

The chain never rounds between steps. It hands the colour stage one float
frame, so the output is still rounded exactly once.

A **region** (an editor's 1:1 view) runs the chain only where it reaches:
each step's tiles are laid on the whole frame's grid, and only those whose
answers land in the region run. They are fed the whole frame's pixels and
added in the whole run's order, so the region is the full render cut, byte
for byte. A corner of a NAFNet + Real-ESRGAN ×2 chain ran 4 + 1 tiles where
the whole frame ran 6 + 6. A step that measures the noise still measures
the whole frame, and a JPEG reconstruction is solved whole and then cut.

| 512×384 sky crop, σ = 8 noise added; mean error vs the clean crop | code values |
|---|---|
| noisy input | 6.37 |
| PIXL's kernel denoiser (`GradeOp::Denoise`) | 1.12 |
| SCUNet, blind (retired 2026-10-07: too slow to ship) | 0.71 |
| DRUNet, noise level measured by PIXL | 0.51 |
| **DRUNet, noise level stated** | **0.33** |

| Also measured on 512×384 crops of the photograph | before | after |
|---|---|---|
| FBCNN on a quality-20 JPEG, detailed crop | 27.32 dB | **29.20 dB** |
| FBCNN on a quality-20 JPEG, flat sky | 38.45 dB | **45.73 dB** |
| NAFNet on a 9-pixel sideways motion blur, detailed crop | 21.07 dB | **27.47 dB** |

FBCNN, NAFNet and the Real-ESRGAN "weak denoise" upscaler are published only as
PyTorch weights. `tests/models/export/` turns them into ONNX with pinned
scripts that check the weights, compare PyTorch with ONNX Runtime, and produce
byte-identical files on every run.

### Which of them can this device run?

PIXL won't guess, but `benchmark()` will measure. Give it the models, the
providers (CPU, CoreML, CUDA, DirectML) and your budgets for load time, run
time and memory. For each model on each provider it reports:

- whether the provider registered on this machine;
- the load time, the first run and the median run;
- the peak memory;
- whether two runs gave the same bits;
- which budgets it missed.

A missing GPU is a line in the report, not an error. Run it once per device
and offer what fits.

| One 256×256 tile, 8 CPU threads (i7-14700F) | load | run | memory |
|---|---|---|---|
| realesr-general-x4v3 (→ 1024×1024) | 24 ms | 250 ms | +113 MB |
| NAFNet deblur | 727 ms | 94 ms | +260 MB |
| DRUNet denoise | 226 ms | 392 ms | +418 MB |
| FBCNN JPEG restore | 538 ms | 500 ms | +939 MB |
| SCUNet denoise (retired 2026-10-07) | 248 ms | 849 ms | +1.4 GB |
| SAM 2.1 Tiny encoder (1024², `--declared`) | 885 ms | 778 ms | +1.4 GB |
| SAM 2.1 Tiny decoder (one box, `--shape …`) | 80 ms | 12 ms | +134 MB |

A model with dynamic inputs — a prompt decoder's points — is fed shapes you
state (`BenchmarkFeed::Shapes`).

```sh
pixl benchmark drunet_color.onnx --ai-runtime libonnxruntime.so \
    --ai-provider cpu --ai-provider coreml --size 256 --condition 0.03
```

## 🧱 Getting back what a JPEG threw away

An 8-bit 4:2:0 JPEG is quantised DCT coefficients. A normal decode rounds three
more times: the inverse DCT's output, the chroma upsampling and the colour
conversion. The first rounding, when the file was written, is where blocking,
ringing and banding come from.

`EnhanceStep::JpegReconstruct` never decodes a pixel. It reads the file's
**coefficients themselves** (libjpeg-turbo's transformer with a custom filter)
and rebuilds the picture in floating point, with no model involved.

Among every image that re-quantises to **exactly** those coefficients, it picks
the one that minimises three terms:

- its total variation;
- plus `second_order` × the total variation of its gradient;
- plus `fidelity` × how far each AC coefficient strays from the centre of its
  quantisation interval.

Chroma is solved at the resolution the file stores it. A `ChromaUpsample` you
name brings it to full resolution: libjpeg's triangle filter, or a
luminance-guided one. RGB comes out in `f32` and is written at the depth you
ask for.

```rust
enhance: Some(vec![EnhanceStep::JpegReconstruct(JpegReconstruct {
    iterations: 40, second_order: 0.5, fidelity: 500.0,
    chroma: Some(ChromaUpsample::Triangle),
})]),
pixel: PixelSpec { depth: Some(Depth::Sixteen), channels: None },
```

The report recounts every coefficient of the result: `requantised_mismatches:
0` is the proof that the output is an image this file could have been made from.
On the 24 MP camera fixture that is 0 of 36 000 000 coefficients.

| Measured | libjpeg's decode | Rebuilt |
|---|---|---|
| PSNR, three crops × q30/q60/q92 | — | +0.2 to +0.9 dB in all nine cases |
| Banding on a shallow ramp at q50 (sum of squared column steps; the true ramp's is 0.31) | 32 | 0.35 |
| 24 MP camera JPEG, 8 threads on a 28-core x86-64 Fedora box | 0.35 s (the float decode) | 5.8 s (40 iterations), 742 MB peak |

`iterations: 0` is the exact float decode, without the extra roundings. The
right numbers depend on the picture, so they are yours, and the report says
which ones ran.

---

## 🔄 …or just a very good format converter

Every pixel format converts to every other one:

| Reads | Writes |
|---|---|
| JPEG · PNG · HEIF/HEIC/AVIF · JPEG XL · TIFF · WebP · RAW | JPEG · PNG · AVIF · JPEG XL · TIFF · WebP · DNG |

…with resizing (nearest, bilinear, Catmull-Rom, Lanczos3, or a model), explicit
bit-depth and channel control, optional linear-light resampling, and metadata
carried across container boundaries. HEIF, HEIC and AVIF files go through the off-by-default [`libheif` feature](../engine/formats.md#libheif-is-a-feature); without it only iPhone and iPad read them.
