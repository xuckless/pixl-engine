# Geometry

Up: [SKILL.md](../../SKILL.md). Related: [grade](../grade/index.md), [raw](../raw/index.md) (`dngLensCorrection`), [ai](../ai/index.md) (inpainting models), [convert](../convert/index.md) (resize).
Full docs: docs/engine/geometry.md. Examples: bindings/node/__test__/smoke.test.mjs (lensFrame, framingCrop, uprightFromLines, the Upright, LateralCa and HealSource analyses); tests/framing.rs, tests/transform.rs, tests/lens.rs, tests/upright.rs, tests/retouch.rs.

PIXL orients, corrects the lens, retouches, straightens, applies perspective and crops inside `convert`, each warp one resample, and it suggests the numbers (upright, lateral CA, a heal's source) without applying them. Don't rotate or crop pixels in JS, and don't port a lens or line-detection library: state the numbers, or ask a `suggest*` call for them.

- [framing.md](framing.md): `framing` (orientation, straighten, crop, perspective, `outside`), `framingCrop`, the `Upright` analysis, `uprightFromLines`.
- [lens.md](lens.md): `lens` (distortion, lateral CA, vignetting, flat-field), `lensFrame`, the `LateralCa` analysis.
- [retouch.md](retouch.md): `retouch` (clone, heal, content fill, AI remove, red eye, pet eye), the `HealSource` analysis.

## Where each step runs

Use: `ConvertRequest` (`framing`, `lens`, `retouch`, `region`; bindings/node/types.d.ts, src/request.rs), `Framing`, `Region` (src/framing.rs).

In a `convert`, in this order: decode, `framing.orientation`, the `enhance` chain, `lens`, `retouch`, the `region`'s cut, the `grade`, `framing`'s transform, rotation and crop (one resample), `resize`, `output_sharpen`, `overlays`, the egress. Everything after the lens sees the **lens-corrected frame**: `report.frame_width` / `frame_height`, every mask, retouch and region coordinate are of it.

```js
const { report: info } = await pixl.probe({ source: { Path: path } })
const request = { /* ...the rest of the request: ../convert/index.md#the-whole-request */
  framing: { orientation: ORIENTATION[info.orientation], rotate_degrees: 0,
    rotate_resampler: 'Lanczos3', crop: null, transform: null, outside: null },
  lens: null, retouch: null }
const { report, objects } = await pixl.convert(request)
// every normalised coordinate is a fraction of the oriented, lens-corrected frame
```

(`ORIENTATION` is the map from EXIF 1 to 8 in [framing](framing.md#orientation-straighten-crop).)

Traps:
- Without `framing`, nothing is turned upright: the frame is the decoded one and the EXIF tag travels as it was. Pass `probe`'s `orientation` as `framing.orientation` to show a phone photo upright. A RAW is developed upright already (`info.orientation` is 1).
- A mask, a retouch spot or a region drawn on an uncorrected preview is in the wrong place once `lens` changes the frame. Draw on a render with the same `lens`.
- The grade runs before straightening: a vignette or gradient that must follow a rotated crop is placed in the unrotated frame ([ops](../grade/ops.md), `Vignette`).
- `lens` and `retouch` force the float pass and are refused on the bitstream copies, RAW to DNG and with `resampler: 'Ai'`; `framing.rotate_resampler: 'Ai'` is refused too.
- A region on a framed photo is a rectangle of the framed output, not of the frame: [regions](../grade/regions-inspect.md).
