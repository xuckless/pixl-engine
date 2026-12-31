# The camera's colour

Up: [index](index.md). Related: [develop](develop.md), [dng](dng.md), [colour master](../colour/master.md), [grade](../grade/index.md), [analysis](../analysis/index.md).
Full docs: docs/engine/raw.md (The camera's colour, DNG camera profiles, PIXL's camera database). Example tests: tests/colour_accuracy.rs, tests/dcp.rs, tests/dng.rs.

PIXL turns camera RGB into the working space by DNG 1.7.1 chapter 6 (colour and forward matrices, calibrations weighted in inverse temperature at the white), from the file's own profile, a profile you state, PIXL's own fitted profile for 46 bodies, or an Adobe `.dcp`. Don't multiply camera matrices yourself.

## Choose the camera colour

Use: `CameraColour` `'Container'` | `{ Stated: CameraProfile }` | `{ Pixl: { version } }` | `{ Dcp: DcpProfile }` (src/request.rs), `CameraProfile`, `ProfileIlluminant` (src/request.rs), `SourceInfo.camera_colour` (`CameraColourInfo`), `SourceInfo.camera_profile` (bindings/node/types.d.ts).

`colour` is required on `Scene` and `Develop`. `'Container'` is the file's own (LibRaw's Adobe D65 matrix for a camera format; a DNG's ColorMatrix, CameraCalibration, AnalogBalance and ForwardMatrix tags). `Pixl` is PIXL's fit for the body from a frozen database version; `probe` says which versions hold the camera.

```js
const { report: info } = await pixl.probe({ source: { Path: '/photos/IMG_0042.CR3' } })
const cc = info.camera_colour
const colour = cc && cc.pixl_versions.includes(1) ? { Pixl: { version: 1 } } : 'Container'
raw.Scene.colour = colour   // develop.md
```

Traps:
- `{ Pixl: { version } }` on a camera that version does not hold is refused by `raw.colour`, naming the camera. It never falls back to `Container`: the fallback above is yours. An unknown version is refused by `raw.colour.version`.
- Matching is by the exact make and model LibRaw (or a DNG's IFD0) gives; there is no fuzzy matching to work around.
- Under `Pixl`, start a temperature/tint UI from `info.camera_colour.as_shot_white` (the white through PIXL's calibrations), not `info.as_shot_white` (the file's own). Both are `WhitePoint`s (xy, temperature, tint).
- `info.camera_profile` stated back as `{ Stated: info.camera_profile }` develops byte for byte as `'Container'`: edit a copy of it to correct a matrix, don't rebuild it from EXIF.
- A stated profile is checked before a byte is read (`raw.colour...`): 1 to 3 illuminants, distinct temperatures, finite non-singular matrices, forward matrices on all calibrations or none, a positive analog balance. Four-colour sensors refuse a stated profile.

```js
// A corrected profile, stated whole
const stated = structuredClone(info.camera_profile)
stated.illuminants[0].color_matrix = myMatrix   // 3 x 3, rows XYZ -> camera
raw.Scene.colour = { Stated: stated }
```

## A DCP camera profile

Use: `readCameraProfile` (bindings/node/lib.d.ts), `DcpProfile`, `HueSatTable`, `TableEncoding` (bindings/node/types.d.ts), `MasterLook` (src/graph/nodes/pipeline/master_look.rs).

`readCameraProfile(buffer)` reads a `.dcp` (pure, synchronous) into the record a request states whole as `colour: { Dcp: profile }`, so a recipe reproduces without the file. Its matrices develop as `Stated` does; its HueSatMap and LookTable run in a `Scene` develop after the camera matrix; its tone curve runs on the master.

```js
const fs = require('node:fs')
const { report: profile } = await pixl.readCameraProfile({}, { bytes: fs.readFileSync('/profiles/Canon EOS R5 Adobe Standard.dcp') })
if (profile.unique_camera_model !== expectedModel) throw new Error('profile is for another camera')
raw.Scene.colour = { Dcp: profile }
// profile.baseline_exposure_offset: add it to the exposure your grade states (trap below)
```

Traps:
- The engine never matches a DCP to a camera: compare `unique_camera_model` yourself.
- `baseline_exposure_offset` (stops) is read and never applied. Adobe adds it to the exposure; add it to the exposure your grade states (a `Primary` exposure: [grade](../grade/index.md)), or the render is that many stops off Adobe's.
- The tables need `Scene` (`raw.colour` under `Develop`). The tone curve needs `color: { Master: { headroom: false, look: 'Colorimetric', ... } }`, refused by `raw.colour.tone_curve` otherwise (DNG's curve ends at white).
- `profile.camera.analog_balance` must stay `null`: the file's own AnalogBalance is used.
- Not a DCP, no ColorMatrix1, or a malformed part: `InvalidRequest` on `bytes`, naming the part. Adobe `.xmp` profiles are not read.
- A changed profile makes a master cache stale ([colour master cache](../colour/master-cache.md)).
