# Colour

Up: [SKILL.md](../../SKILL.md). Related: [convert](../convert/index.md), [analysis](../analysis/index.md), [raw](../raw/index.md), [grade](../grade/index.md).
Full docs: docs/engine/colour.md, docs/engine/master.md, docs/engine/gain-maps.md, docs/pixlrgb/, docs/integration.md (4.3, 4.5). Example tests: bindings/node/__test__/smoke.test.mjs, tests/hdr.rs, tests/master.rs, tests/gainmap.rs, tests/pixlrgb.rs.

PIXL already resolves every source's colour, converts through Little CMS, tone maps PQ/HLG, expands SDR into HDR, renders its own HDR master with a gain map, and reads and writes gain maps. Never decode to RGB and convert in JS, never guess a file's space from its extension: name a `ColorPolicy` and read the render's node lines.

- [policies.md](policies.md): `Preserve`, `Assign`, `ConvertTo`, colour space names, resizing.
- [hdr.md](hdr.md): PQ and HLG sources, `ToneMap`, `Expand`, `hdr` (working in HDR), the limit, `sdr` (an SDR rendition), light levels.
- [master.md](master.md): `ColorPolicy::Master`, the engine's own SDR/HDR path; the display target, float output, the SDR companion, the look.
- [master-cache.md](master-cache.md): `Encode::MasterCache`, rendering from it, `StaleCache`.
- [gain-maps.md](gain-maps.md): reading a gain-map file (`gain_map`: `Base` or `Apply`) and writing one (`encode.gain_map` beside `sdr`).

## Colour is resolved, never assumed

Use: `probe` (bindings/node/lib.d.ts), `SourceInfo` (`color`, `color_source`, `has_icc`, `has_cicp`, `is_hdr`, `peak_nits`) (bindings/node/types.d.ts), `NodeReport` (src/graph/render.rs).

The order is: an embedded ICC profile, then CICP code points (a HEIF `nclx`, PNG `cICP`, JXL colour encoding), then the format's documented default, sRGB, reported as `Assumed`. `probe` tells you which before you choose a policy; the report tells you what was written.

```js
const pixl = require('@xuckless/pixl-engine')

const { report: info } = await pixl.probe({ source: { Path: '/photos/IMG_0042.heic' } })
// info.color: a human-readable name; info.color_source: 'IccProfile' | 'Cicp' | 'Assumed'
// info.is_hdr: PQ or HLG; info.peak_nits: what the file states, or null
const { report, objects } = await pixl.convert({ /* ...the rest of the request: ../convert/index.md#the-whole-request */ color: 'Preserve' })
// report.render.nodes: the ingest and EncodeFile lines say what was read and written
```

Traps:
- `color_source: 'Assumed'` means the file said nothing. It is not "the file says sRGB". If you know better (a camera that strips its profile), retag with `Assign`: [policies.md](policies.md#assign-retag-without-touching-pixels).
- An embedded profile that does not describe the pixels (an RGB JPEG with a grey profile, a CMYK or Lab profile, a device link) is refused as `InvalidRequest` on `color` right after the decode. `Assign` is the override: it never reads the profile.
- A phone HEIC often carries CICP and no ICC profile. That is a full description, not a missing one; `has_icc: false` is not a reason to `Assign`.
- Profiles PIXL builds are reproducible: the same conversion writes the same bytes on any OS. Don't hash-compare against another tool's output.
- Every name here is a `ColorSpaceRef`; the list is in [policies.md](policies.md#colour-space-names).

## Pick the policy

Use: `ColorPolicy` (src/color/mod.rs; the Node shape in bindings/agent/manifest/engine.schema.json).

| You want | `color` | Page |
| --- | --- | --- |
| Copy colour as it is (fastest path) | `'Preserve'` | [policies.md](policies.md#preserve-the-fast-path) |
| Fix a file that lies about its space | `{ Assign: { to } }` | [policies.md](policies.md#assign-retag-without-touching-pixels) |
| sRGB for the web, P3, a printer's ICC | `{ ConvertTo: { to, intent, black_point_compensation } }` | [policies.md](policies.md#convertto-transform-through-little-cms) |
| A PQ/HLG photo as SDR, or remastered to another peak | `{ ToneMap: {...} }` | [hdr.md](hdr.md#tonemap-hdr-down-to-sdr-or-to-another-peak) |
| An SDR photo placed in PQ/HLG | `{ Expand: {...} }` | [hdr.md](hdr.md#expand-sdr-into-pq-or-hlg) |
| A photo editor's output: one master, SDR or HDR by the sink, gain maps built in | `{ Master: {...} }` | [master.md](master.md) |

Traps:
- There is no `Auto` policy. A PQ/HLG source into an SDR sink under `Preserve` or `ConvertTo` is `Unsupported` naming the transfer function: choose `ToneMap` or `Master` yourself ([hdr.md](hdr.md)).
- A file with a gain map needs `gain_map` on the request whatever the policy ([gain-maps.md](gain-maps.md)).

## PixlRGB, the working space

Use: `ColorSpaceRef` `'PixlRgb'`, `'LinearPixlRgb'` (bindings/node/types.d.ts).

Every float stage (grade, tone map, master, a RAW `Scene` develop) works in linear PixlRGB: primaries wide enough that every colour of sRGB, P3, Adobe RGB and Rec.2020 is positive, white D65. You meet it as a target (`ConvertTo { to: 'LinearPixlRgb' }`), as the master's float output, and as what a `Scene` frame is described by. The spec and both ICC profiles are in docs/pixlrgb/.

```js
// A 16-bit linear PixlRGB TIFF for another editor
const { report, objects } = await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  pixel: { depth: 'Sixteen', channels: null },
  encode: { Tiff: { compression: 'Deflate' } },
  color: { ConvertTo: { to: 'LinearPixlRgb', intent: 'RelativeColorimetric', black_point_compensation: false } },
})
```

Traps:
- An 8-bit output described by either PixlRGB profile that PIXL converts into, grades or narrows is refused by `pixel.depth`: use `Sixteen` or `F32`. An 8-bit PixlRGB file only copied keeps its 8 bits.
- No CICP code names PixlRGB; it is always described by its ICC profile. A float reader of PIXL's output needs ICC support.
- Its blue luminance weight is negative (`Y = 0.33774 R + 0.67539 G - 0.01313 B`), so a value pushed outside the visible range can have `Y < 0`. Don't compute luma on working floats with Rec.709 weights.
- Rec.2020 is a signal's primaries (PQ/HLG), not the working space. Don't name `'Rec2020'` expecting the working frame.
- `'AcesCct'`, `'DavinciIntermediate'` and `'PixlLog'` are grading spaces only: refused as `color.to` under every policy and as `sdr.to`. See [grade](../grade/index.md).
