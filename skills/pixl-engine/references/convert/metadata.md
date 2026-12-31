# Metadata

Up: [index](index.md). Related: [encoders](encoders.md), [what convert did](what-happened.md), [colour](../colour/index.md), [geometry](../geometry/index.md) (orientation).
Full docs: docs/engine/formats.md (Metadata), src/request.rs (`MetadataPolicy`), src/exif.rs. Example tests: tests/conversions.rs, bindings/node/__test__/smoke.test.mjs.

PIXL carries EXIF, ICC (with CICP and luminance signalling), XMP and IPTC from source to output, each block copied verbatim into the right place for every container. Don't extract and re-inject metadata with exiftool or a JS library; state which blocks to keep and read what landed.

## Choosing the blocks

Use: `MetadataPolicy` (src/request.rs), `SourceMetadata` (src/graph/nodes/pipeline/source_metadata.rs), `FramingReport` (src/framing.rs), `EncodeFile` (src/graph/nodes/pipeline/encode_file.rs).

`metadata: { exif, icc, xmp, iptc }`, four booleans, all required. `icc` covers the ICC profile, the CICP code points and the content light level together: they all describe the pixels. In the graph, `EncodeFile` filters the source's blocks by this policy and `SourceMetadata` reads back what a written file actually carries (the old `ConvertReport.metadata_written` is gone).

```js
// Share a photo without location or camera data, keeping its colour.
const fields = { metadata: { exif: false, icc: true, xmp: false, iptc: false } }
const { report } = await pixl.convert({ ...request, ...fields })
// graph: read the written bytes back through SourceMetadata (or probe) to see what landed.
```

| Sink | EXIF | ICC | XMP | IPTC | CICP |
| --- | --- | --- | --- | --- | --- |
| JPEG | APP1 | APP2 | APP1 | APP13 | via ICC |
| PNG | `eXIf` | `iCCP` | `iTXt` | none | `cICP` + `cLLI` |
| AVIF | yes | yes | yes | `iptc` item (libheif and PIXL read it) | `nclx` |
| JPEG XL | `Exif` box | yes | `xml ` box | none | colour encoding |
| TIFF | IFD0 + Exif/GPS sub-IFDs | tag 34675 | tag 700 | tag 33723 | via ICC |
| WebP | `EXIF` | `ICCP` | `XMP ` | none | via ICC |
| DNG | the camera's own, always | none | none | none | none |

Traps:
- Blocks are copied, never parsed, rewritten or "fixed". To change a tag (copyright, GPS) edit the file afterwards with a metadata tool; PIXL will not.
- A sink with no place for a block leaves it out (PNG, WebP and JPEG XL for IPTC). Read the written file back (`SourceMetadata` / `probe`); don't assume.
- `icc: false` writes no colour description; a picture that is not sRGB then shows wrongly everywhere. Convert to sRGB first if you must strip it: [colour](../colour/index.md). It is refused (`metadata.icc`) under `Master`, when writing a gain map (`encode.gain_map`) and with `encode: { Pixels }`.
- The bit-exact paths (`JxlJpegRepack`, `JpegFromJxl`) and the master cache need every flag `true`; DNG always carries the camera's EXIF, whatever you state.
- EXIF dimensions are never rewritten: after a resize or `decode_reduce` they state the source's size.

## Orientation and EXIF

Use: `FramingReport.exif_orientation_reset` (src/framing.rs), `SourceInfo.orientation`, `SourceInfo.exif_orientation` (src/request.rs).

With `framing: null` the pixels stay as decoded and the EXIF Orientation tag is carried, so a viewer turns them. When the pixels were turned already (by `framing`, or by the decoder for a HEIF's `irot`/`imir`), PIXL rewrites the tag to 1: `EncodeFile.reset_exif_orientation` is set and `FramingReport.exif_orientation_reset` says so (the `Framing` node's detail carries the report).

```js
const { report: info } = await pixl.probe({ source: { Path: path } })
const upright = info.orientation === 1 // otherwise it still needs turning: state framing.orientation (../geometry/index.md)
```

Traps:
- Don't rotate pixels yourself and keep the tag: viewers turn them a second time. Let `framing` do it and the tag is reset.
- `exif_orientation` is the file's own tag, informational; `orientation` is what is still to apply (1 for a RAW or HEIF, already turned).
- A developed RAW's EXIF has no MakerNote and no orientation tag (the pixels are already upright).
