# How PIXL works

<sub>[README](../../README.md) · [What you can build](what-you-can-build.md) · [How it works](how-it-works.md) · [Using it](using-it.md) · [Bring your own codec](bring-your-own-codec.md) · [Measured](measured.md) · [Topic docs](../engine/)</sub>

Moved from the README on 2026-11-23, word for word; the API has grown since some of it was written, and [surface.md](../engine/surface.md) is the current contract.

## What PIXL will never do for you

This list is the feature, not a disclaimer. Every item is a judgement call that
belongs to the app that knows its users:

- Route by file extension, or re-sniff a file you already told it about
- Decide a quality, an effort level or a codec
- Decide whether a conversion is *worth it* (it isn't always — see the chart in [what you can build](what-you-can-build.md))
- Pick a tone-mapping operator or invent a mastering peak
- Press "Auto"
- Batch, keep a thread pool, pick a thread count, report progress, or
  decide when a call is no longer wanted (it uses exactly the `threads` a
  request names, on scoped threads that end with the call, and the output is
  identical whatever that number is; a `CancelToken` on the request is only a
  flag it looks at)
- Fall back to a second-best path when the first fails
- Clamp anything to what it guesses your device can handle
- Drop your alpha channel or halve your bit depth to make a request succeed

Batching, concurrency, progress and the decision to cancel belong to the
caller — an HTTP service or a Node host. Both wrap the same calls.

## The pipeline

```mermaid
flowchart TD
    S["source bytes"] --> D["decode<br/><i>the decoder you named —<br/>wrong guess = FormatMismatch, not a reroute</i>"]
    S --> JR["JpegReconstruct<br/><i>coefficients → f32, in place of the decoder</i>"]
    JR --> CH
    D --> R{"RAW?"}
    R -- "yes" --> RW["develop or lift the preview<br/><i>only because you asked</i>"]
    R -- "no" --> CH
    RW --> CH["channel count<br/><i>first: it decides what a<br/>colour profile must describe</i>"]
    CH --> CO["colour + resize<br/><i>together, at the source's full precision</i>"]
    CO --> DP["depth<br/><i>last</i>"]
    DP --> E["encode<br/><i>every parameter yours</i>"]
    E --> M["attach metadata<br/><i>EXIF · ICC · XMP · IPTC, verbatim</i>"]
    M --> O["output bytes + report"]
```

Inside the colour stage, when any float work is needed (a grade, a tone map, a
linear-light resize), there is exactly **one excursion into floating point**:

```
split alpha → ingest to linear → lens correction → retouch → grade → resample in linear light
            → sharpen for the output size → overlays
            → round to the output depth → merge alpha
```

Which is why the answer to "how many times were my pixels rounded?" is a number
in the report, not a guess.

## Rounded once, and it says so

Every `convert` returns a `LossReport`:

```
loss: 16→8 bits, 1 rounding, one float pass, dithered
```

Source bits, output bits, **how many times the pixels were quantised to
integers**, whether that happened inside a single float pass, and whether the
encoder itself is lossy or subsamples chroma. A 16-bit RAW graded through three
stages and written as 8-bit JPEG rounds **once**. Read the report; never assume.

When one rounding still isn't enough — a shallow sky gradient, say — `Dither::TriangularNoise { seed }`
adds reproducible triangular-PDF noise at that single rounding. On the test
gradient it cuts visible banding by 4×, and the same seed always gives the same
bytes.

## Colour, in detail

Colour is resolved, carried, and — only when asked — transformed.

- **Resolution order:** embedded ICC profile → CICP code points → the format's
  documented default. `SourceInfo::color_source` says which one answered.
- **CICP** (ITU-T H.273 code points) is modelled alongside the ICC profile,
  because on a phone HEIC it is frequently the *only* colour description present.
  AVIF carries it as a real `nclx` box; JPEG XL as its colour encoding.
  For sinks with no native slot, the colour stage synthesises an equivalent ICC
  profile so the colorimetry survives anyway. The matrix coefficients are the
  one code point a sink overrides: PNG stores RGB and says identity, while
  AVIF takes the matrix you name (`YCbCrMatrix::Bt601 | Bt709 |
  Bt2020Ncl | Identity`). The same `nclx` struct drives libheif's RGB → Y/Cb/Cr
  conversion and the box a decoder converts back with, so the two cannot
  disagree, and a box that disagrees with the pixels is how a neutral frame
  comes back magenta. `Identity` with `lossless` (4:4:4) is the one HEIF that
  gives back every decoded pixel exactly: nothing is converted. HDR output
  carries its measured MaxCLL/MaxFALL as a `clli` box.
- **Every resize is in linear light with premultiplied alpha.**
  Averaging gamma-encoded samples darkens downscales, and un-premultiplied alpha
  haloes hard edges.
- **`Preserve` with no resize is the fast path**: no colour-management call, no
  float buffer, byte-identical to what a colour-unaware engine would produce.

Transforms run through **Little CMS**, vendored, with the rendering intent and
black-point compensation you name.

## Metadata is copied, never "fixed"

EXIF, ICC, XMP and IPTC are normalised to their bare payload and copied
**verbatim** — never parsed, never rewritten, never repaired. The container
wrapper each format wants (JPEG's `Exif\0\0`, the 4-byte offset HEIF and JXL
prepend, the Photoshop resource block around IPTC) is applied at each boundary.

| Sink | EXIF | ICC | XMP | IPTC |
|---|---|---|---|---|
| JPEG | APP1 | APP2 | APP1 | APP13 `8BIM` |
| PNG | `eXIf` | `iCCP` | `iTXt` | — |
| AVIF | ✓ | ✓ | ✓ | `iptc` item |
| JPEG XL | `Exif` box | ✓ | `xml ` box | — |
| TIFF | IFD0 + sub-IFDs | tag 34675 | tag 700 | tag 33723 |
| WebP | `EXIF` chunk | `ICCP` chunk | `XMP ` chunk | — |
| DNG | the camera's own (MakerNote as `DNGPrivateData`) | — | — | — |
| Linear DNG | IFD0 + sub-IFDs | — (its ColorMatrix) | tag 700 | — |

A sink with nowhere to put a block reports `false` in `metadata_written` rather
than pretending. TIFF is the one exception to "verbatim": there EXIF *is* the
file's directory, so it is re-serialised — the bytes differ, the tags compare
equal, and the test checks the tags.

## The two bit-exact paths

Only two conversions reproduce their source byte-for-byte, and they are inverses
of each other:

- **`JxlJpegRepack`** — JPEG → JPEG XL, ~19% smaller, no pixel ever decoded
- **`JpegFromJxl`** — back again, byte-identical

The second works **only** when the JXL carries JPEG reconstruction data.
Otherwise it returns `Unsupported` rather than quietly re-encoding, which would
be lossy. Everywhere else, "lossless" means lossless *of the decoded pixels*: a
JPEG → PNG keeps every decoded sample but can never reproduce the JPEG
bitstream.

## Errors name the field to change

`PixlError` is the whole story — nothing is logged and swallowed, no path
half-succeeds, and no variant is a catch-all.

| Variant | Means |
|---|---|
| `Io { path, detail }` | the source could not be read, or the sink written |
| `InvalidRequest { field, detail }` | the request contradicts itself — fix that field |
| `FormatMismatch { declared, detected }` | `input` does not match the bytes |
| `Decode { format, detail }` | the named decoder rejected the data |
| `Unsupported { operation, detail }` | a combination PIXL will not perform |
| `EncoderUnavailable { encoder, detail }` | the codec is missing from the backing library |
| `Encode { encoder, detail }` | the encoder ran and failed |
| `Metadata { kind, detail }` | metadata you asked for could not be read or attached |
| `Color { operation, detail }` | a colour transform could not be built or applied |
| `Model { stage, detail }` | your model or runtime failed to load or run; `stage` says where (a description you can fix is `InvalidRequest` naming the field) |
| `Grade { stage, detail }` | an operation could not run on these pixels |
| `NotImplemented { feature }` | a named seam with no implementation in this build |
| `Cancelled { stage }` | you cancelled the call's `CancelToken`; nothing was written |

House rules in the source: no `todo!()`, no `unwrap()`/`expect()` outside tests,
no log-and-continue in a conversion path, and every `unsafe` block carries a
`// SAFETY:` note.

## What it's built on

| Job | Library |
|---|---|
| JPEG | `turbojpeg` (libjpeg-turbo, SIMD, built from vendored source) |
| PNG | `png` 0.18 — native depth and colour type preserved |
| HEIF / HEIC / AVIF | `libheif`, 8/10/12-bit: HEIC is read (libde265) but never written; AVIF is read and written (aom) |
| JPEG XL | libjxl 0.11, through PIXL's own bindings (generated once with bindgen, committed) |
| TIFF | `tiff` 0.11 in and out (the directory), `weezl`/`flate2` for the strips |
| WebP | `libwebp` |
| RAW | LibRaw 0.22.2, built from its unmodified source with PIXL's own C++ shim into one shared library, pixl_libraw (CDDL-1.0; the shim MIT), beside the addon; everything after the decode (levels, white balance, demosaic, colour) is PIXL's |
| DNG | PIXL's own reader and writer, from the DNG 1.7.1 specification (lossless JPEG both ways, deflate through `flate2`, lossy JPEG and JPEG XL tiles through libjpeg-turbo and libjxl) |
| Colour management | Little CMS via `lcms2`, vendored |
| Resampling | `fast_image_resize` (SIMD, 8- and 16-bit) |
| Bindings | `napi-rs` 3 — the Node-API binding in `bindings/node` |
| Upscaling | `ort` / ONNX Runtime, loaded dynamically |

LibRaw is C++ parsing untrusted files inside the host's process. PIXL's shim
(`libraw-src/shim`) catches every exception at its boundary — one unwinding
into Rust would be undefined behaviour — and hands Rust fixed-width plain data
only. Truncated and corrupted files are tested to come back as errors, and the
RAW decoders are fuzzed under AddressSanitizer. LibRaw and the shim are one
shared library, **pixl_libraw**, beside the addon, and its sources travel with
it: LibRaw's release, the shim (MIT), and the `CMakeLists.txt` the engine is
built with, with `REBUILD.md` on how to rebuild the library and put it in
place. Every release rebuilds it that way from what it ships and reads a RAW
through the rebuild.

## Not in 0.9.0 (as written then)

Honest about its own edges, same as everywhere else. [`TODO.md`](../../TODO.md) carries the
detail.

- **Nothing *produces* HDR from an SDR source.** PQ/HLG files survive into
  HDR-capable sinks untouched, and can be tone-mapped down, but there is no
  policy for going up.
- **Grading an HDR source** is refused except after a tone map (`ToneMap` +
  grade is the supported route, and works).
- **A grade or a tone map cannot be combined with `Resampler::Ai`** in one call —
  the model wants display-referred sRGB, which both produce last. Run them as
  two conversions. The same goes for PQ/HLG pixels: tone map to SDR first,
  then upscale.
- **Upscaler memory**: the output accumulator is `f32 × 3` per output pixel
  (the tiles cross-fade as an exact partition of unity, so there is no weight
  plane), so a 24 MP source needs about 1.2 GB for the output alone at ×2 and
  4.6 GB at ×4. Tiling bounds what the *model* sees, not the accumulator.
- **Writing `cICP` into PNG** does not yet reach the file: the `png` crate
  decodes the chunk but has no encoder path for it, so the colour description
  survives via the embedded ICC profile instead. `ConvertReport` currently
  reports this optimistically. AVIF and JPEG XL are unaffected and are
  covered by tests.
