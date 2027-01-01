# Gain maps

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Gain maps (`src/gainmap/`)

A gain-map file holds two renditions — a base and a map that lifts it to the
other — and neither is the obvious one, so **`gain_map` is required exactly when
the source carries a map and refused otherwise** on `ConvertRequest` and on
`DecodeFile` (the graph's source node; `gain_map_of` checks the bytes after the
header; the byte-exact transcodes refuse the field and carry the map as bytes).
`probe` fills `SourceInfo::gain_map` (kind, map geometry, both headrooms).

**Reading** (`read.rs`, one answer per file, the report naming it): ISO 21496-1
first — a HEIF `tmap` item (the box walk in `heif_boxes.rs`: `iinf`, `iref dimg
[base, map]`, `iloc` method 0 or 1 with `idat`), or a JPEG map's APP2 after the
URN — then Adobe's `hdrgm` XMP in the JPEG map, then Apple's legacy map (the
primary's `auxC urn:com:apple:photo:2020:aux:hdrgainmap` in a HEIC, an MPF
second image with `HDRGainMap` XMP in a JPEG). A JPEG's second image is found
through its MPF index (`mpf.rs`, CIPA DC-007, either byte order). A file with
both a `tmap` and the aux map (an iPhone 17) is read as ISO. A `tmap` whose
base (`dimg`'s first item) is not the primary describes another image and is
not read. The map's channels are the map image's own (1 for monochrome, 3 for
colour), whatever the metadata's channel flag says. The box walk compares each
size with the room left, and an item is never longer than its file.

Applying a HEIF's gain map by its item needs the [`libheif` feature](formats.md#libheif-is-a-feature).

**Apple's legacy map is applied as Core Image applies it** (decided
2026-10-03, measured against macOS 27.0's renders): headroom
`2^stops` with stops from MakerNote tags 33/48 by Apple's piecewise formula
("Applying Apple HDR effect to your photos", fetched 2026-09-29), and `hdr = sdr
· (1 + (min(H, h) − 1) · map^2.2)` (`Formula::AppleLegacy`), HEIC aux map and
JPEG MPF map alike: a pure 2.2 gamma on the map (even one tagged Linear Gray),
not the Rec.709 curve Apple's document gives, and a display of headroom `H`
below the file's `h` taken linearly. `HDRGainMapHeadroom` (map version 2) is a
**ratio** (item 30). libultrahdr v2.0.2 reads these maps otherwise, so its
decodes of Apple files are not references.

**`GainMapMode::Apply { headroom_stops, signal }`** (`apply.rs`, `DecodeFile`)
runs at decode, before orientation: the base → linear PixlRGB through its own
profile, the map resampled bilinearly to the base's size, per pixel `(e +
offset_base) · 2^(w · lerp(min, max, v^(1/γ))) − offset_alternate` with `w =
clamp((H − base) / (alternate − base), 0, 1)` (a three-channel map image, or
three sets of numbers, in the base's own linear primaries, `base_to_working`;
over a grey base, one set of numbers takes the map's luma). The result is a graph image
with headroom (`ColourState::headroom_nits`, 1.0 = the base's white): **1.0 is
the base's white**, and the frame behaves as a PQ/HLG source that `hdr`
describes (required; `reference_white_nits` is what that white stands for).
`HdrIngest::linear` takes it unchanged; `ToneMap` takes it ×white → the `hdr`
limit → the operator, as a PQ export of it would go (`ToneMapPlan::linear_source`),
and `sdr` renders it bit for bit as `ToneMap` does. Refused by name: `hdr`
missing, a negative headroom, an SDR `signal`, `Assign` (`gain_map`), `Expand`
(`colour`), `ToneMap` into an HDR space (`colour.to` — choose the rendition with the
headroom), `Peak::FromFile` (`colour.source_peak`), `enhance`, `ImageAnalysis`
on an HDR image (`inputs`: the image reaches nits and the analysis reads
display-referred pixels), an HDR base, a three-channel map over a grey base, an
alternate-space three-channel map. `Base` reads the base and nothing carries
the map through.

**Writing** (`write.rs`; graph node `EncodeGainMapFile`): `Encode::Jpeg`/`Avif
{ gain_map: Some(GainMapEncode { scale, channels, quality, gamma, offset_sdr,
offset_hdr, gain_min_log2, gain_max_log2, hdr_capacity_min,
hdr_capacity_max }) }`, valid only with an HDR picture beside the SDR base
(`sdr`, or a master with headroom) and `metadata.icc`. The map is computed
where the master (nits, after the limit) and the rounded SDR base both exist:
the base read back to linear, the master ÷ `sdr.target_peak_nits`,
`log2((hdr + o_hdr)/(sdr + o_sdr))` of the working luminances (one channel) or
per channel in the base's primaries (three), resampled to `ceil(size / scale)`
bilinearly, placed in `min..max` (clamped and counted), rounded to 8 bits
once. A fitted map's capacity is `log2(min(peak, ceiling) / base white)`: no
map when nothing lies above the base's white, and refused
(`map.hdr_capacity_min`) when not above the stated minimum. The `EncodeGainMapFile` node's `NodeReport.detail` reports the map's
size, channel count and bytes; the master's built-in map is made the same way
with `fit`. The ISO block has a denominator per value (item 66).
- **A one-channel map restores luminance and nothing else** (the
  device check): its HDR keeps the base's colour, which beside a per-channel
  tone-mapped base looked faded on a Mac (sky colourfulness 0.041
  against the master's 0.066; three channels give back 0.066). The iPhone's own
  base keeps the master's colour and moves only brightness, which is what lets
  one channel serve it. Beside a per-channel rendition, write three channels.
- **The UltraHDR JPEG** is the sink's own JPEG plus XMP (`hdrgm:Version` and the
  Container directory, only when the base has no XMP of its own — then ISO
  alone), the ISO version block and an 86-byte MPF index (filled in place), then
  the map JPEG with its `hdrgm` XMP and ISO APP2.
- **The HEIF writer** encodes the map as a second image (grey, or RGB with the
  base's matrix; nclx 2/2), adds a `tmap` item (`iref dimg [base, map]`, `ispe`,
  an essential `colr` nclx with the master's transfer), brand `tmap`, then
  `finish_gain_map_file`: the map's `infe` hidden, the `tmap`'s un-hidden (item
  29), `grpl { altr [tmap, base] }` at the end of `meta`, every method-0 `iloc`
  offset past it shifted.

Measured (`tests/gainmap.rs`, 10-bit PQ codes): libultrahdr's own file against
its own decode, mean 2.6 per sample (map registration differs; the bases decode
identically); the iPhone's two readings agree to a median of 0.094 stops;
written and read back against the master, a q100 4:4:4 JPEG with a full-size
three-channel map mean 0.86, a lossless AVIF base mean 0.38. The base of a
written file is the rendition exactly (lossless AVIF) or the same JPEG. DNG
1.7.1 gain maps (§4.6) wait for a ProRAW fixture and §12.

**The iPhone corpus** (`tests/heic/`, `tests/heic.rs`): eleven private
HEICs, not distributed, so their tests are `#[ignore]`d and public CI does not
run them (`tests/heic/README.md` is the manifest and lists what that leaves
unproven): an iPhone 17 on iOS 26.4/27.0 (ISO
`tmap` beside the legacy map, 12 and 48 MP) and an iPhone 13 Pro on iOS
17.5.1/18.6.1 (legacy only; ultra wide, tele, front camera with `irot` +
`imir`, a Live Photo still, a Photos edit cut to 3743 × 2807).
- **Held:** each file's upright size, orientation 1 with the camera's value in
  `exif_orientation`, the map's dialect, size and headroom; `Base` and `Apply`
  at full size, the rendition above white and never past the file's headroom;
  a turned file written upright under Orientation 1.
- **ISO against legacy** (the `tmap` renamed away): the same headroom to 1e-3,
  renditions agreeing to a median of ≤ 0.032 stops. They differ by design: ISO's
  minimum gain can be below 1, the legacy formula never darkens.
- iOS 26's auxiliary images (sky matte, linear thumbnail, style delta, portrait
  mattes) are skipped; every map is full range.
- **Apple's renders** (`tests/heic/pixl-heic-reference.swift`, run once on a
  Mac), with these bounds (2026-10-03): the base within 2 codes at
  8 bits, no more than 0.001% of samples over 1, 1.5 the aim; the HDR within a
  luminance mean of 1.0 / p99 4.0 ten-bit PQ codes over the pixels where
  Apple's render has no negative channel. All eleven pass (base ≤ 1.27 codes,
  HDR mean ≤ 0.85, p99 ≤ 3.80). The renders live with the corpus
  (`tests/heic/renders/`, pinned in the README), so both tests are
  `#[ignore]`d and run by hand. A disagreement is a reader fix on its own
  branch. `IMG_1222`'s `hdr_expand` is left out (Apple's own two readings
  differ; `EXPAND_DIFFERS`).
- **Gaps** : a Portrait with depth, an SDR HEIC, 24 MP and an Android HEIC are untested.
- The tests take turns (`ONE_AT_A_TIME`) and measure through histograms (the
  48 MP rendition is 585 MB of `f32`).
