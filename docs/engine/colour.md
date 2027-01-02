# Colour: resolution, policies, CICP, HDR, PixlRGB

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Colour

This is the part that earns its complexity. Colour is resolved, carried and — when
asked — transformed. It is never assumed silently.

**Resolution order**, reported in `SourceInfo::colour_source`:
embedded ICC profile → CICP code points → the format's documented default (sRGB,
reported as `Assumed` so a caller can tell "the file says sRGB" from "nothing
said"). Grey pixels whose resolved space is an RGB one (an untagged grey file,
or an RGB source reduced with `pixel.channels: Some(1)`) are described by a grey
profile with that space's curve (`cms::source_profile`), which is also what
`Preserve` writes for grey; lcms2 refuses an RGB profile over a `GRAY` buffer.

**An embedded profile must describe the pixels' colour model** (item 79; `cms::embedded_mismatch`). Its data colour space is the pixels'
(Gray for one colour channel, RGB for three) and its class a source's;
PIXL's linear PixlRGB profile describes a grey frame too. Anything else (an
RGB JPEG with a grey profile, a grey PNG with an RGB one, a CMYK or Lab
profile, a device link, an abstract or named-colour profile) is refused
right after the decode, before Little CMS is asked: by `colour` in `convert`
unless it is `Assign` (the override, which never reads the profile), by
`encode` on the JPEG repacks, by `source` on every call with no colour
override, by `overlays[i].source.*` for an overlay. `source_profile` keeps a
backstop (`Color { "embedded ICC profile" }`).

**`ColourPolicy`:**

| Policy | Pixels | Output tag |
|---|---|---|
| `Preserve` | untouched | the source's own description, carried through |
| `Assign { to }` | untouched | re-tagged as `to` — for files that lie about themselves |
| `ConvertTo { to, intent, black_point_compensation, gamut }` | transformed via Little CMS; `gamut: Compress { reach }` first runs the master's gamut compression toward `to`'s primaries | `to` |
| `ToneMap { to, operator, mode, source_peak, target_peak_nits, gamut, intent, black_point_compensation }` | PQ/HLG decoded to nits, tone mapped, gamut mapped, encoded into `to` (an SDR space via Little CMS, or `Rec2100Pq`/`Rec2100Hlg` via the transfer function — a remaster) | `to` |
| `Expand { to, operator, peak_nits, limit }` | an SDR source linearised, expanded to nits by the operator (`Linear { sdr_white_nits }` or `Bt2446A`), limited at `peak_nits` by `limit`, encoded with `to`'s transfer (`Rec2100Pq`/`Rec2100Hlg` only) | `to` as CICP, plus the measured light level |
| `Master { headroom, peak, ceiling, reach, look }` | the built-in path ([The master](master.md#the-master-srccolormasterrs)): any source to linear light at 203 cd/m², the peak measured, out as SDR, PQ, a base with a gain map or floats by the sink | Display P3 (ICC), Rec.2100 PQ or linear PixlRGB (ICC) |

In the graph every image edge is linear PixlRGB; the source node states how
its samples enter (`SourceColour::{Embedded, Stated, Hlg}`) and the sink node
states the output signal (`SdrSpace::Source` for `Preserve`, an HDR transfer,
or a linear space). The byte-exact transcodes are `transcode`'s and decode no
pixels.

**CICP** (ITU-T H.273, from a HEIF `nclx` box, a PNG `cICP` chunk or a JXL
colour encoding) is modelled in `Meta` beside the ICC profile, because it is
often the *only* description a phone HEIC carries. AVIF and JXL write it
natively; the PNG sink splices `cICP` (and `cLLI`) in itself (`png` 0.18
writes neither); other sinks get an equivalent synthesised ICC profile. JXL
holds one description, so with both the profile is written and `cicp_written`
says `false`; PNG and HEIF carry both.

**A JXL's ICC profile is the file's only when the file holds one** (`decode::jxl::read_colour`). libjxl synthesises a profile
for any codestream. An enumerated encoding (every lossy JXL, every PQ/HLG JXL,
any JXL written from code points) is read as CICP alone; the file's profile is
carried byte for byte when it holds one and the pixels are in it (lossless,
`uses_original_profile`); libjxl's profile stays only where PIXL would build
none or keeps libjxl's (DCI-P3, primaries 11, whose white PIXL's own CICP
profile also states; the DCI transfer 17).
`tests/hdr.rs::a_pq_jxl_copied_into_avif_carries_nclx_and_no_icc`.

**Profiles PIXL builds are reproducible.** `cms::icc_bytes` overwrites Little
CMS's creation time and platform with 2026-01-01 00:00:00 and `APPL` and
recomputes the MD5 profile ID if present, so the same conversion writes the
same bytes on any run and OS. Caller-supplied and embedded profiles pass
through untouched.

**The YCbCr matrix is the caller's, not the source's.** `Cicp::matrix` is 0
(identity / GBR) for every named space — what a container storing RGB must
say. AVIF is the one sink whose codec sees YCbCr: `Encode::Avif { matrix:
YCbCrMatrix::{Bt601, Bt709, Bt2020Ncl, Identity} }`, no default. The sink
calls libheif's C API (`src/encode/heif_sys.rs`, RAII over `libheif-sys`)
because libheif-rs cannot set `heif_encoding_options::output_nclx_profile` —
the one struct that is both the matrix libheif converts with and the `nclx`
box a decoder converts back with, so they cannot disagree. It states the
output's CICP primaries and transfer, or 2/2 where an ICC profile in its own
`colr` box is the description (the decoder does not read a 2/2 `nclx` as a
description; `HeifInfo::matrix` reports the box). `Identity` needs
`Chroma::Yuv444` (`encode.matrix`); with `lossless` it is the one lossless HEIF
of the decoded pixels (`lossless_identity_round_trips_byte_exact`, 8 and 10
bits); any other matrix rounds RGB → Y/Cb/Cr before the codec. A mismatched box turns
a neutral frame magenta (`the_nclx_box_states_the_matrix_the_caller_named`).

**Resampling** (`Resample` node) always runs in linear light with
premultiplied alpha (gamma-encoded averaging darkens downscales;
un-premultiplied alpha haloes). The graph has no encoded-resample option; the
resize reads the linear PixlRGB image and its reach is exactly the source rows
and columns its kernel touches.

**HDR is tone mapped only on request.** A PQ or HLG source bound for an SDR sink
under `Preserve` or `ConvertTo` returns `Unsupported` naming the transfer
function; `ToneMap` is the one policy that takes it down, and every judgement in
it is the caller's:

- `operator`: `Bt2390` (the EETF, a Hermite knee in the PQ domain), `Hable`
  (filmic), `Reinhard` (extended), `Clip`, in linear light.
- `mode` (`ToneMapMode`, required): `PerChannel` is each channel on
  its own (the pre-77 behaviour bit for bit,
  `hdr::tests::per_channel_is_the_tone_map_as_it_was_bit_for_bit`; a bright
  saturated colour desaturates and turns hue). `MaxRgb` and `Luminance` scale
  the pixel by `curve(s)/s` of its largest channel or its Rec.2020 luminance,
  keeping channel ratios; `MaxRgb` never passes the target's white,
  `Luminance` leaves a channel past white to `gamut`. Grey is per sample under
  any mode. CLI `--tonemap-mode`, `--sdr-mode`. Hue turn on saturated
  highlights (`tests/tone_map_hue.rs`, ICtCp, median, iPhone corpus):
  `PerChannel` 1.4–15.8°, `MaxRgb` 0.1–2.4° (darkens most), `Luminance`
  1.1–7.1° under `Compress`, up to 42° under `Clip`.
- `source_peak`: `Peak::Nits(n)` or `Peak::FromFile` (HEIF `clli` MaxCLL else
  `mdcv`, PNG `cLLi`/`mDCv`, JXL `intensity_target`; `InvalidRequest` when the
  file states nothing — most PQ files don't). For HLG it is the nominal display
  peak the OOTF is evaluated for (1000 per BT.2100).
- `target_peak_nits`: what the output's white means — 100 for reference SDR,
  203 for BT.2408 graphics white.
- `gamut`: `Clip` (the ICC transform clips per channel) or `Compress`
  (luminance-preserving desaturation toward the target boundary along a soft
  knee starting 80% of the way out). `Compress` needs a target with RGB
  primaries.

The pipeline is `src/color/hdr.rs`: signal → nits (PQ EOTF, or HLG inverse OETF
+ OOTF; HLG's c is computed as ½ − a·ln 4a in `f64`, so its two pieces meet in
value and slope, proofs/pixlrgb `Joins.lean`) → linear Rec.2020 → linear PixlRGB → the operator on Rec.2020's channels
(`tone_map_tail` moves there and back) → target primaries → gamut → Little CMS
into `to`; the `ToneMap` node applies those numbers and names it in
`RenderReport::nodes`, and the output's colour description states the result. The fixtures
`tests/images/pq_test.heic` and `hlg_test.heic` were made from `sfsfs.png` by
`examples/make_hdr_fixture.rs` with SDR white at 203 cd/m², so tone mapping them
back with `Clip` at the same peaks reproduces the original within a code value;
that is the test.

An HDR source into an HDR-capable sink under `Preserve` stays HDR: AVIF via
a real `nclx` box, JXL via its colour encoding, PNG via a `cICP` chunk.

**Two HDR spaces can be named**, `ColourSpaceRef::Rec2100Pq` and `Rec2100Hlg`.
No ICC profile describes them, so `cms::profile_for` refuses them and they are
never a `ConvertTo` target; every path into or out of them is the transfer
function in `hdr.rs`:

- `Expand { to, operator, peak_nits, limit }` places an SDR source in one:
  source → linear → operator (`Expand`) → grade → framing, resize, overlays →
  limited at `peak_nits` (`PeakLimit`) → transfer. `ExpandOperator::Linear { sdr_white_nits }` multiplies (nothing
  above white invented; the operator for editing into headroom); `Bt2446A` is
  ITU-R BT.2446-1 § 4.2 Table 4 verbatim (100 → 1000 cd/m²) and clips its
  input to SDR white, so graded headroom is lost there. `peak_nits` is HLG's
  nominal display for the inverse OOTF and PQ's ceiling.
- `ToneMap { to: Rec2100Pq | Rec2100Hlg, .. }` is a remaster: `source_peak` to
  `target_peak_nits`, encoded with the target's transfer at that peak.
- `Preserve` (or `Assign { to: Rec2100.. }`) with a grade, a linear resample, a
  rotation or a headroom inspection needs `hdr = Some(HdrWorking {
  reference_white_nits, peak_nits, limit })`: decoded to nits, into linear
  PixlRGB, ÷ the reference white (1.0 = that luminance, highlights above it,
  unclipped), worked on, multiplied back, limited, re-encoded. Required
  exactly then; stated without float work on a staying-HDR picture it is
  accepted and its numbers are the output signal's. Refused by name where
  nothing would use it (an SDR source, a policy that states its own
  luminances).

**The limit** (`HdrLimit`, required beside each `peak_nits` it limits to) is
what the egress does above the peak, per channel in nits: `Clip` is the
`clamp(0, peak)` every egress always did (byte-identical); `Rolloff {
knee_nits, source_max_nits }` is BT.2390's Hermite in the PQ domain normalised
by `PQ⁻¹(source_max)`: untouched up to the knee, exactly the peak at and above
the source maximum, in `f64`. It is monotone exactly when `KS ≤ 1.5·M − 0.5`,
so a higher knee is refused, the message stating the largest allowed
(`hdr::largest_rolloff_knee`). `ToneMap → Rec2100*` keeps a clip.
An expansion's limit is its own node, `PeakLimit`, on the final pixels: its
`NodeReport.detail` reports how many samples were held to the peak (an integer
sum per run, thread-independent), and a pixel with none held keeps its samples.
Every other HDR egress applies its limit as it encodes.

**8-bit PQ/HLG is refused where PIXL computes it**, and so is 8-bit PixlRGB
([PixlRGB](#pixlrgb-the-working-space-srccolorpixlrgbrs)) (`pixel.depth`,
`Plan::check_output` right after the output depth is known): any float pass
ending in the HDR egress, or a narrowing of a deeper PQ/HLG source. An 8-bit
PQ/HLG *file* only copied, resized on the integer path or retagged keeps its 8
bits — no step loses precision it had.

**`Inspect::Headroom { stops }`** outputs one grey plane `clamp(log2(Y / white)
/ stops, 0, 1)` measured where the HDR egress would encode (after the grade,
framing, resize and limit: the `hdr_to_nits` half of `egress_hdr`), `Y` the
Rec.2020 luminance in nits. Every HDR path takes it (`ToneMap → Rec2100*`: white
is the peak, the plane 0); an SDR pipeline is refused (`inspect`, or `colour` for
an SDR policy). It is float work (a PQ source needs `hdr`), goes into any
one-channel sink, and reports the light level and limit of the pixels it
describes. `LightLevel::headroom_stops = log2(MaxCLL / working white)`, `None`
for a black frame.

Every HDR egress measures **MaxCLL and MaxFALL** on the pixels it produced
(`hdr::light_level`, the internal `LightLevel` record) and writes them where the sink has a place: JXL
`intensity_target` (MaxCLL), PNG `cLLI`, HEIF `clli` (whole cd/m², through
`heif_image_set_content_light_level` in `heif_sys`). The
source's own `clli`/`mdcv` never survives a transform, and mastering-display
data is never written.

**The SDR rendition of an HDR master** (`sdr: Option<SdrRendition { to,
operator, mode, source_peak_nits, target_peak_nits, gamut, intent,
black_point_compensation, grade }>`) is the display tone map at the egress.
- **The master** is what the policy states: `Preserve` or an HDR `Assign` with
  `hdr` on a PQ/HLG source, or `Expand`. The grade, framing, resize, output
  sharpening and overlays run on it.
- **The egress** (graph nodes `sdr/tone_map`, then the rendition's `GradeOps`,
  then `EncodeFile`): `hdr_to_nits` with its limit; measured
  (`light_level`/`limit` describe the master; the output states no light
  level); `hdr::tone_map(source_peak_nits → target_peak_nits)` (1.0 = SDR
  white); the rendition's own `grade`; the sink's signal and gamut map into
  `to`, dithered or not.
- **Its `grade`** lowers as `GradeOps` nodes after the rendition's `ToneMap`
  node (`sdr/tone_map`, then `sdr/grade/layers/...`). The graph lowering lowers
  plain stages only: a masked or blended layer in `sdr.grade` is refused by
  `sdr.grade.layers[i]`. A region with a resize and an `sdr.grade` is refused
  (`resize`).
- The output description is `to`'s (`EncodeFile`'s signal). A `Measure` node
  on the graph image measures the master; the written SDR output's numbers are
  a `Measure` on a `DecodeFile` of those bytes. The HDR sink checks are
  skipped; `sdr` counts as a user of `hdr` and as float work.
- **Refused:** `sdr.to` HDR; peaks out of range (`sdr.source_peak_nits` /
  `target_peak_nits`); under `ToneMap`, `ConvertTo` or an SDR `Assign`
  (`sdr`); with `inspect` or `Resampler::Ai` (`sdr`); no HDR master at plan
  time (an SDR source under `Preserve`, `sdr`).
- **Tested** (`tests/hdr.rs`): a preview equals a `ToneMap` of its PQ export to
  max 1 code, mean ≤ 0.005 (three operator/gamut pairs); an `Expand` edit's
  preview likewise after a +1 EV grade. The rendition's look moves only the
  rendition.

**A RAW edited into headroom** is `RawMode::Scene` (linear PixlRGB, unclamped)
→ a `LinearWorking` grade → `Expand::Linear` → PQ: the profile's ingest is the
exact identity (`cms::tests::linear_pixlrgb_enters_the_working_space_unchanged`)
and `Expand` takes the f32 frame through `ingest_float`. The CR2 lifted a stop
reaches MaxCLL 368 cd/m², rounded once
(`tests/raw_hdr.rs::a_raw_in_headroom_reaches_every_pq_and_hlg_container`). It reaches every HDR
output family (`tests/raw_hdr.rs`): PQ and HLG in PNG and JXL (read
back exactly) and AVIF (10-bit lossless identity, within 0.515 of a code),
each with its CICP and MaxCLL; gain maps beside an SDR rendition (UltraHDR
JPEG, AVIF `tmap`); float (`Depth::F32` into a float TIFF and `Encode::Pixels`
F32, linear PixlRGB, nothing rounded).

### PixlRGB, the working space (`src/color/pixlrgb.rs`)

Every float stage works
in **linear PixlRGB**: red (0.7360, 0.2644), green (−0.3256, 1.3204), blue
(0.1414, −0.0105), white D65. `pixlrgb::PRIMARIES_XY` is the one place they are
named; `cms::linear_working`, the master and colorfit's `harness::WORKING`
follow it. `docs/pixlrgb/` publishes the specification and both ICC profiles
(CC BY-SA 4.0, the CIE credited; its NOTICE goes into every package's
THIRD-PARTY-NOTICES). Every colour of every standard space is positive in the working space (not every PixlRGB colour is positive in Rec.2020); the camera matrix is `camera_to_working`.
- **Why these.** The smallest triangle in u′v′ around the visible range (the
  hull of the CIE 1931 2° table, 360–830 nm) and the published primaries of
  sRGB, Display P3, Adobe RGB and Rec.2020, rounded outward to four decimals,
  so every colour of every standard space is positive in PixlRGB (P3's and
  Rec.2020's reds lie just past the locus). 6.17% of its u′v′ area is not a
  colour. `colorfit pixlrgb` derives it (`CHOSEN`, candidate `uvS`) beside the
  five candidates that were compared; `pixlrgb_candidates_are_the_charts` holds colorfit, the engine
  and the harness to the same numbers.
- **Luminance** `Y = 0.33774 R + 0.67539 G − 0.01313 B` (`pixlrgb::luma`).
  Blue's weight is negative, so a value pushed outside the visible range can
  have `Y < 0`. Every luma on the working channels uses it (the grade's, the
  tone plane, the `Linear` measurement domain, a one-channel gain map, Scene's
  denoiser, upright, the eyedropper).
- **Described by a profile, never a code.** No CICP names PixlRGB. A frame in
  it carries PIXL's linear PixlRGB profile (`cms::pixlrgb_icc(true)`, ICC v4
  matrix/TRC, reproducible, MD5 ID set, no `chrm` tag), recognised byte for
  byte (`cms::is_linear_pixlrgb`) and entered as the identity (a Scene frame,
  the master cache's JXL, the master's float output). The integer form
  (`pixlrgb_icc(false)`) is a pure power of 2.2 as s15.16 holds it
  (`pixlrgb::INTEGER_GAMMA`, 144179/65536), SDR only. Both are
  `docs/pixlrgb/`'s files, held to the engine's bytes
  (`cms::tests::the_published_profiles_are_what_pixl_writes`;
  `PIXL_WRITE_PROFILES=1` writes them again).
- **Named spaces**: `ColourSpaceRef::PixlRgb` (the 2.2 curve) and
  `LinearPixlRgb`, built-ins with the published bytes and analytic moves
  (`the_analytic_path_is_what_little_cms_computes`). **The integer form
  computes with its file's numbers**: `profile_for(PixlRgb)` is `PixlRGB.icc`
  parsed, so a reader of the file lands on PIXL's samples (built from exact xy
  it was up to 30 16-bit codes off). `LinearPixlRgb` stays the xy derivation. A
  source carrying either published profile is read as that space by the
  source node's `SourceColour` ingest. `Encoded { LinearPixlRgb }` is a linear stage, the
  same light as `LinearWorking`; a LinearDng takes `LinearPixlRgb` as a target
  (ColorMatrix1 = XYZ → PixlRGB). CLI `--color pixlrgb | linear-pixlrgb`.
- **At least 10 bits in integers**. `Plan::check_output` refuses,
  by `pixel.depth`, an 8-bit output described by either PixlRGB profile
  (`cms::is_pixlrgb`) that PIXL converts into, grades or narrows; an 8-bit
  file only copied keeps its bits. Largest step on a smooth ramp, ΔE2000: 1.39
  at 8 bits, 0.34 at 10, 0.0054 at 16. `tests/pixlrgb.rs`
  (`eight_bit_pixlrgb_is_refused_by_pixel_depth`): refused at 8 bits; a 10-
  and 12-bit AVIF read back.
- **Where Rec.2020 stays** (item 76). Rec.2020 is a signal's primaries, PixlRGB
  the working space's. Whatever is defined on a Rec.2100 signal's channels
  moves into Rec.2020 first and back after (`pixlrgb::to_rec2020` /
  `from_rec2020`): the PQ/HLG ingest (`hdr::to_working`) and `tone_map_tail`;
  the HDR egress (`hdr_to_nits`: gamut compress, `Expand`'s operators, the
  limit per channel, CICP 9 out); `Rec2100Pq`/`Hlg` grade stages, blends,
  colours and mask keys; MaxCLL/MaxFALL in the output's primaries
  (`hdr::light_level_in`), so a gain map's `hdr_capacity_max`; the master's
  display tone map and ceiling (`master::hold`, in the output's primaries),
  ICtCp and its PQ output (`master::into_rec2020`). The master's float output
  stays in linear PixlRGB: Rec.2020 → PixlRGB weighs every channel
  positively with rows summing to 1, so no channel passes a ceiling held in
  Rec.2020.
- **`LinearWorking` moved everywhere**, in every policy. White balance,
  exposure, per-pixel gains, saturation and contrast about a pivot render the
  same light (they differ only by rounding, the guard and the clamps); what
  acts on the channels themselves renders differently: per-channel gamma,
  unequal lift and gain, RGB curves, CDL slope and power per channel, the HSV
  hue shift, `HslBands`, the channel mixer and per-channel blends. Measured against a linear Rec.2020 working space (ΔE2000 mean / p99 / largest, 16-bit): master renders of
  every source within 0.0003 mean (0.06 largest); white balance with exposure,
  saturation ×0.5–2 and contrast within 0.007 largest; per-channel gain 1.93 /
  4.8 / 6.5, red gain 2.34 / 5.8 / 8.5, gamma 3.04 / 5.5 / 8.9, an RGB S-curve
  0.13 / 0.57 / 2.6; saturation ×2 in the master 0.64 / 5.4 / 14.3 (the guard
  pulls back a third of the pixels).
- **The guard** (`pixlrgb::Guard`, maths on the type), in the master only, on
  three channels, after every grade stage and every layer's composite (item
  76; in the graph, a `MasterGuard` node, the SDR rendition's look not
  guarded): a pixel that was a colour before the step and is not after it is pulled
  back along its line from white in `(X/Y, Z/Y)` (dominant wavelength kept) to
  the range's edge, luminance kept; `Y ≤ 0` goes to black, and so does a pull
  `f32` cannot hold (every channel below about 2.2e-38, where rounding puts
  it back where it was), so the guard's output is always a colour. What was outside
  before a step is left alone, so a camera's colour is never moved. The range
  is `VISIBLE_RANGE_XY` (152 vertices, `colorfit pixlrgb`'s `guard_range`),
  with `GUARD_TOLERANCE_XY` (1e-5 in xy) counting as inside, so real colours
  stay bit-identical; a bitset of which pixels are colours is carried step to
  step. The guard counts pulls (`GradeReport::guarded_pixels` when the grade
  executor is called directly, a `MasterGuard` node's `NodeReport.detail` in
  the graph). A pixel positive in
  Rec.2020 is accepted without the range looked at (`Guard::in_rec2020`;
  `the_quick_accept_never_calls_a_non_colour_a_colour`). Cost at 24 MP, 8
  threads: about **0.60 s per stage**, quick accept or not
  (`master::the_guards_cost_measured`, ignored: 584 ms at one stage of
  saturation ×1.2, 4389 ms at seven, against 533 and 733 unguarded); the quick
  accept does not help an edit pushing colours past Rec.2020.
- **Measured.** Camera colours (52 bodies' fitted profiles, 190 patches,
  `every_body_fitted_under_a_and_d65`): all colours under D65; under A, D50,
  LED and fluorescent light patch 64 and a few beside it fall outside (≤
  3.6e-2 in xy), and the guard leaves them. Real Scene frames: at most 106
  pixels of 25 M are not colours. Saturation ×2 in `LinearWorking`
  (`the_guard_pulls_back_only_what_a_saturation_boost_pushed_out`): 29.8% of
  the frame pulled back, ΔE2000 mean 0.86, largest 14, ΔL at most 2.6;
  saturation ×0.5 pulls nothing.

### Exports out of PixlRGB, verified (2026-12-20)

Every built-in `ConvertTo` target is checked against its standard rather than
against Little CMS (`cms::tests::every_export_is_its_standard`;
`proofs/pixlrgb/PixlRGB/Export.lean`):

- **The move is the exact one.** For sRGB, Display P3, Adobe RGB (1998),
  Rec.2020 and their linear forms, the joined matrix is within 1e-12 of the
  exact PixlRGB → target matrix, which keeps every colour's XYZ, sends white to
  white and inverts exactly (proved). PixlRGB's own file is the identity
  within its s15.16 colorants (3e-5).
- **The curve is the standard's.** Inside the target's gamut, F32 decodes back
  within 1e-6, and 16-bit and 8-bit outputs land within one code of the
  standard's formula: IEC 61966-2-1's sRGB curve for sRGB and P3, x^(256/563)
  for Adobe RGB, x^(1/2.4) for Rec.2020 (BT.1886), and linear.
- **Outside the gamut the caller chooses.** Under `gamut: Clip` the move is
  colorimetric, so a colour the target cannot hold keeps its negative channel.
  In F32, sRGB's and P3's curve carries it on the linear toe, while a pure
  gamma (Adobe RGB, Rec.2020, PixlRGB's file) sends it to 0. Integer output
  clamps per channel, which shifts hue. Under `gamut: Compress { reach }` the master's gamut compression ([master.md](master.md)) runs first, as a `color/gamut` node
  (`GamutCompressionTarget::Stated`) aimed at `to`'s primaries. The final
  guard takes non-colours onto the visible range's edge. Then every pixel past
  a knee set by the picture's reach is eased in along ICtCp's constant-hue line
  at its own luminance, so a picture that fits moves nothing. The node reports
  `reach R, N pixels moved, G guarded`. A region needs that reach stated
  (`MasterReach::Stated`): a measured one is refused by `colour.gamut`. As on
  the master's SDR way out, what lies above white (a channel past 1 at a
  luminance below it) is left to the output's clip. `Compress` into a grey
  output, `Icc` or a log space is refused by `colour.gamut`
  (`conversions::convert_to_compresses_as_the_master_does`; GPU parity in
  `tests/gpu.rs`). `ToneMap`'s `GamutMap::Compress` is a different,
  older step: a straight-line desaturation per pixel in the target's primaries.
- **Containment** (proved): sRGB ⊂ P3, sRGB ⊂ Adobe RGB ⊂ Rec.2020. **P3's red
  is outside Rec.2020**: its Rec.2020 blue lies in (−0.002, −0.001), because
  P3's red (0.680, 0.320) sits past Rec.2020's red–green edge. Adobe RGB and P3
  each hold a colour the other cannot. All of them are inside PixlRGB, and no
  PixlRGB → target matrix is all positive, so every export can leave its gamut.

### Linear Display P3

`ColourSpaceRef::LinearDisplayP3`: Display P3's primaries, D65, a linear
transfer, CICP 12/8.
- It is built in (`cms::profile_for`) and on the analytic path, held by
  `the_analytic_path_is_what_little_cms_computes` with every other built-in
  RGB space.
- It is the master's `MasterFloat::ExtendedLinearDisplayP3` output
  ([master.md](master.md)): values above 1 are headroom, for macOS EDR as
  they stand, or for a `float16` canvas once the host applies the sRGB curve.
- The CLI names it `linear-p3`.

### The log grading spaces (`src/color/log.rs`)

`ColourSpaceRef::AcesCct`, `DavinciIntermediate` and `PixlLog`: a
scene-referred log encoding with stated primaries, for grading only (the
maths is in [grading.md](grading.md#log-spaces-and-log-wheels)).
- **No ICC form.** `profile_for`, `grey_profile_for` and
  `linear_profile_of` refuse them; `cicp()` is `None`; `primaries_of_space`
  is `None` (ACEScct's white is not D65, and nothing reading chromaticities
  takes a grading-only space); `luma_weights` is the space's own `Y` row at
  its own white.
- **Moves.** `cms::SpaceMove::into_named` / `out_of_named` build a
  `How::Log` move for them (matrix and curve in `f64`, one rounding) and go
  through `profile_for` + `into_space` / `out_of_space` for every other
  space; `SpaceMoves::new` (stages, blends, white balance's eyedropper,
  stated colours) and a mask's keying space use them. A space PIXL defines has
  its move made once a process and held (`cms::held`: a constant of the space,
  no caller's data), as has the way in of a source stated in one. `is_analytic()` is
  true for a log move, and `analytic_parts()` gives the GPU its curve and
  matrix, so a log stage runs on the device, held to the GPU parity bars
  (`TOLERANCES`, `src/gpu/spec.rs`; `tests/gpu.rs` runs `AcesCct`,
  `DavinciIntermediate` and `PixlLog` stages).
- **Refused as a file's space**, by field: `colour.to` under `Assign`,
  `ConvertTo`, `ToneMap` and `Expand`, and `sdr.to`
  (`ConvertRequest::validate_log_spaces`).
- **ACEScct** adapts D65 to the ACES white with Bradford (Bradford is what Little CMS and every
  other PIXL move use; CAT02, the ACES CSCs', differs by about 2·10⁻⁴).
  Its way out stops at 65504 as S-2016-001 does. **PixlLog** is the models'
  `ModelEncoding::Log { gain: 64, peak: 8 }` bit for bit up to the peak and
  unclamped past it. DaVinci Intermediate and PixlLog have no stop: an
  encoded value far past any light decodes past `f32` and the stage's
  check refuses it (`Invariant`).
- Tests: `log::tests` (published values, inverses, the models' curve, the
  primaries' `Y` rows, neutrality, round trips), `grade_run::log_space_tests`,
  `tests/log_space.rs`.

### The camera logs (`src/color/camera_log.rs`)

`ColourSpaceRef::Camera(CameraLog)`: the makers' curves and primaries, all at
D65, from their own documents (named in the file).

| `CameraLog` | primaries | 18% grey | black |
|---|---|---|---|
| `AppleLog` | Rec.2020 | 0.488272 | 0.150476 |
| `SLog3SGamut3`, `SLog3SGamut3Cine` | S-Gamut3, S-Gamut3.Cine | 420/1023 | 95/1023 |
| `VLog` | V-Gamut | 0.423311 | 0.125 |
| `LogC3 { exposure_index }` | ALEXA Wide Gamut 3 | 0.391007 (EI 800) | 0.092809 (EI 800) |
| `LogC4` | ARRI Wide Gamut 4 | 0.278396 | 95/1023 |
| `CanonLog3` | Cinema Gamut | 0.343389 | 0.125122 |

Each is a log space as above (a grade stage, a blend, a mask's key and a
stated colour take it, on the CPU and the device) and also:
- **a source's colour** (`PixelColour::Space`, `SourceColour::Stated`), which
  enters through the curve and matrix (`cms::Entry::Log`), scene-referred,
  its headroom what the curve's value 1 reaches, held to 10 000 cd/m²;
- **a frame's signal** (`OutputSignal::Camera`, `EncodeFrame` only: no ICC
  profile or code point says it, so no file is written in it).

LogC3 above EI 1600 is another curve and is not here. Each curve's inverse is
proved in `proofs/pixlrgb/PixlRGB/Camera.lean`.

### An embedded profile's ingest, and the no-grade conversion into F32

Two Little CMS float transforms are now run analytically when the profile
allows it, behind a guard. **Both give Little CMS's floats:** where the
guard finds one bit apart, Little CMS runs.

- **The analytic pieces** (`src/color/cms.rs`):
  - `input_tables`: each channel's input curve, filled by Little CMS's own `cmsEvalToneCurveFloat` (the call its float pipeline's curve stage makes, `EvaluateCurves`, lcms2-sys 4.0.7 `vendor/src/cmslut.c` 167–184) at every code of the depth. Any curve type: parametric, gamma or sampled.
  - The matrix: the profile's own colorants joined as `_MultiplyMatrix` joins them (`joined_matrix`), evaluated as `EvaluateMatrix` (`cmslut.c` 312–336: an `f64` running sum from zero in column order, then `f32`), which `Analytic::finish` transcribes (item 21).
- **Eligible:** an RGB matrix-shaper (or grey) with an XYZ connection space and no `A2B*`/`D2B*` tag (Little CMS reads those in place of the matrix), from 8- or 16-bit samples. An F32 source stays on Little CMS.
- **The guard** (`guarded`): every code of every channel (`(v, 0, 0)`, `(0, v, 0)`, `(0, 0, v)`; every code for grey) plus 65 536 mixed pixels against Little CMS's own transform. So **the curves are exhaustively equal, and the matrix arithmetic is Little CMS's transcribed and sampled.** It runs on every convert (PIXL keeps nothing between calls).
- **The ingest** (`embedded_to_linear_f32`, called by the source node's ingest when the source's space isn't built in). The P3-tagged 2560 × 1707 proxy, 16-bit, 8 threads: Little CMS's ingest 79.6 ms; the guarded analytic ingest 21.2 ms, of which the guard alone is 9.4 ms; the convert's ingest time 89 → 17 ms.
- **The no-grade direct move into F32** (`direct_int_to_f32`): one direct move, as Little CMS builds it — the source's tabulated curves, the one joined matrix `from → to`, then a built-in destination's reversed curve, behind the same guard against Little CMS's direct transform with the request's intent and black-point setting. The graph's ingest and egress call it through `cms::{embedded_to_linear_f32, to_srgb_f32, linear_f32_to_space, from_linear_f32}`; an embedded destination, an F32 source and every 8- or 16-bit output stay on Little CMS. At the graph's sink the same one-transform move (`cms::direct_int_move`, guarded as above with its Little CMS fallback) also serves a linear destination (`LinearDisplayP3`, `LinearPixlRgb`) at F32 output — the caller's intent and black-point setting ride on `DirectSource`, which the linear signal cannot carry — while an integer linear output stays on the staged egress and its quantise. Measured over 3 346 cases (sources × 7 destinations × 4 intents × black-point compensation): every one bit-equal; 406 kept on Little CMS by eligibility or the guard.
- **Engagement isn't a bar** (the guard decides). One case it refuses: a **lifted black**. A curve whose black sits above 0 (lcms2's parametric type 3, `(aX + b)^g + c`) makes the ingest's black-point compensation add an offset stage the analytic path doesn't have, so it stays on Little CMS. Run 1 met it by accident: the in-test "ITU curve" had been written as type 3. The ITU curve proper (type 4) engages. `where_the_itu_curve_differs` (ignored, `calibrate`) prints the codes apart.
- **The direct move's measurement:** a `grade: None` conversion of the 2560 × 1707 proxy into F32 Display P3 pixels, 8 threads, 173 → 122 ms (P3-tagged) and 124 ms (untagged), of which the guard alone is 11.6–12.5 ms.
- Tests: `tests/profile_ingest.rs`.

### The model's sRGB ingest, and 8-bit egress into an embedded profile

Two more Little CMS float transforms run analytically, behind a guard. **Both
give Little CMS's own floats or bytes;** a refusal is the one Little CMS's
transform would give, since the guard's reference is the caller's own
transform.

- **P3, the model's sRGB ingest** (`to_srgb_f32`, the model input in
  `ai/frame`, `enhance`, `upright` and the enhance chain's colour step): an
  RGB matrix-shaper at 8 or 16 bits takes the direct move above
  (`direct_int_to_f32`) into Little CMS's own sRGB, guarded against
  `to_srgb_f32`'s own transform (`RGB_FLT`, relative colorimetric,
  black-point compensation). Grey (one channel in, three out), float input
  and LUT profiles stay on Little CMS.
- **P2, 8-bit egress into an embedded profile** (`from_linear_f32` when the
  destination isn't built in, e.g. the iPhone's Display P3 under Preserve):
  the joined matrix out of the working space, then each channel's `Coder`,
  built from the curve Little CMS's pipeline runs there: the TRC reversed by
  `cmsReverseToneCurve` (`BuildRGBOutputMatrixShaper`,
  `BuildGrayOutputPipeline`), evaluated by Little CMS itself and packed as
  item 22 packs.
  - **A reverse Little CMS tabulated** (any `curv` of 2 entries or more):
    `cmsEvalToneCurveFloat` reads `m` only through
    `_cmsQuickSaturateWord(m × 65535)`, so a table of 65 536 codes is exact
    for every `m`, monotone or not.
  - **A reverse made analytically** (lcms2 types −1, −4, −5: `para`
    functions 0, 3, 4, and a 0- or 1-entry `curv`): item 22's step points,
    found by bisection over `total_cmp`'s key, **per monotone piece**, split
    where Little CMS's evaluation switches (`R >= disc`). With parameters
    rounded to s15.16 (Apple's P3) the reverse can step *down* there by a
    few `f32`s; one bisection across it would misplace them. Each piece is
    monotone for g, a, c > 0; other parameters stay on Little CMS.
  - **The parameters** come from the TRC tag's own bytes (`trc_tag`, as
    `Type_ParametricCurve_Read` and `Type_Curve_Read` read them; the lcms2
    crate exposes a curve's type, not its parameters). The reader treats the
    bytes as untrusted: every offset and length is checked, and anything
    malformed is "not eligible", never an error or a panic. The parameters
    are cross-checked by rebuilding the curve and comparing it with the one
    Little CMS read. The bytes are `to.icc()`, a re-save: once Little CMS has read a
    tag it writes it again from memory. A v4 `para` survives that exactly.
    A v4 `para` curve in a profile saved at version 2 does not: it comes
    back as a 1-entry `curv` rounded to 8.8 while the transform runs the
    s15.16 curve. The cross-check refuses that profile, and Little CMS runs
    (`the_embedded_egress_keeps_little_cms_where_it_must`, "re-saved at
    v2").
  - **Stays on Little CMS:** `para` functions 1 and 2, a `B2A*`/`B2D*` tag,
    16-bit and float output.
- **The guards, on every call.** P3: the direct move's (`guarded`). P2: (a) each
  coder against Little CMS's curve and packing at every step ±2 `f32`s,
  the breakpoint ±4 096 and a scatter; (b) the whole move against Little
  CMS's own transform for the request (intent, black-point compensation) on
  a ramp per channel, the finite extremes and 65 536 mixed pixels. One code
  apart and Little CMS runs.
- **Small buffers go straight to Little CMS:** the guards cost nearly a
  fixed amount per call (P3 about 5 ms at 8 bits and 12 ms at 16; P2
  about 5 ms), so below the crossover they cost more than they save; the
  result is Little CMS's either way. The thresholds are the first measured
  power of two that is faster (S2's crossover, i7-14700F cores 0–7, 8
  threads, medians of 7):

  | | Little CMS | guarded | |
  |---|---:|---:|---|
  | P3, 8-bit, 131 072 px | 7.25 ms | 7.28 ms | |
  | P3, 8-bit, 262 144 px | 8.15 | 6.10 | **threshold** (`model_ingest_min_pixels`) |
  | P3, 8-bit, 4 M px | 108.71 | 38.84 | |
  | P3, 16-bit, 524 288 px | 13.47 | 16.55 | |
  | P3, 16-bit, 1 048 576 px | 27.23 | 20.22 | **threshold** |
  | P3, 16-bit, 4 M px | 108.10 | 47.74 | |
  | P2, 262 144 px | 6.68 | 6.90 | |
  | P2, 524 288 px | 13.16 | 8.73 | **threshold** (`EGRESS_MIN_PIXELS`) |
  | P2, 4 M px | 117.90 | 34.15 | |

  A drag-sized region (S2-region's 1024 × 640 with its margin, 655 360 px)
  is above P2's threshold. `the_guards_cost_and_the_crossover` (ignored)
  measures it again.
- Tests (units in `src/color/cms.rs`):
  `the_model_ingest_is_little_cms_bit_for_bit`,
  `the_model_ingest_keeps_little_cms_where_it_must`,
  `the_eight_bit_coder_is_little_cms_s_curve_at_every_step`,
  `the_embedded_egress_is_little_cms_bit_for_bit`,
  `the_embedded_egress_keeps_little_cms_where_it_must`,
  `the_trc_reader_never_panics_on_malformed_bytes`.

### Print: CMYK separations and preflight (`src/print.rs`, graph nodes)

The print subset is the graph's `CmykSeparations` (image + spot planes →
`Value::Plates`), `PlateTrap`, `PlateOverprint`, `PlateProof`, `EncodePlates` and `Preflight` (image →
`PreflightReport`) nodes ([graph.md](graph.md#multi-still-and-print-nodes-nodesmulti-nodesprint));
`src/print.rs` holds the shared maths
(`linear_to_inks`, `ink_stats`, `verdict`). The caller's CMYK ICC profile
(required, never invented, refused by `cmyk_profile` when it does not parse,
is not CMYK, or lacks either perceptual table, B2A0 to separate and A2B0 to
proof) is the only separation
knowledge PIXL has — black generation is the profile's business, there is no
field for it. The one fixed choice, stated in the module docs: perceptual
intent with black-point compensation, through Little CMS (`CMYK_FLT`, whose
range is 0..100 %, divided to 0..=1 and held to it), from the decoded
RGB/grey picture's resolved source profile (`cms::source_profile`, item 79
included). Plates are 8-bit samples in C/M/Y/K order, identical at any thread
count. Sources with alpha are refused by `source` (compositing transparent
art is the caller's decision), HDR sources by `source` (no SDR rendition is
stated), RAW by `input` (no raw mode field by design). Spot plates are
caller-supplied coverage planes at the frame's exact geometry (any other size
refused by `spots[i].coverage`) plus a stated CMYK aim that is reported,
never applied.

The preflight node separates internally and measures: per-ink coverage/maxima,
maximum total ink, pixels strictly over the stated `total_ink_limit`,
ink samples strictly between 0 and the stated `min_dot`, and a stated
`effective_ppi` against `ppi_minimum`. Verdict rules, folded from that
table: failures (over-limit ink, or ppi below the minimum) take precedence
over warnings (under-minimum-dot ink). Not here, stated in the module:
spot colour libraries, PDF/X trim/bleed
boxes (the ppi is the caller's own number), and any CMYK file sink.
Tests: the unit tests in `src/print.rs` and the graph node tests; the test
profile is Ghostscript's small `ps_cmyk.icc`, embedded as hex.
