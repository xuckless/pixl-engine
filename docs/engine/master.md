# The master, the look and the master cache

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

### The master (`src/color/master.rs`)

`ColourPolicy::Master { headroom: bool, peak: MasterPeak, ceiling:
Option<Ceiling>, reach: MasterReach, look: RawLook }` is the one built-in path
Its numbers are the engine's own,
every one in `master.rs`; the master's node lines (`HeadroomCeiling`,
`DisplayToneMap`, `GamutCompression`, `MasterLook`) report the figures each
step used.
- **The numbers.** White 203 cd/m², the top 10 000 (PQ's), HLG's display 1000
  cd/m², the peak's percentile 99.9, the SDR space Display P3, the display tone
  map's version 2 with its roll-off mix 0.5 and its path to white
  0.2, the effects' scale to 1000 cd/m², the gamut compression's version 2 with its zone width 0.2 (final) and power 1.2, and the gain
  map at full size, three channels (one for grey), gamma 1 and
  offsets 1/64. The working primaries are PixlRGB's
  ([PixlRGB](colour.md#pixlrgb-the-working-space-srccolorpixlrgbrs)).
- **The way in** (the lowering's `Master` arm and the source nodes): white
  203, scale peak 10 000, so a grade stage sees headroom whatever the flag: an
  SDR source through its profile, at white; PQ through its EOTF, HLG at a
  1000 cd/m² display; a gain-map file applied at its own alternate headroom,
  so its 1.0 is the base's white (a map stating no headroom is
  `Unsupported "master of a gain-map file"`); a `Scene` RAW's PixlRGB frame as
  it stands (colorimetric unless a look runs); grey stays one channel.
- **The peak** (`measure_peak`, at the egress, after framing, the resize and
  overlays): the 99.9th percentile of luminance (Y of the master's primaries)
  by nearest rank, over 1/1024-stop `(lo, hi]` bins from 2⁻⁸ of white to the
  top (integer counts: the same at any thread count). Alpha-0 pixels are left
  out (all transparent → white, noted); a peak in the first bin above white
  counts as white (`above_white`). `MasterPeak::Nits(n)` states it instead (a
  preview's figure, so a region renders as the whole does); a region with
  `Measured` is refused by `colour.peak`.
- **The ceiling** (headroom on): `Ceiling::Peak` (the peak, at least white) or
  `Nits` (203–10 000). The master is held to it in Rec.2020's primaries
  (`master::hold`): a peak above it rolls off from the peak
  (`HdrLimit::Rolloff`, BT.2390's largest knee), otherwise a clip at it. It is
  what `colour.limit` reports.
- **The display tone map v2** (`master::hold`; v0 was BT.2390 per
  channel, v1 the roll-off on luminance alone, which cost chroma near white).
  The roll-off runs on `n = Y + 0.5 × (max(o, Y) − Y)` in the output's
  primaries (`ROLL_OFF_MIX`; half was chosen after looking at none, half and all, 2026-10-03), every channel scaled by `limit(n)/n`: a
  saturated highlight keeps its colour by ending a little below white, a grey
  one rolls off as on luminance. Then **the path to white** (bright
  saturated colours go gently toward white near the ceiling, hue kept): along
  the pixel's ICtCp hue line at its own intensity, each point scaled back to
  `Y'`, the boundary where the largest channel meets `T` is found by the
  Illinois method (`master::boundary`, ~6 evaluations;
  `the_boundary_is_where_a_bisection_puts_it`); above `κ = 1 − 0.2 ×
  smoothstep(knee, T, Y')` the colour is drawn toward it by a soft exponential
  knee (below the knee only a colour past `T` moves, onto the boundary). Why
  ICtCp: a straight line to white in light turns hue as the eye sees it, and
  keeping ICtCp's intensity sent 20× the pixels to pure white. Measured
  (`tests/tone_map_hue.rs`): hue shift median 0.07–0.18° (p95 ≤ 0.28°) on every
  corpus file with saturated highlights (v0 4.3–19.8°); chroma kept a median
  0.50–0.83 (v1 0.13–0.48). Item 71: a pixel below the knee with every channel
  inside keeps its bits; a negative channel (a colour outside the primaries)
  is kept for the output to map (zeroing it moved dark reds by 300 16-bit
  codes); a held colour is clamped at `T` where the master's primaries are the
  output's. The path costs about 1.3 s at 24 MP (~0.15 s at a 2048-px
  preview).
- **The way out** lowers to the graph's `HeadroomCeiling` (when headroom is
  on), `DisplayToneMap`, `GamutCompression`, `EncodeFile` and
  `EncodeGainMapFile` nodes ([graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs));
   The master's own look and
  display steps report their lines in `RenderReport::nodes`. By sink:
  - **Headroom off, every sink:** the display tone map v2 to white in Display
    P3's primaries, then into Display P3 with its ICC profile (grey profile for
    grey), clipped (`encode_sdr`, relative, no BPC). With nothing above white
    no tone map runs, so an unedited photograph is `ConvertTo` Display P3, byte
    for byte (`an_unedited_photo_is_its_conversion_to_display_p3`; but see the
    resize finding under Gamut compression).
  - **On, JXL and PNG:** Rec.2100 PQ (CICP 9/16) at the encode's depth (8 bits
    refused by `pixel.depth`).
  - **On, AVIF and JPEG:** the base (the flag-off rendition of the held master,
    so flipping the flag changes only the headroom) and the built-in gain map
    (`gainmap::write::make` with `fit`: each channel's range is what its pixels
    need over the colours the base can hold, a flat range opened by 1/256 stop,
    every gain clamped into it). **Each channel's top is the gain that takes the
    base's white to the ceiling** (`gainmap::write::Fit`, `log2((C + o) / (1 +
    o))`), so no map code rebuilds past the ceiling however a lossy
    codec moved base or map. `hdr_capacity_max` is the held master's MaxCLL in
    stops over white; quality is the encode's. Nothing above white: no map,
    noted.
  - **On, a float sink** (`Depth::F32`: TIFF, `Pixels`): the held master
    unrounded, linear PixlRGB described by its ICC profile, no CICP. Read back, the same bits
    (`with_headroom_a_float_sink_gets_the_master_in_linear_pixlrgb`). A float reader needs ICC support.
  - **On, an SDR-only sink** (WebP, integer TIFF): the base, noted.
- **Refused beside it** (`request::validate_master`): `hdr`, `sdr`, `gain_map`
  (the policy reads a map itself), `encode.gain_map`, the DNG sinks (`colour`),
  `Resampler::Ai`, `metadata.icc` false (but for `inspect`), a region with
  `Measured` (`colour.peak`), a ceiling with headroom off or none with it on
  (`colour.ceiling`), a region with a measured reach where the gamut step runs
  (`colour.reach`), an unknown look version (`colour.look`), an AVIF grid with
  headroom on (`encode.tiling`). Resampling is always in linear light in the
  graph. `inspect` works: the mask planes, and `Headroom` with white 203, after
  the ceiling.
- **The full-size map and the cap** ("Full-size map", replacing 2026-10-03's scale 2; "Yes, the cap", in place of
  a measured codec margin). At half size a reader's rebuild of a lossless file
  missed the held master by up to 1.3 stops (the base changes as sharply as the
  picture's edges); full size it is within 0.04 stops, files 23–39% larger.
  Lossy coding then put the rebuilt peak +0.49 stops past the ceiling (a white
  base's map code pushed to the top of a widened blue range); a margin that
  size would have dimmed every highlight by 30%, the cap costs nothing
  measurable. Rebuilt MaxCLL against the ceiling, JPEG q50–100 and AVIF
  `Iq` q40–100 and lossless, on four pictures: within 0.4 cd/m², no pixel past
  1%; libultrahdr 2.0.2 and libavif 1.3.0 read them the same way.
  `tests/master.rs::a_rebuilt_lossy_file_never_passes_the_ceiling`.
- **The final guard** (`master::final_guard`, first in the egress,
  before the peak): every pixel still not a colour (a camera matrix's error, a
  resize's ringing, noise below black) onto the visible range's edge, hue and
  luminance kept, `Y ≤ 0` (or a pull `f32` cannot hold) to black (`pixlrgb::Guard::clip`, the guard's tolerance, so a real colour keeps its bits). Not at the ingest, on purpose: a RAW's shadow noise is half below black, and clipping it
  before noise reduction or a downscale lifts the blacks. A float output holds
  nothing below black. `DisplayToneMap` and `HeadroomCeiling` node details
  count the pixels guarded and rolled off.
- **Gamut compression** (version 2: one PIXL step per output, never chained, ours in ICtCp, a
  soft zone near the edge, only when needed). The maths is on
  `master::Compression` and `compress_gamut`:
  - **Where:** after the hold (the ceiling or the display tone map), into
    Display P3 (headroom off, and a gain map's base) or Rec.2020 at the
    ceiling (PQ); not into the float output, grey or an inspection plane.
  - **Per pixel:** along the hold's ICtCp hue line (`c(k)`, the pixel at
    `k = 1`, its neutral at 0, each point scaled back to its luminance),
    `c_b` is where the line leaves the target's primaries (a channel below
    0; v1 also counted the cube's top, which eased bright colours well
    inside P3 — the red car lifted half a stop at ×1.5 saturation moved
    1.21 M pixels, v2 262 k), `r = 1/c_b`. The picture's reach `R` is the
    99.9th percentile of `r` (an integer histogram at 1/1024 stop up to
    2^6, nearest rank, alpha 0 left out). `R ≤ 1`: nothing moves, so a
    photo that fits is byte for byte what it was. Else the knee `k(R) = 1
    − w(1 − e^(−(R−1)/w))`, `w` = `GAMUT_ZONE_WIDTH` (0.2, **final**, 2026-10-04: renders at 0, 0.1, 0.2 and 0.3 showed no visible difference in colour), and `r' = k + s·x/(1 +
    x^p)^(1/p)` above it (ACES RGC's curve, `p` 1.2, slope 1 at the knee,
    `R` onto the boundary, beyond it onto the boundary). A pixel below the
    knee keeps its bits. If the moved point bulges out of the cube (near a
    corner), the line's first exit is taken.
  - **A region** states the reach (`MasterReach::Stated(1..=64)`, as
    `MasterPeak::Nits` states the peak), refused by `colour.reach` only
    where the step runs. The CLI prints the reach with `{}` so it reads
    back as the same `f32`. A copied master reports reach 1, not measured.
  - **Reported:** the `GamutCompression` node's `NodeReport.detail` gives the
    reach and the pixels moved (`reach …, N pixels moved`).
  - **`ConvertTo` uses it too** (`ConvertGamut::Compress { reach }`): the
    same node with a `Stated { primaries }` target, `to`'s, at the top 1.
    Its input is any working-space picture, so the final guard runs first, and
    the line adds `, G guarded`. There is no hold before it, as on the
    master's SDR way out for a picture at or below white.
  - **Measured** (`tests/gamut.rs`): on the P3 photo at a quarter with
    saturation ×2, reach 1.47, knee 0.82, hue over 71 k pixels past P3
    0.00° median / 0.01° p95 against the clip's 0.23° / 0.70°; bright
    colours inside P3's sides keep the clip's bits (214 905 pixels); 1 = 7
    threads; a region with the stated peak and reach the full render cut.
  - **Found:** a resize's ringing (Lanczos3) makes
    non-colours and colours outside P3 from an all-P3 photo, which the
    guard and the compression ease where a plain conversion clips (the P3
    JPEG at an eighth: 2 339 pixels differ, by up to 20 574 16-bit codes).
    So "an unedited photograph is its conversion to Display P3"
    holds unresized, or under a kernel of positive weights (the tests
    resize with Bilinear: `convex`).
- **Measured** (`tests/master.rs`): flag off, an unedited photograph is
  `ConvertTo` Display P3 sample for sample (and the 24 MP JPEG at q90 through
  the CLI byte for byte); lifted a stop with headroom off, under a tenth of the
  clip's pixels at pure white and 7.5× its colours where the clip flattens a
  highlight, every pixel below a quarter of white the clip's bit for bit; with
  headroom into PQ, `Expand::Linear` at 203 on over 99% of pixels, MaxCLL the
  ceiling within 0.5 cd/m², a ceiling of 400 never passed; the gain map read
  back against the PQ export (ten-bit PQ codes mean / p99): lossless AVIF 0.13
  / 0.38, JPEG q100 4:4:4 0.93 / 5.07, MaxCLL within 0.3%; nothing above white
  writes no map; an SDR-only sink gets the base; every source kind enters
  (JPEG, PNG, JXL, HEIC, TIFF, WebP, PQ, HLG, gain-map files, a `Scene` CR2) and
  comes out as PQ JXL and as base + three-channel map in AVIF and JPEG; grey
  stays one channel; 1 = 7 threads; a region with the preview's peak stated is
  the full render cut, flag off and on; every refusal by field; the copy; grain
  above white. Cost (24 MP, 8 threads, colour stage): the unedited photo copied
  4 ms; lifted a stop, flag off 2.32 s; flag on into a JPEG with its map
  2.98 s; into 16-bit PQ JXL 0.88 s.
- The cache's seam is a graph seam: `MasterCacheSink` writes and
  `MasterCacheSource` resumes ([graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs)).
- **The display target** (for Playroom):

  - **`Ceiling::Display { white_nits, peak_nits }`** resolves in
    `ceiling_nits` to `WHITE_NITS · (P/W)`, exactly `Nits` of it, byte for
    byte. It is refused by `colour.ceiling.white_nits`,
    `colour.ceiling.peak_nits` (P > W) and `colour.ceiling` (≤ 10 000).
    `ceiling_nits` resolves W, P and `H = P/W` to the ceiling, which the
    `HeadroomCeiling` node's detail states. The master's white and the
    effects' scale never move: only the ceiling does.
  - **The gain map's `hdr_capacity_max`** is
    `log2(min(MaxCLL, ceiling) / 203)`: at most `log2 H` under `Display`,
    so a reader at that display applies it at weight 1. Under `Nits` or `Peak` it differs from the plain MaxCLL's by at most an `f32` ulp of MaxCLL,
    about 1e-7 stops (MaxCLL 300.00003 under `Nits(300)`, the move into
    Rec.2020's rounding);
    `tests/master.rs::under_a_display_the_maps_capacity_is_at_most_its_headroom`.
  - **`Master.float: MasterFloat`**, required.
    - `LinearPixlRgb` is the plain float output (`Output::Linear`; with
      headroom off, SDR Display P3 floats).
    - `ExtendedLinearDisplayP3` is `Output::LinearP3 { headroom }` for any
      float sink: linear P3, `1.0` = white, CICP 12/8 plus the
      `LinearDisplayP3` profile.
      - With headroom on: the hold to the ceiling, the gamut step into P3
        at `ceiling/203`, `master::into_display_p3` (the matrix, then a
        clamp to `0..=T` for the move's ulps). The light level is reported
        as `Linear`'s.
      - With headroom off: the display tone map to white, the step into P3
        at 1, the same move. One convention for a presenter whichever way
        the flag is set.
      - It runs the gamut step, so a region needs a stated reach.
    - Measured: F32 back to PixlRGB = the `LinearPixlRgb` output within
      5.8e-8; F16 within 4.8e-4 relative; headroom off = the SDR output
      linearised within 3e-7 (`extended_linear_p3_is_the_master_in_display_p3`).
  - **The SDR companion** (`SdrCompanion { longest_side, resampler }`,
    the render's extra `companion` output in `RenderReport::outputs`; chosen over a second render):
    - The steps, in order:
      - taken from the master after the ceiling's hold, before any output
        changes it;
      - resampled in linear light with alpha premultiplied (never
        enlarged);
      - the final guard again (for the resample's ringing);
      - the display tone map from this render's peak;
      - the gamut step into P3 (stated reach, or measured on the companion);
      - `encode_sdr` into 8-bit Display P3 with the request's dither, its
        own loss line (1 quantisation).
    - At the output's size with headroom off it is the output byte for byte.
    - RGBA when the output has alpha; 1 thread = 7.
    - Refused: grey, `inspect`, making a cache (`colour.companion`), size 0,
      `Ai`, a region with a measured reach (`colour.reach`).
    - `MasterPlan::may_copy` is false with a companion.
  - **Checked**: PNG (`cICP`, `cLLI`), JXL, AVIF (base nclx 12/13, the
    tmap's alternate 9/16) and `Pixels` (the report) state CICP. TIFF has
    no place for it: an integer TIFF gets the base, a float TIFF the master
    under its profile (`every_sink_that_can_states_the_masters_cicp`).
  - **Measured** (`pq_jxl_encode_time_per_effort_measured`, `#[ignore]`,
    run alone, `--cpus=8`): PQ JXL at 2560 × 1707, distance 1.0, 8
    encoder threads. Effort 5 encodes in 146 ms (1476 KB), effort 6 in
    234 ms (1475 KB), efforts 1–4 in 73–87 ms (1677–1758 KB), efforts 8–9 in
    3.1–4.9 s. The pick is effort 5.
- CLI `--master off|on:peak|on:<nits>|on:display:<W>,<P>`, `--master-float
  pixlrgb|p3`, `--master-companion <px>` (with `--resampler`),
  `--master-peak <nits>`; the report
  prints a `master:` line, the display tone map's and each note.

### A master on any graph (`src/graph/lower/master.rs`)

The way out above is nodes, and `graph_with_master(graph, output, namespace,
&GraphMaster)` puts them after any graph's image output: a timeline, a comp
(`CompOptions::master`, `graph_from_timeline_with`'s `master`), a scene. No
master stated is the graph as it was, bit for bit.
- **`GraphMaster { look, peak_nits, reach, out }`**, every field stated. The
  nodes are `convert`'s: the look, `HeadroomCeiling` where `out` has a
  ceiling, `DisplayToneMap` where it goes to white, `GamutCompression`.
- **`out`**: `Sdr` (to white, into Display P3), `Pq { ceiling }` (held, into
  Rec.2020), `Linear { ceiling }` (held, no gamut step), `LinearP3 { ceiling:
  Option }` (into Display P3; held, or rolled to white with none). The picture
  stays linear PixlRGB: the caller's sink converts and encodes it. There is no
  gain map pair: that is `convert`'s, for a still.
- **One curve a clip.** `peak_nits` and `reach` are stated, never measured a
  frame at a time, so frames of different content roll off alike, and a region
  is the full render cut.
- **The measuring pass**, `measure_light(LightPass { graph, output, look,
  times, scale, .. })`, renders the stated times one at a time and answers a
  `LightLevel` as CTA-861.3 defines it: **MaxCLL** the largest of R, G, B over
  every pixel of every frame, **MaxFALL** the largest frame mean of each
  pixel's largest channel, in cd/m² (1.0 = 203) and Rec.2020's primaries. A
  pixel counts as it shows over black (times its alpha). The look runs first;
  no ceiling, tone map or gamut step does. The caller states the figure back
  as `peak_nits`; a scale below 1/1 measures a proxy. It is not `convert`'s
  measured peak, which is the 99.9th percentile of luminance.

---

### The look (`src/raw/look.rs`, `data/look/`)

**v1 and v2 are approved and both ship** (2026-10-04,
 from renders: v2 is the closer to colorimetric, v1 brings out more reflections and highlights, and the host decides).
`RawLook::Pixl { version }` has no default, so the host chooses.
- **The table engine** (DNG chapter 6): `HueSatMap` (a ProfileHueSatMap or
  ProfileLookTable, HSV-indexed 2.5-D or 3-D, trilinear, hue wrapping, in
  linear ProPhoto D50 as DNG applies them; stored value slowest, then hue,
  then saturation, as the DNG SDK reads it) and `ToneCurve` (DNG's RGB
  tone). Refused by `HueSatMap::check`: 0 hue or value divisions, fewer
  than 2 saturation divisions, the wrong entry count, a non-finite entry.
  A `.dcp` can be read into them.
- **Named, never defaulted:** `ColourPolicy::Master { look: RawLook::
  Colorimetric | Pixl { version } }` (an unknown version refused by
  `colour.look`), Playroom choosing per photo (RAW on,
  other sources off). It runs on the linear master, unclamped, after
  retouching and before the grade, so it reaches HDR and SDR outputs alike:
  the table on any source, the tone curve only on a RAW developed in
  `Scene` (`input == Raw && raw == Scene`, so a float TIFF of a Scene frame
  does not take it). The copy never skips it (`MasterPlan::may_copy`).
  the `MasterLook` node's detail reports how many pixels changed and were
  pulled back (on a grey frame: the table needs colour, so only a Scene
  frame's tone curve).
- **v1, "natural plus"** (`data/look/pixl-v1.json`, built into its table at
  load by `Look::build`): contrast +0.12 about 0.18 over ±2.5 stops (`x' =
  x + c·w·tanh(x/w)` in stops on luminance, every channel by `Y'/Y`; above
  white stays above), saturation ×1.04 fading in over the first tenth from
  grey, skin (ProPhoto-HSV hue 30° ±22°, raised cosine, saturation
  0.15–0.75) −1.5° hue and ×1.03 saturation. Against colorimetric
  (ΔE2000 mean / p95, 2026-10-04): the CR2 1.41 /
  2.44, the RAF 1.38 / 1.87, IMG_1318 0.30 / 0.53, IMG_1364 0.50 / 1.11,
  the P3 JPEG 0.53 / 1.12. Earlier figures (the CR2 2.21 /
  4.33, the RAF 1.76 / 2.92, HEICs 0.76–1.15 / 2.0–3.9, the P3 JPEG 1.70 /
  4.27) could not be reproduced. Any change is a new version, so a recipe
  reproduces.
- **v2** (`data/look/pixl-v2.json`, two-sided): v1 with a tone curve that keeps white (`ToneShape::
  TwoSided`, the maths on `LookTone`): v1's curve below the pivot, above it
  `x' = x + c·x_w·t(1 − t)²` back to the identity at white, white and above
  untouched. v1's curve lifted white 0.227 stop (`Y' = 1.17`), sending more
  of each RAW into the roll-off and stating more HDR headroom than the
  photo held. v1's file is unchanged. Against colorimetric: the CR2 1.16 /
  1.55, the RAF 1.32 / 1.83; off RAW identical to v1 (the tone curve is a
  Scene RAW's). **Approved with v1** (above).
  `raw::look::tests::v2s_tone_curve_keeps_white`.
- **Not yet:** the per-camera accuracy table (a HueSatMap per calibration,
  fitted by `colorfit`, applying whenever `Pixl` camera colour does) and
  the RAW section's rewrite.
- CLI `--look pixl:<version>|colorimetric` (colorimetric when left out).

### The master cache (`src/master_cache.rs`)

**One request, two sources.** A
host renders an edited photo many times; everything before the grade (the
decode, a gain map applied, orientation, the enhance chain, the lens) is the
same each time, and costs most on a RAW or a 48 MP HEIC. The cache holds the
master at that point, and **a render from it is the render from the original,
byte for byte.**
- **Making it:** `convert` with `encode: Encode::MasterCache { effort, threads
  }` and `colour: Master` runs to **the seam** and writes a lossless float JPEG
  XL (IEEE single; linear PixlRGB by PIXL's profile alone, no CICP,
  `intensity_target` 203, so a plain JXL reader sees the master's floats,
  alpha included) with a `pixl` box. Refused by name: every field past the
  seam (`grade`, `retouch`, `region`, `resize`, `upscaler`, `overlays`,
  `output_sharpen`, `inspect`, `measure`, `sdr`, `dither`,
  `framing.rotate_degrees`/`crop`/`transform`/`outside`), `colour` other than
  `Master`, `metadata` other than `preserve_all()` (the box keeps every block;
  the render's policy chooses), a cache as the source. A `pixel.depth` other
  than F32 is the sink's `Unsupported`.
- **Rendering from it:** the cache is `MasterCacheSource` (the lowering's
  source node for `input: InputFormat::MasterCache`): the box is read and held
  to the key and engine before a float is decoded, and the node yields the
  linear PixlRGB image with the original's headroom and referred state. A
  region is cut from the whole cached frame by the ordinary render reach.
  `Resampler::Ai` is refused; `DecodeFile` refuses a cache (`MasterCacheSource`
  is its reader), and `ImageAnalysis` reads the graph image it is given.
- **The seam** is after the lens (and above the fields a cache refuses:
  tone operator, grade, retouch, framing past orientation, resize): the
  `MasterCacheSink` / `MasterCacheSource` nodes hold and resume the linear
  PixlRGB image as floats. Without a cache every render is the bytes it was.
- **What a render is held to** (item 72): the engine version (`StaleCache {
  field: "engine" }`, so a fix never leaves a stale master behind), then `raw`,
  `enhance`, `lens`, `framing.orientation` (unstated = `Normal`) and
  `pixel.channels` (unless an inspection that outputs one plane; `GradeInput`
  and `Beside` hold it), each the SHA-256 of its value's `Debug`
  form (`master_cache::settings`). A mismatch is `PixlError::StaleCache {
  field, detail }`: the host makes the cache again. The
  EXIF orientation tag is kept as decoded and reset by the render as one from
  the original is. The lens's camera → frame matrix is a function of
  the held `raw` and source, so the box does not carry it (`Meta::camera_planes`
  is `None` on read).
- **What it cannot check:** that a cache belongs to this original, and files a
  field names but does not hold (a model, a flat-field or mask PNG changed at
  the same path). The host keys caches by the source's SHA-256, which the
  record carries; where the cache lives is the host's (Playroom: a disposable
  folder).
- **The box** (`pixl`, version 1, layout on the module): magic `PXMC`, the box
  and engine versions, the source's SHA-256 and length, format, frame size,
  source depth and channels, flags (turned upright; lens warped; synthesised —
  so `loss` is the original's), the original's whole `Meta`, each field's
  digest, and a SHA-256 of all of it. Damaged: `InvalidRequest` on `source`;
  another box version: `StaleCache` on `engine`; a JXL with none:
  `InvalidRequest` on `input`.
- **Reports:** `SourceInfo::master_cache` (`probe` with `input: MasterCache`)
  is a `MasterCacheInfo`; the graph reports the `MasterCacheSource` /
  `MasterCacheSink` node in `NodeReport`. A render from the cache reads no
  `raw`, `lens`, `enhance` or gain map node.
- **Measured** (`the_cache_codec_measured`, ignored): bit for bit at every
  effort; effort 1 is the smallest and fastest (24 MP road JPEG: 187 MB, encode
  0.64 s, decode 0.13 s; 48 MP HEIC 346 MB, 1.29 / 0.28 s). Preview at 2048
  (`preview_times_at_2048_measured`): PQ JXL from the cache 0.49 s against
  0.68 s from the original (the ingest saved; a RAW or 48 MP HEIC saves its
  decode too).
- **Tested** (`tests/master_cache.rs`): byte for byte both ways on an RGBA PNG
  through a lens and turned, the PQ HEIC, the UltraHDR JPEG, an iPhone HEIC
  with `irot` + `imir` and Apple's map, and the CR2 in Scene — each as graded,
  straightened, cropped, resized PQ PNG, master floats, a region, a heal in
  SDR, an SDR JPEG and a gain-map JPEG; every `StaleCache` field; the making
  refusals; `probe`'s record; a float JXL keeping −0, subnormals and
  `f32::MAX`; the JXL decoder at 1, 7 and 16 threads.
- **Previews**: lossy PQ JPEG XL from the master at a low
  effort; Playroom turns on `JXLImageFormat` (Electron 44.4.3, Chromium 152).
  Chromium's JPEG XL path ignores `intensity_target` and assumes 1000 cd/m², so
  a JXL preview is a little dimmer than an AVIF stating its MaxCLL (
  accepted). `Encode::Pixels` F16
  stays for exact highlights.
- CLI `--encode master-cache`, `--input master-cache`.
