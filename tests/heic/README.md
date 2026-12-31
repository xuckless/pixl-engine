# The iPhone HEIC corpus (Pass 72)

Eleven HEICs from iPhones, which `tests/heic.rs` and a few other tests read.
HEIC is an input only (PIXL writes AVIF), so it has to be read exactly.

**The corpus is private and is not distributed.** The photographs are not
openly licensed, so they are not in this repository and nothing downloads
them. Every test that reads them is `#[ignore = "needs a private iPhone
corpus; see tests/heic/README.md"]`. Whoever holds a copy puts the files
beside this README (they are git-ignored), checks them against the SHA-256
table at the end, and runs:

```sh
cargo test --profile ci -- --ignored
```

A test whose file is missing fails and names the file; it never skips.

## What public CI does not prove

The one public iPhone file, `tests/images/iphone_gainmap.heic`, is an
MIT-licensed iPhone 13 Pro photograph (`tests/images/README.md`): 1512 x 850,
Apple's legacy gain map, no turn. Without the corpus nothing public checks:

- an ISO 21496-1 `tmap` read from a HEIF (the preference over the aux map,
  its items and payload, applying it up to its headroom, and its agreement
  with the legacy map). ISO 21496-1 itself is still checked on libultrahdr's
  JPEG and on written files;
- a HEIC turned by `irot` or mirrored by `imir`: written upright under
  Orientation 1, and served the same from a master cache;
- libheif's arithmetic on a grid whose size is not a whole number of tiles
  in the 4032-wide and front-camera layouts, and with `irot` + `imir`;
- the manifest below, file by file, and Apple's own renders of them;
- Little CMS agreement on an iPhone's embedded Display P3 profile.

## The files

Every primary is an 8-bit HEVC `grid` of 512-px tiles under a Display P3
ICC profile, with an 8-bit single-channel gain map: a grid too, except
`IMG_7162`'s, which is one coded image.

| File | Camera, iOS | Lens | Upright size | EXIF | Gain map | Map size | Headroom (stops) |
|---|---|---|---|---|---|---|---|
| `IMG_1213.heic` | iPhone 17, 26.4 | back wide 5.96 mm f/1.6 | 3024 × 4032 | 6 | ISO + legacy | 1512 × 2016 | 1.189 |
| `IMG_1222.heic` | iPhone 17, 26.4 | back wide 5.96 mm f/1.6 | 8064 × 6048 (48 MP) | 1 | ISO + legacy | 4032 × 3024 | 2.305 |
| `IMG_1248.heic` | iPhone 17, 26.4 | back wide 5.96 mm f/1.6 | 3024 × 4032 | 8 | ISO + legacy | 1512 × 2016 | 2.750 |
| `IMG_1309.heic` | iPhone 17, 26.4 | back wide 5.96 mm f/1.6 | 4032 × 3024 | 1 | ISO + legacy | 2016 × 1512 | 2.719 |
| `IMG_1318.heic` | iPhone 17, 26.4 | back wide 5.96 mm f/1.6 | 3024 × 4032 | 6 | ISO + legacy | 1512 × 2016 | 2.723 |
| `IMG_1348.heic` | iPhone 13 Pro, 18.6.1 | back ultra wide 1.57 mm f/1.8 | 4032 × 3024 | 1 | legacy | 2016 × 1512 | 1.792 |
| `IMG_1361.heic` | iPhone 13 Pro, 18.6.1 | back tele 9 mm f/2.8 | 3743 × 2807 | 1 | legacy | 1872 × 1404 | 3.000 |
| `IMG_1364.heic` | iPhone 13 Pro, 18.6.1 | back ultra wide 1.57 mm f/1.8 | 4032 × 3024 | 1 | legacy | 2016 × 1512 | 2.241 |
| `IMG_1385.heic` | iPhone 13 Pro, 18.6.1 | back ultra wide 1.57 mm f/1.8 | 3024 × 4032 | 6 | legacy | 1512 × 2016 | 3.000 |
| `IMG_1941.heic` | iPhone 17, 27.0 | back wide 5.96 mm f/1.6 | 3024 × 4032 | 6 | ISO + legacy | 1512 × 2016 | 2.295 |
| `IMG_7162.heic` | iPhone 13 Pro, 17.5.1 | front 2.71 mm f/2.2 | 2316 × 3088 | 5 | legacy | 1158 × 1544 | 1.769 |

"Headroom" is the alternate rendition's, as `probe` reports it
(`GainMapInfo::alternate_headroom_stops`). On a file with both maps the two
name the same headroom to 1e-3.

What each file covers, beyond its row:
- **`IMG_1222`**: 48 MP, the largest frame (a 16 × 12 grid; the HDR
  rendition is 585 MB of `f32`).
- **`IMG_1213`, `IMG_1318`, `IMG_1385`, `IMG_1941`** (EXIF 6) and
  **`IMG_1248`** (EXIF 8): turned by `irot`.
- **`IMG_7162`**: the front camera, a Live Photo's still, turned and
  mirrored (`irot` and `imir`, EXIF 5).
- **`IMG_1361`**: a photo edited in Photos (cropped, so its 3743 × 2807
  grid is cut to the grid's own output size), with a `clli` box on the
  primary.
- **`IMG_1309`**: Apple's portrait mattes (`portraiteffectsmatte`,
  `semanticskinmatte`) beside the sky matte.
- **iPhone 17 files**: the auxiliary images iOS 26 writes beside the map:
  `semanticskymatte` (8-bit, half size), `linearthumbnail` (10-bit,
  1024 × 768) and `styledeltamap` (a 10-bit grid; 2880 × 2160, 5760 × 4320
  on the 48 MP frame). Their `tmap` item carries its own ICC profile (about
  26 KB) and a 10-bit `pixi`: the alternate rendition's description, not
  pixels.

## What the corpus showed about the reader

Each feature Pass 72 named, checked on these files:
- **Orientation** (`irot`/`imir`): libheif applies both at decode, so
  `probe` reports orientation 1 and the file's value in `exif_orientation`,
  and a file is written upright under EXIF Orientation 1 (0.16.1). Since
  this pass a RAW reports the same way: orientation 1, the upright size.
- **Grids**: every primary and all but one map are grids. libheif cuts the last
  column and row to the grid's output size (`IMG_1361`'s 3743 × 2807).
- **`clap`**: no file in the corpus has one, so the crop path is untested
  here.
- **Auxiliary images**: the mattes, the linear thumbnail and the style
  delta map are skipped. Only the `hdrgainmap` auxiliary and the `tmap` are
  read as gain maps.
- **The map's range**: every map is full range (the iPhone 17's `nclx` says
  so, flag 128), read as `v / 255`.
- **The 10-bit range**: no primary here is 10-bit, and none has an `nclx`
  on its primary, so neither the 10-bit spread nor nclx-versus-ICC
  precedence is exercised.
- **The legacy headroom**: Apple's MakerNote formula (tags 33 and 48) holds
  on every file; the two 3.000 headrooms are tag 48 = 0 with tag 33 ≥ 1,
  which the formula makes exactly 3.
- **ISO against legacy**: on the six files with both, the legacy map read
  alone (the `tmap` renamed away) agrees with the ISO reading to a median
  of 0.040–0.141 stops and a 99th percentile of 0.057–0.168, per channel in
  linear light. They differ by design: the ISO map's minimum gain is below
  1 (down to −1.5 stops on `IMG_1222`), so it can darken a pixel, which the
  legacy formula `1 + (h − 1) · m` never does. ISO is the one read.

No reader bug was found on the corpus alone. Apple's renders (below) are
what can show one.

## Gaps

The pass asked for these, and the corpus does not have them. The pass was
closed without them (2026-10-03):
- a Portrait with a depth map (`IMG_1309` has the mattes, no depth): Pass
  22's, which already asks for one;
- an SDR HEIC (no gain map), a 24 MP frame and a HEIC from an Android
  phone: Pass 74's.

## Renders

Apple's own reading of each file, the reference `tests/heic.rs` holds PIXL
to. `pixl-heic-reference.swift` (beside this file) was run once on
a Mac, on **macOS 27.0 (26A428)**, on 2026-10-03, with no step
failing. For each file it wrote `base_decoded.png` (ImageIO's decode, not
turned), `base_upright.png` (Core Image's, upright, unconverted, 16-bit
RGB), `hdr_expand.tiff`, `hdr_legacy_1stop.tiff`, `hdr_legacy_fullstop.tiff`
(32-bit float RGB, uncompressed, extended linear Rec.2020, 1.0 = SDR white;
the values are Core Image's half floats) and `info.json` (the input's
SHA-256, which matches the pins below, ImageIO's properties without GPS,
the gain-map auxiliary data and the headrooms Core Image read).

- **What the HDR renders are.** `hdr_expand` is Core Image's `expandToHDR`
  at the file's own headroom. The two `hdr_legacy_*` files are the map
  Core Image's `auxiliaryHDRGainMap` option returns, applied for 1 stop and
  for the file's headroom. On macOS 27 that option returns the **ISO** map
  wherever the file has one (`info.json`'s `gain_map_properties` are
  `HDRToneMap` on the six iPhone 17 files) and Apple's legacy map only on
  the five legacy-only files; the script's names assumed the legacy map.
  So every render is the reading PIXL makes by default (ISO first, else
  the legacy map), and the tests compare them with that. There is no
  Apple render of the legacy map on an ISO file; that reading is held to
  the ISO one instead (above).
- **`hdr_expand` = `hdr_legacy_fullstop`, but on `IMG_1222`.** Byte for
  byte on eight files; on `IMG_1213` and `IMG_1348` within one half-float
  step (0.00195) on a few dozen samples at most. Applying the map at the
  file's full headroom is what `expandToHDR` does. On the 48 MP `IMG_1222`
  the two differ (mean 0.0039, at most 1.06 in linear light): Apple's two
  full-headroom readings of one file disagree, so PIXL is compared with the
  map's renders only there, `hdr_legacy_fullstop` and `hdr_legacy_1stop`
  (decided 2026-10-03; `EXPAND_DIFFERS` in `tests/heic.rs`).
  Bounds unchanged.
- **Where they live:** with the private corpus, in `tests/heic/renders/`
  (git-ignored, 6.1 GB), never hosted.
- **The two tests that read them** are `#[ignore]`d and run by hand:
  `cargo test --profile ci --test heic -- --ignored`.
  They hold the base within 2 codes at 8 bits, with no more than 0.001%
  of samples over 1 and 1.5 the aim
  (`the_base_is_apples_within_two_codes_at_eight_bits`), and the HDR
  renditions within a luminance mean of 1.0 and a 99th percentile of 4.0
  ten-bit PQ codes over the pixels where Apple's render has no negative
  channel, the share left out printed
  (`the_hdr_renditions_are_apples_in_ten_bit_pq_codes`). Both were
  set beforehand (2026-10-03; the base's was 1 code, the HDR's counted every
  pixel). A disagreement is fixed in the reader, on a branch of its own,
  never by moving a bound.

### What they showed (2026-10-03)

Both tests failed at first, and each fix was decided (2026-10-03):
- **The base: chroma upsampling.** PIXL decoded with libheif's default,
  nearest-neighbour 4:2:0 chroma: luma agreed with Core Image (mean
  0.16–0.19, p99 about 0.5 codes), colour edges did not (up to 13–48
  codes). libheif's bilinear agrees with Core Image to 1.6–2.0 codes
  inside the frame but gets the outer two pixels of every edge wrong (up to
  154 codes). Apple's own two decoders disagree as much (ImageIO's 8-bit
  decode against Core Image's: R/B p99 1.6–4.0, max 14–41). **Fixed:**
  PIXL upsamples from libheif's coded planes itself, bilinearly from the
  stream's siting or the centre (`src/decode/heif_ycbcr.rs`).
- **The HDR: Apple's legacy map.** On the five legacy-only files the
  renditions disagreed (mean 1.1–10.9, p99 3.8–16). Measured per pixel,
  Core Image applies the legacy map as `1 + (min(H, h) − 1) · m^2.2`, a
  pure 2.2 gamma on the map (even `IMG_1361`'s, tagged Linear Gray), where
  Apple's document gives the Rec.709 curve. **Fixed:** PIXL reads it as
  Core Image does.
- **`IMG_1222`'s `hdr_expand`**: compared with the map's renders only
  (above).

With the readers, under those bounds (2026-10-03):
- **The base** passes on all eleven. Worst sample per file: 0.69–0.97
  codes on eight files; `IMG_1222` 1.268 (194 samples over 1 code,
  0.00013%), `IMG_1364` 1.144 (124, 0.00034%), `IMG_1348` 1.101 (27,
  0.00007%). None is past the aim of 1.5. The tail lies at saturated
  colours beside a channel Apple clipped (`[255, 254.5, 36.7]`), mostly in
  blue, none on the frame's edges.
- **The HDR** passes on all eleven, ten-bit PQ codes of the luminance over
  the pixels where Apple's render has no negative channel: the ISO files
  mean 0.31–0.51, p99 1.17–2.05; `IMG_1222` against the map 0.39 / 2.09
  and 0.37 / 1.88; the legacy-only files mean 0.38–0.85, p99 1.70–3.80.
  Left out: 0.001–0.45% of pixels on the iPhone 17 files, 0.12–2.41% on
  the iPhone 13 Pro's. With them, the legacy-only files read p99
  4.24–5.35: Core Image keeps a float YCbCr conversion's out-of-range
  values through the HDR render, PIXL clips them at the integer decode as
  libheif does, and those pixels are nearly all below 0.5 cd/m².
- **Legacy against ISO** on the six ISO files: p50 0.006–0.032, p99
  0.009–0.065 stops (0.04–0.14 / 0.06–0.17 under the Rec.709 curve).

The renders' SHA-256s (`cd tests/heic/renders && sha256sum -c`, with these
lines in a file):

<details><summary>67 files</summary>

```
48e3fe48408e3ee5eaf3b4dba4a1cb4ef4fe9b1582fd6bd20dd07020aba00287  manifest.json
2a806903ca690f5838e03a4524ded8e7b586b1cb6ebee7021e0417ffb6a9ab22  IMG_1213/base_decoded.png
fe3fbd4fd0157a89d1b04f63114a1aab5b39c7f0434cba4b913adb9af7841752  IMG_1213/base_upright.png
90d8dc16108519e018e294d19864d8a7d71f8a84f33fed88932e5bfb9047095a  IMG_1213/hdr_expand.tiff
a6ea9d56f6566389e1cadf8b0e0a635550bc60ed5c7c6ac3bc169302f77601b0  IMG_1213/hdr_legacy_1stop.tiff
62cc0baf9ccfa6fb7118f75875c8f91d72559e2c32f2cf432af395aba694853a  IMG_1213/hdr_legacy_fullstop.tiff
0953f5194c2a250b4cb3316ba954e11ddce7e50ba049f6bf48928ecf033d004d  IMG_1213/info.json
4dc4fae91ee6c37733f08a07b82e36a678c65770a454d63c5a46d7608e206594  IMG_1222/base_decoded.png
0a1db92fee96d54ca52ab4c906e5294486665ef1bfb8c5b87ce45d2f15484748  IMG_1222/base_upright.png
2c935061ba0c3c9a0c85b7c6d9f7a17d00a7ee3874c262e2a728ca8b2702575a  IMG_1222/hdr_expand.tiff
2c3bb1f6b757167f9360ce46b1e0e30612f3d8703ab84f2d7049284fdf610595  IMG_1222/hdr_legacy_1stop.tiff
0ae41e6c4d9b13d2221ceeaaf46999094b4888117034a4d836d7398d4adb1974  IMG_1222/hdr_legacy_fullstop.tiff
bd37ff59cf8b79aed72404057e0875607306df478891df371af12ff80cca7877  IMG_1222/info.json
7e59318a6ec34096439b1c16fd11a87b96e375852ab8ad31d866052d0dbd74cb  IMG_1248/base_decoded.png
93f9975288c9626d5c8dd6b435cf942345a6bb79b2781536fcd4ec3f29d2ee8c  IMG_1248/base_upright.png
b07c047221d870b42c0457e0b7c047202732fad28e9d9ee72c1f343b420b85d4  IMG_1248/hdr_expand.tiff
4b36269949d0ab2fa78fd7ec71f47eadb3725eef61356677647a07c44bb192e3  IMG_1248/hdr_legacy_1stop.tiff
b07c047221d870b42c0457e0b7c047202732fad28e9d9ee72c1f343b420b85d4  IMG_1248/hdr_legacy_fullstop.tiff
034672b2ad7aa05fc710c840e7e6be1c2524da1afe158ad97e1b2c6fa7f71fdc  IMG_1248/info.json
23807e0bd5f64295d4a52f11441517b23c9e58a3d8d1d8dcd1b15f7a853b0b67  IMG_1309/base_decoded.png
cbe824d1d3518b2338fc51507e52cbe739d69ca7c3c4ca3d3c042a0d0eb67cba  IMG_1309/base_upright.png
a8233e5640d7c24980c8defdd272e1c33ba14a62445fc60b921c8ae81354adce  IMG_1309/hdr_expand.tiff
e1f4750f1b689deeae09dde741b8721ee726ae1ef7e0e8633dd141ce2506b7f4  IMG_1309/hdr_legacy_1stop.tiff
a8233e5640d7c24980c8defdd272e1c33ba14a62445fc60b921c8ae81354adce  IMG_1309/hdr_legacy_fullstop.tiff
69dd2729d2a03e10d5c8d13441fa7b06e7f24f29e10b600dfc8888c32d9b433b  IMG_1309/info.json
51c33e01404a1f6a119dc7adba7ef51a6d718ab45cbf2128a597439262a7409c  IMG_1318/base_decoded.png
84d2088e61d50a2f6a923468da8fbfc3c145c21dff7410c0429d805ffd8b4267  IMG_1318/base_upright.png
08d248c0567fd2890664b9249d9df824fd82289fb8c05f6e2282693645db5666  IMG_1318/hdr_expand.tiff
5434ab8f1ad26398d633e0cfc02b103fae6d51c4553ef4155331a4d97206bbcb  IMG_1318/hdr_legacy_1stop.tiff
08d248c0567fd2890664b9249d9df824fd82289fb8c05f6e2282693645db5666  IMG_1318/hdr_legacy_fullstop.tiff
5c290db4b6d9bfe385cee2da9a2aecbc5b04b1258f89c9a33366ce4c723edc01  IMG_1318/info.json
9a127a659fe99375972bb43263ffb3a3cf5a9fbbcf0da819a8fa3c85d2829988  IMG_1348/base_decoded.png
48be2af229c50e43ce2f93f2d5a99ad33b04921a02dc18dcac6d27042e3106b4  IMG_1348/base_upright.png
863abe9cae0ecbd7b90ba549ffc57da9552e2e7af8d240b7ae890316d0489e16  IMG_1348/hdr_expand.tiff
a88e935c83f3021adb6f7d5a874af5e13c05eaba8d5e5aade35dae921ffed26f  IMG_1348/hdr_legacy_1stop.tiff
d64d3a10bf196b83c428a92edd3072b26de8725b33688565954466ff3ea221ef  IMG_1348/hdr_legacy_fullstop.tiff
95137cfb4dba5682f48f230eba7f0251d98aa86a9589dbe25e23162da91b4636  IMG_1348/info.json
c8eeb089e53a7ce0c86c1a492c7130276119c268602269f485eb736167ac1f89  IMG_1361/base_decoded.png
c105945efa3d05984c6e7e0e8a4a4a95645e9dd2a407a25aa26ac12e9e2c9de1  IMG_1361/base_upright.png
2dc483b4f59296784af13b294b1e0d2e4d2704788120bb45c7fc18a9a06cae80  IMG_1361/hdr_expand.tiff
29d5a0b1f0f01703ce038cc19629407889f2f034121d01ff67629c966e1775c9  IMG_1361/hdr_legacy_1stop.tiff
2dc483b4f59296784af13b294b1e0d2e4d2704788120bb45c7fc18a9a06cae80  IMG_1361/hdr_legacy_fullstop.tiff
44cea91b96c96b311000ef737735de15b9343ed1c3bab0e36b58478e05e71be7  IMG_1361/info.json
ef952a0da64aab781dd7f50b0656a8ba279d817ffb972e9608e0f4ec039600e7  IMG_1364/base_decoded.png
22f4157b89185c4dee3bcb6e43afc681258e7507a8b4016133ca97772e974010  IMG_1364/base_upright.png
e539510136bf62389ccc09222268af791018ec2159bac76b5ed58c526cf5c96a  IMG_1364/hdr_expand.tiff
477a5b497462a95f12cf8a85322430269ca7fa35bd3f0981cb51256602d45551  IMG_1364/hdr_legacy_1stop.tiff
e539510136bf62389ccc09222268af791018ec2159bac76b5ed58c526cf5c96a  IMG_1364/hdr_legacy_fullstop.tiff
9d4b1dd127468ce144a4b8442d4e68352d9b331f5e126a21ab84cfa3f654617c  IMG_1364/info.json
60778779d5383f62a7c1957dd47df9064542a78ff5e24780c20dbbacec6c4486  IMG_1385/base_decoded.png
374b3cae1d1e8bdae2d8e9989845ef7b159e1f920c77cf6d0e64990fe09a4a0f  IMG_1385/base_upright.png
7cce6e686c1874dfaa37e04db41bb2fe07c56d95d80fb548944cc0c25e723987  IMG_1385/hdr_expand.tiff
97f4ae28ae9959cfc1f9beae0d75df70bc9e7be207918aa893d83e2ef169a0be  IMG_1385/hdr_legacy_1stop.tiff
7cce6e686c1874dfaa37e04db41bb2fe07c56d95d80fb548944cc0c25e723987  IMG_1385/hdr_legacy_fullstop.tiff
42a43e53ac66a29d7bceea2d55c2645f8b704d3563bdd8524126d5c511296f6c  IMG_1385/info.json
4d8ca0121c9793c90e299373b4ccf7fbf74ac8a4946c2a7992f7401021309d4c  IMG_1941/base_decoded.png
d4b8c0802cbac13d678a46d78f137b453642feb05a68a9e36176284df66da029  IMG_1941/base_upright.png
e2e3ed05c4f97b85f59b039f8d75c81d66f32c0e6807dc329cf3c7fd13371d46  IMG_1941/hdr_expand.tiff
8fe59068b80b101ff8c49c01a875b54b7e1f2eddf8c04feded1caa07e9a791f3  IMG_1941/hdr_legacy_1stop.tiff
e2e3ed05c4f97b85f59b039f8d75c81d66f32c0e6807dc329cf3c7fd13371d46  IMG_1941/hdr_legacy_fullstop.tiff
a37107bf6198ecb87319a3b471c1c5ffd6301b6087597b662bc4613b0381fd75  IMG_1941/info.json
e018ecda15a1445141bf10de556c255dbd752c16b8a24e2e4dc1428ab784d4b2  IMG_7162/base_decoded.png
2812f852d707f68511b00d5675a0c654a8dcb74c56c3c8dc9c19adb522693dba  IMG_7162/base_upright.png
943f063a3dd0baa9c16eb03febc517d2097b474b9e2b3345f1a7d4c3d2bca300  IMG_7162/hdr_expand.tiff
98c7c49b1fbb6e29fd7ad2fa9381e39fcccf247b70868f9ad432ed4b75c5cf1c  IMG_7162/hdr_legacy_1stop.tiff
943f063a3dd0baa9c16eb03febc517d2097b474b9e2b3345f1a7d4c3d2bca300  IMG_7162/hdr_legacy_fullstop.tiff
65f7d813e0dea25ea13637a1ed5e9597ed11b3caca79fb8b0c442d089eb4b86d  IMG_7162/info.json
```

</details>

## SHA-256

Of the corpus as the tests expect it (GPS values blanked with
`tests/fixtures/blank_gps.py`).

| File | SHA-256 |
|---|---|
| `IMG_1213.heic` | `5099c016f432ba2f113841c92b1d57bfcbe78ef71e92d2ea57f08da4c96c25b9` |
| `IMG_1222.heic` | `a79cbc044c4541ed2a3b196dc953c130e654241ba5bd0ab0e58d60a019fee07f` |
| `IMG_1248.heic` | `de9238d6d410d7b41b2fbd56dfcf68473f1b8742b9c5fd80cea0bb3a93b89b69` |
| `IMG_1309.heic` | `d7d34071f242fd853334ca2f59d128c51913f904ee5316582628b7e2a84e33c5` |
| `IMG_1318.heic` | `6d30a31689dd41c833b81e2d1c70ef64ca586756985c43fec05b25f225624a2a` |
| `IMG_1348.heic` | `1c51d0869cb2906420c640688ef6b6a96bf55120373097a4d32c523e3040fcde` |
| `IMG_1361.heic` | `b40442b6d205ab184c07a2003acfda309d65083b8561cfb5c1c8f621380fc4e7` |
| `IMG_1364.heic` | `b56552316d045d79421e625cbba20dd0a3eed5b8f6dafe1d1de14caed908f4be` |
| `IMG_1385.heic` | `40d638c57fc2585bd6b49e48269f89389d6619f382b4125e33ed57e89028de9a` |
| `IMG_1941.heic` | `18271eaa531d8ea31cb7f02f135b518df0bb0b5f620bfdc3b4be63198fd3c566` |
| `IMG_7162.heic` | `3e3fd64369e5115578200acb4db26cb46f24b96822bc30bf6f2b2d81ea2effd1` |
