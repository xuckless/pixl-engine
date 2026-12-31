# Test images: where each fixture comes from

No photograph of the project's authors is committed. Every picture here is
public domain (CC0), openly licensed with its licence stated below, or drawn
by a script in `tests/fixtures/`. Each entry gives the file's origin, what was
done to it, and its SHA-256, so it can be checked or made again.

The camera photographs come from three CC0 RAWs on raw.pixls.us, which
`tests/raws/fetch.sh` fetches and checks:

- **the forest:** entry 4497, "Fujifilm GFX100S, 14bit compressed (4:3)"
  (`tests/raws/fujifilm_gfx100s.RAF`);
- **the road:** entry 2428, "Canon EOS 200D, RAW (3:2)", SHA-256
  `ffed1191fc4d832f847274a4ec1c5e34e50083a5aeedee3d5dd8a24f707e9ede`;
- **the still life:** entry 2062, "Canon EOS Kiss X9, RAW (3:2)", ISO 6400,
  SHA-256 `f50cea4641c97c1154a214a686226ba900002f00f4f844af858ef80b9ec8dea6`.

All are dedicated to the public domain under Creative Commons Zero 1.0
(<https://creativecommons.org/publicdomain/zero/1.0/>), as raw.pixls.us lists
them.

## `raw_test.CR2`

- **Origin:** the road RAW above, used unchanged. Not committed:
  `sh tests/raws/fetch.sh` puts it here.
- **What it carries:** a 6288 × 4056 Bayer mosaic (6000 × 4000 developed),
  ISO 100, orientation 1; a road between snowfields under a clear sky, no
  people. Its EXIF names its photographer and camera serial numbers, as the
  contributor published it.
- **SHA-256:** `ffed1191fc4d832f847274a4ec1c5e34e50083a5aeedee3d5dd8a24f707e9ede`

## `jpeg_test.jpeg`, `png_test.png`, `png_test.jxl`, `heic_test.heic`

- **Origin:** the forest RAW, developed and graded by PIXL: bare trees under a
  bright overcast sky, behind a meadow, no people.
  `tests/fixtures/make_photo_fixtures.py` states the command for the JPEG and
  makes the two still pictures (Pillow 12.3.0).
- **`jpeg_test.jpeg`:** 6000 × 4000, 4:2:0, quality 94, PIXL's Display P3
  profile; EXIF (camera, lens and exposure, time 2001-01-01, no serial number,
  name or position), XMP and IPTC.
- **`png_test.png`:** 3000 × 2000, 16-bit, the 2 × 2 mean of the JPEG with a
  position ramp in the low byte (so a byte-order mistake shows); the same
  profile, cICP, EXIF and XMP.
- **`png_test.jxl`:** `pixl convert png_test.png png_test.jxl --input png
  --encode jxl-lossy --distance 1 --effort 7`.
- **`heic_test.heic`:** `heif-enc -q 80 jpeg_test.jpeg -o heic_test.heic`
  (libheif 1.23.5); 6000 × 4000, one HEVC image, EXIF, XMP, ICC.
- **Licence:** CC0, as the RAW.
- **SHA-256:**
  - `1d98f2a0fe929ed7569e88fbb7c19e4226bddee0288ba208359c55cf9b3d6f4e` (`.jpeg`)
  - `444caef870e117427224ee3a018459105a8283112620f88a08394a1d773d89fb` (`.png`)
  - `b0acb9c4d9e9dd7d0971f207ec57975919609200ce0d3a4d06dfb7d62e537815` (`.jxl`)
  - `2534f5c291f1aaa6712e23feaf47381e468b8a0ad7f8b0918d74f04fe7144a43` (`.heic`)

## `noisy_red.png`, `noisy_dark.png`

- **Origin:** the still-life RAW's Develop master (`pixl convert <raw>
  x9.tif --input raw --raw develop --raw-linear --color lineargb --depth 16
  --encode tiff`), two 640 × 640 crops at (2560, 3360), a red surface in
  shade, and (5360, 2100), a black knife handle, cut with ImageMagick, all
  metadata dropped and the master's linear profile attached.
- **Licence:** CC0, as the RAW.
- **SHA-256:**
  - `c903cc26e9414ed113a1a75775c6fb229eb33490239a11681a8405a34a1c37fc` (`noisy_red.png`)
  - `98d372eefcf37912628bb1adbe4e1f9886a48337e99450979c8f00e08325f03a` (`noisy_dark.png`)

## `sfsfs.png`, `test222.png`

- **Origin:** drawn by `tests/fixtures/make_synthetic_fixtures.py` (Pillow
  12.3.0, its bundled font): a made-up architecture diagram (3084 × 1344
  RGBA, opaque, untagged) and a made-up dialog (2698 × 1176 RGBA, opaque,
  PIXL's Display P3 profile, cICP, EXIF, XMP, pHYs). Every word is invented.
- **Licence:** the project's own.
- **SHA-256:**
  - `0e5645b564c7278f3eb40db3a5b386a407176eef715cc2c231a8777a32fcbf58` (`sfsfs.png`)
  - `abcf22b8032aced9e17afb45b494ae7d7db10657609bc3afb2a27421e3737884` (`test222.png`)

## `pq_test.*`, `hlg_test.*`

- **Origin:** `sfsfs.png` through `examples/make_hdr_fixture.rs` (1200 px
  wide, SDR white at 203 cd/m²). The `.heic` is that PNG, its `cLLI` and
  `mDCV` chunks removed (`heif-enc` would copy them), through `heif-enc -L
  -p chroma=444 -b 10 --colour_primaries 9 --transfer_characteristic 16|18
  --matrix_coefficients 9`; the `.avif` is it through `pixl convert --input
  png --encode avif --matrix 2020 --chroma 444 --bit-depth 10 --depth 16
  --lossless --quality 100 --speed 4`.
- **SHA-256:**
  - `de04a405bac5633cbc959fd273899f380822b072219d8663a2f2b27e4698d6b9` (`pq_test.heic`)
  - `bbff2025d8b7361b5ddbe24c287e810cdf6e661de9d757522e4ccd87f95add00` (`hlg_test.heic`)
  - `98b1c25cbdacd7da2b7b579a8b59fa19e3a3ccae7954b791537842639b829ead` (`pq_test.avif`)
  - `363c8da516e979f089a1b6fe4aa35765fe95d0683f173fcb3fd9cdd39fb7ac53` (`hlg_test.avif`)

## `iphone_gainmap.heic`

- **Origin:** `tests/data/hdr-sample.heic` of
  <https://github.com/johncf/apple-hdr-heic> at commit
  `e64716c29abc91a3b40543d7c47fb0f526608982` (SHA-256 of the original
  `c690fa4ecc6ae71ee9a926de869a95835a5d41e764ccbc200647e2fb9d0800cc`), a
  photograph from an iPhone 13 Pro: a sea at sunset, no people.
- **Licence:** MIT, copyright (c) 2024 John Charankattu, in
  `iphone_gainmap.LICENSE` beside it.
- **What was changed:** the capture and XMP times, the time zone and two
  identifier UUIDs were overwritten in place with 2001-01-01, +00:00 and
  zeros. Nothing moved. The file holds no GPS.
- **What it carries:** a 1512 × 850 primary (a `grid` of 3 × 2 tiles of 512,
  Display P3 ICC, no turn) and Apple's legacy gain map (756 × 425, item 10).
  Its MakerNote tags 33 = 1.025506 and 48 = 0.001686 give 2.882001 stops by
  Apple's formula. It has no ISO 21496-1 `tmap`: see `tests/heic/README.md`
  for what only the private corpus covers.
- **SHA-256:** `63e43bac5f5e210ac24162ab97ed15743b2c7362cc0a3d19dbc5fb221a77c9b1`

## `apple_gainmap_new.jpg`, `apple_gainmap_old.jpg`

- **Origin:** libultrahdr's test data, `tests/data/` at google/libultrahdr
  v2.0.2 (commit `e5f5a022fe96fc4dc2ee35c19f733a50df807abe`), used unchanged.
  They are licensed Creative Commons Attribution 4.0 International
  (<https://creativecommons.org/licenses/by/4.0/>), per `tests/data/LICENSE`
  in that repository, which names no holder. Attribution: the libultrahdr
  project, <https://github.com/google/libultrahdr>. Their GPS tag holds an
  altitude, a direction and a time, and no latitude or longitude.
- **What they carry:** Apple legacy JPEGs, 384×512, each with an MPF second
  image of 192×256.
  - `_new` states `HDRGainMapHeadroom` 4.532783, a ratio of 2.1804 stops.
  - `_old` states only the MakerNote tags, which give 3 stops.
- **SHA-256:**
  - `492a94bd0636bcf15b3f560c68142a7783936c1597e78b0d0461d8be7fddc078` (`_new`)
  - `2e4310a0dd37a98678e057e25d936bbc4f936bb6fe17380c0ce99e58ecaa603b` (`_old`)

## `ultrahdr_test.jpg`, `ultrahdr_test.pq1010102.raw`

- **Origin:** made by `tests/fixtures/make_ultrahdr.sh` with libultrahdr
  v2.0.2's `ultrahdr_app`.
  - The inputs are `pq_test.heic` (the HDR intent, BT.2100 PQ) and
    `sfsfs.png` (the SDR intent), both brought to 600×262 by PIXL.
  - Both were then an earlier drawing of the diagram.
  - The file has ISO 21496-1 metadata only, and a one-channel map at half
    resolution.
- **The `.raw`:** `ultrahdr_app`'s own decode of the file at full boost, as
  PQ `rgba1010102` in BT.2100 primaries with SDR white at 203 cd/m². It is
  the reference `tests/gainmap.rs` reads the file against.
- **SHA-256:**
  - `dde542fcdb0486eaa3657d1a68038bb787c46eb6396689c5bd163586c521fb79` (`.jpg`)
  - `7af3e40b49cec50a6bed2a66d65a785740dc91bf1491d216c5bb9ecc8945af1b` (`.raw`)

libultrahdr's decodes of the two Apple files are not kept as references.
libultrahdr reads Apple's legacy maps differently from Apple's own document:
it applies them as a log-space lerp, and it takes `HDRGainMapHeadroom` as
stops. PIXL follows Apple's document (see `src/gainmap/apple.rs`).

## `xtrans_test.RAF`

- **Origin:** raw.pixls.us, the "Fujifilm X-E1 — 12bit uncompressed (3:2)"
  sample of a kitchen, no people (file id 3098, `DSCF6490.RAF`, uploaded 2019-04-22), used unchanged.
  The sample is dedicated to the public domain under Creative Commons Zero 1.0
  (<https://creativecommons.org/publicdomain/zero/1.0/>), as raw.pixls.us lists
  it.
- **What it carries:** a 16 MP X-Trans mosaic (5120×3288, active area
  4952×3288, default crop 4896×3264 at 28, 12), 12-bit, black 255, white 4094,
  orientation 1, the camera's embedded JPEG (1920×1280); no GPS. It is the one
  X-Trans fixture: `tests/raw_sensors.rs` develops it with `RawMode::Scene`
  and with `RawMode::Develop` (refused before Pass 6a, when Develop was
  rawler's). LibRaw moves the default crop's left edge up to the X-Trans
  period, so the develop reads it as 4894×3264 at 30, 12.
- **SHA-256:** `0fa01fa1a674bcfa40f659225b4e66c5bedf15d2f78407ca1966dc8f38cd0e9f`
  (the checksum raw.pixls.us publishes for it).

## `rgb_grey_icc.jpg`, `grey_rgb_icc.png`

- **Origin:** `jpeg_test.jpeg`, reduced to 48 × 32 (libjpeg's ⅛ decode, then
  Lanczos), by `tests/fixtures/make_mismatch_fixtures.py` with Pillow 12.3.0.
  The profiles are ones PIXL wrote; these two files carry them.
- **What they carry:** a profile that doesn't describe the pixels' colour
  model, for `tests/profile_mismatch.rs` (item 79).
  - `rgb_grey_icc.jpg`: the RGB pixels (quality 90, 4:4:4) carrying
    `jpeg_test_grey.icc`, a Gray display profile ('gray built-in', 348 bytes).
  - `grey_rgb_icc.png`: the same picture in grey carrying `jpeg_test.icc`,
    the Display P3 profile PIXL wrote ('RGB built-in', 584 bytes).

  This is the shape of COCO's `val2017/000000098287.jpg` (an RGB JPEG with a
  Nikon grey profile), on our own picture.
- **SHA-256:**
  - `36fda97fd1fe72a3c9d53b370d31a308744608338abbbfde3dfde6b7dd2c8a8e` (`rgb_grey_icc.jpg`)
  - `32dd29a9a4d4c2ef3ac2420515c4e1ef7ae9368bf888c016062483a020380d11` (`grey_rgb_icc.png`)
