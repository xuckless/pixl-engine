# Fetched RAW and DNG fixtures

`fetch.sh` downloads these from [raw.pixls.us](https://raw.pixls.us), each
checked against the SHA-256 raw.pixls.us publishes for it. Every one is
dedicated to the public domain under Creative Commons Zero 1.0
(<https://creativecommons.org/publicdomain/zero/1.0/>), as raw.pixls.us lists
it, and is used unchanged. When raw.pixls.us does not answer, the script takes
the same files from this repository's `raws-r1` release. They are not committed (about 360 MB): the files
are git-ignored, CI caches them on `fetch.sh`, and a test whose file is
missing fails, naming the script.

They are what `tests/libraw.rs` (Pass 6a) decodes with LibRaw and
`tests/dng.rs` (Pass 6b) with PIXL's own DNG reader: one or more files per
maker LibRaw reads, two portrait shots from two makers, and DNGs of every kind
PIXL's reader takes (the five LibRaw also reads are held to it, sample for
sample).

| File | raw.pixls.us id | Camera, as listed | What it is for |
|---|---|---|---|
| `canon_200d.CR2` | 2428 | Canon EOS 200D, RAW (3:2) | the general CR2 fixture: `fetch.sh` also copies it to `tests/images/raw_test.CR2` (6288 × 4056 mosaic, 6000 × 4000 developed, ISO 100, orientation 1; a road and snowfields under a clear sky, no people) |
| `canon_x9.CR2` | 2062 | Canon EOS Kiss X9, RAW (3:2) | ISO 6400, the same sensor as the 200D: `tests/images/noisy_*.png` are crops of its develop, and two by-hand tests of `tests/denoise_export.rs` develop it whole |
| `canon_r6m2.CR3` | 6408 | Canon EOS R6 Mark II, 3:2 | CR3 (ISO BMFF, CRX), its CMT boxes' EXIF |
| `canon_r5.CR3` | 4696 | Canon EOS R5, 3:2 | a second CR3 |
| `canon_350d_portrait.CR2` | 1230 | Canon EOS Digital Rebel XT, RAW (3:2) | portrait, EXIF orientation 8 |
| `nikon_df_portrait.NEF` | 1387 | Nikon Df, 12-bit lossless compressed (3:2) | NEF, portrait, EXIF orientation 6; a large makernote; 175 000 photosites at clip and a red outside sRGB: the highlight, headroom and Scene tests |
| `sony_a7m4.ARW` | 6936 | Sony ILCE-7M4, 14-bit (3:2) | ARW (Sony's compressed raw) |
| `panasonic_lx7.RW2` | 7010 | Panasonic DMC-LX7, 3:2 | RW2 (its own TIFF magic) |
| `olympus_e410.ORF` | 1173 | Olympus E-410, 16-bit (4:3) | ORF (its own TIFF magic) |
| `pentax_kx.DNG` | 830 | Pentax K-x, 12-bit (3:2) | an in-camera DNG, two matrices (A, D65) |
| `leica_m9.DNG` | 753 | Leica M9, 8-bit compressed (3:2) | a DNG with a linearisation table |
| `leica_monochrom.DNG` | 1087 | Leica M Monochrom (Typ 246), 12-bit (3:2) | a monochrome sensor |
| `adobe_lossy_cfa.DNG` | 1023 | Adobe DNG Converter, Canon EOS 5D Mark III, lossy JPEG (3:2) | a lossy-JPEG linear DNG (compression 34892) whose values OpcodeList2's MapPolynomial makes linear |
| `adobe_lossy_rgb.DNG` | 1033 | Adobe DNG Converter, Canon EOS 5D Mark III, lossy JPEG, rgb (3:2) | a lossy-JPEG linear DNG |
| `iphone12pro_proraw.DNG` | 4264 | Apple iPhone 12 Pro, 8-bit (4:3) | ProRAW of 2020: a linear DNG, portrait (orientation 6) |
| `sony_a7r4.ARW` | 3480 | Sony ILCE-7RM4, 14-bit compressed (3:2) | 61 MP: Scene's time and peak memory |
| `fujifilm_gfx100s.RAF` | 4497 | Fujifilm GFX100S, 14-bit compressed (4:3) | 102 MP, Bayer: the 2 GB budget at 100 MP; `tests/images/jpeg_test.jpeg` is its develop |
| `canon_r5_dualpixel.CR3` | 4691 | Canon EOS R5, RAW, 1.6 crop, dual-pixel (3:2) | two frames (dual pixel RAW): refused by name in the pixel modes, each frame to DNG by `Encode::Dng::index` |
| `sigma_fp_12bit.DNG` | 7278 | Sigma fp, 12-bit (16:9) | a cinema-style DNG, packed 12-bit, a rational black, OpcodeList3 (WarpRectilinear, GainMap), no preview |
| `google_pixel6pro.dng` | 5961 | Google Pixel 6 Pro, 16-bit (4:3) | a phone's lens shading: four GainMaps in OpcodeList2 (one per photosite of the 2 × 2 tile, 1.0–4.7); OpcodeList3's WarpRectilinear (Pass 60) |
| `canon_sx130_chdk.DNG` | 5126 | Canon PowerShot SX130 IS, 12-bit, CHDK 1.5.1 (4:3) | CHDK's DNG: 9 591 bad photosites marked 0 and an optional FixBadPixelsConstant in OpcodeList1 (Pass 60) |

The SHA-256 of each is in `fetch.sh`, beside its id and the name raw.pixls.us
gives it.
