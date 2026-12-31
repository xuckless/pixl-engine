# Measured

<sub>[README](../../README.md) · [What you can build](what-you-can-build.md) · [How it works](how-it-works.md) · [Using it](using-it.md) · [Bring your own codec](bring-your-own-codec.md) · [Measured](measured.md) · [Topic docs](../engine/)</sub>

Moved from the README on 2026-11-23, word for word; the API has grown since some of it was written, and [surface.md](../engine/surface.md) is the current contract.

Everything below was produced on the fixtures in `tests/images/` on an **Apple M2
Pro (10 cores, macOS 27, rustc 1.95, release build)** while writing this README.
Nothing is copied from a datasheet.

| Conversion | In | Out | Time |
|---|---|---|---|
| JPEG → JPEG XL, repack (bit-exact) | 8.04 MB | 6.55 MB | 0.33 s |
| JPEG → AVIF q60 speed 6 | 8.04 MB | 2.58 MB | 1.28 s |
| JPEG → WebP q80 method 6 | 8.04 MB | 3.26 MB | 3.44 s |
| JPEG → JPEG XL distance 1, effort 7 | 8.04 MB | 5.53 MB | 3.11 s |
| 16-bit PNG → AVIF 10-bit 4:4:4 q75 | 104.05 MB | 4.92 MB | 2.28 s |
| 16-bit PNG → HEIC 10-bit 4:4:4 q90 (x265; the sink has since been removed) | 104.05 MB | 16.93 MB | 8.49 s |
| 16-bit PNG → JPEG XL lossless, effort 7 | 104.05 MB | 65.80 MB | 9.84 s |
| CR2 → DNG (lossless JPEG, PIXL's writer) | 35.67 MB | 28.27 MB | 0.31 s¹ |
| CR2 → develop → JPEG q92 | 35.67 MB | 5.40 MB | 0.83 s |
| CR2 → embedded preview → JPEG q92 | 35.67 MB | 5.79 MB | 0.42 s |

¹ Measured on an i7-14700F, 8 threads, when PIXL's own DNG writer replaced
rawler's (Pass 6b); rawler's made 30.77 MB in 0.51 s on the machine above.

## AVIF, measured

AVIF is the one HEIF-family format PIXL writes, so it is the one measured
properly: 800 encodes of five inputs, each scored against its source with
two metrics (SSIMULACRA2 and Butteraugli, libjxl's reference tools). An
**i7-14700F, the encoder on 8 threads**, libheif 1.21.2 with aom 3.13.3. The
rows are in [`docs/avif/`](../avif/README.md); `ci/avif-measure.py` makes
them.

**`tune` moves the quality scale.** `quality` is not comparable between
tunings: on the 24 MP photograph, 4:2:0, speed 6 (size, SSIMULACRA2):

| `quality` | `Psnr` | `Ssim` | `Iq` |
|---|---|---|---|
| 50 | 1.71 MB, 57.5 | 1.61 MB, 57.5 | 2.26 MB, 70.5 |
| 70 | 3.84 MB, 77.2 | 3.76 MB, 77.3 | 4.30 MB, 82.0 |
| 80 | 4.97 MB, 82.7 | 4.96 MB, 82.8 | 5.49 MB, 86.2 |
| 90 | 6.65 MB, 88.1 | 6.64 MB, 88.2 | 7.01 MB, 88.9 |

At the same *score*, `Iq` (aom's still-image tuning) is the smallest: 7–13%
under `Ssim` on the photograph, 9–12% on its 16-bit version, 4–15% on the
HDR fixtures. aom tuned `Iq` against SSIMULACRA2 itself, so that metric
favours it by construction; Butteraugli, which it was not tuned against,
agrees in direction and by less — 3–7% smaller at the same 3-norm on the
photograph, 3% on its 16-bit version (and 2% *larger* at its lowest
quality), and no better than `Ssim` on a screen capture.

**Against x265 HEIC** (what PIXL wrote before; libheif's own `slow` preset),
at the same SSIMULACRA2, 4:2:0:

| Input, score | AVIF `Iq`, speed 6 | x265 HEIC | |
|---|---|---|---|
| 24 MP photograph, 70 | 2.22 MB | 2.33 MB | 4% smaller |
| 24 MP photograph, 80 | 3.79 MB | 4.04 MB | 6% smaller |
| 24 MP photograph, 85 | 5.14 MB | 5.50 MB | 6% smaller |
| The same from 16 bits at 10, 85 | 5.16 MB | 5.76 MB | 10% smaller |
| 4 MP screen capture, 85 | 0.18 MB | 0.22 MB | 20% smaller |
| PQ fixture, 80 | 41 kB | 49 kB | 17% smaller |
| HLG fixture, 80 | 37 kB | 45 kB | 19% smaller |

Butteraugli tells it differently. At the same 3-norm the photograph's
AVIF is 7% larger than the HEIC at low quality (2.40 against 2.25 MB),
2–4% larger in the middle and 1% smaller at high quality; the screen
capture's is 10–20% smaller. So: about the size of HEVC on photographs,
smaller on graphics.

The photograph takes 1.3–2.3 s (speed 6) against x265's 2.0–4.0 s, in about
640 MB against 820 MB.
x265's quality scale reaches further up: its q80 and above score 90–92 at
10–16 MB, where AVIF's q95 stops at 89.7 (4:2:0) or 90.7 (4:4:4) in
8–9 MB.

**`speed` buys little below 6.** The photograph at quality 70, `Iq`:

| `speed` | Size | Encode | SSIMULACRA2 |
|---|---|---|---|
| 0 | 4.15 MB | 71.5 s | 82.5 |
| 3 | 4.16 MB | 18.6 s | 82.3 |
| 4 | 4.25 MB | 8.8 s | 82.3 |
| 6 | 4.30 MB | 1.9 s | 82.0 |
| 8 | 4.35 MB | 0.94 s | 81.2 |
| 9 | 4.50 MB | 0.45 s | 81.3 |

At the same score, speed 9 is 9–10% larger than speed 6, and speed 0 is 3–8%
smaller for 25–40 times the time. Peak memory is 625–730 MB at any speed
(the 24 MP frame included).

**`threads`.** From 2 threads up the file is byte-identical whatever the
count. At 1 thread aom searches differently (libheif leaves its row
multithreading off): another file, 0.2% smaller, of the same quality.

**A grid for huge frames.** `AvifTiling::Grid { tile }` encodes tile by
tile, so the peak is one tile's, not the frame's. The 102 MP GFX100S frame
(11648 × 8735, 4:4:4, quality 80, `Iq`, speed 6):

| Layout | Size | Encode | Peak memory |
|---|---|---|---|
| one coded image | 12.39 MB | 4.7 s | 3.86 GB |
| tiles of 4096 (9) | 12.69 MB | 6.5 s | 1.20 GB |
| tiles of 2048 (30) | 12.62 MB | 7.0 s | 0.78 GB |
| tiles of 1024 (108) | 12.60 MB | 8.2 s | 0.73 GB |

The picture is the same (on the 24 MP photograph a grid scores within 0.1
of the single image at every tile size) and up to 2.5% larger. Tiles cost the
*reader*, though: libheif 1.21 keeps a decoder per tile, each with a thread
per core, so 96 small tiles on a 28-core machine are 2 688 threads — past a
container's default limit, where that reader fails (PIXL reports it;
libheif's own default hands back the missing tiles green). libavif and
libheif 1.23 read the same file whole. Use tiles of 2048 or more. One coded
image is refused past 16384 × 16384 pixels or 32768 on a side, which is
where libavif — and so Chrome — stops reading by default.

**What a host might offer** (the engine has no presets; these are the
measured points on the photograph, `Iq`, 4:2:0, speed 6):

| | `quality` | Size (from an 8.04 MB JPEG) | SSIMULACRA2 | Encode |
|---|---|---|---|---|
| Small | 50 | 2.26 MB | 70.5 | 1.3–2.2 s |
| Balanced | 70 | 4.30 MB | 82.0 | 1.7–1.9 s |
| High | 80 | 5.49 MB | 86.2 | 1.8–2.1 s |
| Maximum | 90 | 7.01 MB | 88.9 | 2.0–2.3 s |

Speed 9 for a quick or batch export (a quarter of the time, 9–10% larger at
the same score); 4:4:4 for screen captures and graphics (+1 point for 2–3%
more bytes on a photograph, +45% memory); past quality 90 the bytes grow and
the score barely does.

A live preview of the kind an editor renders on every slider move — a
2048×1365 16-bit TIFF of the CR2, white balance + exposure in linear light,
tone/vibrance/contrast in sRGB, converted to sRGB, 8-bit JPEG — on a 28-core
x86-64 Fedora box, whole `convert` call, median of 7:

| threads | 1 | 4 | 16 | 28 |
|---|---|---|---|---|
| 0.11 (single-threaded Little CMS) | 1321 ms | 1315 ms | — | — |
| now | 478 ms | 185 ms | 83 ms | 75 ms |

The output is byte-identical at every thread count, and to the previous
engine: the analytic colour moves reproduce Little CMS's float pipeline bit for
bit (a test compares every 8-bit triple and a dense float sample).

All source images are 6000×4000 except the CR2, whose mosaic is 6288×4056.

**221 tests pass** — 149 unit, 37 conversion scenarios, 21 grading, 9
`suggest_encode`, 4 `analyze`, 1 doctest — in about 34 s on the same machine.
The suite runs real requests against real files and re-reads every output with
the engine's own decoders: **a missing fixture fails the test, it never skips.**
Among the things it asserts: a 42-cell matrix of every input format
against every sink; EXIF/ICC/XMP/IPTC compared byte-for-byte; a JPEG repacked to
JXL and reconstructed byte-identically; P3→sRGB asserted to move the pixels *and*
retag the file; a RAW developed and checked to be real colour with the camera's
EXIF attached; PQ and HLG tone-mapped back to the SDR image they were generated
from; a 16-bit source graded to 8 bits proven to round exactly once against an
`f64` reference; and the upscaling model beating Lanczos3 on SSIM against a
ground truth.
