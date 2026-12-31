# AVIF, measured

The rows behind the tables in CLAUDE.md and the README. Every CSV here is
written by `ci/avif-measure.py` (its header says how), on one machine:
i7-14700F, the encodes pinned to eight performance cores, one at a time,
with nothing else running.

| File | What |
|---|---|
| `avif-quality.csv` | AVIF (libheif 1.21.2, aom 3.13.3) at speed 6, 8 encoder threads: quality 30–95 in steps of 5 × `psnr`, `ssim`, `iq` × 4:2:0 and 4:4:4 × five inputs (420 rows). The curves the tunings and HEIC are compared on. |
| `avif-speed.csv` | Quality 50, 60, 70, 80, 90, 95 × speed 0–9, 4:2:0, `iq`, five inputs; and the same grid with `ssim` on the 24 MP photograph (360 rows). |
| `avif-tiling.csv` | The 24 MP photograph, 4:2:0, `iq`, speed 6, quality 50/70/90: one coded image against grids of 512, 1024, 2048 and 4096-pixel tiles (the `tile` column; empty is one image). Made with per-tile encoders. |
| `heic-x265.csv` | x265 through libheif 1.21.2 (x265 4.1, libheif's own preset and tuning: `slow`, `ssim`), measured at `cd420c0`, with an x265 HEIC sink PIXL does not have. Quality 30–95 in steps of 5, 4:2:0 and 4:4:4, five inputs. The curve AVIF is compared with at equal quality. Its Butteraugli columns were added afterwards (`--stage rescore` with the archived `cd420c0` CLI: the same bytes, scored). |

Columns: `bytes` is the file; `encode_ms` the engine's `encode` stage;
`peak_rss_mb` the whole conversion's peak resident memory (the reference
PNG's decode included); `ssimulacra2` (higher is better, 100 identical),
`butteraugli` (the largest distance) and `butteraugli_3norm` (lower is
better, 0 identical) are libjxl 0.11.2's `ssimulacra2` and
`butteraugli_main` on PIXL's decode of the file against the reference PNG
the encoder was given. Two metrics, because aom tuned `iq` against
SSIMULACRA2 itself.

How they were run: the AVIF encodes with the CLI (single images) and its per-tile-encoder build (grids), pinned to
CPUs 0, 2, …, 14; scoring afterwards, one scorer at a time, in a container
capped at 10 GB (`--memory=10g --memory-swap=10g`: Butteraugli takes
5.5 GB at 24 MP). The three `tile = 512` rows were scored with
`--pids-limit=-1`: libheif 1.21 reads a 96-tile grid with 2 688 threads on
this machine, more than a container allows by default.

Not in a CSV (`target/avif-measure/gfx.sh`, the same pinning, quality 80,
`iq`, 8 threads, from an 8-bit PNG of the developed frame): the 102 MP
GFX100S frame, 11648 × 8735.

| Layout | Speed 6: size, encode, peak memory | Speed 9: size, encode, peak memory |
|---|---|---|
| one image, 4:4:4 | 12.39 MB, 4.72 s, 3858 MB | 12.73 MB, 1.44 s, 3838 MB |
| one image, 4:2:0 | 12.28 MB, 3.93 s, 2659 MB | 12.59 MB, 1.09 s, 2640 MB |
| tiles of 4096, 4:4:4 (9) | 12.69 MB, 6.46 s, 1196 MB | 13.17 MB, 2.22 s, 1202 MB |
| tiles of 2048, 4:4:4 (30) | 12.62 MB, 7.02 s, 775 MB | 12.98 MB, 2.13 s, 784 MB |
| tiles of 1024, 4:4:4 (108) | 12.60 MB, 8.19 s, 732 MB | 12.91 MB, 1.95 s, 698 MB |
| tiles of 512, 4:4:4 (414) | 12.79 MB, 14.11 s, 692 MB | 12.93 MB, 2.29 s, 678 MB |

(Its odd height rules out a 4:2:0 grid.)

The inputs: `road-jpeg-24mp-p3-8bit` (`jpeg_test.jpeg`, 6000×4000, encoded
at 8 bits), `road-png-24mp-p3-16bit` (`png_test.png`, the same scene from
16 bits, encoded at 10), `screen-png-4mp-srgb-8bit` (`sfsfs.png` without
its alpha, 3084×1344), `pq-1200x523-10bit` and `hlg-1200x523-10bit` (the
HDR fixtures, 10 bits, BT.2020 matrix). An HDR score is the tool's reading
of a 16-bit PNG carrying `cICP`: comparable between codecs on the same
input, not with an SDR score.
