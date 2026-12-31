# AVIF interoperability check (Pass 73)

Do other readers read what PIXL's AVIF sink writes, and read it as PIXL
means it? This directory makes a set of AVIFs covering what the sink can
write, reads each back with second readers, and stages the files for a check
on Apple's and the browsers' viewers. It is a dev tool. Nothing here is
compiled into PIXL or run by CI, because the readers are not in CI's images.

```sh
sh ci/avif-interop/run.sh target/interop          # the files 01–15
sh ci/avif-interop/run.sh target/interop large    # and 21–24, with nothing else running
sh ci/avif-interop/device-compare.sh target/interop [large]   # the device check read back
```

`run.sh` runs each stage in a container capped at 10 GB and pinned to
`CORES` (default `0-7`). It builds `localhost/pixl-dev-interop` (the
`Containerfile`: `pixl-dev-readers` plus exiftool and libavif's headers)
when it is missing. Inputs:
- the repository's fixtures;
- `tests/heic/IMG_1361.heic` (the private iPhone corpus, `tests/heic/README.md`);
- for `large`, `target/avif-measure/gfx.ref.png` (made by `avif-measure.py`).

| File | What it is |
|---|---|
| `make.sh` | Writes the files with PIXL's CLI. |
| `chart.py`, `alpha.py` | The P3 chart described by `cICP` alone, and the RGBA test picture. |
| `readers.sh` | libavif 1.3.0 and libheif 1.23.5 open and decode every file at their default limits. EXIF, XMP and ICC come out through libavif's API (`avifmeta.c`) and through exiftool, against the source's blocks. libavif tone maps the gain-map files to 2 stops. |
| `compare.sh` | PIXL's decode against both readers', sample by sample (`rawcmp.rs`, built with `rustc`). |
| `device/` | `README.txt` (the steps and reply table), `index.html` (each file beside its reference, for Safari and Chrome) and `pixl-avif-check.swift` (ImageIO's and Core Image's reading on a Mac). |
| `device-compare.sh` | After the device check, with the Mac's `results/` unzipped into the out dir: `device-render.sh` puts Apple's renders and PIXL's reading of the same files side by side as raw floats, at the size of Apple's, and `device-compare.py` prints how far apart they are. `large` adds 21 and 22 against a 4:4:4 single image of the same frame (`ycc.rs`), (a heavy job). |

## The files

| File | Written |
|---|---|
| 01 | the road JPEG converted to sRGB; 8-bit 4:2:0, BT.601 |
| 02 | the road JPEG under Preserve: Display P3 by its ICC profile |
| 03 | the P3 chart, described by `nclx` alone; 10-bit 4:4:4 |
| 04 | sRGB, 10-bit 4:4:4, BT.709 |
| 05 | lossless, identity matrix (`sfsfs.png`) |
| 06 | 01 as a grid of 2048-pixel tiles |
| 07 | RGBA: alpha 0 to 255 and a transparent disc |
| 11, 12, 13 | the iPhone's HDR rendition as PQ 10-bit 4:2:0, PQ 12-bit 4:4:4 and HLG 10-bit (BT.2020, a roll-off at 1000 cd/m²) |
| 14, 15 | a Display P3 SDR base with an ISO 21496-1 `tmap` map to a PQ master; one channel at half size, three channels at full size |
| 21, 22 | the 102 MP GFX100S frame as one image (4:2:0) and as a 4:4:4 grid of 2048 |
| 23, 24 | 16384 × 16384 and 32768 × 2048: libavif's default limits exactly |

## What the readers found (2026-10-03)

Measured on the files above, with the writer as of Pass 73:

- **Every file opens and decodes** in libavif and libheif at their default
  limits, 23 and 24 included.
- **libheif's decode is PIXL's**: equal sample for sample at 8 bits. At 10
  and 12 bits the two widen to 16 bits differently, by less than one
  10-bit code.
- **libavif's decode is PIXL's except where chroma is upsampled.** The 4:4:4
  files are within one code, and 05 (lossless) is exact. In the 4:2:0 files
  the channel means are 0.15 to 1.6 codes apart at the file's depth. The
  largest differences, 16 to 111 codes, sit on sharp colour edges. They
  come from libavif's chroma upsampling filter, and fewer than 0.3% of
  samples are more than 16 ten-bit codes apart.
- **Metadata.** EXIF, XMP and a preserved ICC profile are the source's, byte
  for byte, through libavif's API and through exiftool. `nclx` and `clli`
  read back as written. IPTC is libheif's proposed `iptc` item, which
  neither libavif nor exiftool reads.
- **Gain maps.** libavif reads the `tmap` item's numbers as written.
  Tone mapped to 2 stops, it agrees with PIXL's rendition: MaxCLL 795
  against 797 cd/m² (one channel) and 822 against 821 (three channels),
  with means 1 to 2.5 ten-bit PQ codes apart. That is the same spread PIXL
  shows against libultrahdr, from how each places the map's samples.

Two writer bugs were found this way and fixed, each with a test:
- libavif refused the gain-map files. The ISO 21496-1 block used one common
  denominator, which libavif reads as a reserved bit. It is now written per
  value (`src/gainmap/iso.rs`).
- The EXIF item had four zero bytes before the TIFF block (offset 4),
  because libheif's own wrapping was applied over PIXL's. It now starts at
  offset 0, and libavif hands its callers the TIFF block itself
  (`src/encode/heif.rs`; `tests/avif.rs`,
  `the_metadata_items_hold_the_source_blocks_verbatim`).

## What the devices showed (2026-10-03)

The device check: a MacBook Pro (M2 Pro) on macOS 27, the Preview column
filled in, and Safari, Chrome and an iPhone "the same as Preview" (the
screen, the iPhone and its iOS were not named). The Mac script's results
are read back by `device-compare.sh`; the figures below are its output.

- **Every file opens** in Preview, ImageIO and Core Image, none with a
  failure, at the size written: 23 at 16384², 24 at 32768 wide, 21 and 22 at
  102 MP. Apple's limits are not lower than libavif's, so
  `AVIF_SINGLE_MAX_PIXELS` and `AVIF_SINGLE_MAX_SIDE` stay (the decision of
  2026-10-03 lowered them only if Preview showed less).
- **Colour.** ImageIO reads each file's description as written: sRGB and
  Display P3 by ICC, Display P3 by `nclx` alone (03), sRGB through the
  identity matrix (05), BT.2100 PQ and HLG (11–13). Core Image's SDR
  renders are PIXL's decodes: each channel's mean within 0.3 of an 8-bit P3
  code on 01–06 (03: 0.03; 05: 0.26), and 07's mean alpha 0.4449 against
  0.4458. Per pixel the 512-pixel renders differ by the two resamplers.
- **HDR.** Preview shows 11, 12 and 13 in HDR. Core Image takes
  their headroom from the `clli` box (3.80, MaxCLL over 203 cd/m²) and renders
  them as PIXL reads them: 0.017 stops apart on average for PQ and 0.055 for
  HLG, 0.001 to 0.002 in u'v'.
- **Gain maps.** ImageIO finds the ISO map in 14 and 15 (headroom 4, the
  map's 2 stops), and Core Image applies both as PIXL does: 0.017 stops and
  0.0012 in u'v' apart on average. By eye, 14 looked faded beside 15 and the
  HEIC, and was marked SDR; 15 could not be told apart. The fade is the
  one-channel map, not a reader: it restores luminance and nothing else, so
  its HDR keeps the base's colour. Colourfulness, the mean u'v' distance
  from white (frame, sky):

  | Rendition | Frame | Sky | u'v' from the master |
  |---|---|---|---|
  | the master (the HEIC applied at 3 stops) | 0.0329 | 0.0658 | 0 |
  | the iPhone's own base | 0.0329 | 0.0660 | 0.0016 |
  | PIXL's base (the CLI's per-channel BT.2390, gamut compressed) | 0.0257 | 0.0411 | 0.0093 |
  | 14, one channel | 0.0258 | 0.0410 | 0.0088 |
  | 15, three channels | 0.0330 | 0.0661 | 0.0015 |

  (PIXL's readings; Apple's are within 0.0003.) The iPhone's base keeps the
  master's colour and moves only its brightness, which is what lets one
  channel restore it. Beside a per-channel rendition, write three channels.
- **21 and 22.** There is visibly less detail at the branch ends in 21. 21 is
  4:2:0 and 22 a 4:4:4 grid (the frame's odd height allows no 4:2:0 grid),
  and that is the whole difference. Against the reference, in BT.601 codes,
  over all pixels and at fine detail (a luma gradient above 24 codes, 5.8%
  of the frame), with the share of the reference's gradient each keeps:

  | File | Size | Y | Cb | Y, detail | Cb, detail | Luma kept | Chroma kept |
  |---|---|---|---|---|---|---|---|
  | 21, one image, 4:2:0 | 11.88 MB | 1.000 | 1.230 | 2.247 | 3.943 | 0.916 | 0.336 |
  | one image, 4:4:4 | 12.00 MB | 1.000 | 1.136 | 2.249 | 3.176 | 0.916 | 0.453 |
  | 22, grid of 2048, 4:4:4 | 12.23 MB | 0.994 | 1.136 | 2.200 | 3.177 | 0.918 | 0.454 |

  The grid costs nothing, as on the 24 MP photograph (`docs/avif`).
- **03 and 07.** The visible banding is in the 8-bit references (03's
  JPEG, 07's PNG); the AVIFs are smoother.
- **Metadata.** ImageIO reads the EXIF (`{Exif}`, `{TIFF}` and the iPhone's
  `{MakerApple}`) and the XMP. It does not read the `iptc` item: its
  `{IPTC}` for 01 holds only `StarRating`, from the XMP's `xmp:Rating`, and
  none of the item's four dates.
