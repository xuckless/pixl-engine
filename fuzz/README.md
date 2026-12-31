# Fuzzing every parser

Every parser that reads a host's untrusted bytes runs inside the host's
process. These targets feed them arbitrary bytes under AddressSanitizer, with
libFuzzer's coverage in the Rust *and* in the C and C++, which is compiled by
clang with the same instrumentation (`CC`/`CXX`, `CFLAGS`/`CXXFLAGS`; every
C build in the tree reads them: the `cmake` and `cc` crates, LibRaw's CMake).

| Target | What it reaches | Seeds |
|---|---|---|
| `raw_probe` | `probe`: LibRaw's container parse and what PIXL reads of it, or PIXL's DNG walker. No photosite decoded | `seeds/raw` |
| `raw_develop` | `convert` on a RAW: LibRaw's `unpack` or PIXL's DNG decode (every compression, the opcode lists) and every step after, in Develop, Scene or the embedded preview (by the input's length) | `seeds/raw` |
| `decode_jpeg` | libjpeg-turbo, the marker and metadata readers, the gain-map readers (ISO 21496-1, hdrgm XMP, MPF, Apple's MakerNote headroom) and the applied rendition, Little CMS on the file's profile | `seeds/jpeg` |
| `decode_png` | the `png` crate, `cICP`/`cLLI`/`eXIf`/`iCCP`/`iTXt` | `seeds/png` |
| `decode_heif` | libheif with libde265 and aom, PIXL's subsampled-colour conversion, the box walk for `tmap`, Apple's auxiliary map | `seeds/heif` |
| `decode_jxl` | libjxl through PIXL's wrapper, its boxes and colour | `seeds/jxl` |
| `decode_webp` | libwebp | `seeds/webp` |
| `decode_tiff` | the `tiff` crate, PIXL's EXIF directory reader | `seeds/tiff` |
| `exif` | the EXIF reader and metadata writer: the input is wrapped as a JPEG APP1 `Exif\0\0` segment and run through `probe` and `convert` with metadata preserved | `seeds/exif` |
| `icc` | Little CMS on any ICC profile: as a TIFF's source profile (into sRGB) and as a conversion's destination | `seeds/icc` |
| `cube` | the `.cube` parser, and a table it accepts applied to a small RGB frame under every out-of-domain rule | `seeds/cube` |
| `embedding` | `PromptEmbedding::from_bytes`; what it accepts must write back byte for byte | `seeds/embedding` |
| `jpeg_reconstruct` | `JpegReconstruct`: PIXL's marker walk over the whole stream, libjpeg-turbo's coefficient callback, a few solver iterations | `seeds/jpeg_reconstruct` |
| `grade` | a grade from any JSON (the engine's own `Grade`) on a small float frame of awkward values (−0, subnormals, 1e4 …), through the SDR float pass or the master: the output is every sample a number, or a refusal (Pass 98) | `seeds/grade`, made from the committed `grade-seeds/` |
| `psd` | `graph_from_psd`: the PSD/PSB layered records and the lowering to a graph | `seeds/psd` |
| `gif` | `graph_from_gif`: LZW decoding, disposal and the sequence lowering | `seeds/gif` |
| `tiff_layers` | `graph_from_tiff`: the multipage TIFF reader and page lowering | `seeds/tiff` |
| `svg` | `import_svg`: malformed XML, the SVG parser and its graph lowering | `seeds/svg` |
| `lottie` | `graph_from_lottie`: keys, shapes, compositions, embedded pictures | `seeds/lottie` |
| `web_font` | `FontData::parse` in every format: WOFF 1.0 and 2.0 with their transformed tables, ttf-parser on the result | `seeds/web_font`, empty: put fonts there by hand, none is committed |
| `pdf` | `graph_from_pdf`: the pure-Rust PDF/AI reader, content streams and lowering | `seeds/pdf` |
| `jbig2` | the JBIG2 decoder alone: page size, shared globals, segments | `seeds/jbig2` |
| `jpx` | the JPEG 2000 decoder alone: a JP2 file or a codestream | `seeds/jpx` |
| `type1` | a Type 1 program and each glyph's outline | `seeds/type1` (none) |
| `cmap` | an embedded CMap and the codes it splits a string into | `seeds/cmap` (none) |
| `flac` | `pixl_audio::flac::decode`: metadata, every block, a seek; a part must equal the whole cut | `seeds/flac` |
| `expr` | the graph expression evaluator: tokenizer, parser and evaluation | `seeds/expr` |
| `dcp` | `read_camera_profile`: the `.dcp` TIFF/IFD reader and its tables | `seeds/dcp` |
| `project_json` | the serde readers of a host's project JSON: `Graph`, `Document`, `Comp`, `Timeline`, `Grade` | `seeds/project_json` |
| `gltf` | `graph_from_gltf`: the JSON and GLB containers, accessors, skins, an animation, embedded pictures | `seeds/gltf` |
| `eps` | `graph_from_eps`: the DOS EPS header with its TIFF preview, the `%%BeginPreview` bitmap | `seeds/eps` |

The small inputs for `psd`, `gif`, `tiff_layers`, `svg`, `lottie`, `pdf`,
`flac`, `expr`, `dcp`, `project_json`, `gltf` and `eps` are committed under `parser-seeds/` (the layered
TIFFs are copied into `seeds/tiff`, so `decode_tiff` reads them too);
`seeds.sh` copies them before the CLI-made seeds.

The `decode_*` targets share `src/lib.rs`: `probe`, then a `convert` into a
PNG in memory with every metadata block carried, once as stored, once with a
gain map applied when the file has one, else once into sRGB. Every request
is capped at 4 MP and 4096 a side (`limits`, Pass 58), so a forged header is
refused from the header instead of asking for gigabytes.

Native code linked statically, so one binary holds it all:
- LibRaw and the shim (`static-libraw`); shipped builds load pixl_libraw as a
  shared library. For the static archive CMake's compiler check archives
  instead of linking a test program, since the sanitizer runtime comes with
  rustc's final link.
- libjxl from source (`vendored-jxl`), as shipped, with its own fuzzer
  targets off (`ci/fuzz-toolchain.cmake`: libjxl turns them on for any
  compiler that takes `-fsanitize=fuzzer-no-link`).
- libheif from libheif-sys's vendored 1.21.2 (`embedded-libheif`, the
  engine's libheif-sys 5.2.0 pinned in `fuzz/Cargo.lock`), against
  libde265 1.1.1 and aom 3.15.0, which the fuzz image builds from their
  release archives, instrumented (`ci/fuzz.Containerfile`). Fedora keeps
  clang's sanitizer runtimes under its own triple; the image links the
  generic triple's directory to it.

## When it runs

`targets` lists every target with its seeds and longest input; `run.sh`
(`run <seconds> [target…]`, `cmin [target…]`) runs them in the environment
it is called in. A new target is its source in `fuzz_targets/`, its `[[bin]]`
above and one line in `targets`; CI and the release run pick it up.

- **CI** (`fuzz` job, Pass 92a): every target, two minutes each, on every
  pull request and push to `main`, on the dev image's packages plus clang.
  The seeds are made there (`seeds.sh` with the `pixl` example); the corpus
  is carried in the Actions cache and minimised before it is saved. Only
  LibRaw and the shim are instrumented in C++ (`PIXL_LIBRAW_CXX`,
  `PIXL_LIBRAW_CXXFLAGS`, read by `libraw-src/build.rs`), because global
  `CXXFLAGS` reach libheif's and libjxl's CMake too; libheif is the image's
  own, uninstrumented (`FUZZ_CARGO_ARGS=--no-default-features` turns off
  `embedded-libheif`).
- **Before each release**: every target, about 30
  minutes each, overnight, on the development PC: `ci/fuzz-release.sh
  [seconds] [target…]`. It makes the seeds in the dev image (the `pixl`
  example converts the fixtures into small files of every format), builds
  the fuzz image when it is missing, and runs each target through `run.sh`
  in a container of its own, capped at 10 GB and eight CPUs, pinned to the
  P-cores,
  every C library instrumented. A crash stops it.

A crash's input lands in `artifacts/<target>/`; `cargo fuzz run --target
x86_64-unknown-linux-gnu <target> <file>` replays it. It becomes a fix and a
regression seed committed in `regressions/<target>/`, which every release
run reads with the seeds.

By hand, one target:

```sh
podman build --memory=10g --memory-swap=10g --cpu-period=100000 --cpu-quota=800000 \
  -t localhost/pixl-fuzz -f ci/fuzz.Containerfile ci
podman run --rm --memory=10g --memory-swap=10g --cpus=8 -e CARGO_BUILD_JOBS=8 \
  -e CMAKE_BUILD_PARALLEL_LEVEL=4 -v "$PWD":/work:Z \
  -v pixl-cargo:/usr/local/cargo/registry -w /work localhost/pixl-fuzz \
  bash fuzz/run.sh run 300 decode_heif
```

`run.sh` names the target triple: cargo-fuzz defaults `--target` to the
triple it was built for, and a prebuilt cargo-fuzz (`cargo binstall`, CI's
install-action) is a musl build, where a sanitizer cannot link.

Measured (2026-10-02, 8 cores): `raw_probe` 31 040 inputs in 2 minutes,
`raw_develop` 2 884 in 5 minutes, from 19 seeds; no crash, no sanitizer
report.
