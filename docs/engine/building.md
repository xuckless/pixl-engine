# Building and testing

The index is [CLAUDE.md](../../CLAUDE.md). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Building and testing

Needs Rust 1.101, `cmake`, `nasm` on x86-64 and a C++ compiler. libjxl 0.11 or
later comes from the system (`brew install jpeg-xl`, `dnf install libjxl-devel`), or
from source with `--features vendored-jxl`. Every other C library is vendored.
`--features libheif` also reads HEIC and AVIF and writes AVIF, and needs the system's
libheif 1.21 or later; the HEIC and AVIF tests need it.

### Features

| Feature | Default | What it builds | C or C++ it needs |
|---|---|---|---|
| `jpeg` | yes | JPEG, and JPEG reconstruction | libjpeg-turbo (vendored) |
| `webp` | yes | WebP | libwebp (vendored) |
| `jxl` | yes | JPEG XL | the system's libjxl |
| `vendored-jxl` | no | JPEG XL, linked statically; implies `jxl` | libjxl (from source) |
| `raw` | yes | camera RAW | LibRaw (vendored) |
| `libheif` | no | read HEIC and AVIF, write AVIF | the system's libheif |
| `enhance` | no | ONNX Runtime models | none to build; the runtime is loaded |
| `gpu` | no | the GPU executor | none; Metal or the Vulkan loader |
| `schema` | no | the JSON Schema of the types | none |

PNG, TIFF, PSD, GIF, DNG, PDF, SVG and Little CMS are always built. Every type
and enum variant is the same in every build. Using a format whose feature is off
is refused: a decode as `Unsupported`, an encode as `EncoderUnavailable`, each
naming the feature. A DNG needs no `raw`, only the codecs its tiles use. Without
`raw` a TIFF-structured file that is not plainly an ordinary image is refused by
`probe`, since nothing can tell it from a camera's RAW.

The sets, one for each platform, are lists of these features and nothing else:

| Set | Features |
|---|---|
| `linux`, `windows`, `macos`, `ios`, `android` | `jpeg`, `webp`, `vendored-jxl`, `raw`, `enhance`, `gpu` |
| `web` | none: what can go to wasm32, no C but Little CMS. `gpu` comes with WebGPU, later |

Build one with `--no-default-features --features linux`. `bash ci/sets.sh` runs
`cargo check` on each, as CI does. `web` is checked on the host's own target only:
a wasm32 build is not proven.

No build runs bindgen: `src/jxl_sys.rs` is committed, and `ci/jxl-bindgen.sh`
regenerates it when libjxl moves. `sh tests/raws/fetch.sh` fetches the real RAW and
DNG files the RAW tests read (CC0, SHA-pinned, about 360 MB, git-ignored);
`sh tests/colour/fetch.sh` the spectral data of `tests/colour_accuracy.rs`.
`cargo deny check licenses advisories` holds every crate to `deny.toml`.

**Keep `.cargo/config.toml`**. It sets `CFLAGS_aarch64_apple_darwin
= -ffp-contract=off`, so clang never fuses Little CMS's multiply-adds on Apple
Silicon. Without it the macOS arm64 build leaves the analytic path (item 21:
`the_analytic_path_is_what_little_cms_computes` failed on Adobe RGB's 8-bit
ingest). x86-64 never contracted. The cc crate has no per-crate setting, so
the flag reaches every C file compiled for that target; C++ is untouched.

```sh
cargo build                      # engine
cargo build --features enhance   # + the generative upscaler (ort, load-dynamic)
cargo run --example schema --features schema -- bindings/c/engine.schema.json   # the types' JSON Schema; tests/schema.rs holds the file to them
cargo test --profile ci --lib                  # the unit tests, as CI runs them
cargo test --profile ci --features libheif     # every suite
sh tests/models/fetch.sh         # once: ONNX Runtime 1.28.2 + the real models, SHA-pinned (`gh` for PIXL's own exports)
cargo test --profile ci --features enhance   # + tests/ai.rs, tests/ai_exported.rs
cargo clippy --all-targets --features enhance
cargo test --profile ci --features gpu --test gpu   # the GPU parity suite
```

`tests/conversions.rs` runs real requests against `tests/images/` and re-reads
every output with the engine's own decoders. **A missing fixture fails the test** —
it never skips, and that includes the model assets. Highlights: a 36-cell matrix
covering every input format against every sink; EXIF/ICC/XMP/IPTC compared
byte-for-byte (EXIF through TIFF compared tag-for-tag, since it is rewritten);
a JPEG repacked to JXL and reconstructed byte-identically; P3→sRGB asserted to
actually move the pixels *and* retag the file; a RAW developed and checked to be
real colour with the camera's EXIF attached; PQ and HLG tone mapped back to the
SDR image they were made from; the model beating Lanczos3 on SSIM against a
ground truth, a target that is not ×2 needing the named kernel, and an
unavailable execution provider being an error rather than a CPU run.

To look at output by hand:

```sh
cargo run --release --example pixl -- probe tests/images/jpeg_test.jpeg
cargo run --release --example pixl -- convert in.CR2 out.jpg --input raw --encode jpeg --raw develop --depth 8
cargo run --release --example pixl -- convert in.jpg out.png --input jpeg --encode png --color srgb
cargo run --release --example pixl -- convert in.png out.avif --input png --encode avif --quality 70 --channels 3
cargo run --release --example pixl -- convert pq.heic out.jpg --input heif --encode jpeg --depth 8 \
    --tonemap bt2390 --source-peak 1000 --target-peak 203 --gamut compress
cargo run --release --example pixl -- convert in.jpg out.jpg --input jpeg --encode jpeg --color srgb \
    --temperature 7500 --exposure 0.15 --highlights -0.5 --shadows 0.35 --contrast 1.15 \
    --vibrance 0.35 --lut film.cube --lut-amount 0.8 --dither 7          # a consumer look
cargo run --release --example pixl -- convert in.jpg out.jpg --input jpeg \
    --encode jpeg --grade look.json                                     # the same as a preset
cargo run --release --example pixl -- suggest in.jpg                    # the Encode that matches the source
cargo run --release --features enhance --example pixl -- convert in.png out.png --input png --encode png \
    --scale 4 --resampler ai --ai-model tests/models/span_x4_ch48.onnx \
    --ai-runtime tests/models/onnxruntime/lib/libonnxruntime.dylib --ai-provider coreml --ai-tile 512
```

### In a container

`ci/linux-dev.Containerfile` is a complete Linux build environment. Cap a
container's memory: an uncapped build or test run can freeze the machine.

```sh
podman build -t pixl-dev -f ci/linux-dev.Containerfile ci
podman run --rm --memory=10g --memory-swap=10g --cpus=8 -e CARGO_BUILD_JOBS=8 \
  -v "$PWD":/work:Z -v pixl-cargo:/usr/local/cargo/registry -w /work pixl-dev \
  cargo test --profile ci
```

GPU tests skip in a container with no GPU; `PIXL_GPU_SOFTWARE=1` accepts software
Vulkan. To run them on a real GPU, run
`cargo test --profile ci --features gpu --test gpu` on a machine that has one,
with `PIXL_GPU_REQUIRED=1` so that a missing GPU fails instead of skipping.
`--profile ci` turns validation off; `PIXL_GPU_VALIDATE=1` turns it on.

### What CI runs

- `ci.yml`, one Linux check on a pull request: format, licences and known flaws,
  clippy, each platform's set of features, the unit tests, and two C programs
  against the C library.
- `binaries.yml`, by hand: the C library for every platform ([shipping.md](shipping.md)).
- `wiki.yml`, on a push that changes a doc: the wiki.

Everything else is run by hand before a release that changes what it covers: the
full suite, a real GPU on Vulkan and Metal, real models, the fuzzers. All runners
are hosted by GitHub.

### Profiling

`examples/sessions.rs` times TODO.md M5's five sessions (RAW slider, brush,
4K comp, 4K timeline, 32 live voices), the time-critical ones (2D and 3D games,
live vector and photo editing, two decks, a mix), video (a scrub, playback
under a grade, one track, a source that decodes a JPEG a frame), pages (a
PDF, SVG and PSD opened, a page panned and zoomed, text scrolled) and a
catalogue of single effects and codecs, judging sustained rate and response time apart:
`cargo run --release --features gpu --example sessions -- [session…]
[--device cpu|gpu|both] [--json path]`. Its header states what a frame holds
and what each column is. Run a session alone for its own peak memory.

For anyone timing or profiling the engine on Linux:
- **Pin inside the container.** `taskset -c 0-7 podman run …` does not pin
  it (the container starts through conmon and systemd and doesn't inherit the
  client's affinity), and rootless `--cpuset-cpus` fails (the `cpuset`
  controller isn't delegated). Run `taskset -c 0-7` *inside* the container
  and check `Cpus_allowed_list: 0-7`.
- **On an i7-14700F, 0–7 is four P-cores with two hyperthreads each**, not
  eight cores: t8 and t6 share them. A figure measured there is a difference,
  not another machine's.
- **perf on the hybrid CPU records two events** (`cpu_core/cycles`,
  `cpu_atom/cycles`). `inferno-collapse-perf` keeps the first event it meets
  and silently drops the other, so rename both to one event before folding,
  and check the samples against the wall time.
- **perf needs `label=disable` plus a seccomp edit in rootless podman**, and
  that weakens the container's isolation. Without it, time with the engine's
  own clocks (`RenderReport`'s per-node `NodeReport::micros`) and medians of
  ABBA runs.

