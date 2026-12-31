# Building and testing

The index is [CLAUDE.md](../../CLAUDE.md). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Building and testing

Prerequisites: `cmake` (turbojpeg builds libjpeg-turbo from source), a C++
compiler (LibRaw and its shim are compiled from source), plus `brew install
libheif jpeg-xl` (or the distro equivalents). Little CMS, libwebp, LibRaw and
the TIFF codec are vendored — nothing extra to install. `sh tests/raws/fetch.sh`
fetches the real RAW and DNG files `tests/libraw.rs`, `tests/dng.rs` and `tests/raw_memory.rs` read (CC0, SHA-pinned, about 360 MB,
git-ignored). `sh tests/colour/fetch.sh` fetches the spectral data
`tests/colour_accuracy.rs` reads (rawtoaces-data, the CIE's tables, about
435 kB, SHA-pinned, git-ignored).
libjxl is found by pkg-config (0.11 or later; `build.rs`), or built from
source with `--features vendored-jxl` (jpegxl-src, libjxl 0.11.2: what every
release ships). No build runs bindgen: `src/jxl_sys.rs` is committed, and
`ci/jxl-bindgen.sh` regenerates it in the dev image when libjxl moves. CI's
licences job runs `cargo deny check licenses advisories` (`deny.toml`) over every feature of
every workspace member. serde and serde_json are always built: every
request, grade, graph and report type is JSON, and so is the camera database.

**Keep `.cargo/config.toml`** (Pass 92a). It sets `CFLAGS_aarch64_apple_darwin
= -ffp-contract=off`, so clang never fuses Little CMS's multiply-adds on Apple
Silicon. Without it the macOS arm64 build leaves the analytic path (item 21:
`the_analytic_path_is_what_little_cms_computes` failed on Adobe RGB's 8-bit
ingest). x86-64 never contracted. The cc crate has no per-crate setting, so
the flag reaches every C file compiled for that target; C++ is untouched.
CI's macOS job runs the unit tests there, on a GitHub-hosted runner.

```sh
cargo build                      # engine
cargo build --features enhance   # + the generative upscaler (ort, load-dynamic)
cargo run --example schema --features schema -- bindings/agent/manifest/engine.schema.json   # Pass 99: the types' JSON Schema for pixl-agent (schemars; in no shipped build); tests/schema.rs holds the file to the types
cargo test --release   # unit tests + the four scenario suites (~40 s)
cargo test --profile ci # the same, as CI builds it: incremental, no LTO, a fraction of the build time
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

Measured on the fixtures: CR2 35.6 MB → 28.3 MB DNG in 0.31 s (i7-14700F,
8 threads, the whole sensor, PIXL's writer since Pass 6b; rawler's made 30.8 MB
in 0.5 s on an M2 Pro) with the mosaic bit-identical through PIXL's reader and
LibRaw; JPEG 8.0 MB →
6.5 MB via repack, reconstructing the original byte-for-byte; 104 MB 16-bit PNG →
10.8 MB 10-bit 4:4:4 AVIF (`Iq` q90, 3.6 s; x265 HEIC made 16.9 MB at its q90); P3 → sRGB matching ImageMagick's own transform to
within ±1 of 255 (median 0); Real-ESRGAN x2 on a 480×210 source in 3.0 s on the
CPU (8 threads) and 1.1 s on CoreML after a 1.9 s model load.

### In a container

`ci/linux-dev.Containerfile` is a complete Linux build environment. Cap a
container's memory: an uncapped build or test run can freeze the machine.

```sh
podman build -t pixl-dev -f ci/linux-dev.Containerfile ci
podman run --rm --memory=10g --memory-swap=10g --cpus=8 -e CARGO_BUILD_JOBS=8 \
  -v "$PWD":/work:Z -v pixl-cargo:/usr/local/cargo/registry -w /work pixl-dev \
  cargo test --profile ci
```

GPU tests skip in a container with no GPU. CI runs them on software Vulkan
(`PIXL_GPU_REQUIRED=1 PIXL_GPU_SOFTWARE=1`). To run them on a real GPU, run
`cargo test --profile ci --features gpu --test gpu` on a machine that has one,
with `PIXL_GPU_REQUIRED=1` so that a missing GPU fails instead of skipping.
`--profile ci` turns validation off; `PIXL_GPU_VALIDATE=1` turns it on.

### What CI runs

- A pull request (`ci.yml`) runs only the jobs whose files changed: format and
  clippy, licences and notices, the Linux tests, GPU parity on software Vulkan,
  the Node binding and agent, and the unit tests on macOS and Windows.
- `full.yml` runs every suite with the models on Linux, macOS and Windows, and
  fuzzes each parser. It runs weekly, by hand, and before a release publishes.
- All runners are hosted by GitHub.

### Profiling (the flame-graph audit, 2026-10-08)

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

