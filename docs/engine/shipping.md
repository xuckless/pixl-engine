# Shipping (the Node binding)

The index is [CLAUDE.md](../../CLAUDE.md). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Shipping (the Node binding)

The engine is consumed by Electron apps through `bindings/node`, published as
compiled binaries (`@xuckless/pixl-engine` + one platform package per
target on GitHub Packages; installing them needs a token with `read:packages`).
Rules that follow from that:

- **The Cargo workspace** is the engine at the root plus `bindings/node`. The
  release profile (LTO, one codegen unit, stripped) is workspace-wide and keeps
  `panic = "unwind"` (`JpegReconstruct`'s libjpeg callback needs
  `catch_unwind`). Test builds use `[profile.ci]` (incremental, no LTO, level 2,
  unstripped: `cargo test --profile ci`, `npm run build:ci`); only release.yml
  builds what ships.
- **x86-64 builds need AVX2** (`.cargo/config.toml`, x86-64-v3): an Intel CPU
  from 2013, an AMD one from 2015. On an older one the addon stops with an
  illegal instruction, so a host states it in its system requirements. The
  Intel Mac addon under Rosetta 2 needs macOS 15; an Apple Silicon Mac loads the
  arm64 one.
- **Versions move together.** release-please bumps `Cargo.toml`, `Cargo.lock`,
  `bindings/node/Cargo.toml`, `bindings/node/package.json` and
  `package-lock.json` in one PR. `scripts/check-versions.mjs` (`npm run
  check-versions`) holds every version source equal (nine with
  `@xuckless/pixl-models`) — plus the tag with `--tag` — and `index.js` free of
  any version literal; it runs in CI's binding job, on Windows, and in
  release.yml before each build and before publishing.
  - **`fuzz/Cargo.lock` is not among them** (Pass 120). The fuzz targets are
    their own workspace with their own lock, and release-please doesn't
    touch it. After a release, run `cargo update -p pixl-engine
    --manifest-path fuzz/Cargo.toml` and commit the lock.
- **The addon states what it is.** `engineVersion()` (`pixl_engine::VERSION`)
  and `bindingVersion()` are compared with `package.json` when `lib.js` is
  required, which throws `PixlError { code: 'VersionMismatch' }` otherwise
  (`version-check.js`, hinting at a stale local `pixl-engine.<platform>.node` or
  `NAPI_RS_NATIVE_LIBRARY_PATH`); `PIXL_ALLOW_VERSION_MISMATCH=1` loads it
  anyway. napi's own check never looks at a local `.node`.
- **The addon names its build** (0.21.0, E69). `buildInfo()` gives `{
  engine, binding, commit, dirty, kind, features }`. `bindings/node/build.rs`
  resolves the commit by `bindings/node/build/commit.rs`: `PIXL_BUILD_COMMIT`
  from the environment when set (taken as it stands, `dirty: null`), else
  `git rev-parse HEAD` in a checkout git can read (`dirty` when `git status
  --porcelain --untracked-files=no` lists a tracked file, as the build script
  last saw it: cargo reruns it when HEAD, the branch ref, `packed-refs` or
  the index move, or when a file under the addon's sources changes —
  `bindings/node/src`, its `Cargo.toml`, the engine's `src`, `build.rs`,
  `Cargo.toml`, `Cargo.lock` and `libraw-src`; an unstaged edit elsewhere,
  docs or tests, leaves `dirty` as last seen, and so does an edit when no
  build reruns at all), else `'unknown'` with `dirty: null`. **It never fails a
  build** (the dev container mounts a worktree whose `.git` points outside
  it; `tests/build_commit.rs` holds the rules, a real `git` outside a
  checkout included). `kind` is `'release'` exactly when `PIXL_RELEASE=1`;
  release.yml's build job sets both (`git rev-parse HEAD` of the tag
  checked out) and its load step fails an addon whose `buildInfo()` is not
  that commit and `'release'`. Every other build is `'development'`.
  `features` lists `enhance`, `gpu`, `vendored` as compiled in. A version
  mismatch's message (`version-check.js`) names the commit too.
- **Publishing is idempotent.** Each package is skipped if `npm view` finds its
  version already published, so re-running a release that died halfway
  completes it (the main package goes last). **`@xuckless/pixl-agent`**
  (`bindings/agent`; `@xuckless/pixl-auto` in `bindings/auto` from 0.21.0, E54,
  until the 0.22.0 rename, decision 46) is published with the rest: dry-run
  beside the models, then its own idempotent step after the models and
  before the main package. Its version and its two peers (the engine and
  the models, at the same version) move with release-please's `extra-files`
  and are held equal by `check-versions`. The build job asserts the loaded
  addon, `package.json` and the tag agree.
- **`Sink::Bytes` output crosses as a `Buffer`** on `report.output`, never as
  JSON. The binding's `enhance` feature carries the generative upscaler;
  `hasEnhance()` reports it. Pixl Playroom needs it, so release.yml builds with
  `--features vendored,enhance` and its load step fails an addon whose
  `hasEnhance()` is false; CI's binding build carries `enhance` too (`ort` is
  load-dynamic: nothing links at build time).
- **Native libraries for shipped builds:** libjxl is built from source and
  linked statically (`--features vendored-jxl`, `vendored` on the binding);
  libjpeg-turbo, libwebp, Little CMS already are. `webp` is built without its
  `img` feature since Pass 12, so the `image` crate is gone.
  - **pixl_libraw** — LibRaw (LGPL-2.1 or CDDL-1.0, taken under CDDL-1.0) with
    PIXL's MIT shim — is a shared library beside the `.node` (Pass 10, item 60);
    release.yml's `bundle-libraw-source.mjs` puts its sources there too (the
    pinned `LibRaw-0.22.2.tar.gz`, `pixl_libraw-<version>-source.tar.gz` with the
    shim, its licence, `CMakeLists.txt` and `REBUILD.md`, and
    `libraw-NOTICE.txt`). So the source is available (CDDL §3.1) and the library
    can be rebuilt and replaced (LGPL-2.1 §6(b)), which the load step proves on
    macOS arm64 and Windows and CI on Linux; a host app's licence screen
    names LibRaw.
  - **libheif + libde265 are LGPL-3.0** and travel as **shared** libraries
    beside the `.node` (vcpkg dynamic triplets, `scripts/bundle-shared-libs.mjs`)
    with their complete corresponding source (Pass 12, `bundle-lgpl-sources.mjs`:
    the release archive each port builds from, held to its portfile's SHA-512,
    and `<port>-<version>-vcpkg-port.tar.gz` with the portfile, patches and a
    VCPKG.txt naming the vcpkg commit) and the LGPL-3.0 and GPL-3.0 texts
    (`bindings/node/licences/`). GPLv3 §6(d), which LGPL-3.0 relies on, asks for
    the source from the same place as the download; a written offer (§6(b))
    covers physical products only. A port whose installed version differs from
    its ports tree fails the step, and so does a GPL port.
  - **Every platform package carries `THIRD-PARTY-NOTICES.txt`**
    (`bundle-notices.mjs`, the last bundling step), which a host's licence screen
    shows: PIXL's own copyright, "Copyright (c) 2026 Syed Ali (xuckless),
    PixlFoundation" (the shim's MIT licence too); the Rust crates from
    cargo-about 0.9.2 over `Cargo.lock` for the target and the release's
    features (`ci/about.toml`, `ci/about.hbs`; build and dev dependencies left
    out; `--fail` on a crate with no licence); the C libraries compiled in
    (libjpeg-turbo, Little CMS, libwebp, libjxl with Highway, Brotli and skcms);
    the data compiled in (`data/camera-colour/NOTICE.txt` — rawtoaces-data at
    its commit, the CIE's datasets by DOI and licence — and rawtoaces-data's
    Apache-2.0 text; PixlRGB's NOTICE); and the libraries beside it
    (pixl_libraw, each vcpkg port's copyright file and the licence its own
    `ports/<port>/vcpkg.json` declares — vcpkg's SPDX file says `NOASSERTION`
    for libheif and libde265, hence `--vcpkg-root` —, ONNX Runtime and
    DirectML). A shared library in the stage that maps to no notice fails the
    step, and so does an LGPL port whose source, port archive and licence texts
    are not staged beside it. CI's licences job writes it for the three release
    targets (release.yml checks the vcpkg part).
  - **What ships as text keeps its line endings:** `.gitattributes` marks
    `bindings/node/licences/**`, `libraw-src/**`, `data/camera-colour/**` and
    `ci/about.hbs` `-text`, because the Windows checkout otherwise turns them
    into CRLF (cargo-about's SHA-256 of LibRaw's licence then no longer
    matches); the notices file is written with LF throughout. Release-test runs
    36979352397 and 36982440175 hold all of this on the three targets.
  - **vcpkg** builds the libraries for shipped and Windows builds: `.github/actions/vcpkg`
    (shared by platform.yml and release.yml): vcpkg at the commit in
    `ci/vcpkg-commit` (libheif 1.23.2, aom 3.15.0, libde265 1.1.1, a hard
    dependency of the port), the release-only `x64-windows-release` triplet,
    and vcpkg's `files` binary cache carried by `actions/cache` (saved straight
    after the install; vcpkg removed the `x-gha` backend, which made every
    Windows run rebuild aom and libheif for ~18 minutes). The Rust caches are
    keyed on the pin and the triplet (release.yml's `key`, the Windows test job's
    `shared-key` — rust-cache ignores `key` beside it), because libheif-sys's
    cached build-script output keeps the link path of its vcpkg tree. macOS
    builds use the same pinned vcpkg.
  - **x265 is not built**: there is no HEIC sink (removed, see the Format
    matrix), so an app built on PIXL ships no GPL x265.
- **The binding adds nothing to the model.** Requests and reports cross as the
  serde JSON of the engine's own types; a JS-side type is only ever a
  restatement of `src/request.rs`. Errors cross as JSON and become `PixlError {
  code, message, detail }` in `lib.js`.
- **Linux is a CI/dev target, not a shipped one.** `ci/linux-dev.Containerfile`
  is the build environment (Ubuntu LTS's libjxl is too old); see
  [building.md](building.md#in-a-container).
- Pushing a `release-test/**` branch runs every release build and the publish
  job up to the package layout and `npm publish --dry-run`, without publishing.
  Both macOS targets build on a hosted ARM64 runner (x64 cross-compiled).
- **`index.js` carries no version.** `napi build` bakes one in; the `postbuild`
  script `scripts/unbake-version.mjs` rewrites it to a
  `require('./package.json')` lookup, so a release PR changes only
  `package.json` and the "generated files are current" check stays green.
- **The `.node` is not stripped by the profile.** Xcode 27's `strip` leaves an
  arm64 dylib built for macOS 12.0 with a mis-aligned LINKEDIT string pool that
  dyld refuses (the 0.11.0 release died of it). `pixl-node` has `strip = false`;
  its `build.rs` has the linker drop the symbols instead (`-x -S` on macOS,
  `--strip-all` on Linux).
- **ONNX Runtime travels beside the addon.** `ci/onnxruntime.json` pins it per
  target, archive and every file taken out of it: macOS arm64 1.28.2 (CPU,
  CoreML), macOS x64 1.23.2 (Microsoft's last Intel build), Windows the DirectML
  build 1.24.4 from NuGet plus `DirectML.dll` 1.15.4 with Microsoft's licence
  and notices (Windows only, never as a standalone offering:
  `docs/ai/runtime.md`). `scripts/bundle-onnxruntime.mjs` (on `ci/pinned.mjs`:
  cached, SHA-checked downloads and in-JS `.tgz`/`.zip` readers — Git Bash puts
  GNU tar first on PATH, which cannot read a zip) writes the library, licence
  texts and `onnxruntime.json` into `stage/`; `lib.js`'s `bundledRuntime()` /
  `runtimeLibraryPath()` read it (`app.asar` → `app.asar.unpacked`). The engine
  still loads only what a request names. The release load step runs
  `__test__/models.test.mjs` on it (every provider the build carries, CoreML on
  arm64, DirectML present, `segment` returning `Buffer`s); the Linux binding
  job uses `fetch.sh --runtime`.
- **Models ship as packages** (the old "the engine ships no model" reversed,
  2026-09-28). `bindings/models/roster.json` is the source: per model the files
  (an upstream URL or this repository's `models-r1` asset, SHA-256, size), the
  weights' licence and text (`licences/`), provenance, the training-data
  caveat, what the tests measured, and `ref` — the engine's own `UpscalerRef` /
  `EnhancerRef` / `ClassSegmenter` / `InpainterRef` / `{ encoder:
  PromptEncoder, decoder: PromptDecoder }` (kind `prompt_segmenter`) as the
  tests run it, with `{$file}` and `{$host}` holes (runtime, provider, session,
  per-image `noise` / `quality`, and a level's `conditioning` / `tiling` from
  an entry's `levels`: `pixl-enhance-v1`); `pending` (not exported or pinned yet) and
  `retired` (off the roster, each with date, reason and measurements) lists
  beside it. `@xuckless/pixl-models` (`index.js`: `manifest()`, `path()`,
  `ref(id, host)`, which names a missing host value) moves in step with the
  engine. Each model is `@xuckless/pixl-model-<id>` at its own **content
  version** (item 27): `scripts/pack.mjs` lays one out (files, `LICENSE`,
  `NOTICE.md`, hashes under `pixl.sha256`), refuses one over the 256 MB package
  cap, and with `--skip-published` skips a version the registry has with the
  same hashes and fails one it has with others. **GitHub Packages leaves custom
  `package.json` fields (`pixl`) out of what `npm view` serves**, so
  "published" is `npm view <pkg>@<v> version` (an `E404` is "not there"; any
  other answer, a 401 included, is an error, never "not published") and the
  hashes are read from the published tarball (`npm pack <pkg>@<v>`). release.yml's
  publish loops skip a version that exists, the models' too, since the cache
  restores `target/models-dist` whole (0.16.0's publish died on E409 and was
  finished by hand). Publish order: platform packages, model packages, the
  manifest, the main package. `tests/models_manifest.rs` fills every `ref`,
  deserialises and validates it against the engine, and holds
  `tests/models/fetch.sh`'s pins equal to the roster's. FBCNN ships with weights
  stored as float16 and computed in float32 (`tests/models/export/fp16_storage.py`:
  144 MB instead of 288, 88 dB from the float32 export, the same gains and
  speed).
