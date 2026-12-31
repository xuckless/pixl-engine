# Shipping

PIXL supplies its Rust source and one C library for each platform, attached to
the GitHub release.

| Platform | File | Holds |
|---|---|---|
| Linux, x86-64 | `pixl-<version>-linux-x64.tar.gz` | `libpixl.so` |
| Windows, x86-64 | `pixl-<version>-windows-x64.zip` | `pixl.dll` and its import library `pixl.dll.lib` |
| Mac, Apple silicon | `pixl-<version>-macos-arm64.tar.gz` | `libpixl.dylib` |
| iPhone and iPad | `pixl-<version>-ios.tar.gz` | `Pixl.xcframework`: a static library for devices and one for the simulator |
| Android, arm64 | `pixl-<version>-android-arm64.tar.gz` | `libpixl.so` |

Beside each: `pixl.h`, `LICENSE`, `THIRD-PARTY-NOTICES.txt` and
`libraw-source.tar.gz`. The web follows.

## What is inside

Each library is built with its platform's set of Cargo features and no other
([building.md](building.md#features) lists them):
`cargo rustc -p pixl-c --no-default-features --features <set>`.

| File | Set |
|---|---|
| `linux-x64` | `linux` |
| `windows-x64` | `windows` |
| `macos-arm64` | `macos` |
| `ios` | `ios` |
| `android-arm64` | `android` |

- **Everything PIXL needs**: libjpeg-turbo, libjxl, libwebp, Little CMS and LibRaw
  are compiled in. An app ships one file.
- **The GPU** (Metal, or the system's Vulkan loader) and **ONNX Runtime support**.
  The runtime itself is the app's: it names the library to load.
- **No HEIC or AVIF decoder, and no AVIF encoder.** The app decodes those with the
  system's own decoder and passes the pixels; iPhone and iPad read them through
  Apple's ImageIO. A build with the `libheif` feature does both itself.

## What it needs to run

- Linux: glibc 2.35 or later. x86-64: AVX2 (Intel from 2013, AMD from 2015).
- macOS 12, iOS and iPadOS 16, Android 10 (API 29), 16 KB pages included.
- An iPhone app links `libc++` and the frameworks Metal, QuartzCore, ImageIO,
  CoreGraphics, CoreFoundation and Foundation beside the static library.
- The Mac library is signed ad hoc: sign it again with your app.

## The licences a host carries

PIXL is MPL-2.0. LibRaw is taken under CDDL-1.0, so its source travels with the
library: that is `libraw-source.tar.gz`. Everything else is permissive. Show
`THIRD-PARTY-NOTICES.txt` in your licence screen.

## Making a release

1. Set the version in `Cargo.toml` and in `audio/`, `bindings/host`, `bindings/c`
   and `tools/colorfit`, and write its section in `CHANGELOG.md`.
2. Run the `binaries` workflow by hand. It runs `ci/package.sh <platform>`, the
   same command that works on your own machine, and on Linux, Windows and a Mac a C
   program links the result and opens a photo.
3. Download its files and create the release:
   `gh release create v<version> --notes-file <the section> pixl-*`.
