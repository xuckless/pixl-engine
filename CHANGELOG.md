# Changelog

## 0.23.0 (2026-12-30)

The first public release: one media engine for photo, video, sound, vector, type,
design, 3D and effects, under MPL-2.0, in Rust and C.

### Libraries

| Platform | File |
|---|---|
| Linux, x86-64 (glibc 2.35 or later, AVX2) | `pixl-0.23.0-linux-x64.tar.gz` |
| Windows, x86-64 (AVX2) | `pixl-0.23.0-windows-x64.zip` |
| Mac, Apple silicon (macOS 12 or later) | `pixl-0.23.0-macos-arm64.tar.gz` |
| iPhone and iPad (iOS 16 or later) | `pixl-0.23.0-ios.tar.gz` |
| Android, arm64 (Android 10 or later) | `pixl-0.23.0-android-arm64.tar.gz` |

One file each, with its header and licences. On Linux, Windows and the Mac a C
program has linked it and opened a photo. The iPhone, iPad and Android libraries are
built and have not run on a device yet.

### What is in it

* **One graph.** Every photo, clip, title and synth is a node with a permanent ID;
  every setting can be a curve over time; an edit touches one thing and has an exact
  inverse.
* **Photo:** RAW development, grading, masks, HDR, gain maps, retouching and lens
  corrections, in PixlRGB, a wide working space whose formulas are proved in Lean 4.
* **Video and effects:** timelines, speed curves, transitions, comps, keying,
  tracking, stabilising.
* **Sound:** synth, sampler, effects, patterns, automation, FLAC, and a live player
  that never allocates.
* **Design, vector and type:** paths, brushes, OpenType, auto layout, components,
  print; SVG, PDF, AI, PSD and Lottie in.
* **3D and simulation:** scenes, lights, shadows, glTF, particles, cloth, fluid.
* **CPU and GPU:** the CPU's output is identical at any thread count; the GPU (Vulkan
  and Metal) is held to it within stated tolerances, tested on an RTX 5060 and an
  M2 Pro.
* **Your own codecs and models:** any decoder or encoder plugs in from Rust or C, and
  AI models through three ports ([the guide](docs/guide/bring-your-own-codec.md)).

### Know before you use it

* The libraries hold no HEIC or AVIF decoder and no AVIF encoder. Decode those with
  the system's own decoder and pass the pixels; iPhone and iPad read them through
  Apple's. From source, the `libheif` feature does both.
* No app has shipped on the video, sound, design or 3D parts yet, and speed at 120 Hz
  or 4K playback has not been measured.
* Intel Macs, Linux on ARM and the web have no library yet.
