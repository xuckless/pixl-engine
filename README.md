<div align="center">

<img src="docs/readme/hero.svg" alt="PIXL Engine: a mountain lake at dusk that begins as coarse pixels and resolves into a clean picture" width="100%"/>

<br/><br/>

### One engine. Every medium.

Photo, video, sound, vector, type, design, 3D and effects, in one engine your app is built on.<br/>It does exactly what you ask, and tells you exactly what it did.

[Website](https://engine.pixlfoundation.com) &nbsp;·&nbsp; [What you can build](docs/guide/what-you-can-build.md) &nbsp;·&nbsp; [How it works](docs/guide/how-it-works.md) &nbsp;·&nbsp; [Using it](docs/guide/using-it.md) &nbsp;·&nbsp; [Bring your own codec](docs/guide/bring-your-own-codec.md) &nbsp;·&nbsp; [Measured](docs/guide/measured.md) &nbsp;·&nbsp; [Wiki](https://github.com/xuckless/pixl-engine/wiki) &nbsp;·&nbsp; [Changelog](CHANGELOG.md)

<img alt="Version 0.23.0" src="https://img.shields.io/badge/version-0.23.0-9d8bea?style=flat-square&labelColor=0b0816"/> <img alt="Written in Rust" src="https://img.shields.io/badge/written%20in-Rust-ebe9f3?style=flat-square&logo=rust&logoColor=ebe9f3&labelColor=0b0816"/> <img alt="Binding for Node" src="https://img.shields.io/badge/binding-Node-ebe9f3?style=flat-square&logo=nodedotjs&logoColor=ebe9f3&labelColor=0b0816"/> <img alt="Ships on macOS and Windows" src="https://img.shields.io/badge/ships%20on-macOS%20%C2%B7%20Windows-ebe9f3?style=flat-square&labelColor=0b0816"/>

</div>

<br/>

PIXL is a media engine: the part of a creative app that makes the picture and the sound. Most apps glue together a photo library, a video library, a sound library and a drawing library, then fight the seams. PIXL is one engine, so there are none.

<img src="docs/readme/media.svg" alt="One mountain lake in six panels: a photograph, frames of film from dawn to night, a waveform mirrored in the water, vector paths with their handles, a lit 3D mesh, and a phone design." width="100%"/>

| Medium | What it covers | Status |
|:--|:--|:--|
| **Photo** | RAW development, grading, masks, HDR, retouching, on-device models, every modern format | **Released**, and in two shipping apps |
| **Video and effects** | clips, speed ramps, transitions, comps, keying, tracking, stabilising, effects | New in 0.23.0 |
| **Sound** | synth, sampler, effects, patterns, automation, live playback, FLAC | New in 0.23.0 |
| **Design, vector and type** | paths, brushes, OpenType, auto layout, components, print; PSD, PDF, AI, SVG and Lottie in | New in 0.23.0 |
| **3D and simulation** | scenes, lights, shadows, glTF, particles, cloth, fluid, deep compositing | New in 0.23.0 |

**Where things stand:** the photo engine is released, and runs inside [Pixl Playroom](https://github.com/xuckless/pixl-playroom) and [Space Pixl](https://github.com/xuckless/space-pixl). The other four are new in 0.23.0, tested on Linux and a Mac, with the GPU held to the CPU on Vulkan and Metal. No app has shipped on them yet. The [roadmap](TODO.md) has the state.

<br/>

## One graph

A photo, a clip, a title, a synth: each is a node, joined to the next. Every node keeps one ID for life, every setting can be a curve over time, and an edit touches exactly one thing. The GPU does the heavy work, held to an exact CPU reference.

<img src="docs/readme/graph.svg" alt="The engine as a constellation over the lake: photo, clip, type, scene and synth join through grade, mask, retime and effects into one composite and one mix, which go to the screen, a file, print and the speakers." width="100%"/>

<br/>

## The media, up close

### Video and effects

Cut on a timeline where speed is a curve, missing frames are drawn from the motion around them, and every effect can be keyed. PIXL makes the frames and the sound; your app decodes the video, plays it, and wraps the final file.

<img src="docs/readme/motion.svg" alt="A day passing across one mountain lake, with the sun tracked and throwing rays, above a timeline of titles, clips, a dissolve, a speed ramp and a waveform." width="100%"/>

### Sound

Instruments, effects and recorded clips on one tempo map, with automation placed to the sample. Nothing on the audio thread takes a lock or allocates memory. Your app brings the audio device, the MIDI ports and any plug-in formats.

<img src="docs/readme/sound.svg" alt="The mountain range as a waveform mirrored in the lake, under a sky of notes laid out like a piano roll." width="100%"/>

### Design, vector and type

Vector paths, pressure-sensitive brushes, real typography and layouts that resize themselves, on one canvas. Bring in the files designers already have, and send the result to a screen or a press.

<img src="docs/readme/design.svg" alt="A mountain lake drawn as vector paths, painted with a brush stroke, and set in two sizes of one app design, with type on its baseline." width="100%"/>

### 3D and simulation

Every layer has a third dimension; a flat one simply sits at zero. Move it back, light it, drop a model beside it, or blow particles through the scene.

<img src="docs/readme/space.svg" alt="The mountains as a 3D mesh, wireframe on the left and lit by a low sun on the right, with a ribbon of particles blowing across." width="100%"/>

### Photo

From raw sensor to finished picture. This one is out now, and the rest of this page is about what it does today.

<img src="docs/readme/stages.svg" alt="An illustration of one landscape in five panels. Read: a sensor mosaic. Develop: a flat picture. Grade: full colour. Select: a mountain outlined by a mask. Write: the finished picture." width="100%"/>

<br/>

## You decide. It delivers.

Most media libraries guess: a default quality, an assumed colour space, a quiet fallback. PIXL doesn't. You state the format, the size, the colour and the look; it does precisely that and hands back a receipt. Ask for something impossible and it stops, names the field to change, and writes nothing.

<img src="docs/readme/receipt.svg" alt="You ask for a JPEG to become an AVIF at quality 60, and get a receipt back: 8.04 MB read, 2.58 MB written, 1.28 seconds, 68% saved. A request that says PNG for a JPEG file is refused, naming request.input, and nothing is written." width="100%"/>

<br/>

## Rounded once

Stack up a lens correction, ten grading operations and a resize, and most pipelines shave a little off the picture at every step. PIXL runs them in a single floating-point pass and rounds **once**, at the very end. The report counts every rounding, so you can check.

The colour underneath is [proved, not just tested](proofs/pixlrgb/README.md): the working space, the curves, the tone maps and the grade's formulas are checked in Lean 4, 248 theorems of them.

<img src="docs/readme/pipeline.svg" alt="The same sunset twice, crossing decode, lens, colour, grade, resize and write. Rounded at every step, its sky breaks into bands; rounded once at the end, it stays smooth." width="100%"/>

<sub>The banding is exaggerated so you can see it here.</sub>

<br/>

## Three promises

| No decisions | No surprises | No lies |
|:--|:--|:--|
| Nothing is sniffed, assumed or chosen for you. Every setting is yours, and every refusal names its field. | The CPU's output is identical, bit for bit, on one thread or a thousand. | A file is never written with a colour description that disagrees with its pixels. |

<br/>

## What's inside the photo engine

| Formats | Reads JPEG, PNG, HEIC, AVIF, JPEG XL, TIFF, WebP, RAW and DNG. Writes all but HEIC and camera RAW. |
|:--|:--|
| **[RAW](docs/engine/raw.md)** | Camera colour of its own, a [DNG reader and writer](docs/engine/dng.md), and a learned demosaic for raw photos (Bayer and X-Trans, not video). |
| **[Grading](docs/engine/grading.md)** | Layers, masks, curves, HSL, colour wheels, LUTs, detail, grain and haze. |
| **[HDR](docs/engine/master.md)** | PQ and HLG, one master for every screen, [gain maps](docs/engine/gain-maps.md) in and out. |
| **[Geometry](docs/engine/geometry.md)** | Lens corrections, upright, framing, clone, heal and fill. |
| **[Models](docs/engine/enhance-ai.md)** | PIXL's own demosaic and enhance models, with selection and upscaling, run on your device. |
| **[Video and sound](docs/guide/bring-your-own-codec.md)** | Your decoder's and encoder's frames as they are (NV12, P010, ProRes' 4:2:2 and more), from Rust or C. FLAC built in. |
| **[Colour](docs/engine/colour.md)** | [PixlRGB](docs/pixlrgb/README.md), a wide working space built for editing. |

And one free lunch: a JPEG repacked as JPEG XL came out **19% smaller in a third of a second**, and turns back into the original file byte for byte. [How we measured](docs/guide/measured.md)

<br/>

## A first conversion

```js
const pixl = require('@xuckless/pixl-engine')

const { report } = await pixl.probe({ source: { Path: 'IMG_0042.jpg' } })

await pixl.transcode({
  source: { Path: 'IMG_0042.jpg' },
  sink:   { Path: 'IMG_0042.jxl' },
  input:  'Jpeg',
  encode: { JxlJpegRepack: { effort: 7, threads: 8 } },
  /* … every other field, stated: there are no defaults */
})
```

This is 0.23.0's API, for Rust and C and built from source. The last Node package is 0.22.0, with the earlier API; it ships as compiled binaries on GitHub Packages, for macOS (arm64 and x64) and Windows (x64). GitHub Packages asks for a [token to install](bindings/node/README.md#install). [Using it](docs/guide/using-it.md) covers Rust, C, Node and the command line. [The full surface](docs/engine/surface.md) lists every field, and [a host's guide](docs/integration.md) walks through building an app on it.

<br/>

## Made something with PIXL?

We'd love it if you showed the badge, on an about screen, a website or a README. It's a request, not a condition of the licence.

<a href="https://engine.pixlfoundation.com"><img alt="Powered by PIXL Engine" src="https://img.shields.io/badge/Powered%20by-PIXL%20Engine-9d8bea?style=for-the-badge&labelColor=0b0816"/></a>

```md
[![Powered by PIXL Engine](https://img.shields.io/badge/Powered%20by-PIXL%20Engine-9d8bea?style=for-the-badge&labelColor=0b0816)](https://engine.pixlfoundation.com)
```

More versions are in the press kit at [engine.pixlfoundation.com](https://engine.pixlfoundation.com).

<br/>

<details>
<summary><b>Working on the engine</b></summary>

<br/>

The crate is not on crates.io. To use it from git, pin a commit:

```toml
[dependencies]
pixl-engine = { git = "https://github.com/xuckless/pixl-engine", rev = "<commit>" }
```

To work on it:

```sh
cargo build                       # the engine
cargo test --profile ci           # as CI builds it
sh tests/models/fetch.sh && cargo test --profile ci --features enhance
cargo clippy --all-targets --features enhance
```

[building.md](docs/engine/building.md) has the prerequisites, fixtures and what CI runs. Before editing, read [CONTRIBUTING.md](CONTRIBUTING.md), [CLAUDE.md](CLAUDE.md), the topic docs in [`docs/engine/`](docs/engine/) and the numbered [pitfalls](docs/engine/pitfalls.md). The roadmap is [TODO.md](TODO.md).

The pictures on this page are drawn by [`gen_hero.py`](docs/readme/gen_hero.py) and [`gen_media.py`](docs/readme/gen_media.py).

</details>

<details>
<summary><b>Licence</b></summary>

<br/>

Copyright © 2026 Syed Ali (xuckless), PixlFoundation. The engine is open source under the [Mozilla Public License 2.0](LICENSE): use it in anything, closed or commercial included. If you distribute a build that contains changed engine files, share those files under the same licence. Your own code stays yours.

PIXL's own models (`pixl-demosaic-v1`, `pixl-enhance-v1`) are Apache-2.0. [PixlRGB](docs/pixlrgb/README.md) is CC BY-SA 4.0, and [pictures that embed its profile carry no conditions](docs/pixlrgb/NOTICE.txt). Code adapted from other projects is credited in [`licences/`](licences/); LibRaw (CDDL-1.0) is in `libraw-src/`; every library in a platform package is listed in its `THIRD-PARTY-NOTICES.txt`.

</details>

<br/>

<div align="center">
<sub>Made by the PIXL Foundation &nbsp;·&nbsp; <a href="https://engine.pixlfoundation.com">engine.pixlfoundation.com</a></sub>
</div>
