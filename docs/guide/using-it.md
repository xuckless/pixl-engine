# Using PIXL

<sub>[README](../../README.md) · [What you can build](what-you-can-build.md) · [How it works](how-it-works.md) · [Using it](using-it.md) · [Bring your own codec](bring-your-own-codec.md) · [Measured](measured.md) · [Topic docs](../engine/)</sub>

[surface.md](../engine/surface.md) lists every field. For video and sound, see
[Bring your own codec](bring-your-own-codec.md).

## From Rust

One raw photo to a JPEG ([`examples/convert.rs`](../../examples/convert.rs)):

```rust
use pixl_engine::*;

let report = convert(ConvertRequest {
    source: Source::Path(input), // or Source::Bytes(..)
    sink: Sink::Path(output),    // or Sink::Bytes
    input: InputFormat::Raw,
    resize: Resize::None, // Exact { width, height } | Scale { factor }
    resampler: Resampler::Lanczos3,
    pixel: PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    },
    encode: Encode::Jpeg {
        quality: 92,
        subsampling: Subsampling::Quarter,
        optimize: true,
        gain_map: None,
    },
    metadata: MetadataPolicy::preserve_all(),
    color: ColorPolicy::ConvertTo {
        to: ColorSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
        gamut: ConvertGamut::Clip,
    },
    raw: Some(RawMode::Develop {
        scaling: true,
        demosaic: true,
        white_balance: true,
        calibrate: true,
        srgb_gamma: true,
        crop: DngCrop::Best,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
    }),
    decode_reduce: None,
    upscaler: None,
    grade: None, // layers, masks, curves, LUTs
    dither: Dither::None,
    hdr: None,
    sdr: None,      // an HDR master rendered for an SDR display
    gain_map: None, // which picture of a gain-map file
    threads: 8,     // yours; the output is identical at any count
    limits: None,
    framing: None, // orientation, perspective, straighten, crop
    region: None,  // only a rectangle, for a 1:1 view
    inspect: None, // a mask's coverage instead of the picture
    overlays: None,
    enhance: None,        // better pixels before the grade
    lens: None,           // your numbers
    retouch: None,        // clone, heal, red eye
    output_sharpen: None, // for the output's size
    measure: None,
    cancel: None, // Some(CancelToken::new()) to stop it from elsewhere
    sessions: Vec::new(),
})?;
for node in &report.render.nodes {
    println!("{} {} µs", node.kind, node.micros);
}
```

Every field is required. There is no `Default`, no `Auto` variant anywhere, and
no generics or lifetimes in the request, so it crosses into C and Node as JSON.
Work that is more than one file in and one file out is a
[graph](../engine/graph.md).

## From C, and any language that calls C

`cargo build --release -p pixl-c` makes `libpixl`, shared and static. Its header
is [`pixl.h`](../../bindings/c/include/pixl.h), and
[`codec.c`](../../bindings/c/tests/codec.c) is a program that uses it. Ship
`libpixl_libraw` beside the shared library. The calls, by name with JSON
requests, are in [bindings.md](../engine/bindings.md).

## From Node or Electron

```js
const pixl = require('@xuckless/pixl-engine')
const { report } = await pixl.probe({ source: { Path: 'IMG_0042.jpg' } })
```

Installing it, rendering a graph, cancelling and packaging it with Electron are
in [its own README](../../bindings/node/README.md).

## From the command line

`examples/pixl.rs` is a thin CLI over the engine, useful for looking at real
output by hand. Every default in it lives in the CLI, because the engine has none.

```sh
pixl probe photo.heic
pixl analyze photo.jpg --stride 4
pixl suggest photo.jpg

pixl convert in.CR2 out.jpg   --input raw  --encode jpeg --raw develop --depth 8
pixl convert in.CR2 out.tif   --input raw  --encode tiff --raw scene --highlights blend --depth 32
pixl convert in.jpg out.jxl   --input jpeg --encode jxl-repack --effort 7
pixl convert in.png out.avif  --input png  --encode avif --quality 70 --channels 3 --matrix 709 \
    --speed 6 --avif-tune iq --avif-threads 8          # the AV1 encoder's own knobs, all stated
pixl convert in.png out.avif  --input png  --encode avif --lossless --chroma 444 --matrix identity --channels 3
pixl convert big.tif out.avif --input tiff --encode avif --quality 80 --chroma 444 --matrix 709 \
    --avif-tile 4096                                   # a 102 MP frame as a HEIF grid of AV1 tiles

# a consumer look
pixl convert in.jpg out.jpg --input jpeg --encode jpeg --color srgb \
    --temperature 7000 --exposure 0.18 --highlights -0.5 --shadows 0.4 \
    --contrast 1.16 --vibrance 0.4 --lut film.cube --lut-amount 0.8 --dither 7

# a keystoned facade: suggest, then straighten with what was suggested
pixl upright facade.jpg --input jpeg --mode full --focal 0.65
pixl convert facade.jpg out.jpg --input jpeg --encode jpeg --outside crop \
    --t-vertical 8.9 --t-horizontal -3.1 --t-rotate 0.7 --focal 0.65

# HDR down to SDR
pixl convert pq.heic out.jpg --input heif --encode jpeg --depth 8 \
    --tonemap bt2390 --source-peak 1000 --target-peak 203 --gamut compress

# an iPhone HDR photo: its HDR rendition as a PQ AVIF, and a PQ master written
# as an UltraHDR JPEG (map at a quarter size, one channel, -1..3 stops)
pixl convert IMG.heic out.avif --input heif --encode avif --bit-depth 10 --depth 16 \
    --gain-map apply:3:pq --hdr-white 203 --hdr-peak 1000
pixl convert pq.heic out.jpg --input heif --encode jpeg --depth 8 --hdr-white 203 \
    --hdr-peak 1000 --sdr srgb --gain-map-out 4,1,90,-1,3,0,3

# a dust spot: where to copy from, then heal it
pixl heal-source in.jpg --input jpeg --spot 0.41,0.37,0.012 --feather 0.004 --texture
pixl convert in.jpg out.jpg --input jpeg --encode jpeg --heal 0.41,0.37,0.012,0.03,0,0.004
pixl convert in.jpg out.jpg --input jpeg --encode jpeg --fill 0.41,0.37,0.03,0.004 --fill-seed 7
pixl convert in.jpg out.jpg --input jpeg --encode jpeg --remove 0.41,0.37,0.03,0.004 \
    --remove-model migan_512_places2.onnx --ai-runtime libonnxruntime.so --remove-context 0.3

# select by box: the frame once, then a box (and clicks, and the last answer)
pixl embed in.jpg in.emb --input jpeg --encoder sam2.1_hiera_tiny.encoder.onnx \
    --ai-runtime libonnxruntime.so --guide
pixl prompt in.emb sel --decoder sam2.1_hiera_tiny.decoder.onnx --ai-runtime libonnxruntime.so \
    --rect 0.45,0.33,0.36,0.53 --point 0.6,0.5 --guided 0.01:0.001
pixl prompt in.emb sel2 --decoder sam2.1_hiera_tiny.decoder.onnx --ai-runtime libonnxruntime.so \
    --rect 0.45,0.33,0.36,0.53 --point 0.7,0.8,bg --mask sel-c2.logits
# …and while the box is being dragged, the mask at the preview's size
pixl prompt in.emb live --decoder sam2.1_hiera_tiny.decoder.onnx --ai-runtime libonnxruntime.so \
    --rect 0.45,0.33,0.36,0.53 --plane-longest 2048 --repeat 10

# a web export: downscaled in linear light, sharpened for its size, and the
# histogram of what was written
pixl convert in.jpg out.jpg --input jpeg --encode jpeg --scale 0.25 \
    --sharpen-output 0.8,1.0,0.4,0.3 --measure output
```

## Building

Needs `cmake` (turbojpeg builds libjpeg-turbo from source, and
`libraw-src/CMakeLists.txt` builds pixl_libraw), a C++ compiler (LibRaw is
compiled from `libraw-src/LibRaw`), plus `brew install libheif
jpeg-xl`, or the distro equivalents (libjxl 0.11 or later, found by pkg-config;
`--features vendored-jxl` builds it from source instead). Little CMS, libwebp,
LibRaw and the TIFF codec are vendored. No build needs libclang: the libjxl and
LibRaw-shim bindings are committed (`ci/jxl-bindgen.sh`, `ci/libraw-bindgen.sh`
regenerate them). `sh tests/raws/fetch.sh` fetches the real RAW files the
LibRaw tests read (CC0, SHA-pinned). CI holds every crate any build links to
a permissive licence list (`cargo deny check licenses advisories`, `deny.toml`).

```sh
cargo build                               # the engine
cargo build --features enhance            # + the generative upscaler
cargo test  --release  # the full suite
```
