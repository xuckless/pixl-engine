# Bring your own decoder and encoder

<sub>[README](../../README.md) · [What you can build](what-you-can-build.md) · [How it works](how-it-works.md) · [Using it](using-it.md) · [Bring your own codec](bring-your-own-codec.md) · [Measured](measured.md) · [Topic docs](../engine/)</sub>

PIXL reads and writes still pictures and FLAC itself. Everything else that is
compressed, above all video, is yours to decode and encode, with whatever your
platform or your licence prefers. PIXL takes the decoder's memory as it is and
hands the encoder memory it takes as it is.

What you plug in is yours to license.

- [Frames in](#frames-in) · [Frames out](#frames-out) · [Sound](#sound) · [Your format in PIXL's words](#your-format-in-pixls-words)
- **[What does not work](#what-does-not-work)**
- [Decoders and encoders by platform](#decoders-and-encoders-by-platform)

## Frames in

A frame is bytes and a description of them. Nothing in the description has a
default: a decoder that does not know its matrix has to be asked, not guessed for.

| What | Its values |
|---|---|
| `layout` | `Rgb`, `Planar`, `R210`, `Grey` or `Yuv`, below |
| `planes` | each plane's `offset` and `stride` in bytes; padding is not read |
| `fields` | `Progressive`, or `Interlaced` with the `first` field in time (`Top`, `Bottom`) and the `deinterlace` |
| `colour` | the space: `Rec709` for SDR video, `Rec2020`, `Rec2100Pq`, `Srgb`, `DisplayP3`, a camera's log, an ICC profile, or `Hlg` with its display's peak |

There are two ways in:

- **One frame:** a `MemoryFrameRead` node names the bytes under `files/<key>`.
- **A clip:** a `FrameSourceRead` node asks a *frame source* for the frame at a
  time. In Rust it is a `FrameProvider`; from C it is three functions:

```c
static bool frame(void *user, int64_t ticks, uint32_t timescale,
                  PixlFrameMemory *out, char *error, size_t error_len);

PixlFrameSource source = {sizeof source, my_decoder, frame, done, release};
PixlReply *reply = pixl_frame_source(&source, spec, spec_len);
// its object "frame_source" goes into a render as "frame_sources/<key>"
```

[`bindings/c/tests/codec.c`](../../bindings/c/tests/codec.c) is a whole program
that plugs in a decoder and takes frames and sound out. It runs in CI. The
contract of each function is in [`pixl.h`](../../bindings/c/include/pixl.h).

In Rust, [`examples/port_decoder.rs`](../../examples/port_decoder.rs) is a
whole frame source over a Y4M stream it makes itself:
`cargo run --example port_decoder`.

Three things a frame source must do:

1. **Answer any time, in any order.** Frames are shown until the next one, so
   the answer is the last frame at or before the time asked. A decoder that only
   goes forward keeps a small cache and seeks.
2. **Be asked from any thread, by several at once.** Take a lock if you must.
3. **Say why** when it has no frame. The text reaches the caller unchanged.

A decoder's frames are not turned. Read the file's rotation and add a `Framing`
node with that orientation.

## Frames out

An `EncodeFrame` node makes one frame in the layout you state: planes one after
another, no padding (v210's rows at its own 128-byte step). `frame_planes` (or
`FrameLayout::packed` in Rust) says where each plane is. Copy them into the
encoder's buffer by its own stride.

State the same primaries, transfer, matrix, range and siting to the encoder.
PIXL's numbers are right only if the file says what they are. For HDR10 the
node's report has the frame's MaxCLL and MaxFALL.

Under a GPU placement the frame is made on the device and only its bytes come
back: a 4K picture in 8 bits is 33 MB where its floats are 100. Two signals are made
on the CPU alone, and are refused there by the node's name until you list it in
`PerNode`'s `cpu_nodes`: HDR, whose light is measured as it is written, and a colour
space given as an ICC profile. The same node gives a window its pixels:
`FrameLayout::Rgb` in `Bgra`, 8 bits, sRGB.

For an encoder that takes a camera's log, state the signal
`Camera { curve }`: light above white is kept as far as the curve reaches. No
file can say it, so only `EncodeFrame` takes it; tell the encoder yourself.

The whole frame is rounded once, with the dither you state. PIXL never calls an
encoder: you ask for a frame, then submit it.
[`examples/port_encoder.rs`](../../examples/port_encoder.rs) does so frame by
frame, with the sound.

## Sound

`sound_from_pcm` takes 16-, 24- and 32-bit integers and 32- and 64-bit floats,
interleaved or planar, and `pcm_from_sound` gives them back, dithered as you
state. 24 bits in the high part of 32 are `I32`.

- **Priming.** AAC, MP3 and Opus decoders start with samples that are not in the
  recording. Leave them out, or give the sound a `start` before zero.
- **Long tracks.** The whole track need not be in memory: a sound has a `start`,
  so hand over the piece around the time you render, with a second to spare on
  both sides.
- **Channel order** is the decoder's; PIXL keeps it and does not name it.

## Your format in PIXL's words

Video's usual `Left` siting is assumed in the table; HDR10 and UHD broadcast are
usually `TopLeft`, JPEG is `Centre`. Read it from the stream.

| Elsewhere | `planes` | `sample` |
|---|---|---|
| I420, `yuv420p`, `X264_CSP_I420` | `Planar`, `Yuv420` | `U8` |
| NV12, `420v` (`Limited`), `420f` (`Full`) | `CbCr`, `Yuv420` | `U8` |
| NV21 | `CrCb`, `Yuv420` | `U8` |
| P010, `x420`, `YUV420_10BIT` | `CbCr`, `Yuv420` | `High { bits: 10 }` |
| `yuv420p10le`, dav1d and SVT-AV1 at 10 bits | `Planar`, `Yuv420` | `Low { bits: 10 }` |
| `yuv422p10le` (ProRes 422 in FFmpeg) | `Planar`, `Yuv422` | `Low { bits: 10 }` |
| NV16; P210, `x422` | `CbCr`, `Yuv422` | `U8`; `High { bits: 10 }` |
| `v216` | `Uyvy` | `High { bits: 16 }` |
| YUY2; Y210 | `Yuyv` | `U8`; `High { bits: 10 }` |
| UYVY, `2vuy` | `Uyvy` | `U8` |
| v210 | `V210` | `Low { bits: 10 }` |
| `yuv444p`, and its 10-, 12- and 16-bit forms | `Planar`, `Yuv444` | `U8`, `Low { bits }` |
| `yuva444p10le` (ProRes 4444) | `Planar`, `Yuv444`, `alpha: Straight` | `Low { bits: 10 }` |
| Y416 | `Uyva`, `alpha: Straight` | `High { bits: 16 }` |
| Y410 | `Y410` (alpha in two bits) | `Low { bits: 10 }` |

RGB is `Rgb` with an `order` (`Rgb`, `Bgr`, `Rgba`, `Bgra`, `Argb`, `Abgr`), a
sample (also `F16` and `F32`) and its alpha: `Straight`, `Premultiplied`, or
`None`, which leaves a fourth byte unread and writes it opaque. Blackmagic RAW's
`RGBAU16` is `Rgba` with `Low { bits: 16 }`, its `RGBF32` is `Rgb` with `F32`.

Planar RGB is `Planar` with an `order` for its planes, `Rgb` or `Gbr`
(FFmpeg's `gbrp`, `gbrp10le`, `gbrpf32le`), and any of those samples; alpha,
where stated, is a fourth plane. `RGBU16Planar` is `Rgb` with
`Low { bits: 16 }`. `r210` is `R210` with its range: a big-endian word a pixel,
`EncodeFrame`'s rows at a 256-byte step.

**Camera logs.** State the colour `Space { space: { Camera: curve } }`:
`AppleLog` (Rec.2020), `SLog3SGamut3`, `SLog3SGamut3Cine`, `VLog` (V-Gamut),
`LogC3 { exposure_index }` (`Ei160` to `Ei1600`, AWG3), `LogC4` (AWG4),
`CanonLog3` (Cinema Gamut). The curve takes the frame's value after its range,
so state the range the file states. The picture enters as scene light with
headroom above SDR white: tone map it (`DisplayToneMap`, `ToneMap`) before an
SDR output. The constants and their documents are in `src/color/camera_log.rs`.

**Interlaced frames.** `Weave` takes the lines as they lie; `First` and `Second`
keep that field's lines and make each of the others the mean of the two about
it. For both pictures of a frame, render it once with each. 4:2:0 is refused.

## What does not work

| It does not take | Why | Do this instead |
|---|---|---|
| Undeveloped raw video: ProRes RAW, BRAW, R3D, ARRIRAW, CinemaDNG sequences as clips | PIXL's raw develop is for photos | Let the camera maker's SDK develop to RGB, then hand over the RGB |
| `pixl-demosaic-v1` on video | It was trained on the raw files of **photo** cameras (Bayer and X-Trans), frame by frame, and nothing keeps it steady from one frame to the next | The SDK's own demosaic |
| A hardware decoder's surface on the GPU: NV12 or P010 as an `IOSurface`, a D3D11 or D3D12 texture, a DMA-BUF, a CUDA pointer, an `AHardwareBuffer` | The GPU door takes RGBA floats in linear PixlRGB only | Map or read back the surface; the conversion runs on the CPU, on your threads |
| Blackmagic Film, S-Log2, Log-C above EI 1600, Canon Log and Log 2, Apple Log 2 and other camera curves by name | No published name for them in PIXL | An ICC profile, or have the SDK deliver Rec.709, PQ or linear |
| `x2rgb10`; 4:1:1, 4:1:0, 4:4:0 | Not built | `r210`, 16-bit RGB, 4:2:0 or 4:2:2 |
| Big-endian samples: `b64a`, `yuv420p10be` | Not built | The little-endian form, `l64r` for `b64a` |
| Tiled and compressed layouts: `Lossless_*`, DRM modifiers, AFBC | Their bytes are the driver's own | Ask for a linear one |
| Constant-luminance BT.2020, ICtCp (Dolby Vision profile 5), Y′CgCo | Not built | Have the decoder convert |
| Dolby Vision's and HDR10+'s changing metadata | Not pixels; PIXL does not read or write it | Convert with the platform's own tools |
| Interlaced 4:2:0; field-separate buffers; motion-adaptive deinterlacing | Chroma rows lie per field, which PIXL does not place; nothing is chosen for you | 4:2:2 or 4:4:4, or deinterlace in the decoder |
| Negative strides | An offset and a stride here are never negative | Point at the last row and flip with `Framing`, or copy |
| Containers (MP4, MOV, MKV), timestamps, subtitles | PIXL has no demuxer or muxer | Your framework's |
| Frame sources from Swift and Kotlin | Only Rust and C can be called back | Decode ahead and pass each frame under `files/` or `pixels/` |
| Dithered or resampled audio to a codec's rate, by itself | Nothing is implied | State the dither; add an `AudioResample` node (Opus wants 48 kHz) |

## Decoders and encoders by platform

**Tested** means a run compared the pictures. **Should work** means the formats
match on paper and nobody has run it: if you do, tell us and we will mark it.

| | Goes in or out as | State |
|---|---|---|
| **Any platform** | | |
| FFmpeg, decoding and encoding in software | any row above | **Tested** 2026-12-29, FFmpeg 8.1.4 on Linux: 8- and 10-bit 4:2:0, 4:2:2 and 4:4:4, 12-bit 4:2:0 and 16-bit 4:4:4, planar, two-plane and packed, `Rec709` and `Rec2100Pq`, both ranges, both ways (`tests/ffmpeg.rs`). By the same names its codecs use; v210, RGB and alpha were checked against worked values only |
| dav1d, SVT-AV1, rav1e, x264, x265, libvpx, OpenH264 | `Planar` | Should work; FFmpeg's use of some of them is what was tested |
| GStreamer | NV12, P010, I420 by `GstVideoMeta`'s offsets and strides | Should work |
| WebCodecs | `VideoFrame.copyTo` gives planes and strides; it states no siting | Should work |
| Symphonia, libsndfile, libopus, LAME | `F32` or `I16` | Should work |
| **Apple** | | |
| VideoToolbox, `AVAssetReader`, `AVAssetWriter` | `420v`, `x420`, `x422`, `y416`, by each plane's bytes per row | Should work |
| ImageIO | the `CGImage`'s own RGB layout, usually `Premultiplied` | Should work |
| AVAudioFile, ExtAudioFile | `F32`, `Planar` | Should work |
| **Windows** | | |
| Media Foundation | NV12 or P010 by `IMF2DBuffer`'s pitch, YUY2; its H.264 and HEVC encoders take 8 bits | Should work |
| WIC | 24bppBGR, 32bppPBGRA (`Premultiplied`), 64bppRGBA | Should work |
| NVENC and NVDEC, Quick Sync, AMF | NV12 or P010, copied to and from system memory | Should work |
| **Linux** | | |
| VA-API, V4L2 | NV12 or P010 from a mapped surface | Should work |
| **Android** | | |
| MediaCodec | `YUV420Flexible` or P010 from the `Image`'s planes. Chroma whose pixel stride is 2 is `CbCr` or `CrCb` | Should work |
| **Camera SDKs** | | |
| Blackmagic RAW, RED, ARRI | developed RGB, 16-bit or float | Should work, never run here |
