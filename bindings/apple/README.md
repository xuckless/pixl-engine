# Pixl for iOS, iPadOS and macOS

The engine's calls in Swift, on Metal. Nothing here has run on an iPhone or iPad yet.

```swift
let graph = try Pixl.call("graph", ["graph": json]).objects["graph"]!
let made = try await Pixl.cancellable("render", request, ["graph": graph])
made.objects["outputs/picture/rgb"]!.withFloats { … }   // linear PixlRGB
```

- **Calls.** `Pixl.call(name, request, objects)` answers a report and objects,
  on this thread; `Pixl.cancellable` does it on a background queue and stops with
  its task (for a call that takes `cancel`). The names, requests and objects are in
  [docs/engine/bindings.md](../../docs/engine/bindings.md).
- **Metal.** Open a session with the call `gpu`, make textures on its
  `metalDevice`, wrap one with `Pixl.texture(_:on:)` and attach it to a render as
  `textures/<output>`: the picture is drawn into it and never read back. The call
  `texture_frame` makes a texture (a `CVPixelBuffer`'s, through
  `CVMetalTextureCache`) a frame a graph reads.
- **Sound.** `compile_audio` makes a program, `PixlProgram` takes it out and
  `PixlPlayer` plays it. On an audio thread call the C functions of
  [`pixl.h`](../c/include/pixl.h) with `player.raw`: they allocate nothing, take no
  lock and wait for nothing. Carrying a new program to that thread and the old one
  off it is the host's.

## Building

`ci/package.sh ios` on a Mac makes `Pixl.xcframework` (device and simulator)
from `bindings/c`, the C interface Android shares. `Package.swift` here still
names it `PixlC.xcframework`.

LibRaw is compiled into the library. iOS and iPadOS link no libheif: HEIC and
AVIF are read by ImageIO, and AVIF is not written there
([formats.md](../../docs/engine/formats.md#libheif-is-a-feature)).

**Nothing has run on an iPhone or iPad yet.**
