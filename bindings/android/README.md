# Pixl for Android

The engine's calls in Kotlin, on the CPU and Vulkan. The Kotlin and the JNI
compile, and a call has gone through them on a desktop JVM; no `.aar` has been
built and no device has run it. The last section says what a build still needs.

```kotlin
val graph = Pixl.call("graph", JSONObject().put("graph", json)).objects.getValue("graph")
Pixl.call("render", request, mapOf("graph" to graph)).use { made ->
    val row = FloatArray(width * 3)                       // linear PixlRGB
    made.objects.getValue("outputs/picture/rgb").read(row, from = y * width * 3L)
}
```

- **Calls.** `Pixl.call(name, request, objects)` answers a report and objects, on
  this thread, to its end: keep it off the main one. The names, requests and
  objects are in [docs/engine/bindings.md](../../docs/engine/bindings.md). To stop
  one, attach a `cancel` object and call `cancel()` on it; a refusal is a
  `PixlException`.
- **Closing.** An object's memory is outside the Java heap and nothing collects
  it: close it, or its `PixlReply`, once you are done. A call that has it
  finishes first.
- **Vulkan.** Open a session with the call `gpu` (`"backend": "Vulkan"`) and
  attach it to a render as `gpu`. The pixels are read back: `wgpu` cannot import
  an `AHardwareBuffer`, so no texture is shared with the app.
- **Sound.** `compile_audio` makes a program, `PixlProgram` takes it out and
  `PixlPlayer` plays it into a direct `FloatBuffer`. A Java thread can be paused
  by the garbage collector; an app that needs the shortest latency calls the C
  functions of [`pixl.h`](../c/include/pixl.h) from its own AAudio callback.

It is three thin parts: `bindings/c`, the C interface Apple's binding shares;
`src/main/cpp/pixl_jni.c`, which carries it to Java; the Kotlin classes.

## Building

```sh
ANDROID_NDK_HOME=... PIXL_ANDROID_DEPS=... ./build.sh   # libpixl.a and the shared libraries
gradle assembleRelease                                  # the .aar
gradle connectedAndroidTest                             # the tests, on a device
```

arm64-v8a devices and the x86_64 emulator, from Android 10 (API 29). 32-bit ABIs
are not built. The Gradle and test library versions in `build.gradle.kts` were
written without a build and may need moving.

## The native libraries it still needs

Nobody has built these for Android yet. `build.sh` reads the first group from
`PIXL_ANDROID_DEPS` and Cargo builds the second with the NDK.

| Library | Licence | How |
|---|---|---|
| libheif 1.21 | LGPL-3.0 | shared, in `<abi>/lib` with its `.pc` file |
| libde265 | LGPL-3.0 | shared, beside it: HEIC |
| libaom, or what libheif was built with | BSD-2-Clause | shared, or inside libheif: AVIF, both ways |
| pixl_libraw (LibRaw) | LGPL-2.1 or CDDL-1.0 | shared, by `libraw-src`'s CMake |
| libjxl 0.11 | BSD-3-Clause | static, from source (`vendored`) |
| libjpeg-turbo, libwebp, Little CMS | BSD and MIT | static, from source; libjpeg-turbo's SIMD on x86_64 needs `nasm` |
| libc++_shared | Apache-2.0 with LLVM exception | the NDK's, put in the package by Gradle |
| ONNX Runtime | MIT | only for the `enhance` feature: a library the request names |

- The LGPL libraries stay shared, so an app's user can replace them, and their
  sources and notices ship with it as they do beside the Node addon
  ([shipping.md](../../docs/engine/shipping.md)). No script makes that bundle for
  Android yet.
- Every `.so` must be linked for 16 KB pages (Android 15): the toolchain file
  asks for it, and a libheif built elsewhere must do the same.
- libheif is where Android's own decoder could take over, as ImageIO does on iOS.
  That is not decided, so nothing here does it.
