# Pixl for Android

The engine's calls in Kotlin, on the CPU and Vulkan. The Kotlin and the JNI compile, and a call has gone through them on a desktop JVM; no `.aar` has been built and no device has run it.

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
ANDROID_NDK_HOME=... ci/package.sh android-arm64   # libpixl.so, its header and licences
```

arm64 only, from Android 10 (API 29). No libheif is needed: the host decodes
HEIC and AVIF with Android's own decoder and passes the pixels.

LibRaw is compiled into the library, and every `.so` must be linked for 16 KB
pages (Android 15): the toolchain file and the script ask for it.

**Nothing has run on an Android device yet.** The Gradle files here
(`build.gradle.kts`, `src/main/cpp/CMakeLists.txt`) have not been moved to what
the script builds, and their Gradle and test library versions were written
without a build.
