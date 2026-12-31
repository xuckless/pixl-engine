# Rebuilding pixl_libraw

PIXL reads camera RAW files through **pixl_libraw**, a shared library beside
the addon: LibRaw 0.22.2, unmodified, and PIXL's shim over it, built from
these sources by `CMakeLists.txt`. You may rebuild it, change it and put your
build in place of the one shipped; the addon loads whatever library is there,
as long as it exports the shim's functions (`pixl_raw_*`, declared in
`shim/pixl_libraw.h`).

- **LibRaw** is LibRaw LLC's, offered under the GNU LGPL 2.1 or the CDDL 1.0
  (`libraw-NOTICE.txt`; the licence texts are inside the LibRaw archive). Its
  source, exactly as built, is `LibRaw-0.22.2.tar.gz`, shipped beside the
  addon (SHA-256
  `de86b035655accff8d4010f1a221fdf50d353cb7b1422ba26f14a0db92612cfa`).
- **The shim** (`shim/`) and `CMakeLists.txt` are PIXL's, under the MIT
  licence (`shim/LICENSE`).

## Build

You need CMake 3.16 or later and a C++14 compiler: Xcode's command-line
tools on macOS, Visual Studio 2019 or later on Windows, GCC or Clang on
Linux.

```sh
tar -xzf LibRaw-0.22.2.tar.gz
tar -xzf pixl_libraw-<version>-source.tar.gz
cmake -S pixl_libraw-<version> -B build -DLIBRAW_DIR="$PWD/LibRaw-0.22.2" -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

macOS: for an Intel addon on an Apple Silicon Mac add
`-DCMAKE_OSX_ARCHITECTURES=x86_64` to the first `cmake`. The shipped library
targets macOS 12 (`MACOSX_DEPLOYMENT_TARGET=12.0`).

## Put it in place

The addon's platform package (`@xuckless/pixl-engine-<platform>`) holds the
library beside `pixl-engine.<platform>.node`:

| Platform | Built file | Replaces |
|---|---|---|
| macOS | `build/libpixl_libraw.dylib` | `libpixl_libraw.dylib` |
| Windows | `build/Release/pixl_libraw.dll` | `pixl_libraw.dll` |
| Linux | `build/libpixl_libraw.so` | `libpixl_libraw.so` |

macOS also needs the install name the addon refers to it by, and a signature:

```sh
install_name_tool -id @loader_path/libpixl_libraw.dylib build/libpixl_libraw.dylib
codesign --force --sign - build/libpixl_libraw.dylib
```

Then load the addon and read a RAW file, for example
`node -e "require('@xuckless/pixl-engine').probe('photo.CR2').then(console.log)"`.

## What the build must keep

- `LIBRAW_NOTHREADS` undefined: PIXL decodes several files at once, and
  LibRaw keeps its decoder state per object only without it.
- `LIBRAW_NODLL` and hidden visibility: the library exports the shim's C
  functions, never LibRaw's C++ classes.
- `shim/pixl_libraw.h` as shipped: the addon was compiled against its
  functions and its fixed-width structs, so a rebuilt library must keep
  both unchanged. Change what is behind them freely. The header is the one
  in the source archive of your addon's version, and it changes between
  versions (0.17.0 adds LibRaw's normalised make and model to
  `PixlRawInfo`), so build from that archive.
