#!/bin/sh
# Builds the engine for Android, for Gradle to link: arm64 devices and the x86_64
# emulator. It needs the two Rust targets, the NDK, and libheif built for each ABI:
#
#   ANDROID_NDK_HOME=... PIXL_ANDROID_DEPS=... bindings/android/build.sh [cargo features]
#
# PIXL_ANDROID_DEPS holds <abi>/lib with the shared libraries (libheif, libde265
# and libheif's AV1 codec) and their pkgconfig files. libjxl is built from source
# (`vendored`).
set -eu
cd "$(dirname "$0")"
: "${ANDROID_NDK_HOME:?names the NDK}" "${PIXL_ANDROID_DEPS:?names the libraries built for Android}"
features="vendored${1:+,$1}"
export PIXL_ANDROID_API=29 PKG_CONFIG_ALLOW_CROSS=1 CMAKE_TOOLCHAIN_FILE="$PWD/android.toolchain.cmake"
tools=$(echo "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/*/bin)

for abi in arm64-v8a x86_64; do
    case $abi in
        arm64-v8a) target=aarch64-linux-android ;;
        x86_64) target=x86_64-linux-android ;;
    esac
    name=$(echo "$target" | tr - _)
    upper=$(echo "$name" | tr '[:lower:]' '[:upper:]')
    clang="$tools/$target$PIXL_ANDROID_API-clang"
    env PIXL_ANDROID_ABI="$abi" PKG_CONFIG_LIBDIR="$PIXL_ANDROID_DEPS/$abi/lib/pkgconfig" \
        "CC_$name=$clang" "CXX_$name=$clang++" "AR_$name=$tools/llvm-ar" \
        "CARGO_TARGET_${upper}_LINKER=$clang" \
        cargo build --release --manifest-path ../c/Cargo.toml --target "$target" --features "$features"
    mkdir -p "build/pixl/$abi" "src/main/jniLibs/$abi"
    cp "../../target/$target/release/libpixl.a" "../../target/$target/release/libpixl_libraw.so" "build/pixl/$abi/"
    # Gradle packages what CMakeLists.txt links, and finds the rest in jniLibs: a
    # library in both is refused.
    cp "$PIXL_ANDROID_DEPS/$abi"/lib/*.so "src/main/jniLibs/$abi/"
    mv "src/main/jniLibs/$abi/libheif.so" "build/pixl/$abi/"
done
