#!/usr/bin/env bash
# Builds PIXL's C library for one platform and packs it with its header and licences.
#   ci/package.sh linux-x64 | windows-x64 | macos-arm64 | ios | android-arm64
# Needs Rust, CMake, NASM (x64), jq and cargo-about; Android also the NDK.
set -euo pipefail
cd "$(dirname "$0")/.."
platform=$1
name=pixl-$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)-$platform
stage=$PWD/dist/$name
rm -rf "$stage"; mkdir -p "$stage"

set=${platform%-*} # the platform's set of Cargo features
build() { # <target> <crate type> [rustc's own arguments]
  cargo rustc --release --locked -p pixl-c --lib --crate-type "$2" --target "$1" \
    --no-default-features --features "$set" -- "${@:3}"
}
soname=(-C link-arg=-Wl,-soname,libpixl.so)
case $platform in
  linux-x64)
    target=x86_64-unknown-linux-gnu
    build $target cdylib "${soname[@]}"
    cp target/$target/release/libpixl.so "$stage/" ;;
  windows-x64)
    target=x86_64-pc-windows-msvc
    build $target cdylib
    cp target/$target/release/pixl.dll target/$target/release/pixl.dll.lib "$stage/" ;;
  macos-arm64)
    target=aarch64-apple-darwin
    export MACOSX_DEPLOYMENT_TARGET=12.0
    build $target cdylib
    install_name_tool -id @rpath/libpixl.dylib target/$target/release/libpixl.dylib
    codesign --force --sign - target/$target/release/libpixl.dylib
    cp target/$target/release/libpixl.dylib "$stage/" ;;
  ios)
    target=aarch64-apple-ios
    export IPHONEOS_DEPLOYMENT_TARGET=16.0
    export CMAKE_TOOLCHAIN_FILE=$PWD/bindings/apple/ios.toolchain.cmake
    PIXL_IOS_SDK=iphoneos build $target staticlib
    PIXL_IOS_SDK=iphonesimulator build $target-sim staticlib
    xcodebuild -create-xcframework -output "$stage/Pixl.xcframework" \
      -library target/$target/release/libpixl.a -headers bindings/c/include \
      -library target/$target-sim/release/libpixl.a -headers bindings/c/include ;;
  android-arm64)
    target=aarch64-linux-android
    tools=$(echo "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/*/bin)
    clang=$tools/aarch64-linux-android29-clang
    export CMAKE_TOOLCHAIN_FILE=$PWD/bindings/android/android.toolchain.cmake
    export CC_aarch64_linux_android=$clang CXX_aarch64_linux_android=$clang++ AR_aarch64_linux_android=$tools/llvm-ar
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$clang
    # Android 15 loads 16 KB pages.
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"
    build $target cdylib "${soname[@]}"
    cp target/$target/release/libpixl.so "$stage/" ;;
  *) echo "no platform $platform" >&2; exit 1 ;;
esac

# What the licences ask to travel with the library: each notice, and LibRaw's source.
cp bindings/c/include/pixl.h LICENSE "$stage/"
tar -czf "$stage/libraw-source.tar.gz" libraw-src
crate() {
  cargo metadata --format-version 1 --locked --manifest-path bindings/c/Cargo.toml --features vendored \
    | jq -r --arg n "$1" '.packages[] | select(.name == $n) | .manifest_path' | tr -d '\r' | tr '\\' '/' | sed 's|/Cargo.toml$||'
}
{
  for file in libraw-src/{libraw-NOTICE.txt,shim/LICENSE} licences/* \
    data/camera-colour/{NOTICE.txt,rawtoaces-data-LICENSE} docs/pixlrgb/NOTICE.txt \
    "$(crate turbojpeg-sys)"/libjpeg-turbo/{LICENSE.md,README.ijg} "$(crate lcms2-sys)"/vendor/LICENSE \
    "$(crate libwebp-sys)"/vendor/{COPYING,PATENTS} \
    "$(crate jpegxl-src)"/libjxl/{LICENSE,PATENTS,third_party/highway/LICENSE,third_party/brotli/LICENSE,third_party/skcms/LICENSE}
  do
    printf '\n======== %s\n\n' "$(echo "$file" | sed 's|.*/registry/src/[^/]*/||')"
    cat "$file"
  done
  cargo about generate --fail --locked -c ci/about.toml --manifest-path bindings/c/Cargo.toml \
    --no-default-features --features "$set" --target $target ci/about.hbs
} > "$stage/THIRD-PARTY-NOTICES.txt"

cd dist
case $platform in
  windows-x64) 7z a -bso0 "$name.zip" "$name" ;;
  *) tar -czf "$name.tar.gz" "$name" ;;
esac
ls -la "$name" "$name".*
