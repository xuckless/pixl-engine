#!/bin/sh
# Builds PixlC.xcframework, the library Package.swift links: iOS and iPadOS
# devices, their simulator on Apple silicon, and macOS arm64. Run it on a Mac
# with Xcode and the three Rust targets installed:
#
#   bindings/apple/build.sh [cargo features]
#
# The engine's C libraries must exist for each platform. libjxl is built from
# source (`vendored`). macOS also needs libheif, which pkg-config must find; iOS
# does not link it (ImageIO reads HEIF there).
set -eu
cd "$(dirname "$0")"
features="vendored${1:+,$1}"
export IPHONEOS_DEPLOYMENT_TARGET=16.0 MACOSX_DEPLOYMENT_TARGET=13.0 PKG_CONFIG_ALLOW_CROSS=1

set --
for target in aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin; do
    cargo build --release --manifest-path ../c/Cargo.toml --target "$target" --features "$features"
    set -- "$@" -library "../../target/$target/release/libpixl.a" -headers ../c/include
done
rm -rf PixlC.xcframework
xcodebuild -create-xcframework "$@" -output PixlC.xcframework
