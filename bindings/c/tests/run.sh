#!/bin/sh
# Builds the C library and a C program against it, and runs the program.
# sh bindings/c/tests/run.sh [cargo's own arguments, e.g. --profile ci]
set -eu
cd "$(dirname "$0")/../../.."
cargo build -p pixl-c "$@"
lib=$(find "${CARGO_TARGET_DIR:-target}" -maxdepth 2 \( -name 'libpixl.so' -o -name 'libpixl.dylib' \) -exec ls -t {} + | head -n 1)
libraw=$(find "${CARGO_TARGET_DIR:-target}" -name 'libpixl_libraw.*' ! -name '*.a' -exec ls -t {} + | head -n 1)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
# A host ships the two side by side.
cp "$lib" "$libraw" "$out"
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror bindings/c/tests/codec.c "$out/$(basename "$lib")" \
  -Wl,-rpath,"$out" -o "$out/codec"
"$out/codec"
