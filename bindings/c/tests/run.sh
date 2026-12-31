#!/bin/sh
# Builds the C library and the C programs here against it, and runs them.
# sh bindings/c/tests/run.sh [cargo's own arguments, e.g. --profile ci]
set -eu
cd "$(dirname "$0")/../../.."
cargo build -p pixl-c "$@"
lib=$(find "${CARGO_TARGET_DIR:-target}" -maxdepth 2 \( -name 'libpixl.so' -o -name 'libpixl.dylib' \) -exec ls -t {} + | head -n 1)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

cp "$lib" "$out"
build() {
  "${CC:-cc}" -std=c11 -Wall -Wextra -Werror "bindings/c/tests/$1.c" "$out/$(basename "$lib")" \
    -Wl,-rpath,"$out" -o "$out/$1"
}
build codec
"$out/codec"
build probe
"$out/probe" tests/images/jpeg_test.jpeg
