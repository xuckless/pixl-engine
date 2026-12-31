#!/bin/sh
# The rawtoaces cross-check (Pass 69), run by hand from anywhere after
# `sh tests/colour/fetch.sh`: colorfit writes its lights in rawtoaces-data's
# format, then a throwaway Fedora container builds rawtoaces' core and fits
# every camera under A and D65 (build.sh). The answer, idt.json, is
# committed; tests/colour_accuracy.rs reads it. Both containers are capped
# at 10 GB and run on cores 16–27.
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
podman run --rm --memory=10g --memory-swap=10g -v "$root":/work:Z \
    -v pixl-cargo:/usr/local/cargo/registry -w /work localhost/pixl-dev \
    taskset -c 16-27 cargo run -q --profile ci -p colorfit --bin colorfit -- \
    lights tests/colour target/rawtoaces/lights
podman run --rm --memory=10g --memory-swap=10g -v "$root":/work:Z -w /work \
    registry.fedoraproject.org/fedora:44 sh tools/colorfit/rawtoaces/build.sh
