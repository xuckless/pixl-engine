#!/bin/bash
# The release fuzz run (Pass 59: before each release,
# overnight, on the development PC, about 30 minutes a target). CI's fuzz job
# runs the same targets for a few minutes each (Pass 92a).
#
#   ci/fuzz-release.sh [seconds per target] [target…]
#
# 1. Seeds, in the dev image (localhost/pixl-dev, ci/linux-dev.Containerfile):
#    the `pixl` example built and fuzz/seeds.sh run with it.
# 2. Every target in fuzz/targets, by fuzz/run.sh in the fuzz image
#    (localhost/pixl-fuzz, ci/fuzz.Containerfile, built when missing), with
#    libheif built instrumented from source (the fuzz crate's default
#    feature), one after another, each in a container of its own
#    capped at 10 GB and eight CPUs (a run of every target is a heavy job),
#    pinned to the eight P-cores, its corpus kept in fuzz/corpus/<target>.
#
# A crash stops the run: its input is in fuzz/artifacts/<target>/. It becomes
# a fix and a committed regression seed (fuzz/regressions/<target>/, which
# every run reads too). The log of each target is fuzz/logs/<target>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
SECONDS_EACH=${1:-1800}
shift || true
# Every target in fuzz/targets unless named; fuzz/run.sh reads each one's
# seeds and longest input from the same list.
if [ $# -gt 0 ]; then
    TARGETS="$*"
else
    TARGETS=$(awk '!/^#/ && NF { print $1 }' fuzz/targets)
fi
# The limits for every container (2026-10-06, after a
# sanitizer build without them froze the desktop): 10 GB, eight CPUs, eight
# cargo jobs and four per CMake build. `podman build` takes no --cpus or -e,
# so its CPUs are a CFS quota (the Containerfile's builds run -j 8).
CAP=(--memory=10g --memory-swap=10g --cpus=8 -e CARGO_BUILD_JOBS=8 -e CMAKE_BUILD_PARALLEL_LEVEL=4)
BUILD_CAP=(--memory=10g --memory-swap=10g --cpu-period=100000 --cpu-quota=800000)
CORES=0-7

if ! podman image exists localhost/pixl-fuzz; then
    podman build "${BUILD_CAP[@]}" -t localhost/pixl-fuzz -f ci/fuzz.Containerfile ci
fi

podman run --rm "${CAP[@]}" -v "$PWD":/work:Z -v pixl-cargo:/usr/local/cargo/registry \
    -w /work localhost/pixl-dev taskset -c $CORES sh -c \
    'cargo build --profile ci --example pixl && PIXL=target/ci/examples/pixl bash fuzz/seeds.sh'

mkdir -p fuzz/logs
for t in $TARGETS; do
    podman run --rm "${CAP[@]}" -v "$PWD":/work:Z -v pixl-cargo:/usr/local/cargo/registry \
        -w /work localhost/pixl-fuzz taskset -c $CORES bash fuzz/run.sh run "$SECONDS_EACH" "$t" \
        2>&1 | tee "fuzz/logs/$t.log" | grep -E '^(==|#[0-9]+ +DONE|stat::number_of_executed_units|SUMMARY)' || {
        echo "$t failed: see fuzz/logs/$t.log and fuzz/artifacts/$t/" >&2
        exit 1
    }
done
echo "every target ran clean"
