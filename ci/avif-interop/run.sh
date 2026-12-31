#!/bin/sh
# The AVIF interoperability check (Pass 73), from the host:
#   sh ci/avif-interop/run.sh <out dir> [large]
# Builds localhost/pixl-dev-interop if it is missing, makes the files
# (make.sh), reads them with libavif, libheif and exiftool (readers.sh),
# compares PIXL's decodes with theirs (compare.sh), and puts the device
# check (device/) beside the files. Every container is capped at 10 GB
# (a memory cap) and pinned to CORES (default 0-7). `large` adds the
# 102 MP and libavif-limit files: run them on their own.
set -e
O=${1:?usage: run.sh <out dir> [large]}; LARGE=$2; CORES=${CORES:-0-7}
mkdir -p "$O"
cap="--rm --memory=10g --memory-swap=10g --pids-limit=-1 -v $PWD:/work:z -w /work"
inside() { image=$1; shift; podman run $cap -v pixl-cargo:/usr/local/cargo/registry "$image" taskset -c "$CORES" "$@"; }
podman image exists localhost/pixl-dev-interop \
  || podman build --memory=4g -t localhost/pixl-dev-interop -f ci/avif-interop/Containerfile ci/avif-interop
inside localhost/pixl-dev-interop sh -c "python3 ci/avif-interop/chart.py $O/chart-p3.png && python3 ci/avif-interop/alpha.py $O/alpha.png"
inside localhost/pixl-dev sh -c "cargo build -q --profile ci --features enhance --example pixl && sh ci/avif-interop/make.sh $O $LARGE"
inside localhost/pixl-dev-interop sh ci/avif-interop/readers.sh "$O"
inside localhost/pixl-dev sh ci/avif-interop/compare.sh "$O"
cp ci/avif-interop/device/* "$O"/
echo "done: $O (copy it without decoded/ and .tools/ for the device check; README.txt there)"
