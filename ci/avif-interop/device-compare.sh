#!/bin/sh
# The device check read back (Pass 73), from the host:
#   sh ci/avif-interop/device-compare.sh <out dir> [large]
# <out dir> is run.sh's, with the Mac script's results/ unzipped into it.
# device-render.sh puts Apple's renders (results/<file>/sdr.png, hdr.tiff)
# and PIXL's reading of the same files side by side as raw floats, at the
# size of Apple's renders; device-compare.py prints how far apart they are
# (README.md, "What the devices showed"). Every container is capped at 10 GB
# and pinned to CORES (default 0-7). `large` adds 21 and 22 against a 4:4:4
# single image of the same frame: the files must be in <out dir>, and the
# nothing else running.
set -e
O=${1:?usage: device-compare.sh <out dir> [large]}; LARGE=$2; CORES=${CORES:-0-7}
[ -d "$O/results" ] || { echo "no $O/results: unzip the Mac's results.zip there"; exit 1; }
cap="--rm --memory=10g --memory-swap=10g --pids-limit=-1 -v $PWD:/work:z -w /work"
inside() { image=$1; shift; podman run $cap -v pixl-cargo:/usr/local/cargo/registry "$image" taskset -c "$CORES" "$@"; }
inside localhost/pixl-dev sh -c "cargo build -q --profile ci --features enhance --example pixl && sh ci/avif-interop/device-render.sh $O $LARGE"
inside localhost/pixl-dev-interop python3 ci/avif-interop/device-compare.py "$O/.device"
