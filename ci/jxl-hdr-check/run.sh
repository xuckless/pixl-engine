#!/bin/sh
# The JPEG XL HDR check (Pass 76), from the host:
#   sh ci/jxl-hdr-check/run.sh <out dir> [stage dir]
# Writes the chart (chart.py, in localhost/pixl-dev-interop, which has
# Python), builds the CLI and makes the files (make.sh, in
# localhost/pixl-dev), then puts the Electron page (app/) and README.txt
# beside them, and zips what the page needs as <out dir>.zip, the folder
# you open on the Mac (pixl-jxl-check/). With a stage dir (a
# folder synced to the Mac) the
# same files are copied there unzipped. Every
# container is capped at 10 GB (a memory cap) and pinned to CORES
# (default 16-27).
set -e
O=${1:?usage: run.sh <out dir> [stage dir]}; STAGE=$2; CORES=${CORES:-16-27}
mkdir -p "$O/work"
cap="--rm --memory=10g --memory-swap=10g --pids-limit=-1 -v $PWD:/work:z -w /work"
inside() { image=$1; shift; podman run $cap -v pixl-cargo:/usr/local/cargo/registry "$image" taskset -c "$CORES" "$@"; }
podman image exists localhost/pixl-dev-interop \
  || podman build --memory=4g -t localhost/pixl-dev-interop -f ci/avif-interop/Containerfile ci/avif-interop
inside localhost/pixl-dev-interop python3 ci/jxl-hdr-check/chart.py "$O/work/chart-pq.png"
inside localhost/pixl-dev sh -c "cargo build -q --profile ci --features enhance --example pixl && sh ci/jxl-hdr-check/make.sh $O"
cp ci/jxl-hdr-check/app/* ci/jxl-hdr-check/README.txt "$O"/
python3 - "$O" <<'PY'
import pathlib, sys, zipfile
o = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(o.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(o.iterdir()):
        if f.is_file() and not f.name.startswith("results"):
            z.write(f, f"pixl-jxl-check/{f.name}")
PY
if [ -n "$STAGE" ]; then
  mkdir -p "$STAGE"
  find "$O" -maxdepth 1 -type f ! -name 'results*' -exec cp {} "$STAGE"/ \;
  echo "staged: $STAGE"
fi
echo "done: $O.zip (or the stage dir; README.txt inside)"
