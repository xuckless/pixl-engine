#!/bin/sh
# The files of the JPEG XL HDR check (Pass 76), made by PIXL's CLI inside
# localhost/pixl-dev. run.sh calls it after the chart is written:
#   sh ci/jxl-hdr-check/make.sh <out dir>
# Needs tests/heic/IMG_1361.heic (private, tests/heic/README.md), the mountain the
# AVIF check used, and <out dir>/work/chart-pq.png (chart.py). What the
# page shows lands in <out dir>; what it does not, in <out dir>/work.
set -e
O=${1:?usage: make.sh <out dir>}
P=target/ci/examples/pixl; MTN=tests/heic/IMG_1361.heic; CH=$O/work/chart-pq.png; W=$O/work
T="--threads 8"
# The previews' size: the mountain (3743 x 2807) at 2048 on its long side.
R="--exact 2048 1536 --linear --resampler lanczos3 $T"
M="--master on:peak"
A="--encode avif --speed 6 --avif-tune iq --avif-threads 8"
mkdir -p "$W/reports"
run() { name=$1; shift; echo "== $name"; $P convert "$@" > "$W/reports/$name.txt" 2>&1 \
  || { cat "$W/reports/$name.txt"; exit 1; }
  grep -E "^  (colour|master|light|limit|gain|pixels)" "$W/reports/$name.txt" || true; }

# The photograph: the iPhone's own HDR, through the master, once, into a
# 16-bit PQ PNG (cICP only). 02 to 04 copy it, so the JPEG XL files and
# their AVIF control hold the same pixels and the same description. (A JXL
# read back by PIXL carries the ICC profile libjxl synthesises for its
# enumerated encoding, so an AVIF made from one would state an ICC profile
# beside its nclx, which Chromium renders differently.)
run 01 $MTN $O/01-mountain-sdr.jpg --input heif --encode jpeg --quality 92 --depth 8 --master off $R
run 00 $MTN $W/mountain-pq.png --input heif --encode png --depth 16 $M $R
run 02 $W/mountain-pq.png $O/02-mountain-pq-lossy.jxl --input png --encode jxl-lossy --distance 1 --effort 3 --depth 16 $T
run 03 $W/mountain-pq.png $O/03-mountain-pq-lossless.jxl --input png --encode jxl-lossless --effort 1 --depth 16 $T
# The control: the same pixels in a PQ AVIF, a format Chromium shows in HDR.
run 04 $W/mountain-pq.png $O/04-mountain-pq.avif --input png $A --quality 90 --depth 16 \
  --bit-depth 10 --chroma 444 --matrix 2020 $T
# The master's other outputs: an SDR base with an ISO 21496-1 gain map.
run 05 $MTN $O/05-mountain-gainmap.jpg --input heif --encode jpeg --quality 92 --depth 8 $M $R
run 06 $MTN $O/06-mountain-gainmap.avif --input heif $A --quality 80 --depth 16 --bit-depth 10 \
  --chroma 420 --matrix 709 $M $R

# The chart, as written (PQ), into each format.
run 11 $CH $O/11-chart-pq-lossless.jxl --input png --encode jxl-lossless --effort 1 --depth 16 $T
run 12 $CH $O/12-chart-pq-lossy.jxl --input png --encode jxl-lossy --distance 1 --effort 3 --depth 16 $T
run 13 $CH $O/13-chart-pq.avif --input png $A --quality 90 --depth 16 --bit-depth 10 --chroma 444 --matrix 2020 $T
run 14 $CH $O/14-chart-sdr.png --input png --encode png --depth 8 --master off $T

# The fallback: the master as half floats for an HDR canvas (linear
# Rec.2020, 1.0 = 203 cd/m², three channels, rows packed, little-endian).
run 21 $MTN $O/21-mountain.f16 --input heif --encode pixels --sample f16 --depth f32 $M $R
run 22 $CH $O/22-chart.f16 --input png --encode pixels --sample f16 --depth f32 $M $T

check() { want=$(( $2 * $3 * 3 * 2 )); got=$(wc -c < "$1")
  [ "$got" = "$want" ] || { echo "$1: $got bytes, not $want"; exit 1; }; }
check $O/21-mountain.f16 2048 1536
check $O/22-chart.f16 1600 700
cat > "$O/pixels.json" <<'EOF'
{
  "21-mountain.f16": { "width": 2048, "height": 1536, "channels": 3 },
  "22-chart.f16": { "width": 1600, "height": 700, "channels": 3 }
}
EOF
echo "made: $O"
