# The AVIF files of the interoperability check (Pass 73), written by PIXL's
# CLI. Run in localhost/pixl-dev from the repository root, after
# `cargo build --profile ci --features enhance --example pixl`:
#   sh ci/avif-interop/make.sh <out dir> [large]
# Needs tests/heic/IMG_1361.heic (private, tests/heic/README.md) and, in <out dir>,
# chart-p3.png and alpha.png (chart.py, alpha.py; run.sh makes them). With
# `large` it also writes the 102 MP and libavif-limit files from
# target/avif-measure/gfx.ref.png (avif-measure.py makes it): about 4 GB of
# memory at a time, so run with nothing else.
set -e
O=$1; LARGE=$2
P=target/ci/examples/pixl; ROAD=tests/images/jpeg_test.jpeg; MTN=tests/heic/IMG_1361.heic
A="--encode avif --speed 6 --avif-tune iq --avif-threads 8 --threads 8"
run() { name=$1; shift; echo "== $name"; $P convert "$@" | grep -E "^(error|  metadata|  colour|  gain|  light|  limit)" || true; }

run 01 $ROAD $O/01-sdr-srgb.avif --input jpeg $A --quality 80 --color srgb --depth 8 --bit-depth 8 --chroma 420 --matrix 601
run 02 $ROAD $O/02-sdr-p3-icc.avif --input jpeg $A --quality 80 --depth 8 --bit-depth 8 --chroma 420 --matrix 601
run 03 $O/chart-p3.png $O/03-sdr-p3-nclx-chart.avif --input png $A --quality 90 --depth 16 --bit-depth 10 --chroma 444 --matrix 709
run 03r $O/chart-p3.png $O/03-reference-chart.jpg --input png --encode jpeg --quality 95 --depth 8 --threads 8
run 04 $ROAD $O/04-sdr-10bit-444.avif --input jpeg $A --quality 80 --color srgb --depth 16 --bit-depth 10 --chroma 444 --matrix 709
# Lossless is refused with the iq tuning (encode.tune), and the CLI takes a
# flag's first occurrence, so this line states every flag itself.
run 05 tests/images/sfsfs.png $O/05-sdr-lossless-identity.avif --input png --encode avif --speed 6 --avif-tune ssim --avif-threads 8 --threads 8 --quality 100 --lossless --depth 8 --bit-depth 8 --chroma 444 --matrix identity
cp tests/images/sfsfs.png $O/05-reference.png
run 06 $ROAD $O/06-sdr-grid-2048.avif --input jpeg $A --quality 80 --color srgb --depth 8 --bit-depth 8 --chroma 420 --matrix 601 --avif-tile 2048
run 07 $O/alpha.png $O/07-sdr-alpha.avif --input png $A --quality 80 --depth 8 --bit-depth 8 --chroma 444 --matrix 601
cp $O/alpha.png $O/07-reference-alpha.png

# HDR from the iPhone's own HDR rendition (its gain map applied, 3 stops).
H="--gain-map apply:3:pq --hdr-white 203"
R="--limit rolloff:600:1624 --depth 16 --matrix 2020"
run 11 $MTN $O/11-hdr-pq-10bit.avif --input heif $A --quality 80 $H --hdr-peak 1000 $R --bit-depth 10 --chroma 420
run 12 $MTN $O/12-hdr-pq-12bit-444.avif --input heif $A --quality 80 $H --hdr-peak 1000 $R --bit-depth 12 --chroma 444
run 13 $MTN $O/13-hdr-hlg-10bit.avif --input heif $A --quality 80 --gain-map apply:3:hlg --hdr-white 203 --hdr-peak 1000 $R --bit-depth 10 --chroma 420
# An SDR rendition in Display P3 with an ISO 21496-1 map to the PQ master.
G="--hdr-peak 1624 --sdr p3 --depth 8 --bit-depth 8 --chroma 420 --matrix 601"
run 14 $MTN $O/14-gainmap-1ch.avif --input heif $A --quality 85 $H $G --gain-map-out 2,1,90,-1,2,0,2
run 15 $MTN $O/15-gainmap-3ch.avif --input heif $A --quality 85 $H $G --gain-map-out 1,3,90,-1,2,0,2
cp $ROAD $O/00-original-road.jpg; cp $MTN $O/00-original-mountain.heic

if [ "$LARGE" = large ]; then
  GFX=target/avif-measure/gfx.ref.png
  L="--input png --encode avif --avif-tune iq --avif-threads 8 --threads 8 --depth 8 --bit-depth 8 --matrix 601"
  run 21 $GFX $O/21-large-102mp-single.avif $L --quality 80 --speed 6 --chroma 420
  run 22 $GFX $O/22-large-102mp-grid-2048.avif $L --quality 80 --speed 6 --chroma 444 --avif-tile 2048
  # libavif's default limits exactly: 16384² pixels, a 32768-pixel side.
  # Square and 16:1 crops of the frame, enlarged, so nothing is stretched.
  run 23 $GFX $O/23-limit-16384x16384.avif $L --quality 70 --speed 9 --chroma 420 --crop 0.125043,0,0.749914,1 --exact 16384 16384
  run 24 $GFX $O/24-limit-32768x2048.avif $L --quality 70 --speed 9 --chroma 420 --crop 0,0.458330,1,0.083340 --exact 32768 2048
fi
