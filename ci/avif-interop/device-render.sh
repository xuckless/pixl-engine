# Apple's renders and PIXL's reading of the same files, as raw f32 samples
# in <out dir>/.device. Run in localhost/pixl-dev from the repository root
# (device-compare.sh does):
#   sh ci/avif-interop/device-render.sh <out dir> [large]
# Apple's (pixl-avif-check.swift, 512 pixels on the long side, Core Image's
# Lanczos): sdr.png is Display P3, 16 bits; hdr.tiff is extended linear
# Rec.2020 with 1.0 at SDR white. PIXL's are made at the same size with
# Lanczos3 in linear light: the SDR files in Display P3, the PQ files as
# they are, the HLG file brought to PQ by a Clip tone map at its 1000 cd/m²
# (every level kept), the gain-map files applied at 2 stops into PQ, and the
# master 14 and 15 were written from (make.sh: the HEIC applied at 3 stops).
set -e
O=$1; LARGE=$2; R=$O/results; D=$O/.device; P=target/ci/examples/pixl; mkdir -p $D
X="--encode pixels --sample f32 --depth f32 --threads 8"
size() { $P probe "$1" | sed -n 's/^ *size *\([0-9]*\)x\([0-9]*\).*/\1 \2/p'; }
pixl() { $P convert "$@" $X >> $D/pixl.log || { echo "PIXL failed: $*"; exit 1; }; }
: > $D/sizes; : > $D/pixl.log
for b in 01-sdr-srgb 02-sdr-p3-icc 03-sdr-p3-nclx-chart 04-sdr-10bit-444 05-sdr-lossless-identity \
         06-sdr-grid-2048 07-sdr-alpha 14-gainmap-1ch 15-gainmap-3ch; do
  set -- $(size $R/$b.avif/sdr.png); echo "sdr $b $1 $2" >> $D/sizes
  case $b in *gainmap*) gm="--gain-map base" ;; *) gm= ;; esac
  pixl $R/$b.avif/sdr.png $D/apple-sdr-$b.f32 --input png
  pixl $O/$b.avif $D/pixl-sdr-$b.f32 --input heif $gm --color p3 --exact $1 $2 --linear --resampler lanczos3
done
for b in 11-hdr-pq-10bit 12-hdr-pq-12bit-444 13-hdr-hlg-10bit 14-gainmap-1ch 15-gainmap-3ch; do
  set -- $(size $R/$b.avif/hdr.tiff); echo "hdr $b $1 $2" >> $D/sizes
  case $b in
    *hlg*) h="--tonemap clip --source-peak 1000 --target-peak 1000 --color pq" ;;
    *gainmap*) h="--gain-map apply:2:pq --hdr-white 203 --hdr-peak 1000 --limit clip" ;;
    *) h="--hdr-white 203 --hdr-peak 1000 --limit clip" ;;
  esac
  pixl $R/$b.avif/hdr.tiff $D/apple-hdr-$b.f32 --input tiff
  pixl $O/$b.avif $D/pixl-hdr-$b.pq --input heif $h --exact $1 $2 --linear --resampler lanczos3
done
M=00-original-mountain.heic
set -- $(size $R/$M/hdr.tiff); echo "master $M $1 $2" >> $D/sizes
pixl $R/$M/sdr.png $D/apple-sdr-heic.f32 --input png
pixl $O/$M $D/pixl-master.pq --input heif --gain-map apply:3:pq --hdr-white 203 --hdr-peak 1624 --limit clip \
  --exact $1 $2 --linear --resampler lanczos3
if [ "$LARGE" = large ]; then
  # 21 is 4:2:0 and 22 a 4:4:4 grid (the frame's odd height allows no 4:2:0
  # grid), so a 4:4:4 single image of the same frame tells chroma from tiling.
  GFX=target/avif-measure/gfx.ref.png; U="--encode pixels --sample u8 --depth 8 --threads 8"
  rustc -O -o $D/ycc ci/avif-interop/ycc.rs
  $P convert $GFX $D/ref.raw --input png $U > /dev/null
  $P convert $GFX $D/single-444.avif --input png --encode avif --avif-tune iq --avif-threads 8 --threads 8 \
    --depth 8 --bit-depth 8 --matrix 601 --quality 80 --speed 6 --chroma 444 > /dev/null
  : > $D/large
  for f in $O/21-large-102mp-single.avif $O/22-large-102mp-grid-2048.avif $D/single-444.avif; do
    $P convert $f $D/dec.raw --input heif $U > /dev/null
    echo "$(basename $f) $(stat -c %s $f) bytes: $($D/ycc $D/ref.raw $D/dec.raw 11648 8735)" >> $D/large
  done
  rm -f "${D:?}/dec.raw" "${D:?}/ref.raw"
fi
