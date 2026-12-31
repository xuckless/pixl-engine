# PIXL's own decode of every file against libavif's and libheif's (the
# decodes readers.sh wrote), sample by sample in 16-bit codes. Run in
# localhost/pixl-dev from the repository root, after readers.sh:
#   sh ci/avif-interop/compare.sh <out dir>
# What to expect is in README.md: libheif equal to PIXL where nothing is
# upsampled, libavif apart only by its 4:2:0 chroma upsampling.
O=$1; D=$O/decoded; T=$O/.tools; P=target/ci/examples/pixl; mkdir -p $T
[ -x $T/rawcmp ] || rustc -O -o $T/rawcmp ci/avif-interop/rawcmp.rs || exit 1
# Raw samples of a decode, three channels: 16-bit, or 8-bit for the large files.
raw() {
  src=$1 dst=$2 input=$3 sample=$4 depth=$5; shift 5
  $P convert $src $dst --input $input --encode pixels --sample $sample --depth $depth --channels 3 --threads 8 "$@" > /dev/null \
    || echo "   PIXL could not read $src"
}
for f in $O/*.avif; do
  b=$(basename $f .avif)
  case $b in 2*) s=u8 d=8 ;; *) s=u16 d=16 ;; esac
  case $b in *gainmap*) gm="--gain-map base" ;; *) gm= ;; esac
  raw $f $T/pixl.raw heif $s $d $gm
  for r in avifdec heifdec; do
    raw $D/$b.$r.png $T/$r.raw png $s $d
    echo "$b, PIXL against $r: $($T/rawcmp $T/pixl.raw $T/$r.raw 3 $s)"
  done
  case $b in *gainmap*)
    $P convert $f $T/pixl-h2.png --input heif --encode png --png-compression fast --depth 16 \
      --gain-map apply:2:pq --hdr-white 203 --hdr-peak 1624 --threads 8 | grep "light level" | sed "s/^ */$b, PIXL at 2 stops: /"
    raw $T/pixl-h2.png $T/a.raw png u16 16; raw $D/$b.libavif-h2.png $T/b.raw png u16 16
    echo "$b, HDR at 2 stops, PIXL against libavif: $($T/rawcmp $T/a.raw $T/b.raw 3 u16)" ;;
  esac
done
rm -f $T/*.raw $T/pixl-h2.png
