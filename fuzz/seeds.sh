#!/bin/bash
# The fuzzers' seeds, one directory per target under fuzz/seeds/ (git-ignored).
#
# - raw: the head of every fetched RAW and DNG (tests/raws, run
#   tests/raws/fetch.sh first) and the fixtures' RAWs, cut to the RAW
#   fuzzers' max_len: the container's directories and the image data's first
#   rows, which is what the parsers read.
# - the formats: small files made from tests/images by the engine's own CLI
#   (the `pixl` example, `PIXL=<path to it>`), metadata kept, in every sink
#   and a few of each sink's variants; the small fixtures as they are (the
#   gain-map JPEGs, the PQ/HLG and iPhone HEICs); the heads of the
#   private iPhone corpus where present (tests/heic), which hold the boxes.
# - exif: the TIFF seeds (EXIF is a TIFF directory) and the head of each
#   JPEG's APP1 EXIF block.
# - icc: the profiles the engine writes into JPEGs (each APP2 block), and
#   docs/pixlrgb's.
# - cube: a 3D and a 1D table, with a title, comments and a domain.
# - embedding: a whole small embedding in the format of src/ai/embedding.rs.
# - jpeg_reconstruct: the JPEG seeds.
# - grade: eight bytes (the frame's size, the path, the seed) and a grade's
#   JSON, for each of fuzz/grade-seeds/ (committed; tests/sanity.rs holds
#   them to `Grade`'s JSON).
# - png, psd, gif, svg, lottie, pdf, flac, expr, dcp, project_json, gltf, eps: the small committed inputs
#   under fuzz/parser-seeds/ (the layered PSD/PSB, GIF, SVG, PDF, expression,
#   DCP and project JSON shapes). The layered-TIFF seeds are copied into the
#   TIFF directory beside the single-page seeds the CLI makes.
#
# Usage: seeds.sh [raw max_len]. Without PIXL only the raw, committed and
# synthetic seeds are made.
set -euo pipefail
# PIXL may be relative to the caller's directory; this script moves into fuzz/.
if [ -n "${PIXL:-}" ]; then PIXL=$(realpath "$PIXL"); fi
cd "$(dirname "$0")"
LEN=${1:-1048576}
IMG=../tests/images
S=seeds
mkdir -p $S/raw $S/jpeg $S/png $S/heif $S/jxl $S/webp $S/tiff $S/exif $S/icc \
    $S/cube $S/embedding $S/jpeg_reconstruct $S/grade \
    $S/jbig2 $S/jpx $S/type1 $S/cmap \
    $S/psd $S/gif $S/svg $S/lottie $S/pdf $S/flac $S/expr $S/dcp $S/project_json $S/gltf $S/eps

# The committed parser seeds, copied into their target seed directories. The
# layered TIFFs join $S/tiff, which decode_tiff and tiff_layers both read.
PARSER_SEEDS=parser-seeds
cp "$PARSER_SEEDS"/jpeg/* "$S/jpeg/"
cp "$PARSER_SEEDS"/png/* "$S/png/"
cp "$PARSER_SEEDS"/psd/* "$S/psd/"
cp "$PARSER_SEEDS"/gif/* "$S/gif/"
cp "$PARSER_SEEDS"/tiff_layers/* "$S/tiff/"
cp "$PARSER_SEEDS"/svg/* "$S/svg/"
cp "$PARSER_SEEDS"/lottie/* "$S/lottie/"
cp "$PARSER_SEEDS"/pdf/* "$S/pdf/"
# Encrypted ones, which open with the empty user password: where qpdf is.
if command -v qpdf >/dev/null; then
    qpdf --encrypt "" owner 256 -- "$PARSER_SEEDS"/pdf/basic.pdf "$S/pdf/aes256.pdf"
    qpdf --encrypt "" owner 128 --use-aes=y -- "$PARSER_SEEDS"/pdf/basic.pdf "$S/pdf/aes128.pdf"
else
    echo "qpdf absent: no encrypted PDF seeds" >&2
fi
cp "$PARSER_SEEDS"/flac/* "$S/flac/"
cp "$PARSER_SEEDS"/expr/* "$S/expr/"
cp "$PARSER_SEEDS"/dcp/* "$S/dcp/"
cp "$PARSER_SEEDS"/project_json/* "$S/project_json/"
cp "$PARSER_SEEDS"/gltf/* "$S/gltf/"
cp "$PARSER_SEEDS"/eps/* "$S/eps/"

# The PDF image decoders: the tests' reference vectors.
cp ../tests/vectors/pdf/*.j2k $S/jpx/
# Page 1 of the standard's sample: size 64 x 56, 35 bytes of globals.
{ printf '\x08\x07\x23'; head -c 400 ../tests/vectors/pdf/t88-annex-h.jb2 | tail -c +14; } \
    > $S/jbig2/annex-h-1

# The grade seeds: a 17 × 9 frame on either path, before the JSON.
for f in grade-seeds/*.json; do
    for path in 0 1; do
        { printf '\x10\x08\x0'"$path"'\x01\x62\x61\x5a\x07'; cat "$f"; } \
            > "$S/grade/$(basename "$f" .json)-$path"
    done
done

for f in ../tests/raws/*.* $IMG/*.CR2 $IMG/*.RAF; do
    case "$f" in *.sh|*.md|*'*'*) continue ;; esac
    head -c "$LEN" "$f" > "$S/raw/$(basename "$f")"
done

# The cube tables.
cat > $S/cube/identity3.cube <<'EOF'
TITLE "identity # three"
# a comment
DOMAIN_MIN 0 0 0
DOMAIN_MAX 1 1 1
LUT_3D_SIZE 2
0 0 0
1 0 0
0 1 0
1 1 0
0 0 1
1 0 1
0 1 1
1 1 1
EOF
cat > $S/cube/shaper.cube <<'EOF'
LUT_1D_SIZE 3
DOMAIN_MIN -0.5 0 0
DOMAIN_MAX 2 1 1.5
0 0 0
0.6 0.5 0.4
1 1 1
EOF

# An embedding: a 4 × 3 frame on a 4 × 4 grid, one 2 × 2 tensor, no guide,
# its checksum over everything before it.
le32() { printf "\\x$(printf %02x $(($1 & 255)))\\x$(printf %02x $((($1 >> 8) & 255)))\\x$(printf %02x $((($1 >> 16) & 255)))\\x$(printf %02x $((($1 >> 24) & 255)))"; }
{
    printf 'PIXLEMB\0'; le32 2; le32 0
    head -c 33 /dev/zero   # the encoder: a file (0) and its digest
    le32 4; le32 3
    printf '\x01\x00\x00'
    le32 4; printf 'sRGB'
    le32 4; le32 4; le32 0; le32 0; le32 4; le32 3
    le32 1; le32 1; printf 'x'; le32 2; le32 2; le32 2
    head -c 16 /dev/zero
} > $S/embedding/body
{
    cat $S/embedding/body
    printf "$(sha256sum $S/embedding/body | cut -c1-64 | sed 's/../\\x&/g')"
} > $S/embedding/small.emb
rm $S/embedding/body

if [ -z "${PIXL:-}" ]; then
    echo "PIXL unset: only the raw, committed and synthetic seeds were made" >&2
    exit 0
fi

# Small files from the fixtures, in every sink.
small() { # source input out encode-args…
    local src=$1 input=$2 out=$3
    shift 3
    "$PIXL" convert "$src" "$out" --input "$input" --threads 4 "$@" > /dev/null
}
for src in jpeg_test.jpeg:jpeg:0.04 png_test.png:png:0.03 \
    test222.png:png:0.5 heic_test.heic:heif:0.06; do
    IFS=: read -r file input scale <<< "$src"
    b=${file%.*}
    small $IMG/$file $input $S/jpeg/$b.jpg --scale $scale --encode jpeg --depth 8 --channels 3
    small $IMG/$file $input $S/jpeg/${b}_q30.jpg --scale $scale --encode jpeg --quality 30 --depth 8 --channels 3
    small $IMG/$file $input $S/png/$b.png --scale $scale --encode png
    small $IMG/$file $input $S/png/${b}_rgba.png --scale $scale --encode png --channels 4
    small $IMG/$file $input $S/png/${b}_p3.png --scale $scale --encode png --color p3
    small $IMG/$file $input $S/heif/$b.avif --scale $scale --encode avif --quality 60 --speed 9 --channels 3 --depth 8
    small $IMG/$file $input $S/heif/${b}_10.avif --scale $scale --encode avif --bit-depth 10 --chroma 444 --speed 9 --channels 3 --depth 16
    small $IMG/$file $input $S/heif/${b}_alpha.avif --scale $scale --encode avif --speed 9 --channels 4 --depth 8
    small $IMG/$file $input $S/heif/${b}_grid.avif --scale $scale --encode avif --speed 9 --avif-tile 64 --chroma 444 --channels 3 --depth 8
    small $IMG/$file $input $S/jxl/$b.jxl --scale $scale --encode jxl-lossy --effort 3
    small $IMG/$file $input $S/jxl/${b}_lossless.jxl --scale $scale --encode jxl-lossless --effort 1
    small $IMG/$file $input $S/webp/$b.webp --scale $scale --encode webp --depth 8 --channels 3
    small $IMG/$file $input $S/webp/${b}_lossless.webp --scale $scale --encode webp --lossless --depth 8 --channels 4
    small $IMG/$file $input $S/tiff/$b.tif --scale $scale --encode tiff
done
# A JPEG for the bitstream copy, and a JXL that can give it back.
small $S/jpeg/jpeg_test.jpg jpeg $S/jxl/repack.jxl --encode jxl-repack
# The HDR and gain-map fixtures as they are, and the iPhone corpus's heads.
cp $IMG/ultrahdr_test.jpg $IMG/apple_gainmap_new.jpg $IMG/apple_gainmap_old.jpg $S/jpeg/
cp $IMG/pq_test.heic $IMG/hlg_test.heic $IMG/iphone_gainmap.heic $S/heif/
for f in ../tests/heic/*.heic; do
    [ -e "$f" ] && head -c 1048576 "$f" > "$S/heif/$(basename "$f")"
done
# PQ and HLG in the sinks that carry them.
small $IMG/pq_test.heic heif $S/png/pq.png --encode png --depth 16
small $IMG/hlg_test.heic heif $S/jxl/hlg.jxl --encode jxl-lossless --depth 16

cp $S/jpeg/*.jpg $S/jpeg_reconstruct/
cp $S/tiff/*.tif $S/exif/

# Each APP2 ICC profile and APP1 EXIF block of the JPEG seeds, by their
# markers' offsets: the segment's length is the two bytes before them.
segment() { # file marker-text skip out
    local off len
    off=$(grep -obUaF "$2" "$1" | head -1 | cut -d: -f1) || return 0
    [ -n "$off" ] || return 0
    len=$(od -An -tu1 -j $((off - 2)) -N2 "$1" | awk '{print $1 * 256 + $2}')
    # dd, not tail | head: head closing the pipe early is a SIGPIPE under pipefail.
    dd if="$1" of="$4" bs=1 skip=$((off + $3)) count=$((len - 2 - $3)) status=none
}
for f in $S/jpeg/*.jpg; do
    b=$(basename "$f" .jpg)
    segment "$f" ICC_PROFILE 14 $S/icc/$b.icc
    segment "$f" Exif 6 $S/exif/$b.exif
done
for f in ../docs/pixlrgb/*.icc; do
    [ -e "$f" ] && cp "$f" $S/icc/
done
find $S -type f -empty -delete
for d in $S/*/; do echo "$(ls "$d" | wc -l) $d"; done
