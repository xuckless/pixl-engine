#!/bin/sh
# Build tests/images/ultrahdr_test.jpg with the reference encoder, and its
# reference decode, from PIXL's own HDR and SDR fixtures.
#
#   sh tests/fixtures/make_ultrahdr.sh <path to a libultrahdr build>
#
# Run inside the dev container (localhost/pixl-dev), from the repository root,
# after `cargo build --profile ci --example pixl`. The
# libultrahdr build is google/libultrahdr at tag v2.0.2 (commit
# e5f5a022fe96fc4dc2ee35c19f733a50df807abe), configured with
# -DUHDR_BUILD_DEPS=OFF against the container's libjpeg-turbo.
#
# The HDR intent is tests/images/pq_test.heic (PQ, BT.2020) and the SDR intent
# tests/images/sfsfs.png (sRGB) — the picture the PQ fixture was made from —
# both brought to 600×262 by PIXL and handed to ultrahdr_app as raw
# rgba1010102 (PQ, full range) and rgba8888. The gain map is one channel at
# half resolution. The reference decode is ultrahdr_app's own rendition of
# the file at full boost, as PQ rgba1010102.
set -eu
UHDR="$1"
W=600
H=262
OUT=tests/images
TMP=$(mktemp -d)
PIXL=${PIXL:-./target/ci/examples/pixl}

$PIXL convert tests/images/pq_test.heic "$TMP/hdr.u16" --input heif \
    --encode pixels --sample u16 --depth 16 --exact $W $H --threads 8 >/dev/null
$PIXL convert tests/images/sfsfs.png "$TMP/sdr.rgba" --input png \
    --encode pixels --sample u8 --depth 8 --channels 4 --exact $W $H --assign srgb --threads 8 >/dev/null

# 16-bit PQ RGB (little-endian) → rgba1010102: R in bits 0–9, G 10–19,
# B 20–29, alpha 3 in 30–31, little-endian words.
perl -e '
    local $/; open(my $in, "<:raw", $ARGV[0]) or die; my $d = <$in>;
    open(my $out, ">:raw", $ARGV[1]) or die;
    my @v = unpack("v*", $d);
    for (my $i = 0; $i < @v; $i += 3) {
        my ($r, $g, $b) = map { int(($_ * 1023 + 32767) / 65535) } @v[$i .. $i + 2];
        print $out pack("V", $r | ($g << 10) | ($b << 20) | (3 << 30));
    }' "$TMP/hdr.u16" "$TMP/hdr.rgba1010102"

LD_LIBRARY_PATH="$UHDR" "$UHDR/ultrahdr_app" -m 0 \
    -p "$TMP/hdr.rgba1010102" -a 5 -t 2 -C 2 -R 1 \
    -y "$TMP/sdr.rgba" -b 3 -c 0 \
    -w $W -h $H -q 95 -Q 95 -M 0 -s 2 -z "$OUT/ultrahdr_test.jpg"
LD_LIBRARY_PATH="$UHDR" "$UHDR/ultrahdr_app" -m 1 -j "$OUT/ultrahdr_test.jpg" \
    -o 2 -O 5 -z "$OUT/ultrahdr_test.pq1010102.raw"
rm -rf "$TMP"
sha256sum "$OUT/ultrahdr_test.jpg" "$OUT/ultrahdr_test.pq1010102.raw"
