#!/bin/sh
# Fetch the real RAW and DNG files the LibRaw, DNG and memory tests read
# (tests/libraw.rs, tests/dng.rs, tests/raw_memory.rs), each pinned to
# raw.pixls.us's own SHA-256 and placed in the public domain by its
# contributor (CC0, as raw.pixls.us lists it). Provenance: tests/raws/README.md.
#
# They are not committed (about 330 MB); they land beside this script and are
# git-ignored, and CI caches them. A test whose file is missing fails, naming
# this script; it never skips.
#
#   sh tests/raws/fetch.sh
set -eu
cd "$(dirname "$0")"
MIRROR=https://github.com/xuckless/pixl-engine/releases/download/raws-r1

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch <file> <raw.pixls.us id> <published name> <sha256>
fetch() {
  if [ -f "$1" ] && [ "$(sha256 "$1")" = "$4" ]; then return; fi
  echo "fetching $1"
  url="https://raw.pixls.us/getfile.php/$2/nice/$(printf '%s' "$3" | sed 's/ /%20/g; s/(/%28/g; s/)/%29/g; s/,/%2C/g')"
  # The project's mirror first: raw.pixls.us is one volunteer server, and it
  # does not answer GitHub's machines.
  curl -L --fail --progress-bar -o "$1.part" "$MIRROR/$1" ||
    curl -L --fail --connect-timeout 20 --speed-limit 1000 --speed-time 60 --progress-bar -o "$1.part" "$url"
  got="$(sha256 "$1.part")"
  if [ "$got" != "$4" ]; then
    echo "checksum mismatch for $1: $got" >&2; rm -f "$1.part"; exit 1
  fi
  mv "$1.part" "$1"
}

# The general CR2 fixture, which the suites read as tests/images/raw_test.CR2.
fetch canon_200d.CR2 2428 "Canon - EOS 200D - RAW (3:2).CR2" \
  ffed1191fc4d832f847274a4ec1c5e34e50083a5aeedee3d5dd8a24f707e9ede
cp canon_200d.CR2 ../images/raw_test.CR2
# The noisy ISO 6400 frame tests/images/noisy_*.png were cut from, which
# tests/denoise_export.rs's two by-hand tests develop whole.
fetch canon_x9.CR2 2062 "Canon - EOS Kiss X9 - RAW (3:2).CR2" \
  f50cea4641c97c1154a214a686226ba900002f00f4f844af858ef80b9ec8dea6

# Camera formats (LibRaw).
fetch canon_r6m2.CR3 6408 "Canon - EOS R6 Mark II - 3:2.cr3" \
  51ae1e673d2801d8a54f33dd8669c43034c506e2d355e75b26c0648e2f14a431
fetch canon_r5.CR3 4696 "Canon - EOS R5 - 3:2.CR3" \
  a5f4935e0331cc16003c0b1ab6c657272739e82175557aaae576e78a8262511b
fetch canon_350d_portrait.CR2 1230 "Canon - EOS Digital Rebel XT - RAW (3:2).CR2" \
  4b47ba27c0090efa091aaf99babc76d9a3e6f6f121b443d6c58c3ce7275cd770
fetch nikon_df_portrait.NEF 1387 "Nikon - Df - 12bit 12bit compressed (Lossless) (3:2).NEF" \
  c235099efa19a02f50174dfe473c5d4da1e190d44d9153604486a79cbcf120df
fetch sony_a7m4.ARW 6936 "Sony - ILCE-7M4 - 14bit (3:2).ARW" \
  639a6d4db881f1359e3ea7e1137b314e59417d24e6d4d862b7202111a2c823b2
fetch panasonic_lx7.RW2 7010 "Panasonic - DMC-LX7 - 3:2.RW2" \
  18dfc3877e944020299635a8c2fad61fca2485b1c9b67645a495ee870a86e599
fetch olympus_e410.ORF 1173 "Olympus - E-410 - 16bit (4:3).ORF" \
  b545f3d831275d7febb1d02bfa22b03078eeff27fcb4c5be6806e89857bb1ed7

# Large sensors (Pass 6c's memory budget) and a file of two frames.
fetch sony_a7r4.ARW 3480 "Sony - ILCE-7RM4 - 14bit 14bit compressed (3:2).ARW" \
  e6dafe42643f69ab9d1fd00414b7a1f5104df354bb589201600ac934b29b5e4a
fetch fujifilm_gfx100s.RAF 4497 "Fujifilm - GFX100S - 14bit 14bit compressed (4:3).RAF" \
  1be3e443b42a1ed2a5607eb25013bd06bc6da2bb86bac0a1220cbe82338dac50
fetch canon_r5_dualpixel.CR3 4691 "Canon - EOS R5 - RAW, 1.6 crop, dual-pixel (3:2).CR3" \
  10a1116bd00e92314b09382b403f76706b1eeab3ce33234a6c75fe25ed289756

# DNG files.
fetch pentax_kx.DNG 830 "Pentax - K-x - 12bit (3:2).DNG" \
  7a594b66b54f99bb5aba4627c78abfc41213d6911ea54e4f5d2dd6c8505f6968
fetch leica_m9.DNG 753 "Leica - M9 - 8bit 8bit compressed (3:2).DNG" \
  d1d162fce62210b8951c862189a6098329b5163b7f7492dc397c6e53bba04239
fetch leica_monochrom.DNG 1087 "Leica - M Monochrom (Typ 246) - 12bit (3:2).DNG" \
  3fb74d1fc402daaa48a9c3f1d6279d7e85fb58dfdaf816f036927d49ab228977
fetch adobe_lossy_cfa.DNG 1023 "Adobe DNG Converter - Canon EOS 5D Mark III - Lossy JPEG compression (3:2).DNG" \
  159326856c29073e845c3c5a9ecf98c6474f43ca15798a88ad5e2baecd0664b7
fetch adobe_lossy_rgb.DNG 1033 "Adobe DNG Converter - Canon EOS 5D Mark III - Lossy JPEG compression, rgb (3:2).DNG" \
  b22f1e36331f679abb8b13e433b9bbde3988723adf10fee7aa0dda6381016a98
fetch iphone12pro_proraw.DNG 4264 "Apple - iPhone 12 Pro - 8bit (4:3).DNG" \
  e91e77a4533ed7cce551d83330676ea5c47dd5e55fb38adda7819366afdbdfc2
fetch sigma_fp_12bit.DNG 7278 "Sigma - fp - 12bit (16:9).DNG" \
  99bcffd118630af5cf5712eeac6832045420311fe258094e3489b94c8d51236a

# DNG opcodes on the mosaic (Pass 60): a phone's lens shading as four
# GainMaps in OpcodeList2, and bad pixels marked by FixBadPixelsConstant in
# OpcodeList1.
fetch google_pixel6pro.dng 5961 "Google - Pixel 6 Pro - 16bit (4:3).dng" \
  3a859e917a91698a3e15ce3b3721a48a1fb1296873e0697d3bf7c2793297200d
fetch canon_sx130_chdk.DNG 5126 "Canon - PowerShot SX130 IS - 12bit 12bit CHDK ver. 1.5.1 (4:3).DNG" \
  213eb921a08120f3163a89936036de6a8c5840562a22c7e5875f65560889c936

echo "tests/raws: all files present and checked"
