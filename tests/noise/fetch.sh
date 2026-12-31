#!/bin/sh
# Fetch SIDD's sRGB validation blocks (1280 pairs of 256 × 256, real
# smartphone noise and its ground truth) for the real-noise measurement in
# tests/ai_pending.rs. Provenance and licence: tests/noise/README.md.
#
# Nothing here is committed or shipped: the files land beside this script and
# are git-ignored. A test whose file is missing fails, naming this script.
#
#   sh tests/noise/fetch.sh
set -eu
cd "$(dirname "$0")"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

GT=0f0246417379beb52ac1ce6779ccb3f669440749e69ff82bc3f50223092340f6
NOISY=e7d2c94757629f6b9d9cebecb4795a6d87fcc6e25de88e18c14aaa057ad41105
if [ -f sidd_val_gt.mdb ] && [ "$(sha256 sidd_val_gt.mdb)" = "$GT" ] &&
   [ -f sidd_val_noisy.mdb ] && [ "$(sha256 sidd_val_noisy.mdb)" = "$NOISY" ]; then
  exit 0
fi

# NAFNet's packaging of the validation set (docs/SIDD.md at NAFNet 2b4af71:
# "Download the evaluation data (in lmdb format)"), a zip of two LMDB
# databases whose values are the blocks as PNG.
echo "fetching the SIDD validation zip"
curl -L --fail --silent --show-error -o sidd_val.zip.part \
  "https://drive.usercontent.google.com/download?id=1gZx_K2vmiHalRNOb1aj93KuUQ2guOlLp&export=download&confirm=t"
got="$(sha256 sidd_val.zip.part)"
if [ "$got" != 82b25f54ca4682453bef40c895e7fa9a0b9ead11c8f388d5b4ac6a77fcd0892f ]; then
  echo "checksum mismatch for the SIDD validation zip: $got" >&2; rm -f sidd_val.zip.part; exit 1
fi
unzip -p sidd_val.zip.part SIDD/val/gt_crops.lmdb/data.mdb > sidd_val_gt.mdb
unzip -p sidd_val.zip.part SIDD/val/input_crops.lmdb/data.mdb > sidd_val_noisy.mdb
rm -f sidd_val.zip.part
[ "$(sha256 sidd_val_gt.mdb)" = "$GT" ] || { echo "sidd_val_gt.mdb: checksum mismatch" >&2; exit 1; }
[ "$(sha256 sidd_val_noisy.mdb)" = "$NOISY" ] || { echo "sidd_val_noisy.mdb: checksum mismatch" >&2; exit 1; }
