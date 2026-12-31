#!/bin/sh
# Fetch what the model tests (tests/ai.rs) need and nothing else, each file
# pinned to an upstream revision and checked against its SHA-256. The pins are
# bindings/models/roster.json's; tests/models_manifest.rs holds the two equal:
#   * realesr_general_x4v3.onnx realesr-general-x4v3 (CoderViking/realesr-general-x4v3-onnx, BSD-3-Clause)
#   * drunet_color.onnx         DRUNet colour denoiser, RGB + a σ/255 plane
#                               (synthscript/drunet-color-onnx, MIT; weights KAIR, MIT)
#   * u2netp.onnx               U²-Netp salient-object masks (xuebinqin/U-2-Net, Apache-2.0),
#                               the ONNX files rembg (MIT) publishes
#   * bpe_simple_vocab_16e6.txt.gz  CLIP's BPE merges, SAM 3's tokenizer (facebookresearch/sam3,
#                               SAM License; the token fixture is sam3_tokens.json)
#   * sam2.1_hiera_tiny.encoder.onnx, sam2.1_hiera_tiny.decoder.onnx  SAM 2.1 Hiera-Tiny, the
#                               box/click segmenter (facebookresearch/sam2, Apache-2.0), as
#                               vietanhdev's samexporter exported it (MIT); upstream ships them
#                               in one zip, so they are re-hosted unchanged on `models-r1`
#   * sam2.1_hiera_base_plus.encoder.fp16s.onnx, sam2.1_hiera_base_plus.decoder.onnx  SAM 2.1
#                               Hiera-Base+, the same way, but the encoder's weights stored as
#                               float16 (export/fp16_storage.py: 277 MB → 139 MB, over the
#                               package cap otherwise)
#   * onnxruntime/              Microsoft's prebuilt ONNX Runtime for this platform
#   * fbcnn_color_blind_fp16s.onnx (weights stored as
#     float16, computed in float32: export/fp16_storage.py), nafnet_gopro_w32.onnx,
#     realesr_general_wdn_x4v3.onnx: PIXL's own exports (tests/models/export/),
#     from this repository's release `models-r1`.
#   * nafnet_sidd_w32.onnx, span_x4_ch48.onnx, migan_512_places2.onnx, pmrid.onnx,
#     demosaicnet_bayer.onnx, demosaicnet_xtrans.onnx: PIXL's exports on `models-r1`
#     (Pass 91: "all six"): MI-GAN, the shipped inpainter since
#     LaMa's retirement, and SPAN, the shipped clean-source ×4 since Pass 95a; NAFNet SIDD
#     for tests/ai_pending.rs, PMRID and demosaicnet as fixtures until Passes 46 and 48.
#   * pixl_demosaic_v1_bayer.onnx, pixl_demosaic_v1_xtrans.onnx, pixl_enhance_v1.onnx:
#     PIXL's own models (0.20.0), Apache-2.0, on `models-r1` (tests/ai_pixl_v1.rs).
#   * SAM 3 (sam3_image_encoder_fp16.onnx, sam3_text_encoder_fp16.onnx, sam3_decoder.onnx)
#     and EfficientSAM3 EV-M (efficientsam3_ev_m_{image_encoder,text_encoder,decoder}.onnx):
#     PIXL's exports, on-demand downloads hosted on Hugging Face
#     (xuckless/pixl-sam3-onnx, xuckless/pixl-efficientsam3-onnx; SAM License),
#     pinned to a commit. **Opt-in only**: SAM 3 is 1.7 GB and EfficientSAM3
#     0.38 GB, and only tests/segment_concept.rs (every test #[ignore], run by hand) reads
#     them, so CI never downloads them:
#       PIXL_FETCH_SAM3=1 sh tests/models/fetch.sh
#       PIXL_FETCH_EFFICIENTSAM3=1 sh tests/models/fetch.sh
#   * depth_anything_v2_small_fp16.onnx: the shipped depth model since Pass 95a, and
#     birefnet_lite.onnx, an on-demand download (never a package): from pinned
#     onnx-community revisions (4472b73; BiRefNet lite's de15b22, byte-identical to
#     the author's v1 release asset, decision 47), for tests/ai_pending.rs.
#
# The roster's `retired` models (u2net, sam2-1-hiera-small, fbcnn-color-qf,
# realesr-general-x4v3-fp16w, nafnet-reds-w64, lama;
# real-esrgan-x2plus and scunet-color-real, 2026-10-07) are not fetched: no
# test runs them. Each is kept locally as a distillation teacher,
# outside this repository.
#
# The synthetic models in synthetic/ are committed and need nothing fetched.
# Everything else lands beside this script and is git-ignored. The tests fail,
# naming this script, when a file is missing; they never skip.
#
#   sh tests/models/fetch.sh             everything but the opt-in phrase models
#   sh tests/models/fetch.sh --runtime   ONNX Runtime only (the synthetic tests)
#   sh tests/models/fetch.sh --unit      what `cargo test --lib --features enhance` reads
set -eu
cd "$(dirname "$0")"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch <file> <url> <sha256>
fetch() {
  if [ -f "$1" ] && [ "$(sha256 "$1")" = "$3" ]; then return; fi
  echo "fetching $1"
  curl -L --fail --progress-bar -o "$1.part" "$2"
  got="$(sha256 "$1.part")"
  if [ "$got" != "$3" ]; then
    echo "checksum mismatch for $1: $got" >&2; rm -f "$1.part"; exit 1
  fi
  mv "$1.part" "$1"
}

MODELS_REPO=xuckless/pixl-engine
MODELS_RELEASE=models-r1

# fetch_release <file> <sha256>: an asset of the models release.
fetch_release() {
  fetch "$1" "https://github.com/$MODELS_REPO/releases/download/$MODELS_RELEASE/$1" "$2"
}

# CLIP's BPE merges, which SAM 3's text encoder is tokenized with
# (src/ai/clip_bpe.rs; facebookresearch/sam3, SAM License).
fetch_vocabulary() {
  fetch bpe_simple_vocab_16e6.txt.gz \
    "https://raw.githubusercontent.com/facebookresearch/sam3/2345a4ad109ac29c569da749c91d84f10dc08c40/sam3/assets/bpe_simple_vocab_16e6.txt.gz" \
    924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a
}
if [ "${1:-}" = "--vocabulary" ]; then fetch_vocabulary; exit 0; fi

ORT_VERSION=1.28.2
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)  ORT_ASSET="onnxruntime-osx-arm64-$ORT_VERSION.tgz"
                 ORT_SHA=c4fceacfc53765d0869dc9180c31ec91054d149017a99d1e80ffe28dc79596de ;;
  Linux-x86_64)  ORT_ASSET="onnxruntime-linux-x64-$ORT_VERSION.tgz"
                 ORT_SHA=d7209b8751b27b862b0c76332c2e20e203396edb5dab700ecf4bb485cf147415 ;;
  Linux-aarch64) ORT_ASSET="onnxruntime-linux-aarch64-$ORT_VERSION.tgz"
                 ORT_SHA=f020b3d31106cc7db03889b4a5c21e7c38ce4a09ad26119c11d1ad6d3fa0ec04 ;;
  *) echo "no prebuilt ONNX Runtime $ORT_VERSION for $(uname -s)-$(uname -m); download one by hand into tests/models/onnxruntime/" >&2; exit 1 ;;
esac
if [ ! -f "onnxruntime/VERSION_NUMBER" ] || [ "$(cat onnxruntime/VERSION_NUMBER)" != "$ORT_VERSION" ]; then
  fetch ort.tgz "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/$ORT_ASSET" "$ORT_SHA"
  rm -rf onnxruntime "${ORT_ASSET%.tgz}"
  tar xzf ort.tgz
  mv "${ORT_ASSET%.tgz}" onnxruntime
  rm ort.tgz
fi

fetch_bayer() {
  fetch_release demosaicnet_bayer.onnx 61ca592a53d996a843f7c7354e0b681ae10079347f9441fb3c8419bbebbba8bf
}

if [ "${1:-}" = "--unit" ]; then
  fetch_vocabulary
  fetch_bayer
elif [ "${1:-}" != "--runtime" ]; then
  fetch_vocabulary
  fetch realesr_general_x4v3.onnx \
    "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/c6a971706797c7502945a2b4c4274fce4900d4ab/realesr-general-x4v3.onnx" \
    1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112
  fetch drunet_color.onnx \
    "https://huggingface.co/synthscript/drunet-color-onnx/resolve/a2b9fccfa27b197f44a3876c567f5e48970c44a7/drunet_color.onnx" \
    2ae3ab5eb15daac2ee79be984d584b908ce7f0f60b27be87d005f728c2aa0087
  fetch u2netp.onnx \
    "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx" \
    309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8
  fetch_release fbcnn_color_blind_fp16s.onnx 4638eff82ffbb713b4960c88764005d1b40972ddc3a2109fd0b30c8baab1d578
  fetch_release nafnet_gopro_w32.onnx 53d7bc56d93b6776f9df847bd82feb797195a378d59f3267afcc86fb8a33e2e6
  fetch_release realesr_general_wdn_x4v3.onnx 51b60ab520da64b4c3edb8416acd139313046993d56504caa4843437ca2bfc36
  # The two graphs of vietanhdev/segment-anything-2.1-onnx-models@6a3ac868's
  # sam2.1_hiera_tiny_20260221.zip (sha256 c602cb3f6fd297312a415f885f0df3f0eef9fbb334b069c9d30e828f2ae7c69a).
  fetch_release sam2.1_hiera_tiny.encoder.onnx 667384d1e686de6828b841ac8a24db0fafa2b3452494225f82eeedac56141230
  fetch_release sam2.1_hiera_tiny.decoder.onnx c40f5aa7d37b681cd500481a85d44839fd81c93dce1e86271a2c866470d22105
  # sam2.1_hiera_base_plus_20260221.zip
  # (sha256 389a2b0ba3209e4352887651d794a79e7518b186d85bd640b032ad6d5bee089a): the decoder as
  # it is, the encoder through export/fp16_storage.py --features 1024x1024 --max-relative 0.05.
  fetch_release sam2.1_hiera_base_plus.encoder.fp16s.onnx 0883b98aee673694bc16c69f104cd37a87af6a2ee8961d74afde5dde063647f5
  fetch_release sam2.1_hiera_base_plus.decoder.onnx 94ac44cc552540748c7d9e65d81c2f5b39a32111638d1447d214accfdcdf2064
  # The roster's pending exports (Pass 91), made in export/requirements.txt's toolchain.
  fetch_release nafnet_sidd_w32.onnx 456dc6cbaa357675e94cab5af74610167b8f11cb4528d76107378760a9b215b4
  fetch_release span_x4_ch48.onnx 320753a09ce0ac477d0dc1e033aef6263ff3ba4f53f0e9dfaa0e5410dcd47038
  fetch_release migan_512_places2.onnx 819afffb1c32df2973116378cba7f72311b6841b90323ef07f55b5f5785c7487
  fetch_release pmrid.onnx 22d319e8246f5b10ecda9e0ab01e3abf05eb1084e5bba6a8be3a274045806a89
  fetch_bayer
  fetch_release demosaicnet_xtrans.onnx 0304768201eb14f3a93fb236b6a7375d9ec393541b5f9c1f2e1e97d3755b3477
  # PIXL's own v1 models (0.20.0), exported from its training runs.
  fetch_release pixl_demosaic_v1_bayer.onnx c31ca11b71f43f8a3a212229bcc1d0f9d63cd157879c8a68dc3bd3db6be99945
  fetch_release pixl_demosaic_v1_xtrans.onnx 7e96aa6ab6aaa53cd96ba4a73fcca1392ae4b30bb698ec143d2d39d6f4f2d7ea
  fetch_release pixl_enhance_v1.onnx 6576f6d1a2f4a157f302e47dad66ec42adaf6a448dabc8c1b2d7792e1a88010e
  fetch birefnet_lite.onnx \
    "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/de15b22ba131738a16dff04aab8bdf8dc32e3ac1/onnx/model.onnx" \
    5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333
  # Pass 95e: the named-mask and face models.
  # PIXL's DINOv2 export.
  fetch_release dinov2_vits14_ade20k_linear.onnx fcc2ab760cb33faafff782ac63a5d4fd595513e3f366dec14c90d14a3613dc52
  fetch selfie_multiclass_256x256.onnx \
    "https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/resolve/6db8421a7150ac20558f2c24675078eb3a1a04d0/onnx/model.onnx" \
    35ec1ecd9ee7f85073c99c00020b7f6751b69506eeacf683bc8665f6117f85b0
  fetch face_detection_yunet_2023mar.onnx \
    "https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx" \
    8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
  fetch face_landmarks.onnx \
    "https://huggingface.co/fernandotonon/QtMeshEditor-facemesh-onnx/resolve/32714088ed9830a98df6ee653ad406a3b83ef014/face_landmarks.onnx" \
    d16e5a55e6a480284d468ee32469692464049518c311662ab3956681de31e3e9
  fetch face_blendshapes.onnx \
    "https://huggingface.co/fernandotonon/QtMeshEditor-faceblendshapes-onnx/resolve/495864b0bae88b0b926b8da8cb85f9022ceaa402/face_blendshapes.onnx" \
    37cf54d3ccf671f8936427437a1a0b627799e16f20439de3cc35aa189ad40c66
  fetch depth_anything_v2_small_fp16.onnx \
    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model_fp16.onnx" \
    2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04
  # The phrase models (segment_concept), opt-in: see the header.
  if [ -n "${PIXL_FETCH_SAM3:-}" ]; then
    fetch sam3_image_encoder_fp16.onnx \
      "https://huggingface.co/xuckless/pixl-sam3-onnx/resolve/cca349774d14ab6913245305e64d2d9c0817126e/sam3_image_encoder_fp16.onnx" \
      709e68c56ba6c1e40c0cfa3381b06b29fc358b1281c706e02c1ff45d71dead8c
    fetch sam3_text_encoder_fp16.onnx \
      "https://huggingface.co/xuckless/pixl-sam3-onnx/resolve/cca349774d14ab6913245305e64d2d9c0817126e/sam3_text_encoder_fp16.onnx" \
      2145c1a55137ea64076b441b48a79feaeebdcc6932154c9f702e54702a96eab9
    fetch sam3_decoder.onnx \
      "https://huggingface.co/xuckless/pixl-sam3-onnx/resolve/cca349774d14ab6913245305e64d2d9c0817126e/sam3_decoder.onnx" \
      f6749e7b7a558ab3b16b0ba75075ebe7086003d86d129f8fa831dea727f01a28
  fi
  if [ -n "${PIXL_FETCH_EFFICIENTSAM3:-}" ]; then
    fetch efficientsam3_ev_m_image_encoder.onnx \
      "https://huggingface.co/xuckless/pixl-efficientsam3-onnx/resolve/7e9f0f6857d8cdf22c3baabd41e04750defa59c9/efficientsam3_ev_m_image_encoder.onnx" \
      2ed08306579138120dbf9f1110fd31784d1c20fe1b67fa2187a0a2a6d7c82729
    fetch efficientsam3_ev_m_text_encoder.onnx \
      "https://huggingface.co/xuckless/pixl-efficientsam3-onnx/resolve/7e9f0f6857d8cdf22c3baabd41e04750defa59c9/efficientsam3_ev_m_text_encoder.onnx" \
      3065ea6116f21f6e22bc70a0c041e5da9ae05fdec7b48df953394f5657609590
    fetch efficientsam3_ev_m_decoder.onnx \
      "https://huggingface.co/xuckless/pixl-efficientsam3-onnx/resolve/7e9f0f6857d8cdf22c3baabd41e04750defa59c9/efficientsam3_ev_m_decoder.onnx" \
      16accc22a07ee99c73ef8a14e286ec567f94c116e0d8efa1a3a6c0bc9a2596a8
  fi
fi

echo "runtime: $(ls "$(pwd)"/onnxruntime/lib/libonnxruntime.* | head -1)"
