#!/bin/sh
# Fetch the spectral data the colour harness reads (tests/colour_accuracy.rs,
# tools/colorfit), each file pinned to its SHA-256. Provenance, licences and
# citations: tests/colour/README.md.
#
# Nothing here is committed or shipped: the files land beside this script and
# are git-ignored, and CI caches them. A test whose file is missing fails,
# naming this script; it never skips.
#
#   sh tests/colour/fetch.sh
set -eu
cd "$(dirname "$0")"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch <file> <url> <sha256>
fetch() {
  if [ -f "$1" ] && [ "$(sha256 "$1")" = "$3" ]; then return; fi
  echo "fetching $1"
  curl -L --fail --silent --show-error -o "$1.part" "$2"
  got="$(sha256 "$1.part")"
  if [ "$got" != "$3" ]; then
    echo "checksum mismatch for $1: $got" >&2; rm -f "$1.part"; exit 1
  fi
  mv "$1.part" "$1"
}

# rawtoaces-data (Academy Software Foundation), v1.1.0's commit: camera
# spectral sensitivities, the 190 training reflectances, ISO 7589 studio
# tungsten, the CIE 1931 2° observer. Apache-2.0 (the CMF file: CC BY 4.0).
R2A=https://raw.githubusercontent.com/AcademySoftwareFoundation/rawtoaces-data/e9b8503cf8a0641f40e5345d9757bde60c15f423
fetch rawtoaces-data-LICENSE "$R2A/LICENSE" \
  c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4
fetch cmf_1931.json "$R2A/data/cmf/cmf_1931.json" \
  4f289294876d64a96092a1e567bb95a3e6dcd4caa2e5eb26b3be8ace0d9420a8
fetch iso7589_stutung_380_780_5.json "$R2A/data/illuminant/iso7589_stutung_380_780_5.json" \
  a7d45a5a98ab7c8fad8ab8370641658a84e497b71c66e70db7b480ca52b25953
fetch training_spectral.json "$R2A/data/training/training_spectral.json" \
  1b63cc85f7cf521bf80450fc60172a424a551cc690fdb05313b2cfa7aaa66da1
# Every camera rawtoaces-data measures (52, each file Apache-2.0 by its own
# header), as `<file> <sha256>` pairs.
while read -r file sum; do
  fetch "$file" "$R2A/data/camera/$file" "$sum"
done <<'CAMERAS'
ARRI_D21_380_780_5.json 46637f7c575c6bcc93748d9e919d1e6583d4141d12fb85153ef269c1ac9234b2
Arashi_Vision_Insta360_X5_380_780_5.json c1bcb19c925dc6819d36e4cac425e18898198c664ee8e74fe555516d9400f8fa
Canon_Digital_Rebel_XTi_380_780_5.json ea37526e815170e836bc920f7967266cef384ef831dd11fc0c992aff59561783
Canon_EOS-1D_X_Mark_II_380_780_5.json 719e12a54d7eb467351ea166401d9a76c2a4faa0c31ae08d53ab18648d61f0a2
Canon_EOS-1Ds_Mark_III_380_780_5.json 337420bff14a676aec6ffe7378e083fc22d1cf01237236cb3bd66ca7c8f2fe7a
Canon_EOS-1Ds_Mark_II_380_780_5.json f2b356ba91c51bd570db478f4dfce8d4a951b3cb8ff0dc8a539ee75a17436e1f
Canon_EOS_100D_380_780_5.json a6a160d617f531430df9ee0d18dc7c84613a953a89f94e90e4b32c665fe898b9
Canon_EOS_200D_380_780_5.json f9aaa157bf8c1499990b0c56f4f78636da650b6f4ef3fbfc6fd2a02daf7bcebc
Canon_EOS_200D_II_380_780_5.json 74eae917669a1791037861ab52ff43f7c22796d200964476cab1cfa21b3c6b7e
Canon_EOS_5DS_380_780_5.json f624c3a2b90d4986070939c9d2ee3ed4d61100e123724e3090a5024dee533091
Canon_EOS_5D_380_780_5.json cbb73ad5103aeb9a5f182b56c14e665af3036de02ad8493207d94085bb067d1d
Canon_EOS_5D_Mark_III_380_780_5.json d8f9db387399dd6611edf5d1660764cf7b78f402e0a9bb68eeea9cdc64628e88
Canon_EOS_5D_Mark_II_380_780_5.json 3dd2394e07f00c3fff51de631394ff67b4b72463657f4383ac14855969b93c14
Canon_EOS_5D_Mark_IV_380_780_5.json c3d5bc6a271fa2d0270386e27aa5dcf258c64223322a1730b03815497375be29
Canon_EOS_600D_380_780_5.json 9a4700eb7228c7731bcb4e92a3dae75a510dbbf1308d7f6fcb8ec7199e3d1adc
Canon_EOS_M_380_780_5.json ceb7015727f88e13bcb486e688c1aefa5c7eae1e24fc0873c84d03f23a096686
Canon_EOS_R10_380_780_5.json 288a0398decdf65699c5c88a2dc48644dcd7389bb1d922969ac1e773ba18a282
Canon_EOS_R5_380_780_5.json 6d35746dc44a3e44f3cf7939e957c15bc3f3c62b07a674749b42c140fc00df29
Canon_EOS_R5m2_380_780_5.json b58e96628aa2021eecb2bd3965dfe4fcc2af9a6543a35c739f0247f0687d705b
Canon_EOS_R6_380_780_5.json 8ff0f7329084addeafa433c832aec6e13c5125e7373cec34b4c7d42dfcb8eceb
Canon_EOS_R6m2_380_780_5.json 6819e47131dfdb1836f32970017aed7b7baa4889553936c23065dfabbb527d5d
Canon_EOS_RP_380_780_5.json ed3df43361ff0f6e32075f544b0c72ad180e00234fb8c02d12c323c6c932cf7c
Canon_EOS_R_380_780_5.json 94069a205897ee46426e79816cca82cef641ed2ef5b4a5d1e94fbe89cacaa362
Canon_PowerShot_S90_380_780_5.json 30da0d87505d58f63df9f165fca4b4d76aefc9c77b3a07fc97a872a3d273c5fa
Fujifilm_GFX_100_380_780_5.json d47bd7ec461fb9b0af29c248d5a1446df3db930d1f8e899debedf871b4d0939a
Fujifilm_X-T3_380_780_5.json 2492e22b84228497c6602d279471cd8668eda3fb9673bc7bfa38e0c5d3b05c1e
Fujifilm_X-T4_380_780_5.json e36299929d3d307aed599085d571a04373fe67d08c7058ee9def9bb66892d16f
Hasselblad_L1D-20c_380_780_5.json 9485b3f9783a4bb78aadfa141cd64562f930d08a35c0862567a7b44a443b19ff
Hasselblad_L2D-20c_380_780_5.json 5f46bc969ececb7e020cec091471cae264cbff95228febd57cfde753ff5aa95e
Nikon_D200_380_780_5.json 872cacb38513d81a332eb49731b4a98ba521c539e04685453318cd10d36db94b
Nikon_D3300_380_780_5.json c8b1ef05410719227066d4e214a949a867ff1d61ec12927cfd88b9c1a2bc3efc
Nikon_D5100_380_780_5.json 0800c28a35256c1efd7039acff31064f7a778ee040f99fedcd0f13f393bb3ee4
Nikon_D5300_380_780_5.json a48420e76ccfcb60f8d0cad76dd64787e9416d44f71c99ce200a13776c6a9e29
Nikon_D7000_380_780_5.json 4002530a868b45d11ddc2e11b8db144ae2011efdda04d25ff10a2f006494ed95
Nikon_D700_380_780_5.json 28d4e1d91335bf2aa4d0486afe3abd676e856ba904c9c31715c9b2d172b4a211
Nikon_D70_380_780_5.json 8fb861c9aeae2a338931edc2358ecaf99e154e0afe5f75167aebe6378110ba1b
Nikon_D800E_380_780_5.json 8e8bd2ee474db73361bc4f37937966376ddc6dbcb19fd42dc63fa91bdb93ec40
Nikon_D810_380_780_5.json fe768979da5b732f3a9974ed04cc81d7446ee27500893bf456207624008d1206
Nikon_D850_380_780_5.json 8a22f9092a4c19fc128f3f8fb0dae6d5e67e17b5d9c01f646024efaacdbed9d0
Nikon_Z_f_380_780_5.json 0fafdf21d42b5873e2d2db77bfbb075120e01697111944d12ff0529ac44d3943
Panasonic_DC-GX9_380_780_5.json b354d7fb9b3df822e053505e784b9fbede21f0f5ae4c30e8c899497e826b3bb7
Sony_DSC-RX100M4_380_780_5.json 73d081a99f4d7576a6cef75efb82ebb8398f5879ff7eb34d07c2aa30ab7e53bb
Sony_ILCE-6400_380_780_5.json 9d44a700c154bc6fcdc63f2e8c8af7f1758e3181a0ccbf374b85461c8fc5fde6
Sony_ILCE-7CM2_380_780_5.json 4d8843e19d7dd85099d7533e12db638c91586651102095ebc6319ce297fcb399
Sony_ILCE-7M3_380_780_5.json c6006a237e63e530bf23e4a8b000dce6875305c9c24e54d1410bbbbb8654195f
Sony_ILCE-7M4_380_780_5.json f7a8dc024ef923820c9d26ef4c31dd48deb28f0ea25cf70dd5a1bce3623576f8
Sony_ILCE-7RM2_380_780_5.json 3a3d6650421e6ba835780b8879b885712d2d4f179788899ba0d735c619c5065c
Sony_ILCE-7RM3_380_780_5.json 0359aad186a62ba8be765416c0fc764d9905aa47062961e8a2d447b02e349fa8
Sony_ILCE-7RM4_380_780_5.json 2e2efe8ca7b92ba65e54029e751d8e363ba1e40dec513fd8d65f9357bc592033
Sony_ILCE-7SM2_380_780_5.json 14570ed48d5e93d75433a96f3402398aa5f341f14ac5f6421440f7f97ea1b493
Sony_ILCE-7SM3_380_780_5.json de172c494bce62a65681d5451d13f34c3c6809663f07ec50d894acbd5a777d17
Sony_ILCE-9_380_780_5.json 60a9d16df752934ff0079667b7d1518228e941ca72a134e4914421667fce18d4
CAMERAS

# The CIE's open-access datasets (CIE 015:2018), CC BY-SA 4.0, each cited by
# its DOI in README.md: the daylight components S0/S1/S2, the LED series, the
# fluorescent series.
CIE=https://files.cie.co.at/Publications-datasets
fetch CIE_illum_Dxx_comp.csv "$CIE/CIE_illum_Dxx_comp.csv" \
  4056cf7c1afb23fb8820ff9cbc383a80005acdffe1c0a6945c6032616e08c6be
fetch CIE_illum_LEDs.csv "$CIE/CIE_illum_LEDs.csv" \
  6147313bd1ec570ef308df222e1fe1e58115fde1ad0a7d4ba91fb9dcb776b267
fetch CIE_illum_FLs.csv "$CIE/CIE_illum_FLs.csv" \
  24303adacbfee5e19b2123ea2c3208a993577a054abaf55ea7e19517f98e4d55

# Sharma, Wu and Dalal (2005): the CIEDE2000 test pairs, from the authors'
# page.
fetch ciede2000testdata.txt \
  "https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt" \
  44aebb39107128328add54fbef5ac8ee89909e50508f448a1580adea2058a4b8
