# PIXL model roster: candidates to ship (researched 2026-09-28)

Scope: permissively licensed (MIT / Apache-2.0 / BSD) ONNX models for an Electron app that may be distributed without its source. The app calls them through `ort` 2.0.0-rc.13 with load-dynamic.
Companion files with more detail: `runtime.md` (ONNX Runtime and DirectML) and `sam_depth.md` (SAM family and depth), both in this directory.

**Where each hash comes from**
- **HF LFS**: the `lfs.oid` from `https://huggingface.co/api/models/<repo>/tree/main`.
- **GH digest**: the GitHub release-asset `digest` field.
- **computed**: `sha256sum` on a file I downloaded to `a scratch download directory (not kept)`. The publisher does not state these; pin them yourself.

**What "weights verified" means.** I read the upstream `.pth` without torch and compared every tensor bit for bit with the ONNX initializers (`pthcmp.py` / `legacycmp.py` in this directory).

**Where the tensor I/O comes from.** I read it from the downloaded graph (`onnxio.py`) and exercised it with onnxruntime 1.30 CPU at several sizes (`runshapes.py`, `sanity.py`), not copied from model cards.

**Verdicts**
- **SHIP**: the file as listed can go in the npm package.
- **SHIP-after-export**: no usable prebuilt export exists; one of ours is needed.
- **DO-NOT-SHIP**: for the reason given.

> **Dataset caveat that applies to almost every row.** The authors publish these weights under MIT, Apache or BSD, but many were trained on datasets that carry their own terms:
> - **DIV2K**: "This dataset is made available for academic research purpose only." (https://data.vision.ee.ethz.ch/cvl/DIV2K/). Used by Real-ESRGAN (DF2K + OST), SCUNet (WED + DIV2K + Flickr2K per paper), DRUNet and FBCNN (DIV2K + Flickr2K per paper).
> - **SA-1B** (research licence): used by MobileSAM, EfficientSAM, SAM 2 and Depth Anything V2.
>
> Meta itself trained SAM and SAM 2 on SA-1B and released the checkpoints under Apache-2.0. Whether dataset terms reach the weights is unsettled; this needs legal sign-off.
>
> I mark a row **DO-NOT-SHIP** on dataset grounds only where the dataset terms explicitly extend to processed or derived works. That is **DIS5K**, which is behind ISNet and BiRefNet.

**The model policy supersedes the dataset caveat above.** The weights' own licence governs. Terms that sit only on a training dataset (DIV2K, SA-1B, DIS5K, Places2, DUTS) are recorded as provenance and do not block shipping, and a student distilled from a teacher is not trained on the teacher's data. A model is held only when its weights' licence bars commercial use or redistribution; a CONDITIONAL one ships only when the host passes on its duties. The verdicts below were updated on 2026-10-02 (Pass 14); a cell that says "(was …)" records the earlier verdict.

---

## 1. Upscale (super-resolution)

Upstream is https://github.com/xinntao/Real-ESRGAN at commit `a4abfb2979a7bbff3f69f58f58ae324608821e27`.
- **Code:** BSD-3-Clause (https://github.com/xinntao/Real-ESRGAN/blob/a4abfb2979a7bbff3f69f58f58ae324608821e27/LICENSE, "Copyright (c) 2021, Xintao Wang").
- **Weights:** GitHub release assets under the same licence. The README gives no separate terms for them.
- **Training data:** `docs/Training.md` says: "We use DF2K (DIV2K and Flickr2K) + OST datasets for our training". Which data trained the general-x4v3 checkpoints is not documented (unverified).

| model | code licence | weights terms | ONNX source URL | sha256 | size | tensor convention | extra I/O | verdict |
|---|---|---|---|---|---|---|---|---|
| **realesr-general-x4v3** (SRVGGNetCompact, num_conv=32, ×4, 1.21 M params) | BSD-3 | BSD-3; `realesr-general-x4v3.pth` from release v0.2.5.0 (4,885,111 B, computed sha256 `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`); DIV2K caveat | https://huggingface.co/CoderViking/realesr-general-x4v3-onnx (rev `c6a971706797c7502945a2b4c4274fce4900d4ab`, card bsd-3-clause, export script `export_realesr.py` in repo) `realesr-general-x4v3.onnx`. **Alt:** https://huggingface.co/skillsafe-ai/realesr-general-x4v3 (rev `042a40bc4c918349ad3e2e607a68ae509a4c27b5`): `model.onnx` (dynamic batch) and `model_fp16.onnx` (fp16 weights and compute, f32 I/O: casts at the input and output) | CoderViking `1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112` (HF LFS = computed). skillsafe fp32 `a946f7a9397021b9b6b7e71df3d2821b04cc09ff244423b7ca79cb191ce4a00e`, fp16 `8dedfc4b8916f2426111561351bbd3c35d674214a3f5bc28190084cd15133a67` (HF LFS) | 4,866,417 B (skillsafe 4,866,428 / fp16 2,445,496) | `input` f32 `[1,3,H,W]` NCHW, RGB, 0..1, **any H/W** (37×50 ran) → `output` `[1,3,4H,4W]`. Opset 17; only Conv, PRelu, DepthToSpace, Resize(nearest) and Add. **The output is not clamped** (−0.16…1.10 on a photo); clamp to 0..1 as `RealESRGANer` does. **Weights verified: 101/101 tensors bit-identical** (both exports) | none | **SHIP** |
| **realesr-general-wdn-x4v3** (same architecture, "weak denoise") | BSD-3 | BSD-3; `realesr-general-wdn-x4v3.pth` from release v0.2.5.0 (4,885,111 B, computed `1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca`; GH digest null) | **None found.** HF searches for "wdn-x4v3" and "general-wdn" return nothing. CoderViking's `export_realesr.py` exports it unchanged (same `SRVGGNetCompact(num_conv=32)`, key `params`) | — | ≈4.87 MB expected | Same as the row above | none | **SHIP-after-export** (trivial). See note U1 on how to use it. |
| Qualcomm **Real-ESRGAN-General-x4v3** | BSD-3 (qualcomm/ai-hub-models is BSD-3; `manifest.yaml` has `license_type: bsd-3-clause`) | The card's LICENSE file says only "The license of the original trained model can be found at https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE". **The zip holds no licence or terms file**, just 3 files. | https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3 (rev `184127e1fecfb16261e62f54db1830e91aad5dc9`) → `release_assets.json` v0.63.0 → https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_general_x4v3/releases/v0.63.0/real_esrgan_general_x4v3-onnx-float.zip | zip `a468eb143dee386191c81b6c6d1791575f304e5c0802eea4da04afdebd95d4e4`; `.onnx` `09e6b675a0a18a97e1057c8dd7e984ef878a0a02ce104430da525b6241c858e7`; `.data` `512d0ec9940c2e9d85d27f2952f12a0b77b7841dc22df4ce9f3ea458bc98f37f` (all computed; Qualcomm publishes no hash) | zip 4,540,895 B (`.onnx` 161,087 + `.data` 4,836,096 + `metadata.json`) | `image` f32 **`[1,3,128,128]` fixed**, 0..1 → `upscaled_image` `[1,3,512,512]`. Opset 21, IR 10, external-data sidecar. Weights verified 101/101. Its Resize uses scales `[1,1,4,4]`, so the dims could be made dynamic by editing the graph. | none | **DO-NOT-SHIP** as is. The weights are the same as CoderViking's but the shape is fixed at 128² and it needs a sidecar file. |
| **RealESRGAN_x2plus** (RRDBNet 23 blocks, ×2, 16.70 M params), already used | BSD-3 | BSD-3; `RealESRGAN_x2plus.pth` from release v0.2.1 (67,061,725 B, computed `49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb`; key `params_ema`); DF2K+OST, so the DIV2K caveat applies | https://huggingface.co/SceneWorks/real-esrgan-onnx (rev `09f741bac80a246b407da3ee902bf5f3291b602f`, card bsd-3-clause) `real_esrgan_x2.onnx` | `7115ba92e8a1bfa63d68558ef006ef3d91273a068d321b1439f8bb1c9179002c` (HF LFS = computed; matches the value already pinned) | 67,073,434 B | `input` f32 `[1,3,h,w]`, RGB, 0..1 → `output` `[N,3,2h,2w]`. **h and w must be even** (pixel-unshuffle: 37×51 fails at `/Reshape`, 38×50 runs), which matches `input_multiple: 2`. Not clamped. Opset 17. **Weights verified 702/702.** | none | **SHIP** |
| **RealESRGAN_x4plus** (RRDBNet, ×4, 16.70 M params), optional | BSD-3 | BSD-3; `RealESRGAN_x4plus.pth` from release v0.1.0 (67,040,989 B, computed `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1`); DIV2K caveat | Same SceneWorks repo, `real_esrgan_x4.onnx`. Qualcomm's `qualcomm/Real-ESRGAN-x4plus` is fixed at 128² and is not needed. | `5c586662929cbc686c1a5c38d9c060dbdb4ea5863a1f7672b8c0761e6b89c033` (HF LFS = computed) | 67,051,616 B | `input` `[1,3,h,w]`, RGB 0..1, any h/w (37×51 ran) → `output` `[1,3,4h,4w]`. Not clamped. **Weights verified 702/702.** | none | **SHIP** (optional) |

**Notes**
- **U1: denoise strength is not a blend of two outputs.** `inference_realesrgan.py --denoise_strength s` builds the weights as `s·general + (1−s)·wdn`: DNI, meaning the weights themselves are interpolated (`RealESRGANer.dni`, `realesrgan/utils.py`).
  - s = 1 is general-x4v3 alone ("strong denoise"); s = 0 is wdn ("weak denoise (keep noise)").
  - Blending the outputs of the two ONNX graphs is **not** equivalent.
  - Options: ship both and interpolate the initializers when the session is created (ORT's C API has `AddInitializer`; whether `ort` rc.13 exposes it is unverified), or export a few fixed strengths.
- **U2: every SR export here leaves the output unclamped.** The engine must clamp to 0..1 before quantising.
- **U3: SceneWorks' card states the I/O and PSNR parity it measured.** Its export script is https://github.com/michaeltrefry/SceneWorks/blob/main/scripts/spikes/sc3489_export_reference.py (not checked).

---

## 2. Denoise

| model | code licence | weights terms | ONNX source URL | sha256 | size | tensor convention | extra I/O | verdict |
|---|---|---|---|---|---|---|---|---|
| **SCUNet `color_real_psnr`** (blind real-image denoiser, Swin-Conv-UNet, 17.95 M params). `color_real_gan` is the GAN-loss variant with the same I/O. | Apache-2.0 (https://github.com/cszn/SCUNet at `52e440a80a655b01e0b41e9dd9bfe599bc11625e`) | No weights-specific terms. The weights are hosted in the **KAIR** v1.0 release (MIT): `main_download_pretrained_models.py` fetches `https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth` (71,982,841 B, computed `fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e`). Paper: the AWGN models use WED + DIV2K + Flickr2K, so the DIV2K caveat applies; the blind models' dataset list is unverified. | https://huggingface.co/Heliosoph/scunet-onnx (rev `6d11417ee2fbcc73783c502a238ac115097754fe`). **The card says apache-2.0 but its `LICENSE.txt` is the MIT text "Copyright (c) 2020 Kai Zhang"**; ship both notices. Files: `scunet_color_real_psnr.onnx` + `.onnx.data`. It also has `real_gan`, `color_15/25/50` and `gray_15/25/50`. | real_psnr: `.onnx` `231be201ab413dbc999d7951caa9844846b93a12a40a41e037d6b5888ed4e88c`, `.data` `98825ea1210b641c71e5f052f582c70c49fd44b35387ebe2c034268c17df3feb`. real_gan: `.onnx` `e2bf014ad711f99322f2a94304431ffd6766b79ff00bcebb87d1a4f71c127b2d`, `.data` `1e8d582046abf4a773215445c248d0f54751a57d69d2a2312ec59f1150256b79` (HF LFS; real_psnr computed and matches) | 3,798,678 + 73,138,176 B | `image` f32 `[B,3,H,W]`, RGB, 0..1 → `denoised` of the same shape. **H and W must be multiples of 64.** The card says 8, which is wrong: 72² and 100² fail at a window Reshape, while 64² and 128×192 run. Upstream `forward` pads with `int(np.ceil(h/64)*64-h)`, which the tracer froze to 0, so the caller must replicate-pad to 64 and crop. Opset 18 (torch 2.12 dynamo): Einsum, LayerNormalization, Softmax, ScatterND, Where. External-data sidecar. Weights: 512/540 tensors bit-identical; the other 28 are `relative_position_params`, folded into the attention bias (expected). | none | **SHIP**, with pad-to-64 in the engine. Parity against PyTorch and the CoreML/DirectML partitioning are unverified (issue 3). |
| **DRUNet color** (UNetRes, bias-free, 32.64 M params) | MIT (https://github.com/cszn/KAIR at `fc1732f4a4514e42ce15e5b3a1e18c828af47a1e`; https://github.com/cszn/DPIR is also MIT) | KAIR v1.0 `drunet_color.pth` (130,579,305 B, computed `479abe3c5327dfd10ff54a80ec7d4098ca80752a5c9492cdff31cee430bec4b4`). Trained on train400, DIV2K, Flickr2K and WED (per the export card), so the DIV2K caveat applies. The training σ range is `[0, 50]` (`options/train_drunet.json`). | https://huggingface.co/synthscript/drunet-color-onnx (rev `a2b9fccfa27b197f44a3876c567f5e48970c44a7`, card MIT, export script in repo) `drunet_color.onnx` | `2ae3ab5eb15daac2ee79be984d584b908ce7f0f60b27be87d005f728c2aa0087` (HF LFS = computed) | 130,589,232 B | `input` f32 `[b,4,h,w]`: channels 0–2 are RGB, sRGB display-referred, 0..1; **channel 3 is a constant σ/255 plane**. Output `output` is `[b,3,h,w]`. **h and w must be multiples of 8** (72² runs, 100² fails). Opset 17, a plain CNN (Conv, ConvTranspose, Relu, Add). **Weights verified 64/64.** | σ as the 4th input channel | **SHIP** |
| **FFDNet color** (nc=96, nb=12) | MIT (KAIR) | KAIR v1.0 `ffdnet_color.pth` (3,411,551 B, computed `286f04f7e3a20254c067ba95efb5d3339f4fc8a09a365a93cd469184d4cdb279`). Also `ffdnet_color_clip.pth` (computed `99a5081e32afdaa25df3ded11aa16447556692e550906caed320db31324af5ce`, "for clipped uint8 color images"). Both are legacy torch pickles. Training σ `[0, 75]` (KAIR options comment). | **None found.** The HF "FFDNet" hits are jbarrow's form-field detector (unrelated) and deepinv's PyTorch weights. | — | ≈3.4 MB | To export: `x` f32 `[N,3,H,W]` RGB 0..1 and **`sigma` f32 `[N,1,1,1]` = σ/255** → `[N,3,H,W]` (`main_test_ffdnet.py`: `torch.full((1,1,1,1), noise_level_model/255.)`). **Pitfalls:** `forward` pads to even with `int(np.ceil(h/2)*2-h)`, which the tracer freezes, so either require even H/W or rewrite the pad; KAIR's `PixelUnShuffle` is view/permute and exports fine; `sigma.repeat` becomes Tile. | σ input | **SHIP-after-export** (DRUNet covers the same role better) |

---

## 3. Deblur

NAFNet upstream is https://github.com/megvii-research/NAFNet at `2b4af71ebe098a92a75910c233a3965a3e93ede4`.
- **Why GitHub reports NOASSERTION:** `LICENSE` is two licences in one file. It is **MIT** ("Copyright (c) 2022 megvii-model") followed by the **Apache-2.0** text for the BasicSR-derived code ("BasicSR / Copyright 2018-2020 BasicSR Authors"). Both are permissive; ship the whole file.
- **Weights:** published on Google Drive and Baidu only (README "Results and Pre-trained Models"), with no weights-specific terms.
- **GoPro dataset:** "GOPRO dataset is released under CC BY 4.0 license" (https://seungjunnah.github.io/Datasets/gopro).

| model | code licence | weights terms | ONNX source URL | sha256 | size | tensor convention | extra I/O | verdict |
|---|---|---|---|---|---|---|---|---|
| **NAFNet-GoPro-width32** (17.11 M params) and **-width64** (67.89 M params) | MIT + Apache-2.0 (BasicSR parts) | Weights on GDrive: width32 id `1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj`, 68,671,121 B, computed `19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c`; width64 id `1S0PVRbyTakYY9a82kujgZLbMihfNBLfC`, 271,778,961 B, computed `329d3ab4077b8d6b7ff61de376e483714667960bf85be027bf4335cda701196f` (both zip-format `.pth`, key `params`). GoPro is CC BY 4.0. | **No GoPro ONNX export exists.** HF has only TFLite (`litert-community/NAFNet-GoPro-width32-LiteRT`) and MLX (`mlx-community/NAFNet-GoPro-width64`). | — | fp32 ONNX ≈ 68 MB (w32) / 272 MB (w64) expected | To export: `[N,3,H,W]` RGB 0..1 → same shape. **Pitfalls:** (a) `LayerNorm2d` is a custom `torch.autograd.Function` (`LayerNormFunction`, `basicsr/models/archs/arch_util.py`), so swap it for plain mean/var ops (or permute + `LayerNormalization`) before export. (b) The GoPro test config uses **`NAFNetLocal`** (TLC: local average pooling with `base_size = 1.5 × train_size` = 384). The OpenCV export of TLC fails at ≤256 px, so export plain `NAFNet` for arbitrary sizes, or keep TLC and enforce a minimum size. (c) `check_image_size` zero-pads to a multiple of 16 with traced shape arithmetic; it stays dynamic as long as nothing casts it to a Python int. | none | **SHIP-after-export** (width32 first) |
| OpenCV Zoo **NAFNet** (REDS-width64, "deblurring with JPEG artifacts", int8 weights) | MIT + Apache-2.0: the repo's `LICENSE` is NAFNet's file. The README says "All files in this directory are licensed under MIT License". | The README's source `.pth` link is GDrive id `14D4V4raNYIOhETfcuuLI3bGLB-OYIv6X` = **NAFNet-REDS-width64**. REDS dataset terms are unverified. | https://huggingface.co/opencv/deblurring_nafnet (rev `f1f255116cdb628a311d2b5749871189a4639d84`) `deblurring_nafnet_2025may.onnx` | `07263f416febecce10193dd648e950b22e397cf521eedab1a114ef77b2bc9587` (HF LFS) | 91,736,251 B | `lq` f32 `[B,3,H,W]` RGB 0..1 (the demo uses `blobFromImage(scale 1/255, swapRB)`) → `output`. **Weights are block-quantised INT8** (894 int8 initializers with DequantizeLinear), IR 7 / opset 21. **TLC**: 256² and smaller fail at an edge-mode Pad, while 383×600, 512² and 720×1280 run. | none | **DO-NOT-SHIP** as the deblur model: REDS rather than GoPro, int8, minimum size about 384. Its licence is fine, so it can serve as a stopgap. |
| Qualcomm **NAFNet-DeBlur** / **NAFNet-DeNoise** | MIT (card) | REDS-width64 / SIDD-width64 | https://huggingface.co/qualcomm/NAFNet-DeBlur (rev `136c8590a11d12abecb7e3bfc6f51f7554905990`) and https://huggingface.co/qualcomm/NAFNet-DeNoise (rev `d21e90b85a5a2a336f09edf5278a1e123af1c236`); zips on the qaihub S3 v0.63.0 | not downloaded (unverified) | card: 271.55 MB / 463.93 MB | Per `qai_hub_models/models/nafnet_*/model.py` v0.63.0: `image` `[1,3,360,640]` → `deblurred_image`, and `image` `[1,3,256,256]` → `denoised_image`, both RGB 0..1. **Fixed shapes.** | none | **DO-NOT-SHIP** (fixed shapes; not GoPro) |

---

**Added 2026-10-03 (pending export; `bindings/models/roster.json` `pending`):** NAFNet-**SIDD-width32** for denoise (Google Drive `1lsByk21Xw-6aW7epCwOQxvm6HYCQZPHZ`; config width 32, enc [2,2,4,8], middle 12, dec [2,2,2,2]; SIDD is MIT) and NAFNet-**REDS-width64** for deblur with JPEG artifacts (`14D4V4raNYIOhETfcuuLI3bGLB-OYIv6X`; the GoPro block counts at width 64, NAFNetLocal upstream, exported plain; REDS is CC BY 4.0, about 272 MB in fp32 so fp16 storage is likely). `tests/models/export/export_nafnet.py --variant sidd-w32|reds-w64` exports either; their weights' sha256 is printed and pinned on the first run (`--accept-sha256`). Both are MIT + Apache-2.0 like GoPro's: **SHIP-after-export**.

## 4. JPEG / lossy artefact removal

| model | code licence | weights terms | ONNX source URL | sha256 | size | tensor convention | extra I/O | verdict |
|---|---|---|---|---|---|---|---|---|
| **FBCNN color** | Apache-2.0 (https://github.com/jiaxi-jiang/FBCNN at `54d1831927506b3247e2d4d245abb4f4dab1a1cd`; README: "This project is released under the Apache 2.0 license") | Release v1.0 `fbcnn_color.pth` (287,755,111 B; GH digest null; not hashed). Paper: "we employ DIV2K and Flickr2K as our training data", so the DIV2K caveat applies. | **No published ONNX of the original weights.** Export route: https://github.com/Miosp/dejpeg (Apache-2.0), `tools/convert-fbcnn/convert.py`. It uses opset 17, dynamic H/W, inputs `input` + `qf_input`, outputs `output` + `qf_predicted`, and converts to fp16 by default (`--no-fp16` keeps fp32). | — | ≈288 MB fp32 (≈144 MB fp16) | `input` f32 `[N,3,H,W]` RGB 0..1 → restored `[N,3,H,W]`. **QF convention: both the QF input and the QF output are `1 − QF/100`**. The QF head is a sigmoid; the test scripts do `QF = 1 - QF` and log `round(QF*100)`, and control with `qf_input = 1 - QF_set/100`. **Pitfalls:** (a) the `qf_input=None` Python branch means a graph that always takes `qf_input` cannot be blind in one pass (the predicted QF is output but not used), so export two graphs (blind: image → image, qf; controlled: image + qf → image, qf) or run twice. (b) The pad to a multiple of 8 via `int(np.ceil(h/8)*8-h)` is frozen by the tracer, so require multiples of 8 or rewrite it. | **in:** `qf_input [N,1]`; **out:** `qf_pred [N,1]` | **SHIP-after-export** |
| **DRUNet deblocking color**, an alternative that reuses the DRUNet export | MIT (KAIR / DPIR) | KAIR v1.0 `drunet_deblocking_color.pth` (130,590,513 B; not hashed) | None. synthscript's DRUNet export script works unchanged: DPIR `main_dpir_deblocking_color.py` builds the same `UNetRes(in_nc=4, out_nc=3, nc=[64,128,256,512], nb=4, bias=False)`. | — | ≈130.6 MB | RGB 0..1 plus a **constant 4th channel `(100 − QF)/100`**, multiples of 8 | QF as a plane. `probe`'s `JpegInfo::quality` could feed it. | **SHIP-after-export** (optional) |

For completeness: Miosp/dejpeg's own custom-trained `dejpeg-c40.onnx` is release v1.0.0, 5,372,349 B, GH digest `357b8a37327f75cf95f0fe9ea624af4e6c06c57692eb86f61c052f234196a09f`, Apache-2.0 repo. Its training data is unverified and I did not evaluate it.

---

## 5. Subject / salient mask

**Preprocessing.** Upstream U²-Net (`ToTensorLab`) and rembg divide RGB by **the image's own maximum** (not 255) and then apply ImageNet mean/std. rembg resizes to the square input with Lanczos, ignoring aspect ratio.

**Post-processing.** rembg min-max normalises output 0 and resizes it back to the source size.

| model | code licence | weights terms | ONNX source URL | sha256 | size | tensor convention | extra I/O | verdict |
|---|---|---|---|---|---|---|---|---|
| **U²-Net** (`u2net`, 44.0 M params; **retired 2026-10-04**: U²-Netp is nearly as good at half the time and 1/38 the size) | Apache-2.0 (https://github.com/xuebinqin/U-2-Net at `ac7e1c817ecab7c7dff5ce6b1abba61cd213ff29`) | Weights on Google Drive only; no separate terms. Trained on DUTS-TR (README). The DUTS page states only "All rights reserved by the original authors of DUTS Image Dataset" and gives **no licence or terms** (unclear rather than restrictive). | rembg (MIT) release asset: https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx | `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491` (computed; GH digest null). Its md5 `60024c5c889badc19c04ad937298a77b` equals the md5 rembg pins in `rembg/sessions/u2net.py`. | 175,997,641 B | `input.1` f32 **`[1,3,320,320]` fixed**, RGB/max then ImageNet mean/std → 7 outputs, all already **sigmoid** probabilities. Use **output 0** (`1959`, `[1,1,320,320]`). Opset 11. | 6 side outputs (ignore) | **SHIP** |
| **U²-Netp** (`u2netp`, 1.13 M params) | Apache-2.0 | As above | https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx. The same bytes are at https://huggingface.co/BritishWerewolf/U-2-Netp `onnx/model.onnx`. | `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8` (computed = HF LFS); md5 `8e83ca70e441ab06c318d82300c84806` equals rembg's pin | 4,574,861 B | As U²-Net | as above | **SHIP** |
| **ISNet general-use** (44.0 M params) | Apache-2.0 (https://github.com/xuebinqin/DIS at `b6764e20381f6f42a70f83fa3324181529ed1403`) | The README's "Term of Use" says the code is Apache-2.0 and points to **`DIS5K-Dataset-Terms-of-Use.pdf`**. That PDF says the dataset "is available for **non-commercial use** in research or educational purpose… Without permission from the original authors, **commercial use of this dataset is prohibited even after copying, editing, processing or any operations** of this database", and "It is prohibited to sell, transfer, lend, lease, resell, distribute… or copy, edit, or process this database, in whole or in part". The weights (GDrive only) are DIS5K-trained. | rembg `isnet-general-use.onnx` (the same bytes as HF `BritishWerewolf/IS-Net`). **`onnx-community/ISNet-ONNX` is tagged `agpl-3.0`.** `imgly/isnet-general-onnx` is tagged MIT (176,149,806 B, `cc2c9f5c1751b9737cb81e708ff0c5e9542c2205daed22418a4fd2ab5d4c481a`). | rembg `60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a` (computed = HF LFS); md5 `fc16ebd8b0c10d971d3513d564d01e29` matches rembg | 178,648,008 B | `input_image` f32 `[1,3,1024,1024]` fixed, RGB/255 (rembg divides by max), mean 0.5 / std 1.0 → `output_image` `[1,1,1024,1024]` sigmoid probabilities | 11 side and feature outputs | **SHIP-able** under the 2026-10-02 policy (Apache-2.0 weights; DIS5K is the data's term). Take rembg's or imgly's copy, **never `onnx-community/ISNet-ONNX`** (tagged AGPL-3.0). (was DO-NOT-SHIP on DIS5K) |
| **BiRefNet_lite** (Swin-T, "general use", 44.6 M params) and **BiRefNet** (Swin-L) | MIT (https://github.com/ZhengPeng7/BiRefNet at `ebcc0bc8ec7fe919cec829f2dea656b3078acddc`) | The author's HF cards are `license: mit`. **Training sets for the "general use" weights** (README model zoo): DIS5K-TR, DIS-TEs, DUTS-TR_TE, HRSOD-TR_TE, UHRSD-TR_TE, HRS10K-TR_TE, TR-P3M-10k, TE-P3M-500-NP/P and TR-humans. That includes **DIS5K**, whose terms are quoted in the ISNet row. P3M-10k's agreement is MIT (per the P3M README); `schirrmacher/humans` is apache-2.0. | Lite: the author's GitHub release https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx is **byte-identical** to https://huggingface.co/onnx-community/BiRefNet_lite-ONNX (rev `de15b22ba131738a16dff04aab8bdf8dc32e3ac1`) `onnx/model.onnx` and to rembg's copy. Full: https://huggingface.co/onnx-community/BiRefNet-ONNX (rev `534d3c82d3bb8b2f0867db6dfbc3a525b8e42f67`). | Lite `5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333` (computed from the GH asset = HF LFS; rembg md5 `4fab47adc4ff364be1713e97b7e66334` matches). Lite fp16 `d39b897ceb16ae654c1731f3dba0cf9b368d9cae74b5a57459b455cc8bfec402`. Full `58f621f00f5d756097615970a88a791584600dcf7c45b18a0a6267535a1ebd3c`, full fp16 `3654c741eb80bd926ada8fed1713b506ccf8d30eb1f6487e87eb9f234f33df09` (HF LFS). | Lite 224,005,088 B (fp16 114,538,221); full 972,666,916 B (fp16 489,666,272) | `input_image` f32 `[1,3,1024,1024]` fixed, RGB/255, ImageNet mean/std (`preprocessor_config.json`: rescale 1/255, bilinear resize to 1024²) → `output_image` `[1,1,1024,1024]` **logits** (seen −22.6…23.8), so apply a sigmoid. Opset 17. The deformable conv is decomposed into about 7k Constant nodes plus GatherND/ScatterND. Lite took 4.8 s per 1024² frame on CPU (ORT 1.30, this machine). | none | **SHIP-able** under the 2026-10-02 policy (MIT weights; DIS5K is the data's term): the hair and subject candidate, Pass 42. (was DO-NOT-SHIP pending legal sign-off, DIS5K-derived; if cleared, ship lite.) The DIS5K-free `BiRefNet-HRSOD_DHU` (DUTS/HRSOD/UHRSD; Swin-L, 973 MB) is a possible alternative whose dataset terms are unverified. |

---

## 6. Click / box segmentation

Detail is in `sam_depth.md`. Every I/O below was read from the downloaded graphs.

| model | code licence | weights terms | ONNX source URL | sha256 | size | tensor convention | extra I/O | verdict |
|---|---|---|---|---|---|---|---|---|
| **MobileSAM** (TinyViT encoder + SAM decoder) | Apache-2.0 (https://github.com/ChaoningZhang/MobileSAM at `f706ad9c4eb7f219c00d9050e46328518ffb65d2`) | `weights/mobile_sam.pt` is in the repo under Apache-2.0. Distilled on 1% of SA-1B (research licence), the same situation as Meta's Apache-2.0 SAM. | https://huggingface.co/Acly/MobileSAM (rev `0d3b403339b4674a82493d5e97964dd78089ddc8`). **The card says MIT, which is wrong; ship Apache-2.0.** Files `mobile_sam_image_encoder.onnx` and `sam_mask_decoder_single.onnx` (or `_multi`). Alt: https://huggingface.co/vietanhdev/segment-anything-onnx-models `mobile_sam_20230629.zip`, made by samexporter (MIT). | enc `580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749`; dec single `93915fc7c993ab9d59ab8c9ccd3bce37f7509c81ab4150a74abd4d2abbd8570d` (HF LFS = computed); vietanhdev zip `41aff2660b7531becfee21fb257c49933ddc892c554507bdb775bf504d443942` | enc 28,157,093 B; dec 16,501,323 B | **Encoder:** `input_image` f32 **HWC `[H,W,3]`, RGB 0..255**. The caller resizes the longest side to 1024 (`int(old·1024/max+0.5)`). The graph subtracts mean `[123.675,116.28,103.53]`, divides by std `[58.395,57.12,57.375]`, transposes and pads bottom/right to 1024² (top-left placement). Output `image_embeddings` `[1,256,64,64]`. **Decoder** (the SAM `SamOnnxModel` contract): `image_embeddings`, `point_coords [1,N,2]` (in the resized frame), `point_labels [1,N]`, `mask_input [1,1,256,256]`, `has_mask_input [1]`, `orig_im_size [2]` = (H,W) f32 → `masks` (logits at the original size, threshold at 0), `iou_predictions`, `low_res_masks`. | Labels: 1 fg, 0 bg, 2/3 box corners, −1 pad. **Append a (0,0)/−1 point when there is no box.** | **SHIP** |
| **EfficientSAM-Ti** | Apache-2.0 (https://github.com/yformer/EfficientSAM at `d525f622e6f640acf5a0fc37c7ca1f243da5bde0`) | The weights and the author's ONNX files are in the repo under Apache-2.0. Fine-tuned on SA-1B, so the same caveat applies. | The author's own export (GitHub `weights/`), byte-identical to https://huggingface.co/yunyangx/EfficientSAM (rev `1cf49585c39567bfc49e991ab8eb31f491ad4877`): `efficientsam_ti_encoder.onnx` and `efficientsam_ti_decoder.onnx` | enc `84ed466ffcc5c1f8d08409bc34a23bb364ab2c15e402cb12d4335a42be0e0951`; dec `a62f8fa5ea080447c0689418d69e58f1e83e0b7adf9c142e2bd9bcc8045c0b11` | enc 24,799,761 B; dec 16,565,728 B | **Encoder:** `batched_images` `[B,3,H,W]` RGB 0..1, any size. The graph **stretches** to 1024² (the aspect ratio is not kept) and applies ImageNet mean/std, giving `image_embeddings [B,256,64,64]`. **Decoder:** `batched_point_coords [1,1,N,2]` in original pixels, `batched_point_labels [1,1,N]` f32, `orig_im_size` **int64** `[2]` → `output_masks [1,1,3,H,W]` logits, `iou_predictions [1,1,3]`, and a third unnamed low-res output. | **No `mask_input`**, so no refinement. Label 0 has no learned embedding, so negative clicks are unsupported. | **SHIP** (with those caveats) |
| **SAM 2.1 Hiera-Tiny** | Apache-2.0 (https://github.com/facebookresearch/sam2 at `2b90b9f5ceec907a1c18123530e92e794ad901a4`) | README: "The SAM 2 model checkpoints… are licensed under Apache 2.0". Trained on SA-1B and SA-V (CC BY 4.0). | https://huggingface.co/vietanhdev/segment-anything-2.1-onnx-models (rev `6a3ac868340a3196a349050a6efae22a5acc0330`) `sam2.1_hiera_tiny_20260221.zip`, made by samexporter. Alt: https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX, which has **no licence on the card**, no `mask_input` and external data. | zip `c602cb3f6fd297312a415f885f0df3f0eef9fbb334b069c9d30e828f2ae7c69a` (HF LFS); enc `667384d1e686de6828b841ac8a24db0fafa2b3452494225f82eeedac56141230`, dec `c40f5aa7d37b681cd500481a85d44839fd81c93dce1e86271a2c866470d22105` (computed) | zip 116,507,723 B (enc 109,471,931 + dec 16,519,561) | **Encoder:** `image [1,3,1024,1024]`. The caller **stretches** to 1024², divides by 255 and applies ImageNet mean/std. Outputs `high_res_feats_0 [1,32,256,256]`, `high_res_feats_1 [1,64,128,128]`, `image_embed [1,256,64,64]`. **Decoder:** those three plus `point_coords [L,N,2]` (1024 frame), `point_labels [L,N]`, `mask_input [L,1,256,256]` and `has_mask_input [L]` → `masks [L,3,256,256]` (low-res logits clamped to ±32; the caller upsamples and thresholds at 0) and `iou_predictions [L,3]`. | Padding point added inside the graph | **SHIP** |
| **SAM 2.1 Hiera-Small** (Pass 14; **retired 2026-10-04**: no faster than Tiny, a lower IoU, the wrong candidate first on the sky box) | Apache-2.0, as Tiny | As Tiny. | The same revision, `sam2.1_hiera_small_20260221.zip`; the two graphs re-hosted on `models-r1` unchanged. | zip `7c232acd0a95053704aa2ae9f9a3e8f9e93899fa51335b14d38e34bb7267973d`; enc `275013f35a03fcf9d9f32f0490bfb7acd8b8fb86f145ba173123eb3886c8d4b2`, dec `d158eb26a43d39eed23ef677d6826d17eb9eda951921f9a252fa5d36d871b57d` (computed) | zip 142,896,844 B (enc 138,018,779 + dec 16,519,569) | Tiny's graph and shapes; each size has its own decoder. On a box over sky between branches its highest predicted IoU goes to a small part; its other two candidates select the sky. | As Tiny | **SHIP** |
| **SAM 2.1 Hiera-Base+** (Pass 14) | Apache-2.0, as Tiny | As Tiny. | The same revision, `sam2.1_hiera_base_plus_20260221.zip`; the decoder re-hosted unchanged, the encoder with float16 storage (`tests/models/export/fp16_storage.py`, 277 → 139 MB: over the 256 MB package cap as float32). | zip `389a2b0ba3209e4352887651d794a79e7518b186d85bd640b032ad6d5bee089a`; enc (float32) `c4623a45…`, enc (fp16 storage) `0883b98aee673694bc16c69f104cd37a87af6a2ee8961d74afde5dde063647f5`, dec `94ac44cc552540748c7d9e65d81c2f5b39a32111638d1447d214accfdcdf2064` | zip 271,998,747 B; shipped enc 139,371,908 + dec 16,519,587 | Tiny's graph and shapes. fp16-storage masks match float32's at IoU 1.000 / 0.9995 on the tests' two prompts. | As Tiny | **SHIP** |
| Qualcomm **MobileSam** | Apache-2.0 | — | https://huggingface.co/qualcomm/MobileSam | zip `f0fd030d7bc38c12e0e130392dfad7e68eda573b585aae8b7b48e6630d10cc7d` (computed) | 40,547,562 B | Encoder `image [1,3,1024,1024]` in 0..1. Decoder is **fixed to one point**: no box, no `mask_input`, no negative clicks. | — | **DO-NOT-SHIP** (functionality, not licence) |

---

**SAM 3 (added 2026-10-03):** concept prompts ("red car": every instance) and exemplar boxes, on SAM 3's own image encoder. SAM License (Meta): commercial use and redistribution allowed with the licence and attribution; PIXL's use falls under it. Engine support is `segment_concept` (`src/ai/concept.rs`, CLIP BPE in `src/ai/clip_bpe.rs`), run on the weights against upstream. Everything about it is in `docs/ai/sam3.md`. Exported by PIXL (Pass 93, `tests/models/export/export_sam3.py`); since 2026-10-08 an on-demand download hosted on Hugging Face (below), **the phrase model**, with EfficientSAM3 EV-M its lighter alternative.

## 7. Depth (for later)

| model | code licence | weights terms | ONNX source URL | sha256 | size | tensor convention | extra I/O | verdict |
|---|---|---|---|---|---|---|---|---|
| **Depth Anything V2 Small** (≈24.7 M params per Qualcomm's card) | Apache-2.0 (https://github.com/DepthAnything/Depth-Anything-V2 at `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf`) | README: "Depth-Anything-V2-Small model is under the Apache-2.0 license. Depth-Anything-V2-Base/Large/Giant models are under the CC-BY-NC-4.0 license." Pseudo-labels come from datasets that include SA-1B and ImageNet-21K, so the dataset caveat applies. | https://huggingface.co/onnx-community/depth-anything-v2-small (rev `4472b7362082ad9968fee890ca0f1e5aca36b93d`, apache-2.0) `onnx/model.onnx` | `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c` (HF LFS = computed); fp16 `2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04` | 99,060,839 B (fp16 49,642,442) | `pixel_values` f32 `[B,3,H,W]` RGB/255 with ImageNet mean/std. **H and W are multiples of 14**; upstream uses a bicubic resize with `lower_bound` 518 and keeps the aspect ratio. Output `predicted_depth` `[B,H,W]` (no channel dimension) is **relative inverse depth**, not metric. Opset 14, standard ops only. | none | **SHIP**. Do not ship Base/Large/Giant (NC), the `-ONNX` variant (uses `com.microsoft` contrib ops) or Qualcomm's (fixed 518², licence metadata mismatch). |

---

## 8. Runtime and DirectML

Full detail, with verbatim licence clauses, is in `runtime.md`.

**DirectML redistribution** (NuGet `Microsoft.AI.DirectML`; latest 1.15.x is **1.15.4**, published 2024-10-28; there is no 1.16)
- **Package:** https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg, 202,292,617 B, sha256 `4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9` (computed).
  - `bin/x64-win/DirectML.dll` is 18,527,776 B, sha256 `9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1` (computed).
  - `bin/` is under the proprietary `LICENSE.txt` (MICROSOFT SOFTWARE LICENSE TERMS, DIRECTML); `include/` and `build/` are MIT (`LICENSE-CODE.txt`).
- **Grant (1a):** "solely for use on Windows and Xbox. You may copy and distribute the software (i.e. make available for third parties) in applications and services you develop…"
- **Restrictions (3c, 3e):** you may not remove Microsoft's notices, and may not "provide the software as a stand-alone offering".
- **So an Electron app may ship `DirectML.dll` next to its binaries,** on these conditions:
  - Windows only.
  - Bundled as part of the app.
  - With `LICENSE.txt` and `ThirdPartyNotices.txt` included.
  - There is no source obligation.
- **Open point:** whether a separately published npm platform package counts as "part of the app" is an interpretation, not legal advice.

**`Microsoft.ML.OnnxRuntime.DirectML` 1.24.4**
- It exists and is the **last** DirectML build on NuGet; ORT itself is at 1.30.0. Built from `rel-1.24.4` commit `2d924974ef147392ced8409d36bd6d2e7fcc8a74`.
- nupkg sha256 `57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681` (computed). Licence MIT.
- It **depends on `Microsoft.AI.DirectML` 1.15.4 and does not bundle `DirectML.dll`**, so ship the 1.15.4 DLL beside `onnxruntime.dll`.
- `runtimes/win-x64/native/` holds:
  - `onnxruntime.dll`: 17,328,152 B, `e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40`
  - `onnxruntime_providers_shared.dll`: 22,040 B, `265c8daf29637cb259cac8be9f08f2cd45f3883f0f0e4949cbfddd5b4cbec3b6`
  - `onnxruntime.lib`
- There is also a `win-arm64` set. The DML EP is compiled into `onnxruntime.dll`.
- The GitHub `onnxruntime-win-x64-*.zip` builds are CPU-only.

**ONNX Runtime GitHub release assets** (the GH digest matches the locally computed hash for each)

| asset | bytes | sha256 |
|---|---|---|
| `onnxruntime-osx-arm64-1.28.2.tgz` | 32,093,967 | `c4fceacfc53765d0869dc9180c31ec91054d149017a99d1e80ffe28dc79596de` |
| `onnxruntime-linux-x64-1.28.2.tgz` | 9,128,991 | `d7209b8751b27b862b0c76332c2e20e203396edb5dab700ecf4bb485cf147415` |
| `onnxruntime-osx-x86_64-1.23.2.tgz` | 11,676,322 | `d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6` |

- **1.23.2 is the last release with osx-x86_64.** The v1.24.1 notes say: "x86_64 binaries for macOS/iOS are no longer provided and minimum macOS is raised to 14.0".
- **CoreML is in both macOS builds (confirmed by binary inspection).** Both dylibs link `/System/Library/Frameworks/CoreML.framework`, export `_OrtSessionOptionsAppendExecutionProvider_CoreML` and ship `include/coreml_provider_factory.h`.
  - Minimum macOS is 14.0 for arm64 1.28.2 and 13.4 for x86_64 1.23.2.
  - The ORT docs state CoreML inclusion explicitly only for the Python wheels.
- **`ort` rc.13 compatibility:** the pixl build keeps `default-features = false` with no `api-NN` feature, so the minimum ORT API is 17. That means 1.23.2, 1.24.4 (DirectML) and 1.28.2 all load. Turning on `ort`'s default `api-27` would **refuse** 1.23.2 and the DirectML 1.24.4 build.

---

## 9. Open issues

1. **Dataset terms need legal sign-off.** *Settled by the 2026-10-02 policy: the weights' licence governs, and the dataset terms below are provenance.*
   - DIV2K ("academic research purpose only") sits behind Real-ESRGAN, SCUNet, DRUNet and FBCNN.
   - SA-1B sits behind MobileSAM, EfficientSAM, SAM 2 and DA-V2.
   - **DIS5K** explicitly forbids commercial use "even after … processing", which is why ISNet and BiRefNet are held.
   - DUTS (behind U²-Net) states no terms at all.
2. **Many exports are single-maintainer community repos:** CoderViking, SceneWorks, Heliosoph, synthscript, Acly and vietanhdev.
   - For the SR/denoise rows the **weights are verified bit-identical**, but the graph logic was only sanity-run on a photo crop.
   - HF repos can change, so mirror the files and pin the sha256s above.
   - Better still, re-export under our own control with a pinned script and a parity test against PyTorch. This needs torch, which I did not install.
3. **SCUNet specifics.**
   - It needs multiples of 64, not the 8 its card claims.
   - Numerical parity against PyTorch is not verified.
   - It uses transformer ops (Einsum, LayerNormalization, ScatterND); whether CoreML/DirectML take them or fragment the graph into CPU partitions is unverified.
   - The weights sit in a `.onnx.data` sidecar that must stay next to the `.onnx`; ORT resolves it relative to the model path. The same applies to the Qualcomm, onnx-community SAM2 and DA-V2 `-ONNX` files.
4. **Real-ESRGAN denoise strength** is interpolation of the weights, not of the outputs (note U1). Either export fixed strengths, or check whether `ort` rc.13 exposes initializer overrides.
5. **Clamping:** none of the SR, DRUNet or SCUNet graphs contains a Clip, Min or Max op, so none clamps its output. The engine must clamp to 0..1.
6. **Exports still to be made:** realesr-general-wdn-x4v3, FFDNet, NAFNet-GoPro width32/64, FBCNN (blind and controlled graphs), and DRUNet-deblocking. Each row lists its pitfalls. The NAFNet weights are only on Google Drive, so pin the computed hashes above.
7. **Licence-tag mismatches to correct in our NOTICE file:**
   - Acly/MobileSAM is tagged MIT; upstream is Apache-2.0 (a NOTICE names Apache-2.0).
   - Heliosoph SCUNet's card says Apache-2.0 but its LICENSE file is MIT.
   - Qualcomm DA-V2 is tagged MIT, and its LICENSE file points at the transformers licence.
   - onnx-community ISNet is tagged AGPL-3.0 (the weights are Apache-2.0 through the DIS repo: never take that copy).
   - onnx-community SAM 2.1 has no licence tag.
   - NAFNet's LICENSE is MIT plus Apache-2.0 (hence GitHub's NOASSERTION).
8. **Notices to ship:**
   - BSD-3 and MIT texts with copyright lines: Xintao Wang; Kai Zhang (KAIR/DPIR); megvii-model; ZhengPeng7.
   - Apache-2.0 texts: SCUNet, FBCNN, U²-Net, MobileSAM, EfficientSAM, SAM 2, DA-V2 and BasicSR.
   - DirectML's `LICENSE.txt` and `ThirdPartyNotices.txt`.
9. **Fixed-shape and size constraints the engine must honour:**

   | Model | Constraint |
   |---|---|
   | x2plus | even H/W |
   | SCUNet | ×64 |
   | DRUNet | ×8 |
   | FBCNN export | ×8 unless the pad is rewritten |
   | U²-Net | 320² |
   | BiRefNet | 1024² |
   | MobileSAM encoder | longest side 1024 |
   | SAM 2 / EfficientSAM | stretched to 1024² |
   | DA-V2 | ×14 |
   | OpenCV NAFNet | minimum about 384 px |

10. **Size budget:** FBCNN (≈288 MB fp32), NAFNet-w64 (≈272 MB), DRUNet (131 MB) and BiRefNet (973 MB full) are heavy for npm. fp16 variants exist for some; they are unverified on CoreML/DirectML. **Resolved for FBCNN (S5, 2026-09-29):** it ships with its weights stored as float16 and computed in float32 (`tests/models/export/fp16_storage.py`, 144 MB, 88 dB from float32), under the 256 MB package cap.
11. **Runtime:**
    - The Windows GPU path is frozen at ORT 1.24.4 because DirectML is in "sustained engineering"; the macOS/Linux ORT versions will drift from it.
    - Intel macOS is limited to ORT 1.23.2.
    - The osx-arm64 1.28.2 tarball duplicates the dylib and adds a 48 MB dSYM; ship one copy.
12. **Still unverified:**
    - ~~the REDS and SIDD dataset licences~~ — resolved 2026-10-02: SIDD is MIT (abdokamel.github.io/sidd), REDS is CC BY 4.0 (credit Nah et al., CVPR 2019 workshops)
    - which data trained realesr-general-x4v3/wdn
    - the datasets behind SCUNet's blind models
    - FBCNN's parameter count (inferred from file size)
    - `ort` rc.13 initializer override
    - EfficientSAM label-0 behaviour
    - how to pass "no box" to the onnx-community SAM2 decoder

---

## 10. Inpainting (AI remove) — added 2026-09-30

The engine's `inpainter` kind (`RetouchStep::Remove`, `InpainterRef`) takes an image and a one-channel mask. LaMa is how it is tested, and since Pass 14 (the 2026-10-02 model policy) it ships as `@xuckless/pixl-model-lama`.

**2026-10-07: a retired model is kept locally as a distillation teacher.** Every `retired` entry names its folder in `kept_as_teacher`: `teachers/<id>/`, outside the repository, with the files as pinned, `SHA256SUMS`, the licence text(s) and `TEACHER.md`. The weights' licence governs each teacher's use, distillation included. The seven teachers (fbcnn-color-qf, u2net, sam2-1-hiera-small, realesr-general-x4v3-fp16w, nafnet-reds-w64, lama, real-esrgan-x2plus) come to 1,024 MB.

**2026-10-07: Real-ESRGAN x2plus is retired** (after review by eye). SPAN ×4 then Lanczos3 ↓2 makes a closer ×2 on every window (PSNR 31.36 / 37.59 / 57.14 dB against x2plus's 21.79 / 29.81 / 40.67, SSIM 0.959 / 0.956 / 0.998 against 0.799 / 0.815 / 0.994) in 21–26 ms against 464–502, at 1.7 MB against 67 MB. A host's ×2: SPAN ×4 then ↓2 for clean sources, realesr-general-x4v3 then ↓2 for damaged ones.

**2026-10-07 (Pass 95a): on-demand models.** BiRefNet lite, EfficientSAM3 EV-M and SAM 3 move from `pending` to the roster's new `on_demand` list: downloads, never npm packages (SAM 3 is 3.36 GB, EfficientSAM3 386 MB, BiRefNet 224 MB). Each file states `hosted`, null while a file is not hosted. `@xuckless/pixl-models`' `onDemand()` lists them with their size, licence texts and NOTICE; SAM 3's and EfficientSAM3's NOTICE quotes the SAM License's redistribution clauses (1.b.i, 1.b.v) as written, and EfficientSAM3 carries its code's Apache-2.0 text beside it.

**2026-10-08: SAM 3 and EfficientSAM3 hosted; SAM 3 the phrase model.** **Hosted (2026-10-08):** PIXL's exports are on Hugging Face, public, with the SAM License and a model card: [`xuckless/pixl-sam3-onnx`](https://huggingface.co/xuckless/pixl-sam3-onnx) at `cca34977` (the float16-storage image and text encoders, 909 + 707 MB, and the decoder, 130 MB) and [`xuckless/pixl-efficientsam3-onnx`](https://huggingface.co/xuckless/pixl-efficientsam3-onnx) at `7e9f0f68` (the three EV-M graphs, 385 MB, with the code's Apache-2.0 beside the SAM License). The roster pins each file's resolve URL at those commits as its `url` and `hosted`. SAM 3's roster files are now the float16-storage pair (decided 2026-10-06; the same masks as float32 on the road, IoU 1.0000); the float32 pair left the roster, its figures kept in `measured`. **SAM 3 is the on-demand phrase model and EfficientSAM3 the lighter alternative**: on 12 real photos EfficientSAM3 answered confidently wrong on vague phrases ("background building", "cityscape" → the sky) where SAM 3 answered nothing. `tests/models/fetch.sh` fetches them only with `PIXL_FETCH_SAM3=1` / `PIXL_FETCH_EFFICIENTSAM3=1` (1.7 GB and 0.38 GB, kept out of CI; `tests/segment_concept.rs` stays `#[ignore]`, run by hand).

**2026-10-07 (Pass 95a): SPAN ×4 and Depth Anything V2 Small ship.** SPAN (`@xuckless/pixl-model-span-x4-ch48`) ships beside realesr-general-x4v3, not instead: it is ahead by PSNR and SSIM on clean downscales at half the time, and x4v3, GAN-trained, is the pick for damaged or heavily compressed sources (2026-10-07, after the strips: both stay). Depth Anything V2 Small (`@xuckless/pixl-model-depth-anything-v2-small`) measured mean AbsRel 0.0346 and δ<1.25 0.9955 on Middlebury 2014 (13 independent scenes); only the Small weights are Apache-2.0, and the package's licence text says so.

**2026-10-04: MI-GAN replaces LaMa** ("Retire LaMa"). PIXL's export of MI-GAN 512 (Picsart, MIT code and weights; `tests/models/export/export_migan.py`) ships as `@xuckless/pixl-model-migan-512`; on the same pasted disc it leaves 0.046 against LaMa's 0.047, and the whole conversion takes 0.4 s against 5.0 s (8 CPU threads), at 28 MB against 208 MB. LaMa is in the roster's `retired` list with its upstream URL and pin kept, and `@xuckless/pixl-model-lama` stays published until Playroom has moved off it; the table below is its record.

| model | code licence | weights terms | ONNX source URL | sha256 | size | tensor convention | verdict |
|---|---|---|---|---|---|---|---|
| **LaMa** (big-lama) | Apache-2.0 (https://github.com/advimman/lama at `786f5936b27fb3dacd2b1ad799e4de968ea697e7`) | Trained on **Places2** (Places365-Challenge), whose terms allow non-commercial research and education only. | https://huggingface.co/Carve/LaMa-ONNX (rev `c3c0c9e468934d62e79c329e35d82dd09ff8c444`) `lama_fp32.onnx`, Apache-2.0-tagged; exported with an exportable FourierUnit, opset 17 | `1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6` (= HF LFS) | 208,044,816 B | `image` f32 `[b,3,512,512]` RGB 0–1, `mask` f32 `[b,1,512,512]` 1 = fill → `output` `[b,3,512,512]` 0–255 (ends in a Clip). **Fixed 512²**; the Carve notebook re-exports other sizes. | **SHIP** (Pass 14) under the 2026-10-02 policy: Apache-2.0 weights; Places2's non-commercial terms are the data's. (was TEST ONLY) |

Measured (`tests/ai_remove.rs`, CPU, 8 threads, ORT 1.28.2): a red disc pasted onto a 768 × 512 crop of the road photograph, shown 1:1 on the 512 grid — mean absolute error in the disc 0.047 (content-aware fill 0.051; the pasted object 0.317). Load 3.0 s, run 1.4 s. On dense foliage LaMa's fill is smoother than the texture around it, and a crop larger than 512 px comes back enlarged: context costs resolution.

SDXL inpainting (Open RAIL++-M, commercial use allowed with its use restrictions passed on) is a later generative stage.

## 11. Named masks and faces: added 2026-10-07 (Pass 95e)

The measurements and decisions are in the table and notes below.

| Model | Licence (weights) | Training data and its terms | File | SHA-256 | Size | Status |
|---|---|---|---|---|---|---|
| **DINOv2 ViT-S/14 + ADE20K linear head** (`dinov2-s-ade`) | Apache-2.0 (facebookresearch/dinov2 at `7764ea0f`) | LVD-142M (backbone); ADE20K (head), whose terms are research-only | PIXL's export `dinov2_vits14_ade20k_linear.onnx`, a release asset | `fcc2ab76…` | 88,611,293 B | **SHIP:** sky (a stated stopgap, guided), vegetation, water. Buildings failed their bar and are not offered. |
| **MediaPipe Selfie Multiclass 256** (`selfie-multiclass`) | Apache-2.0 (the model card) | Google's own | HF `senty-au/selfie_multiclass_256x256-ONNX` at `6db8421a` | `35ec1ecd…` | 16,454,560 B | **SHIP:** hair, face skin, body skin, clothes. Not a silhouette (COCO 0.702). |
| **YuNet 2023mar** (`yunet-2023mar`) | MIT (© 2020 Shiqi Yu) | WIDER FACE (libfacedetection's training) | HF `opencv/face_detection_yunet` at `3cc26e7f` | `8f2383e4…` | 232,589 B | **SHIP as a stated stopgap:** 97.4 % one-face, smallest reliable face 1/8 of the long side. |
| **MediaPipe Face Mesh v2 + Blendshapes** (`face-mesh-v2`) | Apache-2.0 (MediaPipe's code and weights) | Google's own | HF `fernandotonon/QtMeshEditor-facemesh-onnx` at `32714088` and `-faceblendshapes-onnx` at `495864b0` | `d16e5a55…`, `37cf54d3…` | 4,920,979 B + 1,094,706 B | **SHIP as a stated stopgap:** outlines (eyes and inner mouth good; lips, oval and brows weaker, brows beta); blink unmeasured. |
| BiSeNet (yakhyo face-parsing, ResNet-18) | MIT | CelebAMask-HQ (non-commercial) | GitHub release `v0.0.1` | `0d9bd318…` | — | **Not shipped**: LaPa held out 0.434 sided and 0.659 side-free. Kept locally as a teacher. |

**Sidedness (item 78):** BiSeNet's and Face Mesh's "left" is the subject's.

## 12. PIXL's own models (0.20.0)

Not candidates: trained by PIXL, so the weights' licence is
PIXL's own, **Apache-2.0, copyright xuckless and PIXL**.
Their training sets' terms are credited in each entry's caveat:
raw.pixls.us (CC0), RawNIND (CC0, and CC BY-SA 4.0 for its `LucieB_*`
scenes), HDR+ (CC BY-SA 4.0), and the project's own photos (not in the X-Trans
model). `pixl-demosaic-v1-bayer` and `-xtrans` replace demosaicnet + PMRID on
a RAW; `pixl-enhance-v1` replaces FBCNN, NAFNet SIDD and NAFNet GoPro in a
host's chain (the borrowed models stay in the roster for now).

