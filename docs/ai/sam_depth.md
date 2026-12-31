# Click/box segmentation and depth: MobileSAM, EfficientSAM, SAM 2/2.1 tiny, Depth Anything V2 Small

Researched 2026-09-28. Every hash below is either the Hugging Face LFS oid (sha256, from
`https://huggingface.co/api/models/<repo>/tree/main`) or, where marked **(local)**, the sha256 I
computed on a file I downloaded and unpacked. The publisher does not state local hashes. Sizes are in bytes.
The tensor I/O was read from the downloaded graphs with `onnx` 1.23 (`onnxio.py`), not copied from model cards.

---

## 0. The preprocessing the three SAM families expect (checked against the official code)

| | SAM 1 / MobileSAM | EfficientSAM | SAM 2 / 2.1 |
|---|---|---|---|
| Resize | Longest side to 1024, aspect kept. `ResizeLongestSide.get_preprocess_shape`: `scale = 1024/max(h,w)`, `new = int(old*scale + 0.5)`. Resampling is `torchvision resize(to_pil_image(uint8 HWC))`, i.e. PIL bilinear | **Stretched** to 1024×1024 (`F.interpolate(..., (1024,1024), mode="bilinear")`) **inside the graph**, so the aspect ratio is not kept | **Stretched** to 1024×1024 (`Resize((1024,1024))`), done by the caller |
| Placement | Pad bottom/right to 1024×1024, so the image sits top-left (`F.pad(x,(0,padw,0,padh))`) | none (stretched) | none (stretched) |
| Normalisation | on 0..255 values: mean `[123.675,116.28,103.53]`, std `[58.395,57.12,57.375]` | on 0..1 values: mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]` (in graph) | on 0..1 values: the same ImageNet mean/std (`ToTensor` then `Normalize`) |
| Prompt coordinates | Original pixel coordinates × `1024/max(h,w)`, in the resized frame (`apply_coords`) | Original pixel coordinates. The graph rescales them by `1024/input_w`, `1024/input_h` | Original coordinates / (w,h) × 1024 (`transform_coords(normalize=True)`) |
| Mask threshold | logits > 0.0 | logits ≥ 0 | logits > 0.0 |

Sources:
- SAM 1 at commit `dca509fe793f601edb92606367a655c15ac00fdf`: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/utils/transforms.py, https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/sam.py (mean/std, pad), https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/utils/onnx.py (`SamOnnxModel`)
- SAM 2 at commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`: https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/sam2/utils/transforms.py
- EfficientSAM at commit `d525f622e6f640acf5a0fc37c7ca1f243da5bde0`: https://github.com/yformer/EfficientSAM/blob/main/efficient_sam/efficient_sam.py (`preprocess`), https://github.com/yformer/EfficientSAM/blob/main/onnx_models.py

**The SAM-1 ONNX decoder contract** (`SamOnnxModel`, and the official notebook `notebooks/onnx_model_example.ipynb`). The same contract applies to MobileSAM, because MobileSAM keeps SAM's decoder unchanged (README: "Original SAM and MobileSAM have exactly the same prompt-guided mask decoder").
- `point_labels` values:
  - 1 = foreground point
  - 0 = background point
  - 2 = box top-left corner
  - 3 = box bottom-right corner
  - −1 = padding point
- Without a box, you must append one padding point at `(0,0)` with label `-1`. With a box, you do not append one. The notebook says: "*If there is no box input, a single padding point with label -1 and coordinates (0.0, 0.0) should be concatenated.*"
- `mask_input` takes the previous `low_res_masks` logits `[1,1,256,256]` with `has_mask_input=[1]`, or zeros with `[0]`.
- `orig_im_size` is `[H, W]` as float32.
- Output `masks` holds logits already cropped to the pre-pad size and bilinearly upscaled to `orig_im_size`. Threshold them at 0.

---

## 1. MobileSAM

**Upstream:** https://github.com/ChaoningZhang/MobileSAM at HEAD `f706ad9c4eb7f219c00d9050e46328518ffb65d2`.
- **Code licence:** Apache-2.0 (GitHub SPDX).
- **Weights:** `weights/mobile_sam.pt` is checked into the repo (40,728,226 bytes, git blob `7ef2d090979fd9853adf17b7a99c8b94a1c5a6a7`). They carry the repo's Apache-2.0 licence, and there is no separate weights notice.
- **Training data:** the README says MobileSAM "is trained on a single GPU with 100k datasets (1% of the original images)", meaning a slice of SA-1B.
- **SA-1B terms:** https://ai.meta.com/datasets/segment-anything/ describes SA-1B as "Research purposes only" / "Limited; see full license language". The SAM README says: "By downloading the datasets you agree that you have read and accepted the terms of the SA-1B Dataset Research License."
- **Mitigating precedent:** Meta itself trained SAM on SA-1B and released the SAM checkpoints under Apache-2.0 (SAM README: "The model is licensed under the Apache 2.0 license"). That is the same data-to-weights situation.
- **Encoder:** Tiny-ViT, about 5.7M parameters in the exported encoder graph. The decoder is SAM's (about 4.06M in the export).
- **Official ONNX route:** `scripts/export_onnx_model.py` exports only the **decoder** (`SamOnnxModel`). No official encoder export exists.

| Export | Publisher / licence on card | Files (bytes, sha256) | Tensor I/O (read from graph) | Verdict |
|---|---|---|---|---|
| https://huggingface.co/Acly/MobileSAM (rev `0d3b403339b4674a82493d5e97964dd78089ddc8`) | Acly, a community account. The card says **MIT**, which does not match the upstream Apache-2.0; treat the weights as Apache-2.0. Export scripts are included in the repo. | `mobile_sam_image_encoder.onnx` 28,157,093 `580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749`; `sam_mask_decoder_single.onnx` 16,501,323 `93915fc7c993ab9d59ab8c9ccd3bce37f7509c81ab4150a74abd4d2abbd8570d`; `sam_mask_decoder_multi.onnx` 16,496,559 `8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe` (local hashes match the LFS oids) | **Encoder:** input `input_image` f32 **HWC `[H, W, 3]`**, RGB **0..255**, already resized by the caller so the longest side is 1024 (each side ≤ 1024). The graph does Sub(mean)/Div(std) → Transpose to CHW → Pad bottom/right to 1024 → batch. Output `image_embeddings` `[1,256,64,64]`. Opset 17, torch 2.0.1. **Decoder:** the SAM contract above. Inputs `image_embeddings [1,256,64,64]`, `point_coords [1,N,2]`, `point_labels [1,N]`, `mask_input [1,1,256,256]`, `has_mask_input [1]`, `orig_im_size [2]` (all f32). Outputs `masks` (logits at orig size), `iou_predictions` (`[.,1]` single or `[.,4]` multi), `low_res_masks`. | **SHIP.** Every tensor is f32 and the shapes are dynamic. Ship it with the Apache-2.0 notice. |
| https://huggingface.co/vietanhdev/segment-anything-onnx-models (rev `9effc01a9e135621d710d49159f1ffb0b6f724dc`), file `mobile_sam_20230629.zip` | Viet-Anh Nguyen (AnyLabeling / samexporter author). The card says Apache-2.0. | zip 36,655,105 `41aff2660b7531becfee21fb257c49933ddc892c554507bdb775bf504d443942`. Contents: `mobile_sam.encoder.onnx` 28,157,093 `20deef402855b31222b528f52b04807e41ebe47216ac0e39a0729f43491a0209` **(local)**; `sam_vit_h_4b8939.decoder.onnx` 16,500,272 `22cf85e35d14182f4b4712364264c06b22edbef63f065189586f080ef4e2f325` **(local)**; `config.yaml` | Encoder: the same HWC 0..255 contract as Acly's (the graphs are the same size, with different bytes). The decoder is the **SAM ViT-H decoder**, which is the same decoder MobileSAM uses, with the same SAM contract and a single mask output. | **SHIP** (alternative). Same content. Produced by samexporter (MIT, https://github.com/vietanhdev/samexporter @ `35133ce8670e0d190ac10cc08efba9b9a443fb51`, `convert_mobile_sam.sh`), which is the reproducible re-export route. |
| https://huggingface.co/qualcomm/MobileSam (rev `e77346b0f5b2bcf8db13b0a4a51f8f0cd748e25e`), S3 `https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/mobilesam/releases/v0.63.0/mobilesam-onnx-float.zip` | Qualcomm. The card says Apache-2.0. Its LICENSE file points to the segment-anything LICENSE. | zip 40,547,562 `f0fd030d7bc38c12e0e130392dfad7e68eda573b585aae8b7b48e6630d10cc7d` **(local)**. Contains `encoder.onnx` + `encoder.data` and `decoder.onnx` + `decoder.data` (external data), plus `metadata.json`. | Encoder: `image [1,3,1024,1024]` in 0..1, with normalisation baked into the graph (Sub, Mul), output `image_embeddings`. Decoder: `image_embeddings`, `point_coords [1,1,2]`, `point_labels [1,1]` → `masks [1,1,256,256]`, `scores [1,1]`. Opset 21. **Fixed to one point: no box, no mask_input, no negative clicks.** | **DO-NOT-SHIP**, because the export cannot do multi-click, box or refinement. The licence is not the problem. |

---

## 2. EfficientSAM

**Upstream:** https://github.com/yformer/EfficientSAM at HEAD `d525f622e6f640acf5a0fc37c7ca1f243da5bde0`.
- **Code licence:** Apache-2.0. The LICENSE is 11,357 bytes, which is the standard Apache-2.0 text.
- **Weights:** `weights/efficient_sam_vitt.pt` (EfficientSAM-Ti) and `efficient_sam_vits.pt.zip` are checked into the repo under the same licence.
- **Training data** (abstract, https://arxiv.org/abs/2312.00863): "we take SAMI-pretrained light-weight image encoders and mask decoder to build EfficientSAMs, and finetune the models on SA-1B". That brings the same SA-1B research-licence caveat as MobileSAM. The paper body places SAMI pretraining on ImageNet-1K, which I did not verify here.
- **Official ONNX:** the repo ships the exports itself:
  - `weights/efficient_sam_vitt_encoder.onnx` 24,799,761
  - `weights/efficient_sam_vitt_decoder.onnx` 16,565,728
  - `weights/efficient_sam_vitt.onnx` 41,365,520 (combined)
- The README says the export code comes from Kentaro Wada (labelme): "ONNX version of EfficientSAM including separate encoder and decoder is available on the Hugging Face Space".

| Export | Publisher / licence | Files (bytes, sha256) | Tensor I/O (from graph) | Verdict |
|---|---|---|---|---|
| https://huggingface.co/yunyangx/EfficientSAM (rev `1cf49585c39567bfc49e991ab8eb31f491ad4877`). yunyangx is the first author's account, linked from the README. The byte-identical files are in the GitHub repo under `weights/`: I downloaded `efficient_sam_vitt_encoder.onnx` and `efficient_sam_vitt_decoder.onnx` from GitHub and their sha256 matches the HF LFS oids. | Author. Apache-2.0. | `efficientsam_ti_encoder.onnx` 24,799,761 `84ed466ffcc5c1f8d08409bc34a23bb364ab2c15e402cb12d4335a42be0e0951`; `efficientsam_ti_decoder.onnx` 16,565,728 `a62f8fa5ea080447c0689418d69e58f1e83e0b7adf9c142e2bd9bcc8045c0b11`; `efficientsam_ti.onnx` (combined) 41,365,520 `143c3198a7b2a15f23c21cdb723432fb3fbcdbabbdad3483cf3babd8b95c1397`. The `efficientsam_s_*` files are the larger S variant (encoder 89,558,337). | **Encoder:** `batched_images` f32 `[B,3,H,W]` NCHW, **RGB 0..1, any H/W**. The graph stretches to 1024² and applies ImageNet mean/std. Output `image_embeddings [B,256,64,64]`. **Decoder:** `image_embeddings [B,256,64,64]`, `batched_point_coords [1,1,N,2]` (x,y in **original-image pixels**), `batched_point_labels [1,1,N]` f32, `orig_im_size` **int64** `[2]` = (H,W). Outputs `output_masks [1,1,3,H,W]` (3 logit masks bilinearly upsampled to `orig_im_size`), `iou_predictions [1,1,3]`, and an unnamed third output `onnx::Shape_1830` (the low-res masks). **Labels:**<br>– −1 = invalid/pad<br>– 1 = foreground point<br>– 2/3 = box corners<br>– label 0 has **no learned embedding** (`efficient_sam_decoder.py` only adds embeddings for −1/1/2/3, and its docstring says "each element is 1,2 or 3")<br>Negative clicks are therefore not really supported; behaviour with 0 is unverified. There is **no `mask_input`**, so iterative refinement is impossible. The decoder pads or truncates to `decoder_max_num_input_points` inside the graph. Opset 17, torch 2.1.1. | **SHIP** (author's own export, reproducible via `export_to_onnx.py`). Caveats: the image is stretched (no letterbox), there are no negative clicks and no mask refinement. |
| https://huggingface.co/opencv/image_segmentation_efficientsam (rev `1e791988b34b2098736003057da0f3e6bc826259`) | OpenCV Zoo. The LICENSE file is the Apache-2.0 text, and the README says "All files in this directory are licensed under Apache 2.0 License". | `image_segmentation_efficientsam_ti_2025april.onnx` 48,312,857 `4eb496e0a7259d435b49b66faf1754aa45a5c382a34558ddda9a8c6fe5915d77` (README also states MD5 `f23cecbb344547c960c933ff454536a3`); `…_2025april_int8.onnx` 20,479,928 `5ecc8d59…774b4e`; `…_2024may.onnx` 47,777,193 `e3957d2c…2943` (single point only) | A combined graph with fixed shapes: `batched_images [1,3,1024,1024]` (RGB 0..1, caller pre-resized; the graph still has Resize, Sub, Div), `batched_point_coords [1,1,6,2]`, `batched_point_labels [1,1,6]` → `output_masks [1,1,3,1024,1024]`, `iou_predictions [1,1,3]`. Maximum 6 points, padded with label −1 (see `efficientSAM.py`). Opset 17. | DO-NOT-SHIP, but only because the author's export is strictly better: it is dynamic and split into encoder and decoder, which caches the embedding across clicks. The licence is fine. |

---

## 3. SAM 2 / SAM 2.1 — Hiera-Tiny

**Upstream:** https://github.com/facebookresearch/sam2 at HEAD `2b90b9f5ceec907a1c18123530e92e794ad901a4`.
- **Licence:** README § License says "*The SAM 2 model checkpoints, SAM 2 demo code (front-end and back-end), and SAM 2 training code are licensed under Apache 2.0*". The fonts in the demo are OFL.
- **Training data:** SA-1B (research licence) and SA-V. SA-V is "released under the CC by 4.0 license" (`sav_dataset/README.md`).
- **Upstream checkpoint:** https://huggingface.co/facebook/sam2.1-hiera-tiny (apache-2.0, rev `de431c4043854a71d8101e17995dfe596bf101a5`). `sam2.1_hiera_tiny.pt` is 156,008,466 bytes, sha256 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.
- **Preprocessing:** see §0. The image is stretched to 1024², ImageNet mean/std is applied on 0..1, and coordinates are in the 1024 frame.

| Export | Publisher / licence | Files (bytes, sha256) | Tensor I/O (from graph) | Verdict |
|---|---|---|---|---|
| https://huggingface.co/vietanhdev/segment-anything-2.1-onnx-models (rev `6a3ac868340a3196a349050a6efae22a5acc0330`), `sam2.1_hiera_tiny_20260221.zip`. Made by samexporter (`samexporter/export_sam2.py`). | Viet-Anh Nguyen. The card says Apache-2.0, "License unchanged from upstream". | zip 116,507,723 `c602cb3f6fd297312a415f885f0df3f0eef9fbb334b069c9d30e828f2ae7c69a`. Contents **(local)**: `sam2.1_hiera_tiny.encoder.onnx` 109,471,931 `667384d1e686de6828b841ac8a24db0fafa2b3452494225f82eeedac56141230`; `sam2.1_hiera_tiny.decoder.onnx` 16,519,561 `c40f5aa7d37b681cd500481a85d44839fd81c93dce1e86271a2c866470d22105`; `config.yaml`. Both graphs are self-contained (no external data). | **Encoder:** `image [1,3,1024,1024]` f32, already normalised by the caller (stretch-resize, /255, ImageNet mean/std, as in samexporter `sam2_onnx.py`). Outputs, in this order: `high_res_feats_0` `[1,32,256,256]`, `high_res_feats_1` `[1,64,128,128]`, `image_embed` `[1,256,64,64]` (the graph shows symbolic dims; the decoder input shapes confirm them). The `no_mem_embed` is already added. **Decoder:** `image_embed`, `high_res_feats_0`, `high_res_feats_1`, `point_coords [L,N,2]` (1024-frame), `point_labels [L,N]` (f32: 1 fg, 0 bg, 2/3 box corners, −1 pad), `mask_input [L,1,256,256]`, `has_mask_input [L]`. The graph appends its own padding point, so the caller does not. Outputs `masks [L,3,256,256]` (low-res logits, **clamped to ±32**, multimask with the first token dropped) and `iou_predictions [L,3]`. The caller upsamples to the original size and thresholds at 0. Opset 18, torch 2.10.0. | **SHIP** (preferred). SAM-style contract including `mask_input` refinement, one embedding per image, Apache-2.0. |
| https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX (rev `814a066640debee5a91e70aa401fb8e17e030503`) | onnx-community (Hugging Face / transformers.js). **There is no README and no licence field** on the card; it inherits Apache-2.0 from `facebook/sam2.1-hiera-tiny`. | `onnx/vision_encoder.onnx` 354,238 `4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c` + `onnx/vision_encoder.onnx_data` 134,084,864 `e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc`; `onnx/prompt_encoder_mask_decoder.onnx` 213,114 `874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf` + `.onnx_data` 20,958,208 `e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47`. Also fp16, int8/uint8/quantized, q4, q4f16 and bnb4 variants (see the HF tree). | **Vision encoder:** `pixel_values [B,3,1024,1024]` → `image_embeddings.0 [B,32,256,256]`, `image_embeddings.1 [B,64,128,128]`, `image_embeddings.2 [B,256,64,64]`. **Decoder:** `input_points [B,1,N,2]` f32, `input_labels [B,1,N]` **int64**, `input_boxes [B,nb,4]` (xyxy), plus the three embeddings → `iou_scores [B,P,3]`, `pred_masks [B,P,3,h,w]` (low-res logits, 256×256 per transformers Sam2; symbolic in the graph), `object_score_logits [B,P,1]`. Labels (transformers `_embed_points`):<br>– 1 = positive<br>– 0 = negative<br>– −1 = not-a-point<br>– −10 = padding (zeroed)<br>**No `mask_input`**, so no refinement from a previous mask. How to pass "no box" to the required `input_boxes` input is unverified. `preprocessor_config.json`: `Sam2ImageProcessorFast`, size 1024×1024, `resample: 2` (bilinear), `rescale_factor` 1/255, ImageNet mean/std, `mask_size` 256, and `point_pad_value: -10` (in `processor_config.json`). Opset 18, torch 2.9.0. Weights live in external `.onnx_data`. | SHIP-able as an alternative, but the vietanhdev export is preferred: this one has no licence on the card, no mask_input and needs an external data file. |
| https://huggingface.co/vietanhdev/segment-anything-2-onnx-models (SAM **2.0** tiny, rev `071f58077599431edd0e5d2ac52ecca4c78f1cab`) | vietanhdev, Apache-2.0 | `sam2_hiera_tiny.encoder.onnx` 134,261,315 `4cc015ee18520e93f8c7ddfeaca7436039daaaaf19721b4b96a8810a805e82f7`; `sam2_hiera_tiny.decoder.onnx` 20,640,886 `f5a4bd656c143899fb7f52d64ed81e6f6aeb37d477a0b6da50146ac7cf2187bf`; `sam2_hiera_tiny.zip` 154,902,833 `7454c3af…e1ec` | Decoder I/O identical to the 2.1 row. Opset 17, torch 2.4.0. | Superseded by 2.1. Ship only if 2.0 is wanted. |
| https://huggingface.co/SharpAI/sam2-hiera-tiny-onnx (SAM 2.0, rev `2b467a10bfd7d49ba5fe6a00fbee4351f0b1a739`) | SharpAI, Apache-2.0. Converted from `facebook/sam2-hiera-tiny` (per `config.json`). | `encoder.onnx` 134,261,315 `df265cb552475e1b3a6cb57c939e57c95ed849bfc2f985c06efab85d8bca6db9`; `decoder.onnx` 20,639,854 `63198f1f1e273d8f2f4a9d1baf926e53a01d78dc50e0674640e1513dc00d9927`; `encoder.with_runtime_opt.ort` | Same samexporter-style contract (encoder `image` → `image_embed`, `high_res_feats_0/1`; decoder identical to vietanhdev's). Opset 18. | Redundant with vietanhdev. Do not ship both. |
| onnx-community/sam2-hiera-tiny-ONNX (rev `36fb6790…a571`) and onnx-community/sam2-hiera-tiny (rev `f5d8fb73…118a`, apache-2.0, 2024 layout) | onnx-community | See the HF trees. The graphs have the same I/O as the 2.1 row (checked for `-ONNX`). | — | Superseded by 2.1. |

**Confirmed 2026-10-01 (Pass 4, S7), from the graphs themselves** (python
`onnx` 1.23, the zip downloaded at the pinned revision and every SHA above
re-checked):

| Graph | Opset / IR | Inputs | Outputs |
|---|---|---|---|
| encoder | 18 / 8 | `image` f32 `[1, 3, 1024, 1024]` | `high_res_feats_0`, `high_res_feats_1`, `image_embed`, all f32, every dimension symbolic (`Reshape…_dim_k`) |
| decoder | 18 / 8 | `image_embed` f32 `[1, 256, 64, 64]`; `high_res_feats_0` f32 `[1, 32, 256, 256]`; `high_res_feats_1` f32 `[1, 64, 128, 128]`; `point_coords` f32 `[num_labels, num_points, 2]`; `point_labels` f32 `[num_labels, num_points]`; `mask_input` f32 `[num_labels, 1, 256, 256]`; `has_mask_input` f32 `[num_labels]` | `masks` f32 (symbolic, `[L, 3, 256, 256]` at run time); `iou_predictions` f32 `[L, 3]` |

So every prompt input is `f32` (the labels too) and `mask_input`'s spatial
size is fixed at 256², which is what `segment_prompt` requires. `config.yaml`
in the zip states `input_size: 1024`. The two graphs are re-hosted unchanged
as assets of this repository's `models-r1` release (the upstream ships them
only inside the zip) and pinned in `tests/models/fetch.sh`; the roster entry
is `sam2-1-hiera-tiny`. Measured through PIXL: `tests/segment_prompt.rs` and
CLAUDE.md "Prompted segmentation".

---

## 4. Depth Anything V2 — Small

**Upstream:** https://github.com/DepthAnything/Depth-Anything-V2 at HEAD `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf`.
- **Licence:** README § LICENSE says "*Depth-Anything-V2-Small model is under the Apache-2.0 license. Depth-Anything-V2-Base/Large/Giant models are under the CC-BY-NC-4.0 license.*" **Only Small may ship.** onnx-community also hosts `depth-anything-v2-base` and `-large` exports, which are **DO-NOT-SHIP** (CC-BY-NC-4.0).
- **Upstream checkpoint:** https://huggingface.co/depth-anything/Depth-Anything-V2-Small (apache-2.0, rev `03876f8651c73a60fe4c2c48294e09fcb6838fcf`). `depth_anything_v2_vits.pth` is 99,218,434 bytes, sha256 `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378`.
- **Training data** (paper Table 7, https://arxiv.org/html/2406.09414):
  - 595K synthetic labelled images: BlendedMVS, Hypersim, IRS, TartanAir, VKITTI 2
  - 62M unlabelled real images, pseudo-labelled: BDD100K, Google Landmarks, **ImageNet-21K**, LSUN, Objects365, Open Images V7, Places365, **SA-1B**
  - Several of these datasets have research-only terms. That is the same data-to-weights caveat as the SAM family, and the authors nonetheless license Small as Apache-2.0.
- **Official preprocessing** (`depth_anything_v2/dpt.py::image2tensor`):
  - Convert BGR to RGB and divide by 255.
  - Resize with `keep_aspect_ratio=True`, `ensure_multiple_of=14`, `resize_method='lower_bound'` (both sides ≥ 518, rounded to a multiple of 14) and `cv2.INTER_CUBIC`.
  - Apply ImageNet mean/std.
  - Afterwards, upsample the output bilinearly (`align_corners=True`) to the original H×W.
- **Output:** relative (affine-invariant) inverse depth, i.e. disparity-like, where larger means nearer. It is not metric; the metric models are separate checkpoints.

| Export | Publisher / licence | Files (bytes, sha256) | Tensor I/O (from graph) | Verdict |
|---|---|---|---|---|
| https://huggingface.co/onnx-community/depth-anything-v2-small (rev `4472b7362082ad9968fee890ca0f1e5aca36b93d`) | onnx-community, Apache-2.0, `base_model: depth-anything/Depth-Anything-V2-Small` | `onnx/model.onnx` 99,060,839 `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c` (local hash matches the LFS oid); `model_fp16.onnx` 49,642,442 `2df6223f206b5164e21f664ace61dabeb9bb6a49b8b5a3e00510b4807d0f5b04`; `model_int8.onnx` 27,258,801 `01aa7a23…9001`; `model_q4.onnx` 27,404,416; `model_q4f16.onnx` 19,126,267; `model_bnb4.onnx` 26,077,648; `model_quantized/uint8.onnx` 27,258,801 `fcf51f1b…f20d` | `pixel_values` f32 `[B,3,H,W]` NCHW RGB, normalised with ImageNet mean/std on 0..1 → `predicted_depth` f32 `[B, 14·⌊H/14⌋, 14·⌊W/14⌋]` (**no channel dim**). H and W should be multiples of 14. **Opset 14, only standard ops** (torch 2.3.0), a single self-contained file. `preprocessor_config.json`: `DPTImageProcessor`, size 518×518, `keep_aspect_ratio: true`, `ensure_multiple_of: 14`, `resample: 3` (bicubic), rescale 1/255, ImageNet mean/std, `do_pad: false`. The HF processor picks the scale closest to 1 of the two sides, whereas upstream uses `lower_bound`, which gives slightly different sizes. The card marks `new_version: onnx-community/depth-anything-v2-small-ONNX`. | **SHIP** (preferred: plain ops, so the CoreML/DirectML EPs can take the whole graph). |
| https://huggingface.co/onnx-community/depth-anything-v2-small-ONNX (rev `c3b67641fd837b2368757101311e5d21e511441e`) | onnx-community, Apache-2.0 | `onnx/model.onnx` 127,382 `345f249eda90f33e0548890f2fe1e89662c1dbb5a8b7c10a50492558f65e85a3` + `onnx/model.onnx_data` 98,798,080 `c4fba31e921953367d8c5348b92296b2bf41f9cef9745ffaca01e2b1653e6d08`; fp16, q4, q4f16 and quantized variants in the tree | Same I/O names and layout (`pixel_values` → `predicted_depth [B,H,W]`). Opset 21 **plus `com.microsoft` contrib ops**: 12 × `MultiHeadAttention` and 23 × `SkipLayerNormalization`. Weights are in an external `.onnx_data`. | SHIP-able, but the contrib ops are ORT-specific. The CPU EP has them; whether the CoreML/DirectML EPs take them is unverified, and they may fall back to CPU partitions. Prefer the plain export above. |
| https://huggingface.co/qualcomm/Depth-Anything-V2 (rev `e268e8a3ced3648d0d18a40f6c107fbe3e8e02d0`), S3 `…/depth_anything_v2/releases/v0.63.0/depth_anything_v2-onnx-float.zip` | Qualcomm. The card says **license: mit**, while the LICENSE file says "The license of the original trained model can be found at https://github.com/huggingface/transformers/blob/main/LICENSE" (the transformers code licence, Apache-2.0). **Both disagree with the upstream weights licence (Apache-2.0).** The card states checkpoint "DepthAnything_V2_Small". | zip 91,925,714 `c5ca085652c1c761d069b407bce96d814ebec113a741498e90935c26810251c8` **(local)**. Contains `depth_anything_v2.onnx` 1,389,755 + `depth_anything_v2.data` 98,799,616 + `metadata.json`. | `image [1,3,518,518]` in 0..1 (normalisation in the graph) → `depth_estimates [1,1,518,518]`. **Fixed 518×518.** Opset 21. | **DO-NOT-SHIP.** The shape is fixed, forcing a square non-aspect resize, and the licence metadata is inconsistent. |

---

## 5. Verdict summary

| Role / model | Pick | Verdict | Why |
|---|---|---|---|
| Click/box seg — MobileSAM | `Acly/MobileSAM` encoder + `sam_mask_decoder_single.onnx` (or `_multi`), or vietanhdev `mobile_sam_20230629.zip` | **SHIP** | Apache-2.0 code and weights (the card's MIT tag is wrong; ship the Apache notice). Classic SAM decoder contract with points, box and mask refinement. About 28 MB + 16.5 MB. Caveat: distilled on 1% of SA-1B (research-licence dataset), as with Meta's own Apache-licensed SAM. |
| Click/box seg — EfficientSAM-Ti | author's `efficientsam_ti_encoder.onnx` + `efficientsam_ti_decoder.onnx` (GitHub `weights/` or HF `yunyangx/EfficientSAM`) | **SHIP** | Apache-2.0, published by the author. Caveats: fine-tuned on SA-1B; stretch resize; no negative-click embedding; no mask_input. |
| Click/box seg — SAM 2.1 Hiera-T | vietanhdev `sam2.1_hiera_tiny_20260221.zip` | **SHIP** | Meta states the checkpoints are Apache-2.0. About 109 MB + 16.5 MB. Refinement via mask_input. Trained on SA-1B and SA-V (CC BY 4.0). |
| Click/box seg — SAM 2.1 (alt) | onnx-community/sam2.1-hiera-tiny-ONNX | SHIP-able alt | No licence on the card (inherits Apache-2.0), no mask_input, external data. |
| Click seg — Qualcomm MobileSam | — | DO-NOT-SHIP | Fixed single point only. |
| Depth — DA-V2 Small | onnx-community/depth-anything-v2-small `onnx/model.onnx` | **SHIP** | Apache-2.0 (Small only), dynamic H/W (multiples of 14), plain opset 14. |
| Depth — DA-V2 Base/Large/Giant | — | DO-NOT-SHIP | CC-BY-NC-4.0. |
| Depth — Qualcomm DA-V2 | — | DO-NOT-SHIP | Fixed 518², licence metadata wrong. |

## 6. Open issues (this slice)

1. **Dataset-to-weights terms.** SA-1B is research-only, and it sits behind MobileSAM, EfficientSAM, SAM 2 and DA-V2's pseudo-labels (DA-V2 also uses ImageNet-21K). Every author licenses the weights permissively, and Meta did the same for its own SA-1B-trained SAM/SAM2. This needs legal sign-off, but it is not a blocker by the authors' own terms.
2. **Wrong licence tag on Acly/MobileSAM.** The card says MIT, but the upstream weights are Apache-2.0. Ship the Apache-2.0 LICENSE and NOTICE, not MIT.
3. **Missing licence on onnx-community SAM2.** onnx-community/sam2.1-hiera-tiny-ONNX has no README and no licence field.
4. **How to pass "no box" to onnx-community SAM2** (the required `input_boxes` input) is unverified.
5. **EfficientSAM negative clicks** (label 0) are unverified. The code gives label 0 no learned embedding.
6. **ORT contrib ops.** Whether the CoreML/DirectML EPs cover `com.microsoft` MultiHeadAttention and SkipLayerNormalization (DA-V2 `-ONNX` variant) is unverified. Avoid that variant by using the plain opset-14 export.
7. **External data files.** Several exports keep their weights in an external `.onnx_data` / `.data` file (onnx-community SAM2, DA-V2 `-ONNX`, all Qualcomm zips). The engine or packager must ship the sidecar next to the `.onnx` (ORT resolves it relative to the model path), or merge it into a single file before shipping.
8. **Encoder input layouts differ by family**, so the host needs per-family pre/post-processing:
   - MobileSAM encoder: HWC 0..255, letterboxed top-left
   - EfficientSAM: NCHW 0..1, stretched
   - SAM 2: NCHW normalised, stretched
