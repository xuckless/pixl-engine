# ONNX exports of the restoration models

Four graphs that no one publishes as ONNX, made from the authors' own weights
by the scripts here. Each script checks the weights' sha256, exports with
the TorchScript tracer at **opset 17, fp32, batch 1, dynamic height and
width**, runs `onnx.checker` with shape inference, compares PyTorch with ONNX
Runtime (CPU) on crops of `tests/images/jpeg_test.jpeg`, measures what the
model is for, and exits non-zero on any failure. The architecture code is
copied into each script (with its licence and upstream commit), so nothing
beyond `requirements.txt` is installed; no basicsr.

## Running

```sh
python3 -m venv ~/.venvs/pixl-export                 # anywhere outside the repo
~/.venvs/pixl-export/bin/pip install -r tests/models/export/requirements.txt
cd tests/models/export
PY=~/.venvs/pixl-export/bin/python
$PY export_fbcnn.py       /path/to/fbcnn_color.pth              ../fbcnn_color_blind.onnx ../fbcnn_color_qf.onnx
$PY export_nafnet.py      /path/to/NAFNet-GoPro-width32.pth     ../nafnet_gopro_w32.onnx
$PY export_nafnet.py --variant sidd-w32 /path/to/NAFNet-SIDD-width32.pth ../nafnet_sidd_w32.onnx
$PY export_nafnet.py --variant reds-w64 /path/to/NAFNet-REDS-width64.pth ../nafnet_reds_w64.onnx   # retired
for g in image_encoder text_encoder decoder; do           # SAM 3: one graph a run fits 10 GB
  PYTHONPATH=/path/to/sam3-checkout $PY export_sam3.py --only $g /path/to/sam3.pt ../
done
PYTHONPATH=/path/to/efficientsam3-checkout/sam3 $PY export_sam3.py --variant efficientsam3-ev-m /path/to/efficientsam3_efficientvit.pt ../
$PY fp16_storage.py ../sam3_image_encoder.onnx ../sam3_image_encoder_fp16.onnx --input image --features 1008x1008 --mean 0.5 --std 0.5 --max-relative 0.05
$PY fp16_storage.py ../sam3_text_encoder.onnx ../sam3_text_encoder_fp16.onnx --input tokens --tokens ../sam3_tokens.json --max-relative 0.05
$PY export_pmrid.py       /path/to/PMRID-checkout               ../pmrid.onnx
$PY export_demosaicnet.py /path/to/demosaicnet-checkout         ../
$PY export_span.py        /path/to/SPAN-checkout spanx4_ch48.pth 4 ../span_x4_ch48.onnx
$PY export_migan.py       /path/to/MI-GAN-checkout migan_512_places2.pt ../migan_512_places2.onnx
$PY export_realesr_wdn.py /path/to/realesr-general-wdn-x4v3.pth ../realesr_general_wdn_x4v3.onnx
```

The weights are not fetched by the scripts (NAFNet's are on Google Drive
only); download them from the table below.

`export_realesr_wdn.py` also compares its result with
`../realesr_general_x4v3.onnx` (fetched by `tests/models/fetch.sh`; another
path with `--general-onnx`). Run times on a 28-thread x86-64: FBCNN ~45 s,
NAFNet ~20 s, wdn ~5 s. With the pinned toolchain every script writes the bytes
listed below (checked by re-running each one).

## Weights

| model | weights | bytes | sha256 |
|---|---|---|---|
| FBCNN colour | https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth (plain state dict) | 287,755,111 | `8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8` |
| NAFNet GoPro width 32 | Google Drive `1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj` (`NAFNet-GoPro-width32.pth`, linked from the NAFNet README), key `params` | 68,671,121 | `19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c` |
| NAFNet SIDD width 32 (pending) | Google Drive `1lsByk21Xw-6aW7epCwOQxvm6HYCQZPHZ` (`NAFNet-SIDD-width32.pth`), key `params` | 116,861,841 | `89c70e808d1783b6c07911306e106aaf0d4f7f3da8c61078b99ff7f8929a26f4` |
| NAFNet REDS width 64 (retired) | Google Drive `14D4V4raNYIOhETfcuuLI3bGLB-OYIv6X` (`NAFNet-REDS-width64.pth`), key `params` | 271,756,689 | `175fe8b3cdf3abedfbc87769779c3d9f491e05bb2e73ea9d627883f90a4b2df3` |
| SPAN ×4 (pending) | Google Drive `1iYUA2TzKuxI0vzmA-UXr_nB43XgPOXUg` (an archive, `675b653c…`), its `spanx4_ch48.pth` | 18,029,841 | `28fef8c6c845a0169afed9f9f566679990ef4c03fef9885298655fb5e4036402` |
| MI-GAN 512 (pending) | Google Drive folder `1xNtvN2lto0p5yFKOEEg9RioMjGrYM74w`, `migan_512_places2.pt` | 29,553,256 | `1d6087eee0aac8923ad2606be5d8caeb4824d3e4de331995e420c74e124a466a` |
| SAM 3 (on demand; its exports on HF) | `facebook/sam3` on Hugging Face (gated, SAM License), `sam3.pt` | 3,450,062,241 | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |
| EfficientSAM3 EV-M (on demand; its exports on HF) | `Simon7108528/EfficientSAM3` at `85b05896`, `efficientsam3_ft/efficientsam3_efficientvit.pt` | 468,394,477 | `086b04b2e7da7cc98aa4621b70c7291608aa9d187357b98d03bd4d6533ed5a17` |
| realesr-general-wdn-x4v3 | https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth, key `params` | 4,885,111 | `1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca` |

## Outputs

| file | bytes | sha256 |
|---|---|---|
| `fbcnn_color_blind.onnx` | 287,705,612 | `a491aa5dcdf87357775113dbfb013861543ec8b223c16ad7397fefa664a31bef` |
| `fbcnn_color_qf.onnx` | 287,705,641 | `2282c36f7eef63e5baa7efca8022e39122fd13d4cff14b3db09fb56e1c912384` |
| `nafnet_gopro_w32.onnx` | 68,856,744 | `53d7bc56d93b6776f9df847bd82feb797195a378d59f3267afcc86fb8a33e2e6` |
| `pmrid.onnx` | 4,165,341 | `22d319e8246f5b10ecda9e0ab01e3abf05eb1084e5bba6a8be3a274045806a89` |
| `demosaicnet_bayer.onnx` (pending) | 2,253,427 | `61ca592a53d996a843f7c7354e0b681ae10079347f9441fb3c8419bbebbba8bf` |
| `demosaicnet_xtrans.onnx` (pending) | 1,645,743 | `0304768201eb14f3a93fb236b6a7375d9ec393541b5f9c1f2e1e97d3755b3477` |
| `nafnet_sidd_w32.onnx` (pending) | 117,048,777 | `456dc6cbaa357675e94cab5af74610167b8f11cb4528d76107378760a9b215b4` |
| `nafnet_reds_w64.onnx` (retired) | 271,964,659 | `8c14d6a7d831f6d7d313fad541e45956b46a3a8b61823df596ca7279312d79be` |
| `span_x4_ch48.onnx` (pending) | 1,718,936 | `320753a09ce0ac477d0dc1e033aef6263ff3ba4f53f0e9dfaa0e5410dcd47038` |
| `migan_512_places2.onnx` (pending) | 28,031,940 | `819afffb1c32df2973116378cba7f72311b6841b90323ef07f55b5f5785c7487` |
| `sam3_image_encoder.onnx` (local only: the float32 source of the fp16 file) | 1,815,749,635 | `7c048addd01e0d4a720c17c86588596053c0c07834ca9386785e134383b4d60b` |
| `sam3_text_encoder.onnx` (local only: the float32 source of the fp16 file) | 1,413,339,604 | `193e2330ba1bbbb3101cc6329e1acff181e534436aa19680877227a09b906dea` |
| `sam3_decoder.onnx` (on demand, hosted on HF; 8 exemplar slots) | 129,868,227 | `f6749e7b7a558ab3b16b0ba75075ebe7086003d86d129f8fa831dea727f01a28` |
| `sam3_image_encoder_fp16.onnx` (on demand, hosted on HF; the same masks as float32) | 908,717,454 | `709e68c56ba6c1e40c0cfa3381b06b29fc358b1281c706e02c1ff45d71dead8c` |
| `sam3_text_encoder_fp16.onnx` (on demand, hosted on HF; the same masks as float32) | 706,988,044 | `2145c1a55137ea64076b441b48a79feaeebdcc6932154c9f702e54702a96eab9` |
| `efficientsam3_ev_m_image_encoder.onnx` (on demand, hosted on HF) | 85,436,582 | `2ed08306579138120dbf9f1110fd31784d1c20fe1b67fa2187a0a2a6d7c82729` |
| `efficientsam3_ev_m_text_encoder.onnx` (on demand, hosted on HF; MobileCLIP-S0) | 169,171,689 | `3065ea6116f21f6e22bc70a0c041e5da9ae05fdec7b48df953394f5657609590` |
| `efficientsam3_ev_m_decoder.onnx` (on demand, hosted on HF; 8 exemplar slots) | 129,858,624 | `16accc22a07ee99c73ef8a14e286ec567f94c116e0d8efa1a3a6c0bc9a2596a8` |

**Hosted (2026-10-08).** PIXL's SAM 3 and EfficientSAM3 exports are on
Hugging Face, public, with the SAM License and a model card each:
`xuckless/pixl-sam3-onnx` at `cca349774d14ab6913245305e64d2d9c0817126e` (the two
fp16-storage encoders and the decoder) and `xuckless/pixl-efficientsam3-onnx` at
`7e9f0f6857d8cdf22c3baabd41e04750defa59c9` (the three EV-M graphs), each file at
the size and sha256 above. The float32 SAM 3 encoders are not hosted.

**SAM 3 and EfficientSAM3 (Pass 93, 2026-10-06).**
- **EfficientSAM3's text encoder.** Every export before 2026-10-06 built
  MobileCLIP-S1 against EV-M's checkpoint, which holds S0. The builder loads
  with `strict=False`, so 96 keys went missing without an error, the text
  transformer kept its random initialisation, and the bytes changed run to
  run (`f451cdf8…`, `80d6f84f…`, `b0a188c9…`, all 253,122,007 B). Any text →
  mask figure from those files is invalid. `export_sam3.py` now refuses any
  missing key itself, and S0 loads with 0 missing and 0 unexpected. The S0
  files are byte-reproducible (exported twice to the same bytes).
- **EfficientSAM3's image encoder** moved from `50b774ff…` (85,436,584 B) to
  `2ed08306…` with the same 147 initializer values and the same 1,100-op
  graph: only the tracer's constant names moved.
- **SAM 3's checkpoint** loads with 0 missing keys. Its 22 unexpected keys,
  `backbone.vision_backbone.sam2_convs.*`, are the SAM 1-style interactive
  neck (upstream's `necks.py:99`), built only with
  `enable_inst_interactivity=True`. They are accepted by that prefix and that
  count only.
- **The checks feed the road photograph** (`photograph()`), not noise, since
  Pass 93. `--check-existing` checks the files already in OUT and exports
  nothing.
- **Reproducible bytes, later.** A graph whose weights are all loaded has
  reproduced its bytes so far; one that did not had random weights. A future
  safeguard could save with canonical initializer names, so a renamed
  constant cannot move a pin. This is a note only.
- **Peak memory** (cgroup `memory.peak`, the 10 GB container). It includes
  page cache: the checkpoint and the ONNX files read from disk, which the
  kernel reclaims before it kills. So a peak above the cap without a kill
  is possible (`--check-existing` on SAM 3 read 10.5 GB and finished). The
  anonymous memory is what kills. An 8 GB machine cannot run these:

  | step | peak |
  |---|---|
  | `export_sam3.py --only decoder` (SAM 3) | 7.2 GB |
  | `fp16_storage.py`, SAM 3's image encoder | 6.8 GB (killed at 10 GB before `fp16_storage` held one model at a time) |
  | `fp16_storage.py`, SAM 3's text encoder | 4.4 GB |
  | `tests/segment_concept.rs`, one test at a time | 5.5 GB |

The pending rows were made 2026-10-04 with exactly `requirements.txt` and
each written twice to the same bytes. PMRID's and demosaicnet's first
exports (a cloud session, torch 2.14.1) had other bytes (`8c9ebc26…`,
`3c340b8b…`, `0b639515…`) at the same sizes and the same measurements; the
pins are this toolchain's. NAFNet SIDD's, SPAN's, MI-GAN's, PMRID's and
demosaicnet's files are on `models-r1`, each
checked by its SHA-256 after the upload; SAM 3's and EfficientSAM3's stay
on the machine that made them. demosaicnet's check also needs `scipy` (its
bilinear baseline). The SAM scripts run in the same toolchain with
torchvision 0.29.0+cpu and the packages each checkout imports (timm, iopath,
ftfy, regex, triton, opencv-python-headless, `setuptools<81`), the
checkout on `PYTHONPATH`.
| `realesr_general_wdn_x4v3.onnx` | 4,866,418 | `51b60ab520da64b4c3edb8416acd139313046993d56504caa4843437ca2bfc36` |

One file each, weights inside (no `.onnx.data` sidecar), IR 8, opset 17.

## Tensor conventions

All images are `float32` NCHW, batch 1, **RGB, sRGB-encoded, `0..1`**. No
output is clamped: clamp to `0..1` before quantising.

| file | inputs | outputs | H, W |
|---|---|---|---|
| `fbcnn_color_blind.onnx` | `input` `[1,3,H,W]` | `output` `[1,3,H,W]`, `qf_pred` `[1,1]` | any (≥ 1); replicate-padded to ×8 inside the graph and cropped back |
| `fbcnn_color_qf.onnx` | `input` `[1,3,H,W]`, `qf_input` `[1,1]` | `output` `[1,3,H,W]`, `qf_pred` `[1,1]` | as above |
| `nafnet_gopro_w32.onnx` | `input` `[1,3,H,W]` | `output` `[1,3,H,W]` | any (≥ 1); zero-padded to ×16 inside the graph and cropped back |
| `realesr_general_wdn_x4v3.onnx` | `input` `[1,3,H,W]` | `output` `[1,3,4H,4W]` | any (≥ 1) |

No multiple is required of the caller, but a tile that already is one (×8 for
FBCNN, ×16 for NAFNet) wastes no work on padding.

**FBCNN's quality convention** is `qf = 1 − QF/100` in both directions: JPEG
quality 30 is `qf_input = 0.7`, and a `qf_pred` of 0.2991 means quality 70.1.
`qf_pred` is a sigmoid, so `0..1`. The blind graph conditions the restoration
on its own `qf_pred` (upstream's `qf_input=None` path); the controlled graph
conditions on `qf_input` and still reports what it predicted. A lower quality
told to the controlled graph means stronger smoothing (FBCNN's "flexible
control"): on a q30 JPEG, telling it 90 then 5 takes the output's Laplacian
energy from 0.166 to 0.108 on one crop (0.191 to 0.183 on a smoother one),
and telling it the truth (30) gives the best PSNR of 90/70/50/30/10/5
(checked on those two crops, not by the script).

**NAFNet** is plain `NAFNet`, not the `NAFNetLocal` (TLC) that
`options/test/GoPro/NAFNet-width32.yml` names. TLC is the same weights with
its global average pools replaced by 384×384 local ones at test time, which
cannot run below that size; the block counts are the config's (width 32,
enc_blk_nums [1,1,1,28], middle_blk_num 1, dec_blk_nums [1,1,1,1]).

**realesr-general-wdn-x4v3** is general-x4v3's architecture with weights that
keep more noise. Real-ESRGAN's `--denoise_strength s` interpolates the
*weights* (`s·general + (1 − s)·wdn`); blending the two graphs' outputs is not
the same.

## Upstream code and licences

| model | code, commit | licence |
|---|---|---|
| FBCNN | https://github.com/jiaxi-jiang/FBCNN at `54d1831927506b3247e2d4d245abb4f4dab1a1cd`, `models/network_fbcnn.py` | Apache-2.0 |
| NAFNet | https://github.com/megvii-research/NAFNet at `2b4af71ebe098a92a75910c233a3965a3e93ede4`, `basicsr/models/archs/NAFNet_arch.py`, `arch_util.py` | MIT (Copyright (c) 2022 megvii-model); the BasicSR-derived parts (`LayerNorm2d`) Apache-2.0 (Copyright 2018-2020 BasicSR Authors). Ship NAFNet's whole `LICENSE`, which holds both. |
| SRVGGNetCompact | https://github.com/xinntao/Real-ESRGAN at `a4abfb2979a7bbff3f69f58f58ae324608821e27`, `realesrgan/archs/srvgg_arch.py` | BSD-3-Clause (Copyright (c) 2021 Xintao Wang) |

Dataset caveats (DIV2K "academic research purpose only" behind FBCNN and
Real-ESRGAN; GoPro CC BY 4.0) are in `docs/ai/roster.md`.

## What differs from upstream, and why

The module trees, and so the state-dict keys, are upstream's; every weight
loads with `strict=True`. Each change leaves PyTorch's output bit-identical
to the untouched upstream module on the same weights (checked for all three),
except the last, which changes only the order of a float32 sum:

- **FBCNN pad**: `(8 - h % 8) % 8` on the traced shape instead of
  `int(np.ceil(h / 8) * 8 - h)`, the same number, but not frozen to the size
  the tracer saw.
- **NAFNet `LayerNorm2d`**: the custom `autograd.Function` becomes its own
  forward in plain ops (mean and biased variance over channels, eps 1e-6);
  the weight is viewed as `(1, -1, 1, 1)` so it folds to a constant.
- **NAFNet `SimpleGate`**: two fixed slices instead of `chunk` on the traced
  shape, so the graph holds no shape arithmetic outside the one pad and crop.
- **SRVGG**: `out += base` is written `out = out + base`.
- **NAFNet's channel-attention mean** (`AdaptiveAvgPool2d(1)` in all 36
  blocks) is exported as a mean along each row and then down the column of
  row means (two `ReduceMean`s), instead of one `GlobalAveragePool`. ONNX
  Runtime's CPU `GlobalAveragePool` sums all H×W pixels in one float32 run,
  which put the output **0.14** (max) from a float64 reference on a 720×1280
  frame, where PyTorch float32 is 3.4e-3 from it. The two-stage mean brings
  ONNX Runtime to 3.1e-3, PyTorch's own level.

## Verification (as the scripts report it)

**FBCNN**: torch vs ONNX Runtime, max / mean |Δ| of `output` (`qf_pred` ≤ 6e-8):

| size | blind | controlled, `qf_input` 0.7 |
|---|---|---|
| 64×96 | 8.9e-7 / 6.8e-8 | 7.5e-7 / 8.2e-8 |
| 136×200 | 1.3e-6 / 1.7e-7 | 1.3e-6 / 1.7e-7 |
| 61×93 (not ×8) | 1.3e-6 / 1.8e-7 | 1.2e-6 / 1.8e-7 |

On 16 crops (256×256, a 4×4 grid over the photo box-reduced 2×) encoded
with libjpeg at q20, the blind graph raises PSNR from the plain decode by
+1.38 dB on average (+0.81 to +2.28). On the diagram (`sfsfs.png`, text and
flat colour) the gain is +6.54 dB. Its quality estimate on every crop is
within 0.34 of the truth at q20, q30 and q70 (e.g. 30.0 and 70.1). The
controlled graph at `qf_input` 0.7 on a q30 JPEG gains +2.30 dB, and
told exactly what the blind graph predicted it returns the blind output bit for bit.

**NAFNet**: this network is ill-conditioned in float32 at larger sizes
(activations pass 4e4 in its 28-block stage), so two correct float32 runs
can differ by more than 1e-4, and the test is against float64. ONNX Runtime
must be within twice PyTorch float32's own distance from it:

| size | ORT vs torch fp32, max / mean | torch fp32 vs fp64 | ORT vs fp64 |
|---|---|---|---|
| 64×96 | 1.6e-7 / 1.9e-8 | 1.5e-7 / 1.6e-8 | 1.8e-7 / 2.1e-8 |
| 136×200 (not ×16) | 9.5e-4 / 2.3e-5 | 4.6e-4 / 2.1e-5 | 5.4e-4 / 2.0e-5 |
| 61×93 | 2.4e-4 / 3.5e-5 | 8.6e-5 / 1.3e-5 | 1.5e-4 / 2.2e-5 |
| 720×1280 | 3.7e-3 / 1.7e-4 | 3.4e-3 / 7.9e-5 | 3.1e-3 / 1.5e-4 |

On 8 crops (256×256) blurred by a horizontal 9-pixel box and stored as 8
bits, the graph raises PSNR against the sharp crop by +3.74 dB on average
(+2.22 to +5.79; e.g. 18.94 → 24.73 dB).

**realesr-general-wdn-x4v3**: torch vs ONNX Runtime, max / mean |Δ|: 64×96
3.4e-6 / 2.3e-7, 136×200 1.6e-5 / 3.9e-7, 37×50 5.2e-6 / 3.1e-7. The same
script run on the general-x4v3 weights reproduces the published
`realesr_general_x4v3.onnx` exactly: outputs identical, all 101 weight tensors
bit-equal. Against that graph on 128×128 crops, wdn differs (mean |Δ|
0.0045 to 0.035), both box-average back to their input (wdn 29.6 to 49.2 dB,
general 26.5 to 43.6 dB), and on flat areas wdn keeps more of an added
σ = 8/255 noise (sky 0.0075 vs 0.0052, road 0.0160 vs 0.0116).

The exporter: `torch.onnx.export(..., dynamo=False)`. Since PyTorch 2.9 the
default is the torch.export-based exporter, which emits opset 18+ with an
external-data sidecar; the TorchScript tracer still ships in 2.14 behind a
deprecation warning. `common.py` holds the helpers the three scripts share.

## Float16 storage (`fp16_storage.py`)

GitHub Packages caps a package at 256 MB, and FBCNN's float32 weights are
288 MB. `fp16_storage.py IN OUT --input input [--extra qf_input=0.8]` stores
every float32 initializer of at least 1024 elements as float16 and casts it
back to float32 inside the graph, so the arithmetic stays float32 (ONNX Runtime
folds the casts at load). It checks the result against the original on a crop
of the photograph and refuses one further than `--min-psnr` (50 dB); the
output is byte-identical on every run.

| File | Bytes | SHA-256 | Against float32 |
|---|---|---|---|
| `fbcnn_color_blind_fp16s.onnx` | 143,923,468 | `4638eff82ffbb713b4960c88764005d1b40972ddc3a2109fd0b30c8baab1d578` | 88.73 dB, max 0.083 of an 8-bit code |
| `fbcnn_color_qf_fp16s.onnx` | 143,923,497 | `e30af666501fd092da6bad597f2a61502a5e76b5af4b28d9467dd024c3badb98` | 87.84 dB, max 0.116 of a code |

Both are assets of the `models-r1` release; they are what the tests run and
what ships. Their gains over libjpeg's decode are the float32 export's to
0.01 dB, and they run as fast (445 vs 434 ms per 256² tile).

**SAM 2.1 Hiera-Base+'s encoder** (Pass 14) is the same treatment of a graph
PIXL did not export: `sam2.1_hiera_base_plus.encoder.onnx` from vietanhdev's
`sam2.1_hiera_base_plus_20260221.zip` (277,472,669 bytes, `c4623a45…`). Its
outputs are features, not a picture, so it is checked with `--features
1024x1024`: the whole photograph stretched to the encoder's grid, every output
compared, refused when an output's largest difference passes `--max-relative`
of its largest magnitude. `image_embed` moves by up to 1.1% of its range at
one point (mean 1.3e-4), so Base+ is made with `--max-relative 0.05`:

    python3 tests/models/export/fp16_storage.py sam2.1_hiera_base_plus.encoder.onnx \
        sam2.1_hiera_base_plus.encoder.fp16s.onnx --input image --features 1024x1024 --max-relative 0.05

| File | Bytes | SHA-256 | Against float32 |
|---|---|---|---|
| `sam2.1_hiera_base_plus.encoder.fp16s.onnx` | 139,371,908 | `0883b98aee673694bc16c69f104cd37a87af6a2ee8961d74afde5dde063647f5` | the decoder's masks: IoU 1.000 on the pasted ball, 0.9995 on the sky box (2 of 65 536 cells), predicted IoUs equal |

The masks are what was judged (the user's bar, IoU ≥ 0.99); the decoder ships
unchanged. Small's encoder (138 MB) fits as float32 and ships as it is.

The three pending files above were made 2026-10-03 in a cloud session with
torch 2.14.1, onnx 1.23.1 and onnxruntime 1.30.0 (not the pinned 2.14.0+cpu
toolchain), and re-running each gave the same bytes. Their weights are in
the upstream repositories (PMRID `8ebb9e8`, demosaicnet `959e9d1`), so the
scripts take a checkout rather than a downloaded file.
