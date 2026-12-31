#!/usr/bin/env python3
"""Export NAFNet to ONNX, and verify it: GoPro width-32 (motion deblur, the
default and the shipped one), SIDD width-32 (real-camera denoise) or REDS
width-64 (deblur with JPEG artifacts).

    python export_nafnet.py NAFNet-GoPro-width32.pth nafnet_gopro_w32.onnx
    python export_nafnet.py --variant sidd-w32 NAFNet-SIDD-width32.pth nafnet_sidd_w32.onnx
    python export_nafnet.py --variant reds-w64 NAFNet-REDS-width64.pth nafnet_reds_w64.onnx

The SIDD and REDS weights' sha256 are not pinned yet (they were never
downloaded): the script prints what it read, and refuses to export unless
`--accept-sha256 <hex>` names exactly that, so the first run is the pin.
SIDD's config (`options/test/SIDD/NAFNet-width32.yml`): width 32,
enc_blk_nums [2, 2, 4, 8], middle_blk_num 12, dec_blk_nums [2, 2, 2, 2], plain
NAFNet. REDS's (`options/test/REDS/NAFNet-width64.yml`): width 64, the GoPro
block counts, NAFNetLocal (TLC) upstream; exported plain like GoPro's.

input [1,3,H,W] -> output [1,3,H,W]: RGB, float32, 0..1, any H and W. The
network's zero-pad to a multiple of 16 (`check_image_size`) and the crop back
are kept inside the graph on the traced shape, exactly as upstream does them.
The output is not clamped.

This is plain `NAFNet`, not the `NAFNetLocal` the GoPro test config names:
NAFNetLocal is the same weights with TLC (test-time local statistics, its
global average pools replaced by 384x384 local ones), which cannot run below
its base size. The block counts are the config's
(`options/test/GoPro/NAFNet-width32.yml`: width 32, enc_blk_nums
[1, 1, 1, 28], middle_blk_num 1, dec_blk_nums [1, 1, 1, 1], img_channel 3).

Architecture: NAFNet, https://github.com/megvii-research/NAFNet at
2b4af71ebe098a92a75910c233a3965a3e93ede4, `basicsr/models/archs/NAFNet_arch.py`
(Copyright (c) 2022 megvii-model, MIT License) and `LayerNorm2d` from
`basicsr/models/archs/arch_util.py` (modified from BasicSR, Copyright
2018-2020 BasicSR Authors, Apache License 2.0). Copied below with the module
tree, and so the state-dict keys, unchanged. `LayerNorm2d`'s custom
`torch.autograd.Function` becomes the same forward arithmetic in plain tensor
ops (mean and biased variance over channels, eps 1e-6), which the exporter can
trace, and `SimpleGate` slices a fixed half instead of chunking on the traced
shape; both leave PyTorch's output bit-identical to upstream's. The graph
that is exported also takes its channel-attention mean as `RowColumnMean`
(see there for why); the module the ONNX output is checked against keeps
upstream's `AdaptiveAvgPool2d`.

Weights: NAFNet-GoPro-width32.pth, Google Drive id
1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj (linked from the NAFNet README), key `params`.
"""

from __future__ import annotations

import argparse
import hashlib
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.dont_write_bytecode = True  # no __pycache__ beside the committed scripts
from common import check_onnx, crop, diff, export, load_state, photo, psnr, require_sha256, session, to_nchw, to_uint8

WEIGHTS_SHA256 = "19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c"

# Each variant: its weights (Google Drive id, linked from the README at
# 2b4af71), their sha256 (None: not pinned yet), the architecture and what it
# is measured on.
VARIANTS = {
    "gopro-w32": dict(drive="1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj", sha256=WEIGHTS_SHA256, width=32,
                      enc=[1, 1, 1, 28], middle=1, dec=[1, 1, 1, 1], task="blur"),
    "sidd-w32": dict(drive="1lsByk21Xw-6aW7epCwOQxvm6HYCQZPHZ",
                     sha256="89c70e808d1783b6c07911306e106aaf0d4f7f3da8c61078b99ff7f8929a26f4", width=32,
                     enc=[2, 2, 4, 8], middle=12, dec=[2, 2, 2, 2], task="noise"),
    "reds-w64": dict(drive="14D4V4raNYIOhETfcuuLI3bGLB-OYIv6X",  # retired 2026-10-04
                     sha256="175fe8b3cdf3abedfbc87769779c3d9f491e05bb2e73ea9d627883f90a4b2df3", width=64,
                     enc=[1, 1, 1, 28], middle=1, dec=[1, 1, 1, 1], task="blur"),
}

# --------------------------------------------------------------------------
# NAFNet (MIT; LayerNorm2d modified from BasicSR, Apache-2.0), at 2b4af71.
# --------------------------------------------------------------------------


class LayerNorm2d(nn.Module):
    """arch_util.LayerNorm2d with LayerNormFunction.forward inlined."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.register_parameter("weight", nn.Parameter(torch.ones(channels)))
        self.register_parameter("bias", nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        # view(1, C, 1, 1) upstream, with C read off the input; -1 lets the
        # exporter fold the reshaped weight into a constant.
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


class RowColumnMean(nn.Module):
    """The spatial mean, taken along each row and then down the column of
    row means: `AdaptiveAvgPool2d(1)` in exact arithmetic, as two ReduceMean
    nodes instead of one GlobalAveragePool.

    ONNX Runtime's CPU GlobalAveragePool sums all H*W pixels in one float32
    run (relative error ~6e-6 at 144x208, against ~3e-8 for every other op in
    the block), and NAFNet multiplies every feature by that mean in each of
    its 36 blocks while its activations grow past 4e4. On a 720x1280 frame
    that took the output 0.14 (max) from a float64 reference where PyTorch's
    float32 is 3.4e-3 from it. Summing at most max(H, W) values at a time
    brings ONNX Runtime back to PyTorch's own float32 accuracy.
    """

    def forward(self, x):
        return x.mean(3, keepdim=True).mean(2, keepdim=True)


class SimpleGate(nn.Module):
    """x.chunk(2, dim=1) upstream; the half is fixed here so the exported
    split is two constant Slices rather than shape arithmetic."""

    def __init__(self, half):
        super().__init__()
        self.half = half

    def forward(self, x):
        return x[:, : self.half] * x[:, self.half :]


class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2):
        super().__init__()
        dw_channel = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw_channel, 1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, 3, padding=1, stride=1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, 1, padding=0, stride=1, groups=1, bias=True)
        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, 1, padding=0, stride=1, groups=1, bias=True),
        )
        ffn_channel = FFN_Expand * c
        # One gate serves both halvings upstream; both halve to c.
        assert dw_channel // 2 == ffn_channel // 2 == c
        self.sg = SimpleGate(c)
        self.conv4 = nn.Conv2d(c, ffn_channel, 1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1, padding=0, stride=1, groups=1, bias=True)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        # drop_out_rate is 0 for these weights: upstream's dropouts are Identity.
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta
        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class NAFNet(nn.Module):
    def __init__(self, img_channel=3, width=16, middle_blk_num=1, enc_blk_nums=(), dec_blk_nums=()):
        super().__init__()
        self.intro = nn.Conv2d(img_channel, width, 3, padding=1, stride=1, groups=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, 3, padding=1, stride=1, groups=1, bias=True)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2))
            chan = chan * 2
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan = chan // 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
        self.padder_size = 2 ** len(self.encoders)

    def forward(self, inp):
        B, C, H, W = inp.shape
        inp = self.check_image_size(inp)
        x = self.intro(inp)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)
        x = self.middle_blks(x)
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)
        x = self.ending(x)
        x = x + inp
        return x[:, :, :H, :W]

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h))


# --------------------------------------------------------------------------


def box_blur_h(nchw: np.ndarray, n: int = 9) -> np.ndarray:
    """A horizontal n-pixel box: uniform linear motion, edges replicated,
    then stored as 8-bit as a camera would."""
    r = n // 2
    p = np.pad(nchw.astype(np.float64), ((0, 0), (0, 0), (0, 0), (r, r)), mode="edge")
    out = sum(p[..., i : i + nchw.shape[-1]] for i in range(n)) / n
    return to_nchw(to_uint8(out.astype(np.float32)))


def quality_noise(sess, big, ok) -> int:
    """SIDD: 256x256 crops with Gaussian noise of sigma 25/255 added (seeded)
    and stored as 8 bits; PSNR against the clean crop. Synthetic noise is not
    SIDD's real camera noise, so the bar is only that it helps everywhere."""
    print("quality (ONNX Runtime, 256x256 crops, Gaussian noise sigma 25/255; PSNR against the clean crop):")
    rng = np.random.default_rng(7)
    H, W = big.shape[:2]
    gains = []
    for (y, x) in [(int(fy * (H - 256)), int(fx * (W - 256))) for fy in (0.1, 0.6) for fx in (0.05, 0.35, 0.65, 0.95)]:
        clean = crop(big, y, x, 256, 256)
        noisy = to_nchw(to_uint8(clean + rng.normal(0, 25 / 255, clean.shape).astype(np.float32)))
        out = sess.run(None, {"input": noisy})[0]
        g = psnr(out, clean) - psnr(noisy, clean)
        gains.append(g)
        print(f"  ({y:4},{x:4})  noisy {psnr(noisy, clean):6.2f} -> denoised {psnr(out, clean):6.2f} dB  ({g:+.2f})")
    print(f"  mean gain {np.mean(gains):+.2f} dB, min {np.min(gains):+.2f} dB")
    ok &= np.mean(gains) > 1.0 and np.min(gains) > 0.0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="gopro-w32")
    ap.add_argument("--accept-sha256", help="the weights' sha256, for a variant not pinned yet")
    ap.add_argument("weights", type=Path, help="NAFNet-<Set>-width<N>.pth")
    ap.add_argument("out", type=Path, help="where to write the .onnx")
    args = ap.parse_args()
    v = VARIANTS[args.variant]

    if v["sha256"] is None:
        got = hashlib.sha256(args.weights.read_bytes()).hexdigest()
        print(f"{args.weights}: sha256 {got} (Google Drive {v['drive']})")
        if args.accept_sha256 != got:
            print("not pinned: re-run with --accept-sha256 " + got + " once you have checked it, and pin it in VARIANTS")
            return 1
    else:
        require_sha256(args.weights, v["sha256"])
    # `net` computes exactly what upstream does (AdaptiveAvgPool2d); `graph`
    # is the same weights with the spatial mean as RowColumnMean, and is what
    # gets exported. `ref` is `net` in float64: the answer both are judged by.
    net = NAFNet(img_channel=3, width=v["width"], middle_blk_num=v["middle"], enc_blk_nums=v["enc"],
                 dec_blk_nums=v["dec"])
    net.load_state_dict(load_state(args.weights, "params"), strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    print(f"NAFNet {args.variant}: {sum(p.numel() for p in net.parameters()):,} parameters")
    graph = copy.deepcopy(net)
    for block in graph.modules():
        if isinstance(block, NAFBlock):
            block.sca[0] = RowColumnMean()
    ref = copy.deepcopy(net).double()

    img = photo()
    trace = torch.from_numpy(crop(img, 40, 40, 72, 88))  # not a multiple of 16: the pad is traced live
    hw = {2: "height", 3: "width"}
    export(graph, (trace,), args.out, ["input"], ["output"], {"input": hw, "output": hw},
           {"output": [1, 3, "height", "width"]})
    check_onnx(args.out)
    sess = session(args.out)
    ok = True

    # This network is ill-conditioned in float32 at larger sizes (activations
    # pass 4e4 in the 28-block stage), so two correct float32 runs can differ
    # by more than 1e-4. The test is therefore against float64: ONNX Runtime
    # must be within twice PyTorch float32's own distance from it (plus 1e-6).
    print("torch (upstream arithmetic, fp32) vs ONNX Runtime (CPU), both against torch fp64:")
    big = photo(reduce=2)
    for (src, y, x, h, w) in [(img, 520, 300, 64, 96), (img, 300, 560, 136, 200), (img, 200, 900, 61, 93),
                              (big, 200, 800, 720, 1280)]:
        a = crop(src, y, x, h, w)
        with torch.no_grad():
            t = net(torch.from_numpy(a)).numpy()
            r = ref(torch.from_numpy(a).double()).numpy()
        o = sess.run(None, {"input": a})[0]
        assert o.shape == t.shape == a.shape
        (tx, tm), (ox, om), (dx, dm) = diff(t, r), diff(o, r), diff(o, t)
        good = ox <= 2 * tx + 1e-6 and om <= 2 * tm + 1e-7
        ok &= good
        print(f"  {h}x{w}: ORT vs torch32 max {dx:.2e} mean {dm:.2e} | vs fp64: torch32 max {tx:.2e} mean {tm:.2e}, "
              f"ORT max {ox:.2e} mean {om:.2e}  {'ok' if good else 'FAIL'}")

    # Quality, on the ONNX graph: 256x256 crops of the photo (2x box-reduced),
    # blurred by a horizontal 9-pixel box and stored as 8 bits. PSNR on 8-bit
    # results against the sharp crop.
    if v["task"] == "noise":
        return quality_noise(sess, big, ok)
    print("quality (ONNX Runtime, 256x256 crops, horizontal 9-px box blur; PSNR against the sharp crop):")
    H, W = big.shape[:2]
    gains = []
    for (y, x) in [(int(fy * (H - 256)), int(fx * (W - 256))) for fy in (0.1, 0.6) for fx in (0.05, 0.35, 0.65, 0.95)]:
        sharp = crop(big, y, x, 256, 256)
        blurred = box_blur_h(sharp)
        out = sess.run(None, {"input": blurred})[0]
        g = psnr(out, sharp) - psnr(blurred, sharp)
        gains.append(g)
        print(f"  ({y:4},{x:4})  blurred {psnr(blurred, sharp):6.2f} -> deblurred {psnr(out, sharp):6.2f} dB  "
              f"({g:+.2f}); output range {out.min():.3f}..{out.max():.3f}")
    print(f"  mean gain {np.mean(gains):+.2f} dB, min {np.min(gains):+.2f} dB")
    ok &= np.mean(gains) > 1.0 and np.min(gains) > 0.0

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
