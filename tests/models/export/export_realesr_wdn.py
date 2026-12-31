#!/usr/bin/env python3
"""Export realesr-general-wdn-x4v3 (Real-ESRGAN, x4, "weak denoise") to ONNX,
and verify it.

    python export_realesr_wdn.py realesr-general-wdn-x4v3.pth realesr_general_wdn_x4v3.onnx \\
        [--general-onnx ../realesr_general_x4v3.onnx]

input [1,3,H,W] -> output [1,3,4H,4W]: RGB, float32, 0..1, any H and W. The
output is not clamped (clamp to 0..1, as RealESRGANer does).

This is general-x4v3's architecture with the weights trained to keep more
noise: Real-ESRGAN's `--denoise_strength s` interpolates the *weights*,
`s * general + (1 - s) * wdn` (deep network interpolation), so s = 0 is this
model alone. Blending the outputs of the two graphs is not the same thing.

Architecture: SRVGGNetCompact, https://github.com/xinntao/Real-ESRGAN at
a4abfb2979a7bbff3f69f58f58ae324608821e27, `realesrgan/archs/srvgg_arch.py`
(Copyright (c) 2021 Xintao Wang, BSD 3-Clause License), copied below without
the basicsr registry decorator, with num_feat 64, num_conv 32, upscale 4,
PReLU, as `inference_realesrgan.py` builds it for this model. `out += base`
is written `out = out + base` (the same sum, not in place).

Weights: https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth,
key `params`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.dont_write_bytecode = True  # no __pycache__ beside the committed scripts
from common import REPO, check_onnx, crop, export, load_state, parity, photo, psnr, require_sha256, session

WEIGHTS_SHA256 = "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca"

# --------------------------------------------------------------------------
# SRVGGNetCompact (BSD-3-Clause), from realesrgan/archs/srvgg_arch.py.
# --------------------------------------------------------------------------


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4, act_type="prelu"):
        super().__init__()
        assert act_type == "prelu", "only the PReLU variant is exported here"
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        # add the nearest upsampled image, so that the network learns the residual
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


# --------------------------------------------------------------------------


def down4(nchw: np.ndarray) -> np.ndarray:
    """4x4 box average of the clamped output: what it says the input was."""
    n, c, h, w = nchw.shape
    return np.clip(nchw, 0, 1).reshape(n, c, h // 4, 4, w // 4, 4).mean(axis=(3, 5))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path, help="realesr-general-wdn-x4v3.pth")
    ap.add_argument("out", type=Path, help="where to write realesr_general_wdn_x4v3.onnx")
    ap.add_argument("--general-onnx", type=Path, default=REPO / "tests" / "models" / "realesr_general_x4v3.onnx",
                    help="the general-x4v3 export to compare with (tests/models/fetch.sh fetches it)")
    args = ap.parse_args()

    require_sha256(args.weights, WEIGHTS_SHA256)
    net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu")
    net.load_state_dict(load_state(args.weights, "params"), strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    print(f"SRVGGNetCompact (wdn-x4v3): {sum(p.numel() for p in net.parameters()):,} parameters")

    img = photo()
    trace = torch.from_numpy(crop(img, 40, 40, 32, 48))
    export(net, (trace,), args.out, ["input"], ["output"],
           {"input": {2: "height", 3: "width"}, "output": {2: "height_x4", 3: "width_x4"}},
           {"output": [1, 3, "height_x4", "width_x4"]})
    check_onnx(args.out)
    sess = session(args.out)
    ok = True

    print("torch vs ONNX Runtime (CPU):")
    for (y, x, h, w) in [(520, 300, 64, 96), (300, 560, 136, 200), (200, 900, 37, 50)]:
        a = crop(img, y, x, h, w)
        with torch.no_grad():
            t = net(torch.from_numpy(a)).numpy()
        print(f"  {h}x{w}")
        ok &= parity("output", (t,), sess.run(None, {"input": a}))

    # Against general-x4v3: the same architecture, other weights. Both must be
    # sane -- finite, near 0..1, and their x4 output box-averaged back must
    # agree with the input (a garbage detector: > 22 dB; a GAN re-renders
    # texture, so it is not a quality score) -- and they must differ. How
    # much of an added noise each keeps (std of down(SR(noisy)) -
    # down(SR(clean)), input sigma 8/255 = 0.031) is printed, not judged: on
    # flat areas wdn keeps more, on texture the two trade places.
    print(f"wdn vs general-x4v3 ({args.general_onnx.name}), ONNX Runtime, 128x128 crops -> 512x512:")
    general = session(args.general_onnx)
    rng = np.random.default_rng(0)
    for label, (y, x) in [("sky", (87, 686)), ("road", (828, 686)), ("trees", (348, 1234))]:
        clean = crop(img, y, x, 128, 128)
        noisy = np.clip(clean + rng.normal(0, 8 / 255, clean.shape).astype(np.float32), 0, 1)
        w, g = sess.run(None, {"input": clean})[0], general.run(None, {"input": clean})[0]
        wn, gn = sess.run(None, {"input": noisy})[0], general.run(None, {"input": noisy})[0]
        mx, mn = float(np.abs(w - g).max()), float(np.abs(w - g).mean())
        pw, pg = psnr(down4(w), clean), psnr(down4(g), clean)
        kw, kg = float((down4(wn) - down4(w)).std()), float((down4(gn) - down4(g)).std())
        print(f"  {label} ({y},{x}): |wdn - general| max {mx:.3f} mean {mn:.4f}; "
              f"range wdn {w.min():.3f}..{w.max():.3f}, general {g.min():.3f}..{g.max():.3f}")
        print(f"      box-down x4 vs input: wdn {pw:.2f} dB, general {pg:.2f} dB; "
              f"noise kept: wdn {kw:.4f}, general {kg:.4f}")
        for o, p in ((w, pw), (g, pg)):
            ok &= bool(np.isfinite(o).all()) and o.min() > -0.5 and o.max() < 1.5 and p > 22
        ok &= mn > 1e-3  # different weights, different pictures

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
