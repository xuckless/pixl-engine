#!/usr/bin/env python3
"""Export SPAN (Swift Parameter-free Attention Network, NTIRE 2024
efficient-SR winner) to ONNX, and verify it.

    python export_span.py /path/to/SPAN-checkout spanx4_ch48.pth 4 ../span_x4_ch48.onnx

**Unverified.** Written in a cloud session where Google Drive (the weights'
host) is blocked. Upstream: https://github.com/hongyuanyu/SPAN at
c77a5917759f09e66fbc7124220c5afc5ee221e5, Apache-2.0 (`LICENSE.txt`);
checkpoints in the README's Google Drive archive
(`1iYUA2TzKuxI0vzmA-UXr_nB43XgPOXUg`): `spanx2_ch48.pth`, `spanx4_ch48.pth`.
They were trained on clean bicubic downscales (DIV2K + Flickr2K): a fidelity
model for clean sources, where Real-ESRGAN's compact model is for degraded
ones.

``input`` [1,3,H,W] RGB 0..1 -> ``output`` [1,3,sH,sW] RGB 0..1, any H and
W. The network subtracts its own RGB mean and scales by 255 inside; PIXL
packs plain 0..1. `Conv3XC`'s training branches are folded into its
`eval_conv` (upstream's `update_params`) after the weights load, so the
graph is one 3x3 convolution per block.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
from common import check_onnx, crop, diff, export, photo, psnr, session  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", type=Path, help="a SPAN checkout")
    ap.add_argument("weights", type=Path, help="spanx2_ch48.pth or spanx4_ch48.pth")
    ap.add_argument("scale", type=int, choices=[2, 4])
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    # The arch file alone: it registers itself with BasicSR's registry, which
    # a stub stands in for.
    reg = types.ModuleType("basicsr.utils.registry")
    reg.ARCH_REGISTRY = types.SimpleNamespace(register=lambda *a, **k: (lambda c: c))
    for name in ("basicsr", "basicsr.utils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["basicsr.utils.registry"] = reg
    spec = importlib.util.spec_from_file_location("span_arch", args.repo / "basicsr/archs/span_arch.py")
    arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch)

    net = arch.SPAN(3, 3, upscale=args.scale, feature_channels=48)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = state.get("params", state.get("params_ema", state))
    net.load_state_dict(state, strict=True)
    net.eval()
    for m in net.modules():
        if hasattr(m, "update_params"):
            m.update_params()
    print(f"SPAN x{args.scale} ch48: {sum(p.numel() for p in net.parameters()):,} parameters (with training branches)")

    hw = {2: "height", 3: "width"}
    out_hw = {2: "out_height", 3: "out_width"}
    export(net, (torch.rand(1, 3, 64, 80),), args.out, ["input"], ["output"], {"input": hw, "output": out_hw})
    check_onnx(args.out)
    sess = session(args.out)

    ok = True
    big = photo(reduce=2)
    for (y, x, h, w) in [(300, 400, 128, 128), (800, 1200, 96, 160)]:
        sharp = crop(big, y, x, h * args.scale, w * args.scale)
        small = torch.nn.functional.interpolate(torch.from_numpy(sharp), scale_factor=1 / args.scale,
                                                mode="bicubic", antialias=True).clamp(0, 1)
        with torch.no_grad():
            t = net(small).numpy()
        o = sess.run(None, {"input": small.numpy()})[0]
        dx, dm = diff(o, t)
        up = torch.nn.functional.interpolate(small, scale_factor=args.scale, mode="bicubic").clamp(0, 1).numpy()
        p_sr, p_bi = psnr(np.clip(o, 0, 1), sharp, border=4), psnr(up, sharp, border=4)
        good = dx < 1e-3 and p_sr > p_bi
        ok &= bool(good)
        print(f"  {h}x{w} -> x{args.scale}: ORT vs torch max {dx:.2e}; SPAN {p_sr:.2f} dB vs bicubic {p_bi:.2f}  {'ok' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
