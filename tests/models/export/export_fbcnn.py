#!/usr/bin/env python3
"""Export FBCNN (colour) to two ONNX graphs, and verify them.

    python export_fbcnn.py fbcnn_color.pth fbcnn_color_blind.onnx fbcnn_color_qf.onnx

* blind:      input [1,3,H,W]                  -> output [1,3,H,W], qf_pred [1,1]
* controlled: input [1,3,H,W], qf_input [1,1]  -> output [1,3,H,W], qf_pred [1,1]

RGB, float32, 0..1, any H and W: the network's own replicate-pad to a multiple
of 8 is kept inside the graph (see `FBCNN.forward`). Quality is FBCNN's
convention in both directions: `qf = 1 - QF / 100` (so JPEG quality 30 is 0.7).
The blind graph conditions on its own prediction (upstream's `qf_input=None`
path); the controlled one on `qf_input`, and still reports what it predicted.
The output is not clamped.

Architecture: FBCNN, https://github.com/jiaxi-jiang/FBCNN at
54d1831927506b3247e2d4d245abb4f4dab1a1cd, `models/network_fbcnn.py`,
Copyright Jiaxi Jiang, Apache License 2.0 (whose `conv`/`sequential` helpers
come from KAIR and BasicSR). Copied below, reduced to what the colour model
uses (act_mode 'R', strideconv down, convtranspose up), with the module tree
and so the state-dict keys unchanged. One change: the pad amount is computed
as `(8 - h % 8) % 8` on the traced shape instead of
`int(np.ceil(h / 8) * 8 - h)`, which equals it but which the tracer would
freeze to the export size.

Weights: https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.dont_write_bytecode = True  # no __pycache__ beside the committed scripts
from common import (
    REPO,
    check_onnx,
    crop,
    export,
    jpeg,
    load_state,
    parity,
    photo,
    psnr,
    require_sha256,
    session,
)

WEIGHTS_SHA256 = "8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8"

# --------------------------------------------------------------------------
# FBCNN (Apache-2.0), from models/network_fbcnn.py at 54d1831.
# --------------------------------------------------------------------------


def sequential(*args):
    if len(args) == 1:
        return args[0]
    modules = []
    for module in args:
        if isinstance(module, nn.Sequential):
            modules.extend(module.children())
        elif isinstance(module, nn.Module):
            modules.append(module)
    return nn.Sequential(*modules)


def conv(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True, mode="CBR"):
    L = []
    for t in mode:
        if t == "C":
            L.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias))
        elif t == "T":
            L.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias))
        elif t == "R":
            L.append(nn.ReLU(inplace=True))
        else:
            raise NotImplementedError(f"mode {t!r} is not used by fbcnn_color")
    return sequential(*L)


class ResBlock(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, bias=True, mode="CRC"):
        super().__init__()
        self.res = conv(in_channels, out_channels, 3, 1, 1, bias, mode)

    def forward(self, x):
        return x + self.res(x)


class QFAttention(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, bias=True, mode="CRC"):
        super().__init__()
        self.res = conv(in_channels, out_channels, 3, 1, 1, bias, mode)

    def forward(self, x, gamma, beta):
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x + (gamma * self.res(x) + beta)


def downsample_strideconv(in_channels, out_channels, bias=True):
    return conv(in_channels, out_channels, 2, 2, 0, bias, "C")


def upsample_convtranspose(in_channels, out_channels, bias=True):
    return conv(in_channels, out_channels, 2, 2, 0, bias, "T")


class FBCNN(nn.Module):
    def __init__(self, in_nc=3, out_nc=3, nc=(64, 128, 256, 512), nb=4):
        super().__init__()
        self.m_head = conv(in_nc, nc[0], bias=True, mode="C")
        self.nb = nb
        self.nc = nc

        def res(c):
            return [ResBlock(c, c, bias=True, mode="CRC") for _ in range(nb)]

        def att(c):
            return [QFAttention(c, c, bias=True, mode="CRC") for _ in range(nb)]

        self.m_down1 = sequential(*res(nc[0]), downsample_strideconv(nc[0], nc[1]))
        self.m_down2 = sequential(*res(nc[1]), downsample_strideconv(nc[1], nc[2]))
        self.m_down3 = sequential(*res(nc[2]), downsample_strideconv(nc[2], nc[3]))
        self.m_body_encoder = sequential(*res(nc[3]))
        self.m_body_decoder = sequential(*res(nc[3]))
        self.m_up3 = nn.ModuleList([upsample_convtranspose(nc[3], nc[2]), *att(nc[2])])
        self.m_up2 = nn.ModuleList([upsample_convtranspose(nc[2], nc[1]), *att(nc[1])])
        self.m_up1 = nn.ModuleList([upsample_convtranspose(nc[1], nc[0]), *att(nc[0])])
        self.m_tail = conv(nc[0], out_nc, bias=True, mode="C")

        self.qf_pred = sequential(
            *res(nc[3]),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
            nn.Sigmoid(),
        )
        self.qf_embed = sequential(
            nn.Linear(1, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU()
        )
        self.to_gamma_3 = sequential(nn.Linear(512, nc[2]), nn.Sigmoid())
        self.to_beta_3 = sequential(nn.Linear(512, nc[2]), nn.Tanh())
        self.to_gamma_2 = sequential(nn.Linear(512, nc[1]), nn.Sigmoid())
        self.to_beta_2 = sequential(nn.Linear(512, nc[1]), nn.Tanh())
        self.to_gamma_1 = sequential(nn.Linear(512, nc[0]), nn.Sigmoid())
        self.to_beta_1 = sequential(nn.Linear(512, nc[0]), nn.Tanh())

    def forward(self, x, qf_input=None):
        h, w = x.shape[-2:]
        # Upstream: int(np.ceil(h / 8) * 8 - h). The same number, but kept on
        # the traced shape so the exported pad follows the input's size.
        pad_bottom = (8 - h % 8) % 8
        pad_right = (8 - w % 8) % 8
        x = F.pad(x, (0, pad_right, 0, pad_bottom), mode="replicate")

        x1 = self.m_head(x)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body_encoder(x4)
        qf = self.qf_pred(x)
        x = self.m_body_decoder(x)
        qf_embedding = self.qf_embed(qf_input) if qf_input is not None else self.qf_embed(qf)
        gamma_3, beta_3 = self.to_gamma_3(qf_embedding), self.to_beta_3(qf_embedding)
        gamma_2, beta_2 = self.to_gamma_2(qf_embedding), self.to_beta_2(qf_embedding)
        gamma_1, beta_1 = self.to_gamma_1(qf_embedding), self.to_beta_1(qf_embedding)

        x = x + x4
        x = self.m_up3[0](x)
        for i in range(self.nb):
            x = self.m_up3[i + 1](x, gamma_3, beta_3)
        x = x + x3
        x = self.m_up2[0](x)
        for i in range(self.nb):
            x = self.m_up2[i + 1](x, gamma_2, beta_2)
        x = x + x2
        x = self.m_up1[0](x)
        for i in range(self.nb):
            x = self.m_up1[i + 1](x, gamma_1, beta_1)
        x = x + x1
        x = self.m_tail(x)
        return x[..., :h, :w], qf


# --------------------------------------------------------------------------


class Blind(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


class Controlled(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, qf_input):
        return self.net(x, qf_input)


def qf_of(v) -> float:
    """FBCNN's qf value -> JPEG quality."""
    return float(100.0 * (1.0 - float(np.asarray(v).reshape(-1)[0])))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path, help="fbcnn_color.pth")
    ap.add_argument("blind_out", type=Path, help="where to write fbcnn_color_blind.onnx")
    ap.add_argument("qf_out", type=Path, help="where to write fbcnn_color_qf.onnx")
    args = ap.parse_args()

    require_sha256(args.weights, WEIGHTS_SHA256)
    torch.manual_seed(0)
    net = FBCNN().eval()
    net.load_state_dict(load_state(args.weights, None), strict=True)
    for p in net.parameters():
        p.requires_grad_(False)
    print(f"FBCNN colour: {sum(p.numel() for p in net.parameters()):,} parameters")

    img = photo()
    trace = torch.from_numpy(crop(img, 40, 40, 60, 84))  # not a multiple of 8: the pad is traced live
    hw = {2: "height", 3: "width"}
    shapes = {"output": [1, 3, "height", "width"], "qf_pred": [1, 1]}
    export(Blind(net).eval(), (trace,), args.blind_out, ["input"], ["output", "qf_pred"],
           {"input": hw, "output": hw}, shapes)
    export(Controlled(net).eval(), (trace, torch.tensor([[0.5]])), args.qf_out, ["input", "qf_input"],
           ["output", "qf_pred"], {"input": hw, "output": hw}, shapes)
    check_onnx(args.blind_out)
    check_onnx(args.qf_out)

    blind, ctrl = session(args.blind_out), session(args.qf_out)
    ok = True

    print("torch vs ONNX Runtime (CPU):")
    for (y, x, h, w) in [(520, 300, 64, 96), (300, 560, 136, 200), (200, 900, 61, 93)]:
        a = crop(img, y, x, h, w)
        with torch.no_grad():
            t_out, t_qf = net(torch.from_numpy(a))
            c_out, c_qf = net(torch.from_numpy(a), torch.tensor([[0.7]]))
        print(f"  {h}x{w} blind")
        ok &= parity("output,qf_pred", (t_out.numpy(), t_qf.numpy()), blind.run(None, {"input": a}))
        print(f"  {h}x{w} controlled, qf_input 0.7")
        ok &= parity("output,qf_pred", (c_out.numpy(), c_qf.numpy()),
                     ctrl.run(None, {"input": a, "qf_input": np.array([[0.7]], np.float32)}))

    # Quality, on the ONNX graphs: a 4x4 grid of 256x256 crops of the photo
    # (2x box-reduced, so its own JPEG blocks are gone), each encoded at
    # q20/30/70 with libjpeg, and one crop of the repo's diagram (text and
    # flat colour, where JPEG ringing is worst). PSNR is on 8-bit results
    # against the clean crop.
    print("quality (ONNX Runtime, 256x256 crops; PSNR against the clean crop):")
    big = photo(reduce=2)
    H, W = big.shape[:2]
    grid = [(int(fy * (H - 256)), int(fx * (W - 256))) for fy in (0.1, 0.35, 0.6, 0.85) for fx in (0.05, 0.35, 0.65, 0.95)]
    gains, errs = [], []
    print("  crop        q20 decode -> blind    gain   predicted quality at q20 / q30 / q70")
    for (y, x) in grid:
        clean = crop(big, y, x, 256, 256)
        lq = jpeg(clean, 20)
        out, qf20 = blind.run(None, {"input": lq})
        est = [qf_of(qf20)] + [qf_of(blind.run(None, {"input": jpeg(clean, q)})[1]) for q in (30, 70)]
        gain = psnr(out, clean) - psnr(lq, clean)
        gains.append(gain)
        errs += [abs(e - q) for e, q in zip(est, (20, 30, 70))]
        print(f"  ({y:4},{x:4})  {psnr(lq, clean):6.2f} -> {psnr(out, clean):6.2f} dB  {gain:+5.2f}   "
              + " / ".join(f"{e:5.1f}" for e in est))
    print(f"  photo: mean gain {np.mean(gains):+.2f} dB, min {np.min(gains):+.2f} dB; "
          f"quality estimate mean |error| {np.mean(errs):.2f}, max {np.max(errs):.2f}")
    ok &= np.mean(gains) > 1.0 and np.min(gains) > 0.0 and np.max(errs) <= 10

    with Image.open(REPO / "tests" / "images" / "sfsfs.png") as im:
        diagram = np.asarray(im.convert("RGB"))
    clean = crop(diagram, 300, 2200, 256, 256)
    lq = jpeg(clean, 20)
    out, qf = blind.run(None, {"input": lq})
    gain = psnr(out, clean) - psnr(lq, clean)
    print(f"  diagram (300,2200): q20 {psnr(lq, clean):.2f} -> {psnr(out, clean):.2f} dB ({gain:+.2f}), "
          f"predicted quality {qf_of(qf):.1f}")
    ok &= gain > 1.0

    # The controlled graph: told quality 30 on a q30 JPEG it runs and helps;
    # told exactly what the blind graph predicted it gives the blind answer.
    clean = crop(big, *grid[2], 256, 256)
    lq30 = jpeg(clean, 30)
    o30, qf30 = ctrl.run(None, {"input": lq30, "qf_input": np.array([[1 - 0.3]], np.float32)})
    print(f"  controlled, qf_input 0.7 on a q30 JPEG {grid[2]}: {psnr(lq30, clean):.2f} -> {psnr(o30, clean):.2f} dB "
          f"({psnr(o30, clean) - psnr(lq30, clean):+.2f}), predicted quality {qf_of(qf30):.1f}, "
          f"output range {o30.min():.3f}..{o30.max():.3f}")
    ok &= psnr(o30, clean) > psnr(lq30, clean)
    b30, bqf = blind.run(None, {"input": lq30})
    same, _ = ctrl.run(None, {"input": lq30, "qf_input": bqf.astype(np.float32)})
    d = float(np.abs(same - b30).max())
    print(f"  controlled told the blind prediction vs blind: max |d| {d:.2e}")
    ok &= d < 1e-5

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
