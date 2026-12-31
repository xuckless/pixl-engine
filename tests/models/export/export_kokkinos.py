#!/usr/bin/env python3
"""Export Kokkinos & Lefkimmiatis's joint demosaic and denoise ("Deep Image
Demosaicking using a Cascade of Convolutional Residual Denoising Networks",
ECCV 2018) to ONNX, Bayer, noisy Bayer and X-Trans, and verify them.

    python export_kokkinos.py /path/to/deep_demosaick-checkout ../

Upstream: https://github.com/cig-skoltech/deep_demosaick at
3ba7b86837b34b20588a0de956cdff21b711e5c2, MIT (code and the weights in
``pretrained_models/``). Measured for Pass 95b's R2, not shipped.

The architecture below is transcribed from upstream (``residual_model_resdnet.py``,
``l2proj.py``, ``MMNet_TBPTT.py``, ``problems.py``) under its licence:

    MIT License, Copyright (c) 2018 CIG Lab @ Skoltech

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the
    "Software"), to deal in the Software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to permit
    persons to whom the Software is furnished to do so, subject to the
    following conditions:

    The above copyright notice and this permission notice shall be included
    in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
    NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
    DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
    USE OR OTHER DEALINGS IN THE SOFTWARE.

The graphs, float32, batch 1, ``kokkinos_<kind>.onnx``:

* inputs ``mosaic`` [1,3,H,W] (each plane zero except where the CFA has that
  colour, **0..255**), ``mask`` [1,3,H,W] (1 where the CFA has that colour:
  any Bayer phase or X-Trans cell, the network reads the pattern from it) and
  ``sigma`` [1] (the noise's standard deviation on the 0..255 scale: 1 for the
  noise-free models, as upstream's ``Problem`` leaves it; for ``bayer_noisy``
  upstream's WMAD estimate of the mosaic, x 255);
* output ``rgb`` [1,3,H,W], 0..255.

Twenty unrolled proximal steps (upstream's ``max_iter``), each ending in an
L2 projection over the **whole input's** norm: a tile sees its own norm, so a
tiled run is close to a whole one, not equal. The training data (MSR
demosaicing, Panasonic) is linear, and upstream tests Kodak and McMaster
directly on their sRGB-encoded values.

Upstream's checkpoints are ``[state_dict, max_iter, depth]``, read with
``weights_only=True`` (tensors, an OrderedDict and two ints; nothing else).
Weight norm is folded into the convolutions before the export; upstream's
per-forward ``zeromean()`` is overwritten by weight norm's own hook before
every convolution, so it changes nothing, which the check against the
original structure confirms.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import remove_weight_norm, weight_norm

sys.dont_write_bytecode = True
from common import check_onnx, diff, export, photo, require_sha256, session  # noqa: E402

COMMIT = "3ba7b86837b34b20588a0de956cdff21b711e5c2"
SHA = {
    "bayer": "9997519fc1752d5b9e727ebb726ec24f23d80fd2a519e766b92d01b4dd9b0f7c",
    "bayer_noisy": "2a5c605b75545e3afddf40d2e22ba6aff1617d1054c03eea1e9a3ba54ebd4ab9",
    "xtrans": "98608c712c7f6414d9c453828cf45a093d8c761fc2ac2d0450841eaf2224151d",
}


# --- upstream's architecture, transcribed -----------------------------------


class BasicBlock(nn.Module):
    def __init__(self, planes: int, shortcut: bool):
        super().__init__()
        self.shortcut = shortcut
        self.conv1 = weight_norm(nn.Conv2d(planes, planes, 3, padding=0, bias=True))
        self.relu1 = nn.PReLU(num_parameters=planes, init=0.1)
        self.relu2 = nn.PReLU(num_parameters=planes, init=0.1)
        self.conv2 = weight_norm(nn.Conv2d(planes, planes, 3, padding=0, bias=True))

    def forward(self, x):
        out = self.conv1(F.pad(self.relu1(x), (1, 1, 1, 1), "reflect"))
        out = self.conv2(F.pad(self.relu2(out), (1, 1, 1, 1), "reflect"))
        return x + out if self.shortcut else out


class ResDNet(nn.Module):
    """``ResNet_Den(BasicBlock, depth, weightnorm=True)``."""

    def __init__(self, depth: int):
        super().__init__()
        self.conv1 = weight_norm(nn.Conv2d(3, 64, 5, padding=0, bias=True))
        self.layer1 = nn.Sequential(*[BasicBlock(64, shortcut=i > 0) for i in range(depth)])
        self.conv_out = weight_norm(nn.ConvTranspose2d(64, 3, 5, padding=2, bias=True))
        self.zeromean_each_forward = True

    def zeromean(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.weight.data = m.weight.data - torch.mean(m.weight.data)

    def forward(self, x, stdn, alpha):
        if self.zeromean_each_forward:
            self.zeromean()
        out = self.conv_out(self.layer1(self.conv1(F.pad(x, (2, 2, 2, 2), "reflect"))))
        # L2Proj, with the element count taken from the tensor so the tracer
        # keeps it dynamic (upstream builds it from Python ints).
        n = torch.ones_like(out).sum(dim=(1, 2, 3))
        epsilon = (torch.exp(alpha) * stdn * torch.sqrt(n - 1))[:, None, None, None]
        norm = torch.sqrt((out * out).sum(dim=(1, 2, 3)))[:, None, None, None]
        return out * (epsilon / torch.max(norm, epsilon))


class MMNet(nn.Module):
    """``MMNet.forward_all_iter`` with upstream's ``Demosaic`` problem."""

    def __init__(self, depth: int, max_iter: int, init: bool):
        super().__init__()
        self.model = ResDNet(depth)
        self.max_iter = max_iter
        self.init = init
        self.alpha = nn.Parameter(torch.zeros(max_iter))
        self.w = nn.Parameter(torch.zeros(max_iter))

    def forward(self, mosaic, mask, sigma):
        xcur = mosaic
        if self.init:  # Demosaic.initialize: bilinear, zero padding
            f_rb = torch.tensor([[1.0, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
            f_g = torch.tensor([[0.0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4
            k = torch.stack([f_rb, f_g, f_rb])[:, None]
            xcur = F.conv2d(mosaic, k, padding=1, groups=3)
        xpre = xcur
        for i in range(self.max_iter):
            yk = xcur + torch.exp(self.w[i]) * (xcur - xpre) if i > 0 else xcur
            xpre = xcur
            net_input = yk - (mask * yk - mosaic)
            xcur = (net_input - self.model(net_input, sigma, self.alpha[i])).clamp(0, 255)
        return xcur


# --- upstream's WMAD noise estimate, for the noisy model's check -------------

DB7_HIGH = torch.tensor([
    -0.07785205408506236, 0.39653931948230575, -0.7291320908465551, 0.4697822874053586,
    0.14390600392910627, -0.22403618499416572, -0.07130921926705004, 0.0806126091510659,
    0.03802993693503463, -0.01657454163101562, -0.012550998556013784, 0.00042957797300470274,
    0.0018016407039998328, 0.0003537138000010399,
])[None, None, :, None]


def wmad(x: torch.Tensor) -> torch.Tensor:
    """``Wmad_estimator`` on [N,1,H,W] 0..1: the median of the diagonal
    wavelet band's magnitude / 0.6745."""
    h = DB7_HIGH.shape[2] // 2
    d = F.conv2d(F.pad(x, (0, 0, h, h), mode="reflect"), DB7_HIGH, stride=(2, 1))
    d = F.conv2d(F.pad(d, (h, h, 0, 0), mode="reflect").transpose(2, 3), DB7_HIGH, stride=(2, 1))
    return torch.median(d.abs().reshape(d.shape[0], -1), dim=1)[0] / 0.6745


def noise_sigma(mosaic: torch.Tensor) -> torch.Tensor:
    """``Demosaic.estimate_noise`` for a 0..255 mosaic, on the 0..255 scale."""
    return wmad((mosaic / 255).sum(dim=1, keepdim=True)) * 255


# --- the CFA, as upstream's loaders lay it --------------------------------------

XTRANS_G = [(0, 0), (0, 2), (0, 3), (0, 5), (1, 1), (1, 4), (2, 0), (2, 2), (2, 3), (2, 5),
            (3, 0), (3, 2), (3, 3), (3, 5), (4, 1), (4, 4), (5, 0), (5, 2), (5, 3), (5, 5)]
XTRANS_R = [(0, 4), (1, 0), (1, 2), (2, 4), (3, 1), (4, 3), (4, 5), (5, 1)]
XTRANS_B = [(0, 1), (1, 3), (1, 5), (2, 1), (3, 4), (4, 0), (4, 2), (5, 4)]


def cfa_mask(kind: str, h: int, w: int, phase: tuple[int, int] = (0, 0)) -> np.ndarray:
    """[1,3,H,W]: upstream's ``bayer_rggb`` (shifted by ``phase``) or X-Trans cell."""
    m = np.zeros((3, h, w), np.float32)
    if kind == "xtrans":
        for c, cells in enumerate((XTRANS_R, XTRANS_G, XTRANS_B)):
            for (y, x) in cells:
                m[c, y::6, x::6] = 1
    else:
        py, px = phase
        m[0, py::2, px::2] = 1
        m[1, py::2, 1 - px::2] = 1
        m[1, 1 - py::2, px::2] = 1
        m[2, 1 - py::2, 1 - px::2] = 1
    return m[None]


def cpsnr(a: np.ndarray, b: np.ndarray, border: int) -> float:
    """CPSNR of two [1,3,H,W] 0..255 images, rounded to 8 bits, a border cut."""
    a8 = np.clip(np.rint(a), 0, 255)[..., border:-border, border:-border]
    b8 = np.clip(np.rint(b), 0, 255)[..., border:-border, border:-border]
    mse = np.mean((a8.astype(np.float64) - b8) ** 2)
    return float(10 * np.log10(255.0**2 / mse))


def baseline(mosaic: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalised-convolution bilinear, any CFA: each colour's 3 x 3
    (Bayer) or 5 x 5 (X-Trans) mean of its photosites; the gate's floor."""
    k = 3 if mask[0, 0, :6, :6].sum() == 9 else 5  # red: 9 in a Bayer 6 x 6, 8 in X-Trans
    w = torch.ones(3, 1, k, k)
    m, x = torch.from_numpy(mask), torch.from_numpy(mosaic)
    num = F.conv2d(x, w, padding=k // 2, groups=3)
    den = F.conv2d(m, w, padding=k // 2, groups=3).clamp(min=1e-6)
    return torch.where(m > 0, x, num / den).numpy()


def built(repo: Path, kind: str, init: bool, folded: bool) -> MMNet:
    state, max_iter, depth = torch.load(
        repo / "pretrained_models" / kind / "model_best.pth", map_location="cpu", weights_only=True
    )
    net = MMNet(depth, max_iter, init)
    net.load_state_dict(state)
    net.eval()
    if folded:
        for m in net.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)) and hasattr(m, "weight_g"):
                remove_weight_norm(m)
        net.model.zeromean_each_forward = False
    return net


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", type=Path, help=f"a deep_demosaick checkout at {COMMIT}")
    ap.add_argument("out", type=Path, help="directory for the three .onnx files")
    args = ap.parse_args()
    for k, s in SHA.items():
        require_sha256(args.repo / "pretrained_models" / k / "model_best.pth", s)

    img = photo(reduce=2).astype(np.float32).transpose(2, 0, 1)[None]  # 0..255
    ok = True
    for kind in SHA:
        cfa = "xtrans" if kind == "xtrans" else "bayer"
        # The init each checkpoint was trained with is not in every args.txt
        # (bayer: bilinear=True; xtrans: False; bayer_noisy: not recorded):
        # both are measured and the better one exported, and said.
        scores = {}
        for init in ([False] if cfa == "xtrans" else [True, False]):
            net = built(args.repo, kind, init, folded=False)
            y, x, h, w = 400, 600, 120, 180
            truth = img[..., y : y + h, x : x + w]
            m = cfa_mask(cfa, h, w)
            mos = truth * m
            sig = torch.ones(1)
            if kind == "bayer_noisy":
                rng = np.random.default_rng(2018)
                mos = (mos + rng.normal(0, 10, mos.shape).astype(np.float32) * m).astype(np.float32)
                sig = noise_sigma(torch.from_numpy(mos))
            with torch.no_grad():
                out = net(torch.from_numpy(mos), torch.from_numpy(m), sig).numpy()
            scores[init] = cpsnr(out, truth, 8)
        init = max(scores, key=scores.get)
        print(f"kokkinos {kind}: init (bilinear) {init}; CPSNR by init {scores}")

        reference = built(args.repo, kind, init, folded=False)
        net = built(args.repo, kind, init, folded=True)
        print(f"  {sum(p.numel() for p in net.parameters()):,} parameters")
        path = args.out / f"kokkinos_{kind}.onnx"
        hw = {2: "height", 3: "width"}
        cell = 6 if cfa == "xtrans" else 2
        dummy = (torch.rand(1, 3, 12 * cell, 16 * cell) * 255, torch.ones(1, 3, 12 * cell, 16 * cell), torch.ones(1))
        export(net, dummy, path, ["mosaic", "mask", "sigma"], ["rgb"],
               {"mosaic": hw, "mask": hw, "rgb": hw}, {"rgb": [1, 3, "height", "width"]})
        check_onnx(path)
        sess = session(path)
        for (y, x, h, w) in [(400, 600, 96, 144), (900, 1300, 240, 360)]:
            truth = img[..., y : y + h, x : x + w]
            phases = [(0, 0)] if cfa == "xtrans" else [(0, 0), (0, 1), (1, 0), (1, 1)]
            for phase in phases:
                m = cfa_mask(cfa, h, w, phase)
                mos = (truth * m).astype(np.float32)
                sig = np.ones(1, np.float32)
                if kind == "bayer_noisy":
                    rng = np.random.default_rng(2018)
                    mos = (mos + rng.normal(0, 10, mos.shape).astype(np.float32) * m).astype(np.float32)
                    sig = noise_sigma(torch.from_numpy(mos)).numpy().astype(np.float32)
                with torch.no_grad():
                    t = reference(torch.from_numpy(mos), torch.from_numpy(m), torch.from_numpy(sig)).numpy()
                o = sess.run(None, {"mosaic": mos, "mask": m, "sigma": sig})[0]
                dx, dm = diff(o, t)
                p = cpsnr(o, truth, 8)
                floor = cpsnr(baseline(mos, m), truth, 8)
                # 20 steps over 0..255: a looser bound than a 0..1 graph's.
                # The gate is parity; quality is reported against the
                # bilinear floor (the weights are MSR's linear data, the crop
                # sRGB, so the paper's figures are not expected here).
                good = dx < 5e-2 and dm < 1e-3
                ok &= bool(good)
                line = (f"  {h}x{w} phase {phase}: ORT vs torch max {dx:.2e} mean {dm:.2e}; "
                        f"CPSNR {p:.2f} dB (bilinear {floor:.2f})")
                if kind == "bayer_noisy":
                    line += f" (sigma {float(sig[0]):.2f} of 10)"
                print(line + ("  ok" if good else "  FAIL"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
