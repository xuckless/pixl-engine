#!/usr/bin/env python3
"""Export demosaicnet (Gharbi et al., "Deep Joint Demosaicking and
Denoising", SIGGRAPH Asia 2016) to ONNX, Bayer and X-Trans, and verify them.

    python export_demosaicnet.py /path/to/demosaicnet-checkout ../

Upstream: https://github.com/mgharbi/demosaicnet at
959e9d1630976b421d5af5e35b2e2a01f5630e5c, MIT (code and the weights in
`demosaicnet/data/`: bayer.pth 2,251,181 B sha256
a90f45c34b89fea3faf49060687839a7d191d302f597a302b31d1bbc021ff7d8,
xtrans.pth 1,644,547 B sha256
3759a13296fecebae83a36a8f0c3890d8a2f7d33e5f8149ed9b76a70f8285bc7).

**These are the demosaic-only weights.** The noise-aware model of the paper
was never ported from Caffe (upstream's README); a RAW denoise belongs before
it (PMRID, export_pmrid.py).

The graphs, float32, batch 1:

* ``demosaicnet_bayer.onnx``: ``mosaic`` [1,3,H,W] -> ``rgb`` [1,3,H,W], H and
  W even. The mosaic is three planes, each zero except where the CFA has that
  colour, laid out as upstream's ``mosaic.bayer`` (**G R / B G** at the
  origin: G at (0,0), R at (0,1), B at (1,0), G at (1,1)); another Bayer
  phase is shifted onto it by the caller (crop or pad one row/column).
* ``demosaicnet_xtrans.onnx``: the same for X-Trans, upstream's 6x6 cell
  (``mosaic.xtrans_cell``) at the origin; H and W multiples of 6.

The training data was sRGB-encoded photographs mosaicked after encoding, so
the values are **gamma-encoded 0..1**, not linear light: the engine encodes
the white-balanced mosaic before and decodes the answer after. Exported with
``pad=True`` (zero padding, same-size output); upstream's default
``pad=False`` crops a border instead, with the same weights.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
from common import check_onnx, crop, diff, export, photo, psnr, require_sha256, session  # noqa: E402

COMMIT = "959e9d1630976b421d5af5e35b2e2a01f5630e5c"
SHA = {
    "bayer": "a90f45c34b89fea3faf49060687839a7d191d302f597a302b31d1bbc021ff7d8",
    "xtrans": "3759a13296fecebae83a36a8f0c3890d8a2f7d33e5f8149ed9b76a70f8285bc7",
}


def bilinear_bayer(m: np.ndarray) -> np.ndarray:
    """A plain bilinear demosaic of the same mosaic: the baseline."""
    from scipy.signal import convolve2d  # noqa: PLC0415

    kg = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    krb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    out = np.empty_like(m)
    for c, k in ((0, krb), (1, kg), (2, krb)):
        out[0, c] = convolve2d(m[0, c], k, mode="same", boundary="symm")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", type=Path, help=f"a demosaicnet checkout at {COMMIT}")
    ap.add_argument("out", type=Path, help="directory for the two .onnx files")
    args = ap.parse_args()
    for k, s in SHA.items():
        require_sha256(args.repo / "demosaicnet" / "data" / f"{k}.pth", s)
    # Upstream's two modules by path: its package __init__ pulls in its
    # dataset loader (imageio), and modules.py names its weight files through
    # pkg_resources; neither is needed to build the networks.
    import importlib.util
    import types

    pkg = args.repo / "demosaicnet"
    sys.modules.setdefault(
        "pkg_resources",
        types.SimpleNamespace(resource_filename=lambda _name, rel: str(pkg / rel)),
    )

    def load(name):
        spec = importlib.util.spec_from_file_location(f"demosaicnet_{name}", pkg / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    nets, M = load("modules"), load("mosaic")

    def built(cls, kind):
        net = cls(pad=True, pretrained=False)
        net.load_state_dict(torch.load(pkg / "data" / f"{kind}.pth", map_location="cpu", weights_only=True))
        return net

    ok = True
    img = photo(reduce=2)
    for kind, net, cell, mosaic in (
        ("bayer", built(nets.BayerDemosaick, "bayer"), 2, M.bayer),
        ("xtrans", built(nets.XTransDemosaick, "xtrans"), 6, M.xtrans),
    ):
        net.eval()
        print(f"demosaicnet {kind}: {sum(p.numel() for p in net.parameters()):,} parameters")
        path = args.out / f"demosaicnet_{kind}.onnx"
        hw = {2: "height", 3: "width"}
        export(net, (torch.rand(1, 3, 12 * cell, 16 * cell),), path, ["mosaic"], ["rgb"],
               {"mosaic": hw, "rgb": hw}, {"rgb": [1, 3, "height", "width"]})
        check_onnx(path)
        sess = session(path)
        for (y, x, h, w) in [(400, 600, 96, 144), (900, 1300, 240, 360)]:
            truth = crop(img, y, x, h, w)
            m = np.ascontiguousarray(mosaic(truth[0])[None]).astype(np.float32)
            with torch.no_grad():
                t = net(torch.from_numpy(m)).numpy()
            o = sess.run(None, {"mosaic": m})[0]
            dx, dm = diff(o, t)
            good = dx < 1e-4
            line = f"  {h}x{w}: ORT vs torch max {dx:.2e} mean {dm:.2e}; PSNR {psnr(o, truth, border=8):.2f} dB"
            if kind == "bayer":
                b = bilinear_bayer(m)
                line += f" (bilinear {psnr(b, truth, border=8):.2f})"
                good &= psnr(o, truth, border=8) > psnr(b, truth, border=8) + 2
            ok &= bool(good)
            print(line + ("  ok" if good else "  FAIL"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
