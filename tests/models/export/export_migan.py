#!/usr/bin/env python3
"""Export MI-GAN (Picsart AI Research, ICCV 2023: mobile inpainting) to an
ONNX graph PIXL's inpainter feeds (`InpainterRef`), and verify it.

    python export_migan.py /path/to/MI-GAN-checkout migan_512_places2.pt ../migan_512_places2.onnx

**Unverified.** Written in a cloud session where Google Drive (the weights'
only host) is blocked; run it where the weights are, and pin what it
writes. Upstream: https://github.com/Picsart-AI-Research/MI-GAN, MIT (code,
`LICENSE`) and MIT (weights, `LICENSE-WEIGHTS`). The weights are the
inference generators `export_inference_model.py` makes, linked from the
README's Google Drive folder (`migan_512_places2.pt`, 512² Places2).

Upstream's generator takes one tensor, ``cat([mask - 0.5, image * mask])``
[1,4,512,512], with the image in -1..1 and the mask **1 where the pixel is
kept, 0 in the hole**, and answers the picture in -1..1
(`scripts/create_onnx_pipeline.py`, `preprocess`/`postprocess`). Its own ONNX
pipeline also crops around the hole and blends, which PIXL does itself. This
graph is the generator behind the two tensors PIXL's inpainter feeds:

* ``image`` [1,3,512,512]: RGB 0..1 packed with mean 0.5 and std 0.5 (so -1..1);
* ``mask`` [1,1,512,512]: 0 = fill (``hole``), 1 = keep (``keep``);
* ``output`` [1,3,512,512]: -1..1 (read back with mean 0.5 and std 0.5).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.dont_write_bytecode = True
from common import check_onnx, crop, diff, export, photo, session  # noqa: E402

RES = 512


class Wrapped(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.g = generator

    def forward(self, image, mask):
        return self.g(torch.cat([mask - 0.5, image * mask], dim=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", type=Path, help="a MI-GAN checkout (for lib.model_zoo.migan_inference)")
    ap.add_argument("weights", type=Path, help="migan_512_places2.pt")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    # The inference generator's file alone: the package's __init__ pulls in
    # the training stack (dnnlib, requests).
    import importlib.util

    spec = importlib.util.spec_from_file_location("migan_inference", args.repo / "lib/model_zoo/migan_inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    Generator = mod.Generator

    g = Generator(resolution=RES)
    g.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    g.eval()
    model = Wrapped(g).eval()
    print(f"MI-GAN {RES}: {sum(p.numel() for p in g.parameters()):,} parameters")
    image = torch.rand(1, 3, RES, RES) * 2 - 1
    mask = torch.ones(1, 1, RES, RES)
    mask[:, :, 200:320, 180:300] = 0
    export(model, (image, mask), args.out, ["image", "mask"], ["output"], None, {"output": [1, 3, RES, RES]})
    check_onnx(args.out)
    sess = session(args.out)

    ok = True
    big = photo(reduce=2)
    for (y, x) in [(300, 400), (900, 1200)]:
        img = torch.from_numpy(crop(big, y, x, RES, RES)) * 2 - 1
        with torch.no_grad():
            t = model(img, mask).numpy()
        o = sess.run(None, {"image": img.numpy(), "mask": mask.numpy()})[0]
        dx, dm = diff(o, t)
        hole = (mask.numpy() == 0).repeat(3, 1)
        err = float(np.abs(o - img.numpy())[hole].mean() / 2)
        good = dx < 1e-3
        ok &= bool(good)
        print(f"  ({y},{x}): ORT vs torch max {dx:.2e} mean {dm:.2e}; hole error {err:.3f} (0..1)  {'ok' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
