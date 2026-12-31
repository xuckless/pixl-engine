#!/usr/bin/env python3
"""Export PMRID (Practical Mobile Raw Image Denoising, ECCV 2020) to ONNX,
and verify it.

    python export_pmrid.py /path/to/PMRID-checkout ../pmrid.onnx

Upstream: https://github.com/megvii-research/PMRID at
8ebb9e8e96559881dee957f34243933c5beb77dd, Apache-2.0 (code and weights).
The checkout is imported for its network (`models/net_torch.py`) and its
weights (`models/torch_pretrained.ckp`, a pickled state dict, 4,183,200 B,
sha256 9361614f3514d27351d81909f2215c0fdc38619c0288d936b7266485ac106c14).

The graph is the network alone: ``input`` [1,4,H,W] -> ``output`` [1,4,H,W],
float32, H and W any multiple of 32 (upstream pads to it). The four channels
are the Bayer mosaic packed R, Gr, Gb, B at half resolution, each in
0..1 of the sensor's range above black, then put through the **k-Sigma
transform** for the shot's ISO and multiplied by 256; the output is undone
the same way. The transform is not in the graph: it needs the camera's noise
calibration (K and sigma² as functions of ISO), which is the engine's to
apply (PIXL's camera database), as upstream's `run_benchmark.py` applies it:

    k, s   = K(iso), Sigma(iso);  k_a, s_a = K(anchor), Sigma(anchor)
    x'     = (x·V · k_a/k + (s/k² − s_a/k_a²)·k_a) / V        V = white − black
    input  = x' · 256;   x = (output/256 · V − cvt_b)/cvt_k / V

The released weights were trained for one phone sensor (OPPO Reno 10x,
anchor ISO 1600, V = 959); the k-Sigma transform is what lets another
sensor use them once its K and sigma are measured.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
from common import check_onnx, crop, diff, export, photo, psnr, require_sha256, session  # noqa: E402

COMMIT = "8ebb9e8e96559881dee957f34243933c5beb77dd"
WEIGHTS_SHA256 = "9361614f3514d27351d81909f2215c0fdc38619c0288d936b7266485ac106c14"

# Upstream's calibration of the Reno 10x sensor (run_benchmark.py).
K_COEFF = (0.0005995267, 0.00868861)
B_COEFF = (7.11772e-7, 6.514934e-4, 0.11492713)
ANCHOR, V = 1600.0, 959.0


def ksigma(x, iso, inverse=False):
    K, S = np.poly1d(K_COEFF), np.poly1d(B_COEFF)
    k, s = K(iso), S(iso)
    ka, sa = K(ANCHOR), S(ANCHOR)
    ck, cb = ka / k, (s / k**2 - sa / ka**2) * ka
    y = x * V
    y = (y - cb) / ck if inverse else y * ck + cb
    return y / V


def pack_rggb(rgb_lin):
    """[1,3,H,W] linear RGB -> [1,4,H/2,W/2] mosaic planes R, Gr, Gb, B."""
    r = rgb_lin[:, 0, 0::2, 0::2]
    gr = rgb_lin[:, 1, 0::2, 1::2]
    gb = rgb_lin[:, 1, 1::2, 0::2]
    b = rgb_lin[:, 2, 1::2, 1::2]
    return np.stack([r, gr, gb, b], 1).astype(np.float32)


def noisy(planes, iso, rng):
    """Poisson-Gaussian noise of the calibrated sensor at `iso`, in 0..1."""
    k, s = np.poly1d(K_COEFF)(iso), np.poly1d(B_COEFF)(iso)
    e = planes * V / k
    shot = rng.poisson(np.clip(e, 0, None)) * k
    read = rng.normal(0.0, np.sqrt(s), planes.shape)
    return np.clip((shot + read) / V, 0, 1).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", type=Path, help=f"a PMRID checkout at {COMMIT}")
    ap.add_argument("out", type=Path, help="where to write pmrid.onnx")
    args = ap.parse_args()

    weights = args.repo / "models" / "torch_pretrained.ckp"
    require_sha256(weights, WEIGHTS_SHA256)
    sys.path.insert(0, str(args.repo))
    from models.net_torch import Network  # noqa: E402

    net = Network()
    # A torch.save'd state dict (upstream's run_benchmark.py unpickles the
    # MegEngine one); loaded without executing code.
    states = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(states, strict=True)
    net.eval()
    print(f"PMRID: {sum(p.numel() for p in net.parameters()):,} parameters")

    trace = torch.rand(1, 4, 64, 96)
    hw = {2: "height", 3: "width"}
    export(net, (trace,), args.out, ["input"], ["output"], {"input": hw, "output": hw})
    check_onnx(args.out)
    sess = session(args.out)

    ok = True
    print("torch vs ONNX Runtime (CPU):")
    for (h, w) in [(64, 64), (128, 192), (256, 320)]:
        a = (torch.rand(1, 4, h, w) * 256).numpy()
        with torch.no_grad():
            t = net(torch.from_numpy(a)).numpy()
        o = sess.run(None, {"input": a})[0]
        dx, dm = diff(o, t)
        good = dx < 1e-3
        ok &= bool(good)
        print(f"  {h}x{w}: max {dx:.2e} mean {dm:.2e}  {'ok' if good else 'FAIL'}")

    # Quality: crops of the photo taken to linear light, three stops under
    # (a dim scene, what a high ISO is for), mosaicked, given the calibrated
    # sensor's noise at ISO 3200 and 6400, and denoised. PSNR with the peak
    # at the exposure's own white (1/8).
    print("quality (simulated Reno 10x noise, 3 stops under; PSNR of the four planes against the clean ones):")
    rng = np.random.default_rng(7)
    big = photo(reduce=2)
    gains = []
    for iso in (3200, 6400):
        for (y, x) in [(200, 300), (600, 900), (300, 1400)]:
            enc = crop(big, y, x, 512, 512)
            clean = pack_rggb(np.where(enc <= 0.04045, enc / 12.92, ((enc + 0.055) / 1.055) ** 2.4)) / 8
            n = noisy(clean, iso, rng)
            inp = (ksigma(n, iso) * 256).astype(np.float32)
            out = ksigma(sess.run(None, {"input": inp})[0] / 256, iso, inverse=True)
            p_in, p_out = psnr(n * 8, clean * 8), psnr(out * 8, clean * 8)
            gains.append(p_out - p_in)
            print(f"  ISO {iso} ({y},{x}): noisy {p_in:6.2f} -> {p_out:6.2f} dB ({p_out - p_in:+.2f})")
    print(f"  mean gain {np.mean(gains):+.2f} dB, min {np.min(gains):+.2f} dB")
    ok &= np.mean(gains) > 3.0 and np.min(gains) > 0.0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
