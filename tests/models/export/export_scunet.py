#!/usr/bin/env python3
"""Export SCUNet (real-photo denoise, PSNR weights) to ONNX with every
tensor at rank 4 or below, so CoreML can take the whole graph, and verify it.

    python export_scunet.py /path/to/scunet_color_real_psnr.pth \\
        ../scunet_color_real_psnr.onnx ../scunet_color_real_psnr_4d.onnx

Upstream: https://github.com/cszn/SCUNet at
52e440a80a655b01e0b41e9dd9bfe599bc11625e (Apache-2.0); the weights are
KAIR's release asset ``scunet_color_real_psnr.pth`` (71,982,841 B, a plain
state dict: a pickletools scan finds only ``collections.OrderedDict``,
``torch.FloatStorage`` and ``torch._utils._rebuild_tensor_v2``; read with
``weights_only=True``).

The roster's ``scunet_color_real_psnr.onnx`` (Heliosoph's export) has 6-D
and 5-D transposes and 56 Einsums; CoreML stops at rank 5 and refuses it at
load (Pass 95a). The architecture below is upstream's
``models/network_scunet.py``, transcribed under its licence (Apache-2.0,
Copyright Kai Zhang; the full text is ``bindings/models/licences/scunet.txt``)
with one change, as Apache-2.0 §4(b) asks to be stated: **the window
attention is rewritten at rank ≤ 4** (batch 1 folded; the window partition
through 4-D reshapes and transposes; matmul for the two Einsums; the shifted
window's mask built at ``[1, windows, P, P]`` from each window's last-row and
last-column flags). ``Reference`` keeps upstream's arithmetic (its 6-D
partition and Einsums, in plain torch for einops) to prove the rewrite.

Checks, each must pass:

1. the old graph against upstream (``Reference``) on photo crops: the
   weights in our file are upstream's;
2. the rewrite against ``Reference`` in torch;
3. ONNX Runtime on the new graph against torch, and against the old graph;
4. the new graph: no Einsum, every value's rank ≤ 4 after shape inference.

Graph: ``image`` [1,3,H,W] sRGB 0..1 -> ``denoised`` [1,3,H,W], as the old
one (padded to a multiple of 64 inside, as upstream does).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from torch import nn

sys.dont_write_bytecode = True
from common import check_onnx, crop, diff, export, photo, require_sha256, session  # noqa: E402

COMMIT = "52e440a80a655b01e0b41e9dd9bfe599bc11625e"
SHA = "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e"


class WMSA(nn.Module):
    """Upstream's window attention; ``rank4`` picks the rewrite."""

    def __init__(self, dim: int, head_dim: int, window: int, kind: str, rank4: bool):
        super().__init__()
        self.dim, self.head_dim, self.window, self.kind, self.rank4 = dim, head_dim, window, kind, rank4
        self.n_heads = dim // head_dim
        self.scale = head_dim**-0.5
        self.embedding_layer = nn.Linear(dim, 3 * dim, bias=True)
        self.relative_position_params = nn.Parameter(torch.zeros(self.n_heads, 2 * window - 1, 2 * window - 1))
        self.linear = nn.Linear(dim, dim)
        p = window
        cord = torch.tensor([[i, j] for i in range(p) for j in range(p)])
        rel = cord[:, None, :] - cord[None, :, :] + p - 1
        self.register_buffer("rel_index", rel, persistent=False)
        # Within a window, whether two positions sit on different sides of
        # the shifted boundary (row-wise, column-wise): [P, P].
        s = p - p // 2
        rows, cols = torch.arange(p * p) // p, torch.arange(p * p) % p
        self.register_buffer("row_split", (rows[:, None] >= s) != (rows[None, :] >= s), persistent=False)
        self.register_buffer("col_split", (cols[:, None] >= s) != (cols[None, :] >= s), persistent=False)

    def relative_embedding(self):
        return self.relative_position_params[:, self.rel_index[:, :, 0], self.rel_index[:, :, 1]]

    def forward(self, x):
        p = self.window
        if self.kind != "W":
            x = torch.roll(x, shifts=(-(p // 2), -(p // 2)), dims=(1, 2))
        out = self._rank4(x) if self.rank4 else self._reference(x)
        if self.kind != "W":
            out = torch.roll(out, shifts=(p // 2, p // 2), dims=(1, 2))
        return out

    def _reference(self, x):
        """Upstream's arithmetic: einops' rearranges as reshape/permute."""
        b, H, W, c = x.shape
        p, hd, nh = self.window, self.head_dim, self.n_heads
        w1, w2 = H // p, W // p
        x = x.reshape(b, w1, p, w2, p, c).permute(0, 1, 3, 2, 4, 5).reshape(b, w1 * w2, p * p, c)
        qkv = self.embedding_layer(x)
        qkv = qkv.reshape(b, w1 * w2, p * p, 3 * nh, hd).permute(3, 0, 1, 2, 4)
        q, k, v = qkv.chunk(3, dim=0)
        sim = torch.einsum("hbwpc,hbwqc->hbwpq", q, k) * self.scale
        sim = sim + self.relative_embedding()[:, None, None]
        if self.kind != "W":
            s = p - p // 2
            m = torch.zeros(w1, w2, p, p, p, p, dtype=torch.bool)
            m[-1, :, :s, :, s:, :] = True
            m[-1, :, s:, :, :s, :] = True
            m[:, -1, :, :s, :, s:] = True
            m[:, -1, :, s:, :, :s] = True
            m = m.reshape(1, 1, w1 * w2, p * p, p * p)
            sim = sim.masked_fill(m, float("-inf"))
        probs = F.softmax(sim, dim=-1)
        out = torch.einsum("hbwij,hbwjc->hbwic", probs, v)
        out = out.permute(1, 2, 3, 0, 4).reshape(b, w1 * w2, p * p, nh * hd)
        out = self.linear(out)
        return out.reshape(b, w1, w2, p, p, c).permute(0, 1, 3, 2, 4, 5).reshape(b, H, W, c)

    def _rank4(self, x):
        """The same at rank ≤ 4, batch 1."""
        _, H, W, c = x.shape
        p, hd, nh = self.window, self.head_dim, self.n_heads
        w1, w2 = H // p, W // p
        t = x[0].reshape(H, w2, p * c).permute(1, 0, 2)  # [w2, H, p·c]
        t = t.reshape(w2, w1, p, p * c).permute(1, 0, 2, 3)  # [w1, w2, p1, p2·c]
        t = t.reshape(w1 * w2, p * p, c)  # [nW, P, c]
        qkv = self.embedding_layer(t)  # [nW, P, 3c]; c = nh·hd, heads outermost

        def heads(z):
            return z.reshape(w1 * w2, p * p, nh, hd).permute(2, 0, 1, 3)  # [nh, nW, P, hd]

        q, k, v = heads(qkv[..., :c]), heads(qkv[..., c : 2 * c]), heads(qkv[..., 2 * c :])
        sim = torch.matmul(q, k.transpose(2, 3)) * self.scale  # [nh, nW, P, P]
        sim = sim + self.relative_embedding()[:, None]
        if self.kind != "W":
            win = torch.arange(w1 * w2, device=x.device)
            last_row = (win // w2) == (w1 - 1)
            last_col = (win % w2) == (w2 - 1)
            m = (last_row[:, None, None] & self.row_split[None]) | (last_col[:, None, None] & self.col_split[None])
            sim = sim.masked_fill(m[None], float("-inf"))
        probs = F.softmax(sim, dim=-1)
        out = torch.matmul(probs, v)  # [nh, nW, P, hd]
        out = out.permute(1, 2, 0, 3).reshape(w1 * w2, p * p, c)
        out = self.linear(out)  # [nW, P, c]
        out = out.reshape(w1, w2, p, p * c).permute(1, 0, 2, 3)  # [w2, w1, p1, p2·c]
        out = out.reshape(w2, H, p * c).permute(1, 0, 2)  # [H, w2, p2·c]
        return out.reshape(1, H, W, c)


class Block(nn.Module):
    def __init__(self, dim, head_dim, window, kind, rank4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.msa = WMSA(dim, head_dim, window, kind, rank4)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.msa(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class ConvTransBlock(nn.Module):
    def __init__(self, conv_dim, trans_dim, head_dim, window, kind, resolution, rank4):
        super().__init__()
        self.conv_dim, self.trans_dim = conv_dim, trans_dim
        kind = "W" if resolution <= window else kind
        self.trans_block = Block(trans_dim, head_dim, window, kind, rank4)
        self.conv1_1 = nn.Conv2d(conv_dim + trans_dim, conv_dim + trans_dim, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv2d(conv_dim + trans_dim, conv_dim + trans_dim, 1, 1, 0, bias=True)
        self.conv_block = nn.Sequential(
            nn.Conv2d(conv_dim, conv_dim, 3, 1, 1, bias=False), nn.ReLU(True),
            nn.Conv2d(conv_dim, conv_dim, 3, 1, 1, bias=False),
        )

    def forward(self, x):
        conv_x, trans_x = torch.split(self.conv1_1(x), (self.conv_dim, self.trans_dim), dim=1)
        conv_x = self.conv_block(conv_x) + conv_x
        trans_x = self.trans_block(trans_x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x + self.conv1_2(torch.cat((conv_x, trans_x), dim=1))


class SCUNet(nn.Module):
    """``SCUNet(in_nc=3, config=[4]*7, dim=64)``, upstream's real-photo model."""

    def __init__(self, rank4: bool, config=(4, 4, 4, 4, 4, 4, 4), dim=64, resolution=256):
        super().__init__()
        hd, ws = 32, 8

        def blocks(n, d, res):
            return [ConvTransBlock(d, d, hd, ws, "W" if not i % 2 else "SW", res, rank4) for i in range(n)]

        self.m_head = nn.Sequential(nn.Conv2d(3, dim, 3, 1, 1, bias=False))
        self.m_down1 = nn.Sequential(*blocks(config[0], dim // 2, resolution), nn.Conv2d(dim, 2 * dim, 2, 2, 0, bias=False))
        self.m_down2 = nn.Sequential(*blocks(config[1], dim, resolution // 2), nn.Conv2d(2 * dim, 4 * dim, 2, 2, 0, bias=False))
        self.m_down3 = nn.Sequential(*blocks(config[2], 2 * dim, resolution // 4), nn.Conv2d(4 * dim, 8 * dim, 2, 2, 0, bias=False))
        self.m_body = nn.Sequential(*blocks(config[3], 4 * dim, resolution // 8))
        self.m_up3 = nn.Sequential(nn.ConvTranspose2d(8 * dim, 4 * dim, 2, 2, 0, bias=False), *blocks(config[4], 2 * dim, resolution // 4))
        self.m_up2 = nn.Sequential(nn.ConvTranspose2d(4 * dim, 2 * dim, 2, 2, 0, bias=False), *blocks(config[5], dim, resolution // 2))
        self.m_up1 = nn.Sequential(nn.ConvTranspose2d(2 * dim, dim, 2, 2, 0, bias=False), *blocks(config[6], dim // 2, resolution))
        self.m_tail = nn.Sequential(nn.Conv2d(dim, 3, 3, 1, 1, bias=False))

    def forward(self, x0):
        h, w = x0.shape[-2:]
        pb = (64 - h % 64) % 64
        pr = (64 - w % 64) % 64
        x0 = F.pad(x0, (0, pr, 0, pb), mode="replicate")
        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_body(x4)
        x = self.m_up3(x + x4)
        x = self.m_up2(x + x3)
        x = self.m_up1(x + x2)
        x = self.m_tail(x + x1)
        return x[..., :h, :w]


def built(weights: Path, rank4: bool) -> SCUNet:
    state = torch.load(weights, map_location="cpu", weights_only=True)
    # Upstream stores relative_position_params already as [heads, 2p-1, 2p-1].
    net = SCUNet(rank4)
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not missing and not unexpected, f"missing {missing}, unexpected {unexpected}"
    return net.eval()


def max_rank(path: Path) -> tuple[int, list[str]]:
    m = onnx.shape_inference.infer_shapes(onnx.load(str(path)))
    ranks = {}
    for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        t = v.type.tensor_type
        if t.HasField("shape"):
            ranks[v.name] = len(t.shape.dim)
    top = max(ranks.values())
    return top, sorted({n.op_type for n in m.graph.node})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path, help="scunet_color_real_psnr.pth")
    ap.add_argument("old", type=Path, help="the roster's scunet_color_real_psnr.onnx (beside its .data)")
    ap.add_argument("out", type=Path, help="where to write the rank-4 graph")
    args = ap.parse_args()
    require_sha256(args.weights, SHA)
    reference, rank4 = built(args.weights, False), built(args.weights, True)
    print(f"SCUNet: {sum(p.numel() for p in rank4.parameters()):,} parameters")
    img = photo(reduce=2)
    # The old graph runs only multiples of 64 (its export froze upstream's
    # padding, which is why the roster tiles SCUNet at `multiple: 64`); the
    # rewrite pads inside, checked on a third crop that is not.
    crops = [(400, 600, 128, 192), (900, 1300, 192, 256)]
    odd = (700, 900, 200, 264)
    ok = True
    old = session(args.old)
    old_in, old_out = old.get_inputs()[0].name, old.get_outputs()[0].name
    for (y, x, h, w) in crops:
        c = crop(img, y, x, h, w)
        noisy = np.clip(c + np.random.default_rng(95).normal(0, 15 / 255, c.shape), 0, 1).astype(np.float32)
        with torch.no_grad():
            r = reference(torch.from_numpy(noisy)).numpy()
            n = rank4(torch.from_numpy(noisy)).numpy()
        o = old.run([old_out], {old_in: noisy})[0]
        d_old, d_new = diff(o, r), diff(n, r)
        good = d_old[0] < 1e-3 and d_new[0] < 1e-4
        ok &= good
        print(f"  {h}x{w}: old graph vs upstream max {d_old[0]:.2e} mean {d_old[1]:.2e}; "
              f"rank-4 vs upstream (torch) max {d_new[0]:.2e} mean {d_new[1]:.2e}" + ("  ok" if good else "  FAIL"))
    hw = {2: "height", 3: "width"}
    export(rank4, (torch.rand(1, 3, 128, 128),), args.out, ["image"], ["denoised"],
           {"image": hw, "denoised": hw}, {"denoised": [1, 3, "height", "width"]})
    check_onnx(args.out)
    top, ops = max_rank(args.out)
    good = top <= 4 and "Einsum" not in ops
    ok &= good
    print(f"  the new graph: highest rank {top}; Einsum {'present' if 'Einsum' in ops else 'none'}" + ("  ok" if good else "  FAIL"))
    new = session(args.out)
    for (y, x, h, w) in crops:
        c = crop(img, y, x, h, w)
        noisy = np.clip(c + np.random.default_rng(95).normal(0, 15 / 255, c.shape), 0, 1).astype(np.float32)
        with torch.no_grad():
            t = rank4(torch.from_numpy(noisy)).numpy()
        a = new.run(None, {"image": noisy})[0]
        b = old.run([old_out], {old_in: noisy})[0]
        d_t, d_o = diff(a, t), diff(a, b)
        good = d_t[0] < 1e-4 and d_o[0] < 1e-3
        ok &= good
        print(f"  {h}x{w}: ORT new vs torch max {d_t[0]:.2e}; new vs old graph max {d_o[0]:.2e} mean {d_o[1]:.2e}"
              + ("  ok" if good else "  FAIL"))
    y, x, h, w = odd
    c = crop(img, y, x, h, w)
    noisy = np.clip(c + np.random.default_rng(95).normal(0, 15 / 255, c.shape), 0, 1).astype(np.float32)
    with torch.no_grad():
        r = reference(torch.from_numpy(noisy)).numpy()
    a = new.run(None, {"image": noisy})[0]
    d = diff(a, r)
    good = d[0] < 1e-4
    ok &= good
    print(f"  {h}x{w} (not a multiple of 64): ORT new vs upstream (torch) max {d[0]:.2e}" + ("  ok" if good else "  FAIL"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
