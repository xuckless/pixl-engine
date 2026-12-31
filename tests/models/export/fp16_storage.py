"""Store an ONNX model's large float32 weights as float16, cast back to
float32 inside the graph: half the file, the same float32 arithmetic.

GitHub Packages caps a package at 256 MB, and FBCNN's float32 weights are
288 MB. Every float32 initializer of at least 1024 elements whose values fit
float16 is stored as float16 under `<name>__fp16` and fed through a `Cast` to
float32 under its old name, so every consumer is unchanged; smaller tensors
(biases, epsilons, scales) stay float32. ONNX Runtime folds the casts when the
session loads. The weights lose precision (11 significant bits); the arithmetic
does not, unlike a model computed in float16.

The script checks the result against the original with ONNX Runtime on the
same crop of the photograph and refuses to write a file that answers further
than `--min-psnr` dB from it. The output is byte-identical on every run.

    python3 tests/models/export/fp16_storage.py IN.onnx OUT.onnx --input input \\
        [--extra qf_input=0.2] [--min-psnr 50]

An encoder whose outputs are features, not a picture (SAM 2.1's), is checked
with `--features WxH`: the whole photograph stretched to W × H with ImageNet's
mean and std, as such encoders are fed, and every output compared; the file is
refused when any output's largest difference exceeds `--max-relative` of that
output's largest magnitude. What the features mean for the masks is the
model's own test (SAM 2.1 Base+: tests/models/export/README.md).

    python3 tests/models/export/fp16_storage.py IN.onnx OUT.onnx --input image \\
        --features 1024x1024 [--max-relative 0.01]

SAM 3's image encoder is fed with mean and std 0.5 (`--mean 0.5 --std 0.5`);
its text encoder takes CLIP tokens, checked with `--tokens FILE`: every token
row of a JSON list of `{"tokens": [...]}` (tests/models/sam3_tokens.json) fed
as int64 [1, N], every output compared as `--features` does.

    python3 tests/models/export/fp16_storage.py IN.onnx OUT.onnx --input tokens \\
        --tokens tests/models/sam3_tokens.json [--max-relative 0.01]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
PHOTO = REPO / "tests" / "images" / "jpeg_test.jpeg"
MIN_ELEMENTS = 1024
FP16_MAX = 65504.0


def convert(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int, int]:
    g = model.graph
    kept, casts, converted, saved = [], [], 0, 0
    for init in g.initializer:
        if init.data_type != TensorProto.FLOAT:
            kept.append(init)
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < MIN_ELEMENTS or not np.isfinite(arr).all() or np.abs(arr).max() >= FP16_MAX:
            kept.append(init)
            continue
        half = numpy_helper.from_array(arr.astype(np.float16), f"{init.name}__fp16")
        kept.append(half)
        casts.append(
            helper.make_node("Cast", [half.name], [init.name], name=f"{init.name}__cast", to=TensorProto.FLOAT)
        )
        converted += 1
        saved += arr.nbytes // 2
    names = {c.output[0] for c in casts}
    del g.initializer[:]
    g.initializer.extend(kept)
    # An old export may list initializers among the graph inputs; a name a node
    # now produces cannot also be one.
    inputs = [i for i in g.input if i.name not in names]
    del g.input[:]
    g.input.extend(inputs)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    return model, converted, saved


def crop() -> np.ndarray:
    """256×256 of the photograph's detailed middle, RGB 0..1, NCHW."""
    img = Image.open(PHOTO).convert("RGB").crop((3500, 1200, 3756, 1456))
    return np.asarray(img, np.float32).transpose(2, 0, 1)[None] / 255.0


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def whole(width: int, height: int, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """The whole photograph stretched to width × height (bilinear), with the
    encoder's mean and std (ImageNet's unless stated), NCHW: how a SAM-style
    encoder is fed."""
    img = Image.open(PHOTO).convert("RGB").resize((width, height), Image.BILINEAR)
    x = np.asarray(img, np.float32) / 255.0
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def run_all(path: Path, feed: dict) -> list[np.ndarray]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    # SAM 3's 1.8 GB image encoder at 1008² ran out of a 10 GB container
    # with the arena and the memory pattern on (Pass 93): neither changes a
    # value.
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return sess.run(None, feed)


def run(path: Path, feed: dict) -> np.ndarray:
    return run_all(path, feed)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--input", required=True, help="the image input's name")
    ap.add_argument("--extra", action="append", default=[], help="name=value for a [1, 1] conditioning input")
    ap.add_argument("--min-psnr", type=float, default=50.0)
    ap.add_argument("--features", help="WxH: compare every output of an encoder fed the whole photograph")
    ap.add_argument("--max-relative", type=float, default=0.01)
    ap.add_argument("--mean", type=float, help="with --features: the encoder's mean, every channel (ImageNet's if left out)")
    ap.add_argument("--std", type=float, help="with --features: the encoder's std, every channel")
    ap.add_argument("--tokens", type=Path, help="a JSON list of {tokens: [...]}: compare every output for each row")
    a = ap.parse_args()

    model, converted, saved = convert(onnx.load(str(a.src)))
    tmp = a.dst.with_suffix(".part")
    onnx.save(model, str(tmp))
    names = [o.name for o in model.graph.output]
    # The proto is the file's size again in memory: gone before any session.
    del model
    gc.collect()

    if a.features or a.tokens:
        if a.features:
            w, h = (int(v) for v in a.features.split("x"))
            mean = [a.mean] * 3 if a.mean is not None else IMAGENET_MEAN
            std = [a.std] * 3 if a.std is not None else IMAGENET_STD
            feeds = [{a.input: whole(w, h, mean, std)}]
        else:
            rows = json.loads(a.tokens.read_text())
            feeds = [{a.input: np.array([r["tokens"]], np.int64)} for r in rows]
        print(f"{a.dst.name}: {converted} tensors to float16, {saved / 1e6:.1f} MB saved, {tmp.stat().st_size / 1e6:.1f} MB")
        worst = 0.0
        for k, feed in enumerate(feeds):
            want, got = run_all(a.src, feed), run_all(tmp, feed)
            for name, p, q in zip(names, want, got):
                p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
                top = float(np.abs(p).max())
                rel = float(np.abs(p - q).max() / top) if top > 0 else float(np.abs(q).max())
                worst = max(worst, rel)
                label = f"[{k}] {name}" if len(feeds) > 1 else name
                print(f"  {label}: max |Δ| / max |v| {rel:.2e}, mean |Δ| {float(np.abs(p - q).mean()):.2e}")
        if worst > a.max_relative:
            tmp.unlink()
            raise SystemExit(f"{worst:.2e} of an output's range is above --max-relative {a.max_relative}")
        tmp.replace(a.dst)
        print(f"sha256 {hashlib.sha256(a.dst.read_bytes()).hexdigest()}")
        return

    feed = {a.input: crop()}
    for e in a.extra:
        name, value = e.split("=")
        feed[name] = np.full((1, 1), float(value), np.float32)
    want, got = run(a.src, feed), run(tmp, feed)
    diff = np.abs(np.clip(want, 0, 1) - np.clip(got, 0, 1))
    mse = float((diff.astype(np.float64) ** 2).mean())
    psnr = float("inf") if mse == 0 else 10 * np.log10(1 / mse)
    print(
        f"{a.dst.name}: {converted} tensors to float16, {saved / 1e6:.1f} MB saved, "
        f"{tmp.stat().st_size / 1e6:.1f} MB; against float32: max |Δ| {diff.max():.2e} "
        f"({diff.max() * 255:.3f} of an 8-bit code), {psnr:.2f} dB"
    )
    if psnr < a.min_psnr:
        tmp.unlink()
        raise SystemExit(f"{psnr:.2f} dB from the float32 model is below --min-psnr {a.min_psnr}")
    tmp.replace(a.dst)
    print(f"sha256 {hashlib.sha256(a.dst.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
