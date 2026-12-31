"""Helpers shared by the export scripts in this directory.

Hashes, the ONNX export call, the test crops, and the comparison of a PyTorch
module with ONNX Runtime on the same pixels. Everything here is plain numpy,
Pillow, onnx, onnxruntime and torch; nothing is downloaded.

Pixels are RGB, `float32`, `0..1`, NCHW with batch 1 throughout, which is the
convention every graph exported here takes.
"""

from __future__ import annotations

import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
PHOTO = REPO / "tests" / "images" / "jpeg_test.jpeg"
OPSET = 17


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require_sha256(path: Path, expected: str) -> None:
    """Refuse weights that are not the file the script was written for."""
    got = sha256(path)
    if got != expected:
        sys.exit(f"{path}: sha256 {got}, expected {expected} -- not the published weights")
    print(f"weights {path.name}: sha256 ok ({got})")


def load_state(path: Path, key: str | None) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state[key] if key is not None else state


def export(model, args, path: Path, input_names, output_names, dynamic_axes, output_shapes=None) -> None:
    """The TorchScript-based exporter at opset 17: fp32, one self-contained file.

    `torch.onnx.export` defaults to the torch.export-based exporter since
    PyTorch 2.9; that one emits opset 18+ and an external-data sidecar, so the
    legacy tracer is asked for by name (`dynamo=False`). It still ships in
    2.14 behind a deprecation warning, which is silenced here.

    `output_shapes` ({name: [1, 3, "height", "width"]}) restates the graph's
    declared output shapes where the tracer could not infer them (a crop
    slice leaves even the batch dimension as an anonymous symbol). It changes
    the declaration only, never a node.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        with torch.no_grad():
            torch.onnx.export(
                model,
                args,
                str(path),
                dynamo=False,
                opset_version=OPSET,
                do_constant_folding=True,
                input_names=list(input_names),
                output_names=list(output_names),
                dynamic_axes=dynamic_axes,
            )
    if output_shapes:
        m = onnx.load(str(path))
        for v in m.graph.output:
            if v.name in output_shapes:
                shape = output_shapes[v.name]
                dims = v.type.tensor_type.shape.dim
                assert len(dims) == len(shape), f"{v.name}: rank {len(dims)} vs {shape}"
                for d, s in zip(dims, shape):
                    if isinstance(s, int):
                        d.ClearField("dim_param")
                        d.dim_value = s
                    else:
                        d.ClearField("dim_value")
                        d.dim_param = s
        onnx.save(m, str(path))


def check_onnx(path: Path) -> None:
    """`onnx.checker` with shape inference, and the graph's declared I/O."""
    onnx.checker.check_model(str(path), full_check=True)
    m = onnx.load(str(path), load_external_data=False)
    opsets = {o.domain or "ai.onnx": o.version for o in m.opset_import}

    def dims(v):
        return [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]

    print(f"onnx.checker ok: {path.name}, ir {m.ir_version}, opset {opsets}")
    for v in m.graph.input:
        print(f"  input  {v.name} {dims(v)}")
    for v in m.graph.output:
        print(f"  output {v.name} {dims(v)}")
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"  ops: {', '.join(ops)}")
    print(f"  {path.stat().st_size} bytes, sha256 {sha256(path)}")


def session(path: Path) -> ort.InferenceSession:
    # No arena, no memory pattern: neither changes a value, and SAM 3's
    # 1.8 GB encoder needs the room (Pass 93).
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def photo(path: Path = PHOTO, reduce: int = 4) -> np.ndarray:
    """The repo's test photograph, box-reduced so its own JPEG blocks average
    out: an HWC uint8 image that serves as the clean reference."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").reduce(reduce))


def crop(img: np.ndarray, y: int, x: int, h: int, w: int) -> np.ndarray:
    """HWC uint8 -> NCHW float32 0..1."""
    c = img[y : y + h, x : x + w]
    assert c.shape[:2] == (h, w), f"crop {h}x{w} at {y},{x} leaves the image"
    return to_nchw(c)


def to_nchw(hwc: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(hwc.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)


def to_uint8(nchw: np.ndarray) -> np.ndarray:
    """What saving the result as an 8-bit image does: clip, round."""
    return np.clip(np.rint(nchw[0].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)


def jpeg(nchw: np.ndarray, quality: int) -> np.ndarray:
    """Encode with libjpeg via Pillow (Annex K tables scaled for `quality`,
    4:2:0, as FBCNN's own test does with OpenCV) and decode again."""
    import io

    buf = io.BytesIO()
    Image.fromarray(to_uint8(nchw)).save(buf, format="JPEG", quality=quality, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as im:
        return to_nchw(np.asarray(im.convert("RGB")))


def psnr(a: np.ndarray, b: np.ndarray, border: int = 0) -> float:
    """PSNR in dB of two NCHW 0..1 images, each quantised to 8 bits first."""
    a8 = to_uint8(a).astype(np.float64)
    b8 = to_uint8(b).astype(np.float64)
    if border:
        a8 = a8[border:-border, border:-border]
        b8 = b8[border:-border, border:-border]
    mse = np.mean((a8 - b8) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(d.max()), float(d.mean())


def parity(name: str, torch_out, ort_out, max_tol: float = 1e-4, mean_tol: float = 1e-5) -> bool:
    """Print and judge max/mean |torch - ORT| for each named output."""
    ok = True
    for key, t, o in zip(name.split(","), torch_out, ort_out):
        assert t.shape == o.shape, f"{key}: torch {t.shape} vs ORT {o.shape}"
        mx, mn = diff(t, o)
        good = mx < max_tol and mn < mean_tol
        ok &= good
        print(f"    {key:<8} {str(tuple(o.shape)):<18} max |d| {mx:.3e}  mean |d| {mn:.3e}  {'ok' if good else 'FAIL'}")
    return ok
