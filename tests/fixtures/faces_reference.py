"""The reference tests/faces.rs reads (Pass 95e): tests/images/faces/reference.json.

Run once in the dev container, offline, with OpenCV (>= 4.8), ONNX Runtime, torch, numpy and Pillow:
    python -s -E tests/fixtures/faces_reference.py tests/images/faces tests/models

For each PNG in the folder (each at most 640 on its longer side, so fitting it into YuNet's 640² grid moves no pixel):
* `faces`: OpenCV's own `cv2.FaceDetectorYN` (score 0.9, NMS 0.3, top-k 5000) on the image padded to 640²
  (zeros at the bottom and right, BGR): its rows of 15, in its order.
* `landmarks` and `blendshapes`, per face: MediaPipe's crop of OpenCV's detection (the box squared on its longer
  side, scaled 1.5, turned so keypoint 0 → keypoint 1 is level, sampled bilinearly with zeros outside by torch's
  grid_sample), Face Mesh v2 at 256² RGB 0..1, its 478 points back in the frame; the blendshape graph on
  MediaPipe's 146-point subset in frame pixels. The subset is read from face_blendshapes_graph.cc at f6988c4,
  passed as the third argument, or the constant below (the same list).
This is the Pass 95e pipeline, the one its bars measured.
"""
import json, math, os, re, sys

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

FOLDER, MODELS = sys.argv[1:3]
SUBSET = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
    154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251,
    263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318,
    321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386,
    387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
]
if len(sys.argv) > 3:
    body = re.search(r"kLandmarksSubsetIdxs = \{([^}]*)\}", open(sys.argv[3]).read()).group(1)
    assert [int(v) for v in re.findall(r"\d+", body)] == SUBSET
assert len(SUBSET) == 146


def session(name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(os.path.join(MODELS, name), opts, providers=["CPUExecutionProvider"])


def main():
    torch.set_num_threads(4)
    print("OpenCV", cv2.__version__, "| onnxruntime", ort.__version__, "| torch", torch.__version__)
    assert tuple(int(v) for v in cv2.__version__.split(".")[:2]) >= (4, 8)
    yunet = os.path.join(MODELS, "face_detection_yunet_2023mar.onnx")
    detector = cv2.FaceDetectorYN.create(yunet, "", (640, 640), 0.9, 0.3, 5000)
    mesh, shapes = session("face_landmarks.onnx"), session("face_blendshapes.onnx")
    out = {"opencv": cv2.__version__, "onnxruntime": ort.__version__, "score": 0.9, "nms": 0.3, "top_k": 5000,
           "crop_scale": 1.5, "images": {}}
    for name in sorted(f for f in os.listdir(FOLDER) if f.endswith(".png")):
        img = Image.open(os.path.join(FOLDER, name)).convert("RGB")
        w, h = img.size
        assert max(w, h) <= 640, name
        rgb = np.asarray(img, np.uint8)
        pad = np.zeros((640, 640, 3), np.uint8)
        pad[:h, :w] = rgb[:, :, ::-1]
        _, faces = detector.detect(pad)
        faces = np.zeros((0, 15), np.float32) if faces is None else faces.astype(np.float32)
        t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].contiguous()
        entries = []
        for f in faces:
            x, y, bw, bh = (float(v) for v in f[:4])
            x0, y0, x1, y1 = (float(v) for v in f[4:8])
            rot = -math.atan2(-(y1 - y0), x1 - x0)
            cx, cy, side = x + bw / 2, y + bh / 2, 1.5 * max(bw, bh)
            a = (torch.arange(256, dtype=torch.float64) + 0.5) / 256 - 0.5
            bb, aa = torch.meshgrid(a, a, indexing="ij")
            c, s = math.cos(rot), math.sin(rot)
            X, Y = cx + side * (c * aa - s * bb), cy + side * (s * aa + c * bb)
            grid = torch.stack([2 * X / w - 1, 2 * Y / h - 1], -1)[None].float()
            crop = F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            x_in = np.ascontiguousarray(crop[0].permute(1, 2, 0).numpy()[None])
            pts = mesh.run(["Identity"], {"input_12": x_in})[0].reshape(478, 3).astype(np.float64)
            u, v = pts[:, 0] / 256 - 0.5, pts[:, 1] / 256 - 0.5
            frame = np.stack([cx + side * (c * u - s * v), cy + side * (s * u + c * v)], 1)
            sub = frame[SUBSET][None].astype(np.float32)
            bs = shapes.run(None, {shapes.get_inputs()[0].name: sub})[0].reshape(-1)
            entries.append({"face": f.tolist(), "landmarks": frame.tolist(), "blendshapes": bs.tolist()})
        out["images"][name] = entries
        print(f"{name}: {w}×{h}, {len(entries)} face(s)")
    json.dump(out, open(os.path.join(FOLDER, "reference.json"), "w"))


if __name__ == "__main__":
    main()
