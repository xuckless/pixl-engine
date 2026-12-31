"""SAM 3 as upstream's own processor runs it (torch, ``Sam3Processor``) on
``tests/segment_concept.rs``'s picture: a 768×512 window of the road
photograph with a red disc pasted in. Prints, per prompt, the presence, the
top scores and each kept mask's IoU against the disc, so PIXL's ONNX answer
can be set beside upstream's (Pass 93: SAM 3 found nothing by name and a
poor mask by box; the three files match torch stage by stage).

    PYTHONPATH=/path/to/sam3-checkout python sam3_upstream.py sam3.pt [--road ../]

With ``--road DIR`` it also writes the reference ``tests/segment_concept.rs``
holds SAM 3 to on a real object: the road photograph reduced 4× (1500×1000)
as ``sam3_road.png``, and upstream's best mask for "road" on it as
``sam3_road_upstream.png`` (0 or 255).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.dont_write_bytecode = True
from common import PHOTO  # noqa: E402
from export_sam3 import checked_loads, cpu_only  # noqa: E402

# As photo_with_disc() in tests/segment_concept.rs.
W, H, X0, Y0 = 768, 512, 1400, 2600
CX, CY, R = 380.0, 330.0, 40.0


def picture() -> tuple[Image.Image, np.ndarray]:
    src = np.asarray(Image.open(PHOTO).convert("RGB"))
    img = src[Y0:Y0 + H, X0:X0 + W].copy()
    ys, xs = np.mgrid[0:H, 0:W]
    disc = np.hypot(xs + 0.5 - CX, ys + 0.5 - CY) < R
    img[disc] = (234, 16, 12)
    return Image.fromarray(img), disc


def report(what: str, state: dict, disc: np.ndarray) -> None:
    scores = state["scores"].float().numpy()
    masks = state["masks"].squeeze(1).numpy()
    order = np.argsort(-scores)
    print(f"{what}: {len(scores)} kept above 0.0; top scores {np.round(scores[order[:5]], 3).tolist()}")
    for i in order[:3]:
        m = masks[i]
        iou = (m & disc).sum() / max(1, (m | disc).sum())
        x0, y0, x1, y1 = state["boxes"][i].tolist()
        print(f"  score {scores[i]:.3f}: box ({x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f}), mask IoU {iou:.3f}, "
              f"mask area {int(m.sum())} px (disc {int(disc.sum())})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--road", type=Path, help="write sam3_road.png and sam3_road_upstream.png here")
    args = ap.parse_args()
    cpu_only()
    refuse = checked_loads("sam3")
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(checkpoint_path=args.checkpoint, device="cpu", eval_mode=True,
                                   load_from_HF=False)
    refuse()
    import sam3.model.vitdet as vitdet

    vitdet.addmm_act = lambda act, linear, x: act()(linear(x))
    img, disc = picture()
    # Threshold 0: every query's product of score and presence is kept and
    # printed; the engine's min_score is 0.5.
    proc = Sam3Processor(model, device="cpu", confidence_threshold=0.0)
    with torch.no_grad():
        state = proc.set_image(img)
        report('"red ball"', proc.set_text_prompt("red ball", state), disc)
        proc.reset_all_prompts(state)
        r = R * 1.2
        box = [CX / W, CY / H, 2 * r / W, 2 * r / H]
        report('"visual" + the disc\'s box', proc.add_geometric_prompt(box, True, state), disc)
        proc.reset_all_prompts(state)
        report('"zebra"', proc.set_text_prompt("zebra", state), disc)
        if args.road:
            road = Image.open(PHOTO).convert("RGB").reduce(4)
            road.save(args.road / "sam3_road.png")
            state = proc.set_image(road)
            out = proc.set_text_prompt("road", state)
            scores = out["scores"].float().numpy()
            best = int(np.argmax(scores))
            mask = out["masks"][best, 0].numpy()
            print(f'"road" on {road.size[0]}×{road.size[1]}: {len(scores)} kept, best score {scores[best]:.3f}, '
                  f"mask {int(mask.sum())} px, box {[round(v) for v in out['boxes'][best].tolist()]}")
            Image.fromarray(mask.astype(np.uint8) * 255).save(args.road / "sam3_road_upstream.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
