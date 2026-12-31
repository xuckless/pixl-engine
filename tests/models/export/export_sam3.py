#!/usr/bin/env python3
"""Export SAM 3 (image, concept prompts) to the three ONNX graphs PIXL's
concept segmenter runs (src/ai/concept.rs), and check them against PyTorch.

    python export_sam3.py /path/to/sam3.pt out_dir/
    python export_sam3.py --variant efficientsam3-ev-m efficientsam3_efficientvit.pt out_dir/

EfficientSAM3 (SimonZeng7108/efficientsam3, Apache-2.0 code; weights
distilled from SAM 3, so the SAM License's terms travel with them) keeps SAM
3's processor (1008², mean and std 0.5), its CLIP BPE tokenizer and its
decoder, with student encoders: EV-M is EfficientViT-B1 for the image and a
MobileCLIP student for the text, at 16 tokens (`text_encoder_context_length=16`
in its README). Its README's model table gives the EV-M text encoder 42.5 M
parameters (MobileCLIP-S0's size) while its stage-3 table pairs EV-M with
MobileCLIP-S1. The checkpoint holds S0 (Pass 93, 2026-10-06: 111 tensors,
42.5 M, 0 missing and 0 unexpected keys; S1 leaves 96 missing). The builders
load with `strict=False` and only print a miss, so this script refuses any
missing key and any unexpected one beyond `KNOWN_UNEXPECTED` itself
(`checked_loads`): before Pass 93 every
EfficientSAM3 export ran S1 with its text transformer randomly initialised.
Install its fork of `sam3` from that repository.

**Unverified.** Written in a cloud session from upstream's code with no
torch, no checkpoint and no GPU (2026-10-03); run it on a machine with the
checkpoint, expect to fix tracing details, and pin what it writes in
docs/ai/sam3.md and bindings/models/roster.json (`pending` → `models`).

Upstream: facebookresearch/sam3 at 2345a4ad109ac29c569da749c91d84f10dc08c40,
SAM License (Meta; commercial use and redistribution allowed with the
licence's notice and attribution, subject to trade controls). Install it
from that commit (`pip install -e .` in a clone) beside requirements.txt.

The graphs, every tensor float32 unless said, batch 1, one prompt a run:

* ``sam3_image_encoder.onnx``: ``image`` [1,3,1008,1008] (RGB, 0..1, then
  (x - 0.5) / 0.5: PIXL packs it with mean and std 0.5) ->
  ``fpn_<i>`` and ``pos_<i>`` for every level ``backbone_fpn`` and
  ``vision_pos_enc`` hold (SAM 3's detector branch; the SAM 2 tracker branch
  is not exported). PIXL keeps all of them as the embedding.
* ``sam3_text_encoder.onnx``: ``tokens`` int64 [1,32] (CLIP BPE, made by PIXL,
  src/ai/clip_bpe.rs) -> ``language_features`` [32,1,256],
  ``language_padding`` [1,32] (1.0 where a token is padding: upstream's
  inverted bool mask, as float so it can be fed back), ``language_embeds``
  [32,1,1024].
* ``sam3_decoder.onnx``: the inputs its trace reads (``fpn_0..2``,
  ``pos_2``, ``language_features``, ``language_padding``; the script prints
  them), ``exemplar_boxes`` [K,1,4] (cx, cy, w, h in fractions of the 1008
  grid), ``exemplar_labels`` int64 [K,1] (1 positive, 0 negative) and
  ``exemplar_mask`` [1,K] (1.0 where a slot is padding), K fixed by
  ``--slots`` (8) -> ``pred_logits`` [1,Q,1], ``pred_boxes`` [1,Q,4]
  (cxcywh, fractions of the grid), ``pred_masks`` [1,Q,h,w] (logits) and
  ``presence_logit`` [1,1].

PIXL's ConceptSegmentRequest for these names is in bindings/models/roster.json
(`pending`, id `sam3`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.dont_write_bytecode = True
from common import PHOTO, check_onnx, session  # noqa: E402

RES = 1008


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def photograph() -> torch.Tensor:
    """The road photograph at RES², as SAM 3's processor feeds it (mean and
    std 0.5). The checks run on a real picture's features: random ones cannot
    show a trace that only holds for noise (Pass 93: SAM 3's first real run
    found the right box with the wrong mask, cause then unknown)."""
    from PIL import Image  # noqa: PLC0415

    img = Image.open(PHOTO).convert("RGB").resize((RES, RES), Image.BILINEAR)
    x = (np.asarray(img, np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None]))


class ImageEncoder(nn.Module):
    """SAM 3's detector backbone (``forward_image``), its FPN levels and
    positional encodings as separate outputs."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        out = self.model.backbone.forward_image(image)
        return tuple(out["backbone_fpn"]) + tuple(out["vision_pos_enc"])


class TextEncoder(nn.Module):
    """``VETextEncoder.forward`` from tokens rather than strings (upstream
    tokenizes inside it; PIXL tokenizes in Rust)."""

    def __init__(self, model):
        super().__init__()
        self.te = model.backbone.language_backbone

    def forward(self, tokens):
        enc = self.te.encoder
        inputs_embeds = enc.token_embedding(tokens)  # [1, L, 1024]
        _, memory = enc(tokens)  # [1, L, 1024]
        padding = (tokens == 0).float()  # upstream: attention_mask.ne(1)
        memory = self.te.resizer(memory.transpose(0, 1))  # [L, 1, 256]
        return memory, padding, inputs_embeds.transpose(0, 1)


class StudentTextEncoder(nn.Module):
    """EfficientSAM3's ``TextStudentEncoder.forward`` from tokens."""

    def __init__(self, model):
        super().__init__()
        self.te = model.backbone.language_backbone

    def forward(self, tokens):
        embeds = self.te.encoder.forward_embedding(tokens)
        memory = self.te.encoder(embeds, return_all_tokens=True, input_is_embeddings=True)
        memory = self.te.projector(memory)
        padding = (tokens == 0).float()
        return memory.transpose(0, 1), padding, embeds.transpose(0, 1)


class Decoder(nn.Module):
    """``forward_grounding`` on the exported features, with an exemplar box
    prompt in K fixed slots and a mask (1 = padding) over them, answering the
    four heads. A traced graph keeps the box count it was traced with (a
    dynamic axis there fails in its reshapes), so the slots are fixed and the
    mask says how many are real: upstream's geometry encoder leaves a masked
    slot out of attention, and the check in main() holds K slots with n real
    to upstream's own run on n boxes."""

    def __init__(self, model, levels: int):
        super().__init__()
        self.model = model
        self.levels = levels

    def forward(self, *args):
        from sam3.model.data_misc import FindStage
        from sam3.model.geometry_encoders import Prompt

        n = self.levels
        fpn, pos = list(args[:n]), list(args[n : 2 * n])
        features, padding, embeds, boxes, labels, mask = args[2 * n :]
        backbone_out = {
            "vision_features": fpn[-1],
            "vision_pos_enc": pos,
            "backbone_fpn": fpn,
            "language_features": features,
            "language_mask": padding > 0.5,
            "language_embeds": embeds,
        }
        dev = fpn[0].device
        find = FindStage(
            img_ids=torch.zeros(1, dtype=torch.long, device=dev),
            text_ids=torch.zeros(1, dtype=torch.long, device=dev),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        # Upstream's shapes: boxes [N, 1, 4] and labels [N, 1] sequence first,
        # the mask [1, N] batch first.
        prompt = Prompt(box_embeddings=boxes, box_mask=mask > 0.5, box_labels=labels.long())
        out = self.model.forward_grounding(
            backbone_out=backbone_out, find_input=find, find_target=None, geometric_prompt=prompt
        )
        return out["pred_logits"], out["pred_boxes"], out["pred_masks"], out["presence_logit_dec"]


def cpu_only() -> None:
    """SAM 3's code names "cuda" in a few places (the position encoding's
    precomputed table, `vl_combiner.py`'s defaults, `.cuda()` and
    `.pin_memory()` calls); on a
    CPU-only torch each becomes "cpu", so the model builds and traces here."""
    if torch.cuda.is_available():
        return

    def on_cpu(make):
        def made(*a, **k):
            if str(k.get("device", "")).startswith("cuda"):
                k["device"] = "cpu"
            return make(*a, **k)

        return made

    for name in ("zeros", "ones", "empty", "full", "arange", "tensor", "rand", "randn", "linspace"):
        setattr(torch, name, on_cpu(getattr(torch, name)))
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.Tensor.pin_memory = lambda self, *a, **k: self


# Unexpected keys a variant's checkpoint is known to carry, by prefix, with
# the exact count: SAM 3's checkpoint holds the SAM 1-style interactive
# neck (`sam2_convs`, upstream's necks.py:99), built only with
# `enable_inst_interactivity=True`; build_sam3_image_model defaults it to
# False and the grounding path exported here never runs it.
KNOWN_UNEXPECTED = {
    "sam3": ("backbone.vision_backbone.sam2_convs.", 22,
             "the SAM 1-style interactive neck (necks.py:99), not built with "
             "enable_inst_interactivity=False and not on the grounding path"),
}


def checked_loads(variant: str):
    """Record every `load_state_dict` a builder makes (they load with
    `strict=False` and only print a miss); `refuse()` fails the export on any
    missing key, and on any unexpected key beyond the variant's
    `KNOWN_UNEXPECTED` (its prefix, exactly its count)."""
    calls = []
    plain = torch.nn.Module.load_state_dict

    def recorded(self, state_dict, *a, **k):
        result = plain(self, state_dict, *a, **k)
        calls.append((type(self).__name__, len(state_dict), list(result.missing_keys),
                      list(result.unexpected_keys)))
        return result

    torch.nn.Module.load_state_dict = recorded

    def refuse() -> None:
        torch.nn.Module.load_state_dict = plain
        if not calls:
            raise SystemExit("the builder loaded no state dict: nothing was checked")
        for name, n, missing, unexpected in calls:
            print(f"load_state_dict into {name}: {n} tensors, {len(missing)} missing, {len(unexpected)} unexpected")
            if missing:
                raise SystemExit(f"{name}: {len(missing)} missing keys {missing[:6]}: those layers would keep "
                                 "their random initialisation")
            known = KNOWN_UNEXPECTED.get(variant)
            if known and unexpected and all(k.startswith(known[0]) for k in unexpected) \
                    and len(unexpected) == known[1]:
                print(f"  accepted: the {known[1]} unexpected keys under {known[0]} are {known[2]}")
            elif unexpected:
                raise SystemExit(f"{name}: {len(unexpected)} unexpected keys {unexpected[:6]}: checkpoint "
                                 "weights the model has no place for (a wrong architecture?)")

    return refuse


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["sam3", "efficientsam3-ev-m"], default="sam3")
    ap.add_argument("--text-encoder", default="MobileCLIP-S0",
                    help="efficientsam3: MobileCLIP-S0 (EV-M's checkpoint) or -S1")
    ap.add_argument("checkpoint", type=Path, help="sam3.pt (facebook/sam3) or efficientsam3_efficientvit.pt")
    ap.add_argument("out", type=Path, help="directory for the three .onnx files")
    ap.add_argument("--slots", type=int, default=8, help="the decoder's exemplar box slots")
    ap.add_argument("--only", choices=["image_encoder", "text_encoder", "decoder"],
                    help="one graph per run (SAM 3 needs this to fit a 10 GB container)")
    ap.add_argument("--check-existing", action="store_true",
                    help="export nothing: check the files already in OUT against torch")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cpu_only()
    refuse = checked_loads(args.variant)

    if args.variant == "sam3":
        from sam3.model_builder import build_sam3_image_model

        model = build_sam3_image_model(checkpoint_path=str(args.checkpoint), device="cpu", eval_mode=True,
                                       load_from_HF=False)
        ctx, Text, prefix = 32, TextEncoder, "sam3"
    else:
        from sam3.model_builder import build_efficientsam3_image_model

        model = build_efficientsam3_image_model(
            checkpoint_path=str(args.checkpoint), device="cpu", eval_mode=True, load_from_HF=False,
            backbone_type="efficientvit", model_name="b1",
            text_encoder_type=args.text_encoder, text_encoder_context_length=16,
        )
        ctx, Text, prefix = 16, StudentTextEncoder, "efficientsam3_ev_m"
    refuse()
    model.eval()
    # Upstream's ViT MLP runs a fused bfloat16 kernel (perflib/fused.py), a
    # GPU speed path; the export is float32, so the plain layers run.
    import sam3.model.vitdet as vitdet

    vitdet.addmm_act = lambda act, linear, x: act()(linear(x))
    # Box prompts are joined to point prompts (none here: length 0). On an
    # empty side ONNX Runtime's ReduceSum answers [1, 0] where torch answers
    # [1], and the join's Expand fails; EfficientSAM3's fork returns the
    # other side unchanged then, and so does this.
    import sam3.model.geometry_encoders as geometry

    join = geometry.concat_padded_sequences

    def join_guarded(seq1, mask1, seq2, mask2, return_index: bool = False):
        bs = seq2.shape[1]
        if seq2.shape[0] == 0:
            index = torch.zeros((0, bs), dtype=torch.long)
            return (seq1, mask1, index) if return_index else (seq1, mask1)
        if seq1.shape[0] == 0:
            index = torch.arange(seq2.shape[0])[:, None].expand(-1, bs)
            return (seq2, mask2, index) if return_index else (seq2, mask2)
        return join(seq1, mask1, seq2, mask2, return_index)

    geometry.concat_padded_sequences = join_guarded
    # Interactive steps at eval send forward_grounding into training's
    # matching, which needs targets; one grounding pass is what PIXL runs.
    model.num_interactive_steps_val = 0
    # The ViT's rotary encoding multiplies by complex numbers, which ONNX has
    # no type for; upstream's own real-valued path (`use_rope_real`, the same
    # products on the real and imaginary parts) is switched on instead.
    for m in model.modules():
        fc = getattr(m, "freqs_cis", None)
        if isinstance(fc, torch.Tensor) and fc.is_complex() and hasattr(m, "use_rope_real"):
            m.register_buffer("freqs_cis_real", fc.real.contiguous())
            m.register_buffer("freqs_cis_imag", fc.imag.contiguous())
            m.use_rope_real = True
    image = photograph()
    tokens = torch.zeros(1, ctx, dtype=torch.long)
    tokens[0, :4] = torch.tensor([49406, 736, 1615, 49407])  # "red car"
    # One real exemplar in K slots; the rest centred boxes, masked.
    K = args.slots
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]] + [[[0.5, 0.5, 0.1, 0.1]]] * (K - 1))
    labels = torch.ones(K, 1, dtype=torch.long)
    mask = torch.ones(1, K)
    mask[0, 0] = 0.0
    # Upstream on exactly n boxes, for the slot check below.
    real = torch.tensor([[[0.3, 0.3, 0.2, 0.2]], [[0.7, 0.6, 0.1, 0.3]], [[0.5, 0.5, 0.4, 0.4]]])
    graphs = [args.only] if args.only else ["image_encoder", "text_encoder", "decoder"]

    with torch.no_grad():
        # Every graph's example inputs and torch's answers, eagerly, before
        # anything is traced.
        feats = ImageEncoder(model).eval()(image)
        levels = len(feats) // 2
        names = [f"fpn_{i}" for i in range(levels)] + [f"pos_{i}" for i in range(levels)]
        text = Text(model).eval()(tokens)
        dec_in = (*feats, *text, boxes, labels, mask)
        exact = {}
        for k in (0, 1, 3):
            nb = real[:k]
            plain = Decoder(model, levels).eval()(
                *feats, *text, nb, torch.ones(k, 1, dtype=torch.long), torch.zeros(1, k)
            )
            exact[k] = [o.float().numpy() for o in plain]
        want = {
            "image_encoder": (feats, {"image": image}),
            "text_encoder": (text, {"tokens": tokens}),
            "decoder": (Decoder(model, levels).eval()(*dec_in), None),
        }
        # Tracing copies the weights it records: drop what the graph does not
        # run, so SAM 3 (3.4 GB of float32) fits the 10 GB container.
        if graphs == ["image_encoder"]:
            model.backbone.language_backbone = None
        elif graphs == ["text_encoder"]:
            model.backbone.vision_backbone = None
        elif graphs == ["decoder"]:
            model.backbone.vision_backbone = None
            model.backbone.language_backbone = None
        gc.collect()
        for g in [] if args.check_existing else graphs:
            path = args.out / f"{prefix}_{g}.onnx"
            if g == "image_encoder":
                torch.onnx.export(ImageEncoder(model).eval(), (image,), path, input_names=["image"],
                                  output_names=names, opset_version=17, dynamo=False)
            elif g == "text_encoder":
                torch.onnx.export(Text(model).eval(), (tokens,), path, input_names=["tokens"],
                                  output_names=["language_features", "language_padding", "language_embeds"],
                                  opset_version=17, dynamo=False)
            else:
                torch.onnx.export(
                    Decoder(model, levels).eval(), dec_in, path,
                    input_names=names + ["language_features", "language_padding", "language_embeds",
                                         "exemplar_boxes", "exemplar_labels", "exemplar_mask"],
                    output_names=["pred_logits", "pred_boxes", "pred_masks", "presence_logit"],
                    opset_version=17,
                    dynamo=False,
                )
    del model
    gc.collect()

    # The comparison runs in a fresh process (os.execv): torch's memory goes
    # back to the system before an ORT session opens. In one process SAM 3's
    # image encoder check ran past a 10 GB container (Pass 93).
    dec_feed = {n: t.numpy() for n, t in zip(names, feats)}
    dec_feed.update({"language_features": text[0].numpy(), "language_padding": text[1].numpy(),
                     "language_embeds": text[2].numpy(), "exemplar_boxes": boxes.numpy(),
                     "exemplar_labels": labels.numpy(), "exemplar_mask": mask.numpy()})
    saved = {
        "graphs": graphs, "out": str(args.out), "prefix": prefix, "K": K, "dec_feed": dec_feed,
        "real": real.numpy(), "exact": exact,
        "want": {g: ([a.float().numpy() for a in answers], {k: v.numpy() for k, v in feed.items()} if feed else None)
                 for g, (answers, feed) in want.items() if g in graphs},
    }
    del feats, text, want
    gc.collect()
    state = args.out / f".{prefix}_check.pkl"
    with open(state, "wb") as f:
        pickle.dump(saved, f)
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, "-u", __file__, "--compare-saved", str(state)])


def compare(state: Path) -> int:
    """Each graph against torch on the same inputs. The decoder declares only
    the inputs its trace used (an FPN level it never reads is dropped), so
    it is fed by the names it declares, and those are printed: they are
    what the roster's ref must name."""
    with open(state, "rb") as f:
        saved = pickle.load(f)
    state.unlink()
    out, prefix, K, dec_feed, real = Path(saved["out"]), saved["prefix"], saved["K"], saved["dec_feed"], saved["real"]
    ok = True
    for g in saved["graphs"]:
        path = out / f"{prefix}_{g}.onnx"
        check_onnx(path)
        sess = session(path)
        declared = [i.name for i in sess.get_inputs()]
        outs = [o.name for o in sess.get_outputs()]
        print(f"{path.name}: {path.stat().st_size:,} bytes, sha256 {sha256(path)}")
        print(f"  inputs {declared}")
        answers, feed = saved["want"][g]
        feed = feed if feed else {k: dec_feed[k] for k in declared}
        got = sess.run(None, feed)
        for name, a, b in zip(outs, answers, got):
            d = float(np.abs(a - b).max())
            scale = max(1.0, float(np.abs(a).max()))
            good = d <= 1e-3 * scale
            ok &= good
            print(f"  {name} {list(b.shape)}: torch vs ORT max {d:.2e} (of {scale:.3g})  {'ok' if good else 'FAIL'}")
        if g == "decoder":
            # K slots with n real and the rest masked against upstream on n.
            for k, want_k in saved["exact"].items():
                slot_boxes = np.concatenate([real[:k], np.full((K - k, 1, 4), 0.5, np.float32)])
                slot_boxes[k:, 0, 2:] = 0.1
                slot_mask = np.ones((1, K), np.float32)
                slot_mask[0, :k] = 0.0
                feed_k = dict(feed, exemplar_boxes=slot_boxes, exemplar_mask=slot_mask)
                got_k = sess.run(None, feed_k)
                for name, a, b in zip(outs, want_k, got_k):
                    d = float(np.abs(a - b).max())
                    scale = max(1.0, float(np.abs(a).max()))
                    good = d <= 1e-3 * scale
                    ok &= good
                    print(f"  {k} real of {K} slots, {name}: against upstream on {k} boxes max {d:.2e}  "
                          f"{'ok' if good else 'FAIL'}")
        del sess
        gc.collect()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare-saved"]:
        raise SystemExit(compare(Path(sys.argv[2])))
    raise SystemExit(main())
