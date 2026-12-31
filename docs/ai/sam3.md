# SAM 3: concept segmentation

The engine side is `src/ai/concept.rs` and `src/ai/clip_bpe.rs`. SAM 3 and
EfficientSAM3 EV-M have run through it against upstream on the same pixels;
the figures are each roster entry's `measured`
(`bindings/models/roster.json`). This page says what exists, what an export
looks like, and how to run the model test.

## What it does

SAM 3 (facebookresearch/sam3 at `2345a4ad109ac29c569da749c91d84f10dc08c40`,
released 2025-11-19) finds **every instance of a noun phrase** in a picture
("red car", "yellow school bus"), each with a mask, a box and a score. It can
also take exemplar boxes, positive or negative ("more like this one, not like
that one"). SAM 2.1 (box and clicks, one object) stays as it is.

## The engine

| step | call | what runs |
|---|---|---|
| once per frame | `prompt_embedding` (existing) with SAM 3's image encoder | the frame stretched to 1008², `0..=1`, mean and std 0.5 (`Sam3Processor`) |
| per prompt | `segment_concept(ConceptSegmentRequest)` (new) | CLIP BPE tokens (Rust), the text encoder, the decoder |

Per prompt the engine:

1. Cleans the text as SAM 3's `lower` does (HTML unescaped twice, whitespace
   collapsed, lower case; `ftfy`'s mojibake repair is not reproduced) and
   tokenizes it with CLIP's byte-level BPE: `[49406] + bpe + [49407]`,
   zero-padded to 32. Held to upstream's own tokenizer on twelve prompts
   (`tests/models/sam3_tokens.json`, `clip_bpe::tests`). A prompt longer
   than the context is refused by `prompt.text`, where upstream cuts it
   (the twelfth case).
2. Runs the text encoder on `[1, context_length]` tokens (int64 or int32,
   as the graph declares; an attention mask too if the export takes one).
   A declared shape that is not `[1, context_length]` (EfficientSAM3's
   text encoder is fixed at 16) is refused by `text_encoder.context_length`,
   naming both shapes.
3. Runs the decoder on the embedding's tensors, the text encoder's outputs
   (fed by name, in their own element; a float goes to the width the decoder
   declares, and any other element that differs is refused by
   `decoder.model`) and the exemplar boxes: cx, cy, w, h in fractions of the
   1008 grid, sequence-first `[N, 1, 4]` as upstream's geometry encoder takes
   them (or batch-first, stated), labels as the graph declares. With no
   exemplars it feeds zero boxes, as upstream's dummy prompt does.
4. Scores each query `sigmoid(logit) × sigmoid(presence)` (upstream's
   `_forward_grounding`), keeps those at or above the caller's `min_score`
   (upstream: 0.5), best first, at most `max_instances`, and brings each mask
   to the frame like SAM 2.1's planes (activation, cut, resample or guided
   upsample, 16-bit PNG). Boxes come back in fractions of the frame.

Nothing is defaulted: threshold, cap, activation and every tensor name are
the caller's. A decoder input PIXL would not feed is refused by name before
it runs, as is a missing one.

## The export

`tests/models/export/export_sam3.py` splits SAM 3's image model into three graphs:

| graph | inputs | outputs |
|---|---|---|
| `sam3_image_encoder.onnx` | `image` [1,3,1008,1008] | `fpn_0..fpn_{n-1}`, `pos_0..pos_{n-1}` (SAM 3's detector FPN and positional encodings) |
| `sam3_text_encoder.onnx` | `tokens` int64 [1,32] | `language_features` [32,1,256], `language_padding` [1,32] (1.0 = padding), `language_embeds` [32,1,1024] |
| `sam3_decoder.onnx` | the encoder's and text encoder's outputs, `exemplar_boxes` [N,1,4], `exemplar_labels` int64 [N,1] | `pred_logits` [1,Q,1], `pred_boxes` [1,Q,4], `pred_masks` [1,Q,h,w], `presence_logit` [1,1] |

The ref in `bindings/models/roster.json` (`on_demand`, id `sam3`; `pending` until Pass 95a) names these
and deserialises into the engine's types. Community exports exist
(greenjava/sam3-onnx on Hugging Face: a 644² FP16 vision encoder, a text
encoder on `[nc,32]` tokens and a decoder with `text_features [32,nc,256]`,
`text_mask`, `text_ids`); their names and sizes differ, which is why the
request names everything. Those exports were not downloaded here (Hugging
Face is blocked from the cloud session).

## Running the model test

The weights are on-demand downloads, so `tests/segment_concept.rs` is
`#[ignore]` and run by hand; CI covers the engine's side on a client runtime
(`tests/model_runtime.rs`).

```sh
PIXL_FETCH_SAM3=1 PIXL_FETCH_EFFICIENTSAM3=1 sh tests/models/fetch.sh
cargo test --profile ci --features enhance --test segment_concept -- --ignored --nocapture
```

The export is `tests/models/export/export_sam3.py`, verified against torch;
`export/fp16_storage.py` makes the float16-storage encoders.

## Hosting (2026-10-08)

**Hosted (2026-10-08):** PIXL's exports are on Hugging Face, public, with the SAM License and a model card: [`xuckless/pixl-sam3-onnx`](https://huggingface.co/xuckless/pixl-sam3-onnx) at `cca34977` (the float16-storage image and text encoders, 909 + 707 MB, and the decoder, 130 MB) and [`xuckless/pixl-efficientsam3-onnx`](https://huggingface.co/xuckless/pixl-efficientsam3-onnx) at `7e9f0f68` (the three EV-M graphs, 385 MB, with the code's Apache-2.0 beside the SAM License). The roster pins each file's resolve URL at those commits as its `url` and `hosted`.

- **The roster's files are the float16-storage encoders**
  (`sam3_image_encoder_fp16.onnx`, `sam3_text_encoder_fp16.onnx`, made by
  `export/fp16_storage.py` from the table's float32 graphs, with the same
  inputs and outputs) and `sam3_decoder.onnx`. ONNX Runtime computes in
  float32, so a session's memory is the float32 size: load the image
  encoder, make the embeddings, drop it, then load the text encoder (the two
  together peaked at 9.1 GB in a 10 GB container).
- **SAM 3 is the phrase model; EfficientSAM3 EV-M is the lighter
  alternative** (2026-10-08, after 12 real photos).
- `tests/models/fetch.sh` fetches them only when asked
  (`PIXL_FETCH_SAM3=1`, `PIXL_FETCH_EFFICIENTSAM3=1`); CI never does, and
  `tests/segment_concept.rs` stays `#[ignore]`, run by hand.

## Licence

The SAM License (Meta, last updated 2025-11-19), `bindings/models/licences/sam3.txt`:
use, reproduction, distribution and modification are allowed, commercial use
included. Redistribution carries a copy of the licence and Meta's
attribution, and trade controls (sanctions) apply. PIXL's use falls under its terms (2026-10-03). The tokenizer's merges are OpenAI CLIP's
(MIT), distributed in SAM 3's repository.
