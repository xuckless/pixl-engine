# The tools

Up: [index](index.md). Related: [document](document.md), [wiring](wiring.md), [human-path](human-path.md), [ai](../ai/index.md), [node](../node/index.md).
Full docs: bindings/agent/README.md ("The tools"), docs/agent/refusals.md. Example tests: bindings/agent/__test__/tools.test.js (one test per tool), bindings/agent/integration/engine.js (`families`).

Eighteen tools in five families, each `{ name, title, description, input_schema, run(input, ctx) }`, with descriptions written for a model (at most 600 characters; about 3,300 tokens in all) and JSON Schema inputs MCP accepts. `run` validates the input, runs the tool against your `ctx` and always answers one shape. Don't rewrite the descriptions or schemas, and don't call the engine for the model yourself: the tools build every request.

## Registering and running

Use: `toolList`, `run`, `tool`, `TOOLS`, `Tool` (bindings/agent/index.d.ts).

`toolList('photo')` or `toolList('project')` is what you register (`name`, `title`, `description`, `input_schema`); `run(name, input, ctx)` runs one. `input` may be `null`/`undefined` for a tool without inputs. The `ctx` is yours: [wiring](wiring.md#the-context).

```js
const answer = await agent.run('find', { name: 'sky', by: 'region', region: 'sky' }, ctx)
if (answer.ok && answer.document) session.push(answer.document, answer.files) // one undo step
```

Traps:
- A bad input is an answer, not a throw: `{ ok: false, error: { code: 'InvalidInput', field: 'changes/1/value', valid } }`. An unknown tool is `UnknownTool` with `valid` listing every name.
- A `TypeError` from `run` is your bug (a `ctx` key left out): log it and answer a generic error; never forward its text to the model. Any other throw is a bug too; `run` swallows none.

## The answer and the refusals

Use: `Answer`, `Refused`, `Problem` (bindings/agent/index.d.ts).

`{ ok: true, summary, data, document, changed, preview, files, next, warnings }`: `document` only when the call changed it, `changed` as JSON pointers (`nodes[<uid>]/…` for a layer), `preview` `{ image, mime }` or two (before first), `files` written into the workdir, `next` one to three `{ tool, why }`. A refusal is `{ ok: false, error: { code, field, message, valid }, next }`.

| Code | Means |
|---|---|
| a `PixlError` code ([errors](../node/index.md)) | the engine's refusal, field kept (`grade.layers[2].stages[1].ops[0]`); `valid` is null, the range is in `message` |
| `InvalidInput` | the tool input, by slash path, with the schema's `enum` or `[min, max]` |
| `UnknownTool`, `UnknownMask` | a name not there; `valid` lists the names |
| `MissingModel` | a model you did not give (`model`, `by` or `level`); no tool picks another |
| `MissingProfile`, `NoConsent`, `NotFound`, `OutOfRange`, `Unsupported` | no lens profile; `view_crop` without consent; nothing found or measured; straighten outside 0.5°–3°; a RAW the denoiser cannot take, a combined mask to measure |

Traps:
- Send a refusal to the model as `isError: true` with its field, so it corrects the field; never soften or retry it in the host.
- The edit tools render nothing: what the schema cannot say (a range, a combination) is refused by the engine at the next render (`preview`, `view_crop`, `scopes`, `compare`). Preview after a batch.
- Engine fields are dotted with brackets, tool inputs are slash paths: both reach the model, by design.

## What reaches the model

Use: `forModel` (bindings/agent/index.d.ts).

`forModel(answer, ctx)` gives `{ text, images }`: the answer as JSON without `document`, `files`, `data.request` or `data.edits`, the photo's path as `<photo>` and the workdir as `<workdir>`; the previews as base64 `{ data, mimeType }`. Wiring it into MCP content: [wiring](wiring.md#the-mcp-server).

Traps:
- Never send an answer without it: the document, local paths and an export's request must not leave the device.

## Look

`describe_photo` (start here: size, format, colour, HDR, RAW, the light, the regions the photo holds, the user's notes, what the document holds; no picture), `preview` (the document at `settings.preview.longest`), `view_crop` (`rect` `[x, y, w, h]` fractions, full resolution, only with `ctx.consent.full_resolution`), `scopes` (histograms, percentiles, clipping and `settings.scopes`' grids, as numbers). None changes the document.

## Find and mask

`list_finders` (the ways to find and whether you gave each model), `find`, `combine`, `refine_mask`. `find` stores a named mask with `status` `pass`, `unconfirmed` or `flag` ([human-path](human-path.md#the-checks-and-the-ladder)) and an overlay.

```js
{ name: 'car', by: 'phrase', phrase: 'the red car' }             // also by: 'region' | 'subject' | 'box' | 'point' | 'face_part'
{ name: 'eyes', by: 'face_part', part: 'eyes' }                  // left_eye … oval
{ name: 'person', parts: [{ mask: 'subject', mode: 'add' }, { mask: 'hair', mode: 'subtract' }] } // combine
{ mask: 'sky', feather: 0.01, shift: -0.005, refine: { Guided: { /* the engine's Refine */ } } } // refine_mask
```

Traps:
- `by: 'phrase'` needs SAM 3 or EfficientSAM3's ref; without either it is `MissingModel` and the ladder falls back ([human-path](human-path.md)).
- Combine before refining: a refined or inverted mask cannot be a part. Layers using a mask follow its refinement.

## Edit

`list_controls` (`group` or `search`), `apply_edits` (a batch, all or none), `enhance` (`level` 0, 1, 2 or `'off'`, `strength`), `denoise` (`strength` or `'off'`), `upscale` (`model`: `realesr-general-x4v3`, `realesr-general-wdn-x4v3`, `span-x4-ch48` or `'off'`), `retouch` (`heal`, `clone`, `remove`, `undo_last`), `geometry` (crop, ratio, rotate, straighten, upright, lens).

```js
{ changes: [{ set: 'tone.highlights', value: -0.4 }, { set: 'exposure', value: -0.3, on: 'sky' }], preview: true } // apply_edits
{ changes: [{ put_op: { Fill: { /* the whole GradeOp */ } }, stage: 'look', on: 'car' }, { remove_layer: true, on: 'sky' }] }
{ action: 'heal', shape: { circle: { centre: [0.42, 0.31], radius: 0.01 } }, source_offset: [0.03, 0] } // retouch
{ ratio: [4, 5], straighten: true, lens: 'profile', lens_amount: { distortion: 1, vignetting: 0.5, lateral_ca: 1 } } // geometry
```

Traps:
- `enhance` and `denoise` refuse `strength: 0` (`InvalidInput`, valid `(0, 1]`) although their schemas say `minimum: 0`: use `'off'`.
- A RAW's `denoise` sets PIXL's learned demosaic for its filter (`strength` 1 or `'off'` only); PMRID on the mosaic only when you gave no learned model (said in `warnings`; X-Trans then refused). On a RAW already on the learned demosaic it is `Unsupported`: more is `enhance`.
- Model tools need the roster ids above in `ctx.models` (`pixl-enhance-v1`, `nafnet-sidd-w32`, `pixl-demosaic-v1-*`, `pmrid`, the three upscalers, `migan-512` for `remove`).
- `straighten` outside 0.5°–3° is `OutOfRange`; no measured lines is `NotFound`. `lens: 'profile'` without `settings.lens` is `MissingProfile`.

## Verify

`measure_mask` (`mask`: area, pieces, holes, bounds, the depth edge when you gave a depth model) and `compare` (two previews, before first, and the change in the light; `before` an optional document, else the photo as it came with its framing).

## Export

`export_proposal` (`format` one of `settings.export.formats`' names, `quality` 1–100 where the format has one, `longest`) answers `data: { needs_confirmation: true, format, request }`. `request` is what `renderPhoto` takes. Nothing is written.

Traps:
- Show the format, size and destination and run `agent.renderPhoto(pixl, answer.data.request, run, { file: true, taps: [] })`, then write its `image` yourself, only when the user agrees ([wiring](wiring.md#consent-confirmations-and-what-leaves-the-device)). `forModel` keeps `request` from the model.
