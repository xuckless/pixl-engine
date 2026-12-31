# Wiring a host: the MCP server, the context, the adapter

Up: [index](index.md). Related: [tools](tools.md), [document](document.md), [human-path](human-path.md), [ai](../ai/index.md), [node](../node/index.md).
Full docs: bindings/agent/README.md ("The context", "The engine"). Example tests: bindings/agent/integration/engine.js (a complete `ctx` and adapter on the real binding), bindings/agent/__test__/fake.js, agent-fake.js.

The tools need three things from you: a transport (an MCP server, or your chat harness as one more MCP client), a per-call `ctx` in which every value is yours, and an `engineAdapter` per open photo. The package then builds every engine request, finder run and answer. Don't let a tool, the model or the adapter choose a setting: a missing one is a `TypeError` naming it.

## The MCP server

Use: `toolList`, `run`, `forModel` (bindings/agent/index.d.ts).

With the MCP TypeScript SDK's low-level server:

```js
server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [...agent.toolList('photo').map((t) => ({ name: t.name, title: t.title, description: t.description, inputSchema: t.input_schema })), ...hostTools],
}))
server.setRequestHandler(CallToolRequestSchema, async ({ params }, extra) => {
  if (isHostTool(params.name)) return runHostTool(params.name, params.arguments)
  const session = sessions.current(extra)
  if (!session) return refusal('NoPhoto', 'open a photo first (open_photo)')
  const ctx = session.context({ signal: extra.signal })
  const answer = await agent.run(params.name, params.arguments ?? {}, ctx)
  if (answer.ok && answer.document) session.push(answer.document, answer.files)
  const { text, images } = agent.forModel(answer, ctx)
  return { content: [{ type: 'text', text }, ...images.map((i) => ({ type: 'image', data: i.data, mimeType: i.mimeType }))], isError: !answer.ok }
})
```

Traps:
- Serve it over stdio or Streamable HTTP on `127.0.0.1` with a per-launch bearer token, never on a public interface; both doors require sign-in.
- Host tools are yours: at least `list_photos`, `open_photo`, `undo`, `redo`, in the same description style. Keep each description short (the 18 cost about 3,300 tokens).
- On Claude Opus, never force a tool choice (`tool_choice` `'tool'` or `'any'` errors every request): use `'auto'` and say "answer only by calling the tool". A model without vision still works from the numbers.

## The context

Use: `ToolContext`, `notesFor` (bindings/agent/index.d.ts).

Build `ctx` per call from the open photo's session. Every key is required unless marked optional in `ToolContext`; a tool picks none of them.

```js
const ctx = {
  pixl, engine,                                   // engine: this photo's engineAdapter
  models: { has: (id) => given.includes(id), entry: (id) => models.manifest().find((m) => m.id === id),
            ref: (id, values) => models.ref(id, { ...host, ...values }) }, // values: an enhance level's conditioning and tiling
  photo: { source: { Path: file }, input: 'Jpeg', info: (await pixl.probe({ source: { Path: file } })).report },
  document, workdir, consent: { full_resolution: userAllowed },
  settings: {
    host: { threads: 8, limits: null, placement: 'Cpu' },
    preview: { longest: 1024, resampler: 'Lanczos3', pixel, encode: { Jpeg: { quality: 85, subsampling: 'Half', optimize: false, gain_map: null } },
               metadata: { exif: false, icc: true, xmp: false, iptc: false }, dither: 'None' },
    crop: { pixel, encode: { Png: { compression: 'Fast', filter: 'NoFilter' } }, metadata: { exif: false, icc: true, xmp: false, iptc: false },
            dither: 'None' },
    framing: { orientation: 'Normal', rotate_resampler: 'Bilinear', outside: 'Crop' },
    retouch: { space: lookSpace, remove_context: 1 },
    analyze: measure,                            // the engine's Measure: at 'Working', domain 'Linear'
    lens: null, scopes: { waveform: null, vectorscope: null, chromaticity: null }, raw_noise: 'MeasuredGreenFloor',
    export: { formats: { JPEG: { Jpeg: { quality: 90, subsampling: 'Half', optimize: false, gain_map: null } } },
              resampler: 'Lanczos3', pixel, metadata: { exif: true, icc: true, xmp: true, iptc: true }, dither: 'None' },
  },
  scope: { scene: 'beach', camera: 'X100V' }, notes, sessions, gpu, cache, signal,   // optional
}
```

Traps:
- `settings.preview.encode` must be `Png`, `Jpeg` or `WebP` (what a vision model reads). Field values (`pixel`, `encode`, `analyze`): [convert](../convert/index.md), [analysis](../analysis/index.md).
- Strip metadata from what is sent (`exif`, `xmp`, `iptc` false, `icc` true): no GPS or serial leaves in a preview.
- `ctx.models.has(id)` is "the host gave this model": the tools refuse `MissingModel` on false and never substitute.
- `notes` and `scope` are the user's stored feedback; `notesFor(notes, scope)` returns the words for this scene and camera, most specific first. You store them.

## The engine adapter

Use: `engineAdapter`, `EngineAdapter`, `Mask` `photoEmbedding` (bindings/agent/index.d.ts); `model` (bindings/node/lib.d.ts).

One adapter per photo wraps the binding for the finders, `measure_mask`, overlays and straighten. Every option is required: `frame` (a whole `ConvertRequest` whose picture every finder reads: oriented and through its lens, no look), `run` (`{ placement, gpu, cache }`), `preview` (a whole `ConvertRequest`, sink `'Bytes'`, 512–768 px, `grade: null`), `planes`, `refs`, `sessions`, `embeddings`, `prompt`, `concept`, `measure`, `overlay`, `upright` (`{ mode: 'Level', focal }`, or null), `workdir`.

```js
const frame = { ...wholeRequest, source: { Path: file }, input: 'Jpeg', grade: null, retouch: null }
const run = { placement: 'Cpu', gpu: null, cache: (await pixl.cache({ budget_bytes: 1 << 30 })).objects.cache }
const load = async (model) => (await pixl.model({ model })).objects.model
const sam = models.ref('sam2-1-hiera-tiny', host)
const encoder = await load(sam.encoder.model) // close it once the embedding exists
const engine = agent.engineAdapter(pixl, {
  frame, run, preview: previewRequest, workdir,
  planes: { upsample: { Resample: { kernel: 'Bilinear' } }, png: { compression: 'Fast', filter: 'NoFilter' }, bounds_at: 0.5, plane_longest: 768 },
  refs: { u2netp: models.ref('u2netp', host), 'sam2-1-hiera-tiny': sam },
  sessions: { u2netp: [await load(models.ref('u2netp', host).model)],
              'sam2-1-hiera-tiny': [await load(sam.decoder.model)] },          // the decoder's, not the encoder's
  embeddings: { 'sam2-1-hiera-tiny': await agent.photoEmbedding(pixl, frame, { encoder: sam.encoder, guide: false }, { ...run, sessions: [encoder] }) },
  prompt: { candidates: 'HighestPredictedIou', activation: 'Sigmoid' }, concept: { max_instances: 4, activation: 'Sigmoid' },
  measure: { boundary_tolerance: 2, edge_percentile: 90, edge_tolerance: 3, threads: 8 },
  overlay: { color: { r: 1, g: 0, b: 1 }, opacity: 0.5 },
  upright: { mode: 'Level', focal: 1 },
})
```

Traps:
- `refs` and `sessions` are keyed by roster id. A prompt or concept segmenter's `sessions` entry is its decoder's (and SAM 3's text encoder's); the image encoder's session goes to your own `photoEmbedding`, whose result goes in `embeddings` ([prompt](../ai/prompt.md)).
- A finder whose model you did not give fails its attempt and the ladder goes on; nothing falls back silently. Close the models, embeddings and cache when the photo closes ([objects you close](../node/objects.md)).
- `plane_longest` is at most the frame's longer side (the engine refuses more), or null. Planes are written to `workdir` and read back as `{ Png: path }`.

## Sessions and undo

A session is one photo open for an agent: its document, the document's history and a workdir (`fs.mkdtemp`). Each answer with a `document` is one undo step: push it with its `files`. `undo` pops, `redo` re-applies; a new edit after an undo drops the redo branch.

Traps:
- One session per photo at a time: refuse or queue a second agent, or the two race the stack.
- On close, delete only workdir files no kept document points at; dropping a plane breaks its mask.

## Consent, confirmations and what leaves the device

Only the language model is in the cloud; it sees what `forModel` gives it (summaries, data, previews at `settings.preview.longest`). A preview of a crop is no denser than the uncropped photo's without it. Full-resolution crops leave only with `ctx.consent.full_resolution` (one clear opt-in; without it `view_crop` is `NoConsent`, field `consent.full_resolution`, and the model works from previews).

Traps:
- No tool writes a file the user sees: an `export_proposal`, a delete or an overwrite is confirmed by the user in the app, never by the model.
- A project in an encrypted folder never reaches a session: leave it out of `list_photos` (absent, not "locked") and end a session whose photo moves there. The engine does not know the folder exists.
- Credits, metering and vendor choice are the host's. The measured suite (72 tasks): Sonnet 5.5 $0.048 a task, Opus 5.5 $0.107, Opus ahead on masked local edits and detail.
