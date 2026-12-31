# The agent path: `@xuckless/pixl-agent`

Up: [SKILL.md](../../SKILL.md). Related: [ai](../ai/index.md), [grade](../grade/index.md), [convert](../convert/index.md), [node](../node/index.md).
Full docs: bindings/agent/README.md (the API), docs/agent/refusals.md. Example tests: bindings/agent/__test__/tools.test.js, golden.test.js, manifest.test.js, route.test.js, ladder.test.js; bindings/agent/integration/engine.js (the real binding, by hand).

The package is PIXL's two doors over one engine: 18 tools a language model edits a photo with, and 8 more for a whole project (any graph: a page, a comp, a timeline, a scene, a sound) (plain handlers, no transport, no state) over an edit document that is the engine's own JSON: request fields and graph nodes edited by UID, and the no-brain finders behind Auto and click-to-select. It ships the tool list, input schemas, descriptions, refusals, the controls' catalogue and the mask checks. Don't write your own tool schemas, slider-to-op mapping, mask finder or answer format for a model: register `toolList('photo')` and route calls to `run()`.

- [document.md](document.md): the edit document (`newDocument`, `checkDocument`, `compile`, `renderPhoto`), the agent's layers and their edits, the controls' catalogue.
- [tools.md](tools.md): the 18 tools, `run`, the answer shape, refusals, `forModel`.
- [wiring.md](wiring.md): the MCP server, the context `ctx`, `engineAdapter`, sessions and undo, consent and what leaves the device.
- [human-path.md](human-path.md): `auto`, `select`, the router, the checks and the ladder, the stated bars.

## Install and what it is not

Use: `TOOLS`, `toolList`, `run`, `newDocument`, `auto`, `engineAdapter` (bindings/agent/index.d.ts).

`@xuckless/pixl-agent` takes `@xuckless/pixl-engine` and `@xuckless/pixl-models` at the same version as peers (one version for all three; [versions](../node/index.md)). Node 20 or later.

```sh
npm i @xuckless/pixl-engine @xuckless/pixl-models @xuckless/pixl-agent
```

```js
const agent = require('@xuckless/pixl-agent')
agent.toolList('photo').map((t) => t.name) // 'describe_photo', 'preview', …, 'export_proposal'
```

| The package ships | The host builds |
|---|---|
| the tools (`toolList`, `run`), no transport, no state | the MCP server or chat harness around them |
| the edit document (`newDocument`, `checkDocument`, `compile`) | the session: one document per photo, its undo stack, the workdir |
| the controls' catalogue with the engine's hints | sign-in, credits, consent, confirmations, what the user sees |
| `forModel`: what of an answer may reach the model | the language model and its vendor choice |
| the finders and checks (shared with Auto) | library tools (`list_photos`, `open_photo`), `undo`, `redo` |

Traps:
- Nothing is applied and nothing is kept between calls: no tool writes the source or an output file; an export is a proposal the user confirms. Storage, batching and progress are yours.
- 0.22.0 renamed `@xuckless/pixl-auto` and removed the brain (`LocalServerBrain`, `CloudBrain`, `toolSchemas`, `planSchema`, `requestPatch`, `buildProposal` and the rest): don't look for them; the model is a cloud model calling these tools over MCP.
- Language models choose and check; PIXL's local models draw the pixels. No tool takes pixels from the language model.
