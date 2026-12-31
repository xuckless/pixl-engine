# Plug-in nodes

Particles, cloth, fluids and deep pictures are built in
([scene.md](scene.md)); a plug-in is for what the engine does not have.

`NodeKind::Plugin(PluginNode { id, params })` builds its op from
`Resources::plugins[id]`: `PluginOp::build(&params) -> Arc<dyn Op>`. The
host implements `Op` (`src/graph/mod.rs`) for what it wants; PIXL schedules,
caches and checks it like any node. There is no separate effect trait.

- **Parameters** are the JSON `params`, resolved at the render's time, so a
  `ParamCurve` with a `/params/...` path animates them.
- **Ports** are what `Op::ports` returns (Image, Plane, Geometry, Transform,
  Scalar, Audio, Measurement, Scene, Deep, Encoded).
- **A simulation of the host's own** is stateful in time. The graph
  is pure, so the host keeps the state in a caller-owned cache keyed by the
  simulation's inputs, and the op's `times()` reaches back to the start:
  `times(at, port)` returns the frame times `0, Δ, 2Δ … at` for a driver
  port (a force field, an emitter Transform), and `eval` steps the
  simulation across them. The same `at` therefore always makes the same
  picture, whichever order frames are asked in; a host cache of the
  last-simulated step makes sequential playback O(1) per frame without
  changing a sample. State the step `Δ` and seed in `params`.
- **Reach and exactness.** Return `Reach::Whole` for a spatially global
  op, or a grown rectangle; return `exact() = false` when the op measures
  what it sees. A plug-in that reads time itself returns
  `time_varying() = true`.
- **Colour.** Images in and out are linear PixlRGB with straight alpha in its
  own plane; an `Image` value must cover exactly the rectangle asked
  (`EvalCx::rect`).
- **Threads and cancel.** The engine's helpers are private: split the work
  over at most `cx.threads.workers()` threads of your own, keep the result the
  same at any count, and ask `cx.cancel.check(&cx.field)?` between steps.
- **Refusals** are `PixlError::invalid_public(field, detail)` naming a `params`
  leaf; a missing plug-in id is refused by `nodes[<uid>].kind.Plugin.id`.

A whole effect, with a reach and an animated parameter:
[`examples/port_effect.rs`](../../examples/port_effect.rs).
