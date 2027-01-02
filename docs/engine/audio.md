# Audio: the runtime and FLAC (F2)

Written, not compiled or run (2026-12-23).

Two ways to make sound from one graph:

- **Offline blocks.** `render` with `RenderSpan::Interval` answers the block
  `[at, at + duration)` from the stateless audio nodes
  ([graph.md](graph.md), "Audio interval").
- **The runtime** (`audio/`, crate `pixl-audio`; `pixl_engine::pixl_audio`).
  `graph::audio::compile` turns the same nodes, uids and curves into a
  `Program`, and a `Runtime` plays it on the audio thread with its state kept.
  `Runtime::bounce` is the same program off that thread, for an export.

The crate knows no engine type and depends on `serde` and `md5` only. Devices,
MIDI ports and plug-in formats (VST3, CLAP, AU) are the host's.

## The runtime

- **Compiling allocates; playing does not.** `process`, `swap`, `seek`,
  `play`, `stop`, `set_loop` and `retired` allocate nothing, free nothing and
  take no lock. Everything held (delay lines, clips at the program's rate) is
  counted against `Config::max_samples` before it is made.
- **A slice is 32 frames** (`SLICE`), shorter at a loop's end or an automation
  point. The host asks for blocks of any length. Blocks cut at multiples of
  32 frames make the same samples, bit for bit.
- **A loop** in the graph needs a `Feedback` unit, which gives back what it was
  fed `Config::block` frames ago. A loop without one is refused.
- **Latency** (a limiter's look-ahead, a plug-in's own) is compensated: every
  shorter path is held back to meet the longest, and automation and notes move
  with it. `Runtime::latency` is what is left; `bounce` takes it off.
- **Swaps.** Compile the edited graph off the audio thread, hand the
  `Box<Program>` over, call `swap(next, fade, shape)`. Units with the same uid
  and shape keep their state; the old program fades out over `fade` frames by
  the stated `FadeShape` (`Linear`, or `EqualPower`: weights `cos` and `sin`;
  over C `pixl_player_swap` and `pixl_player_swap_equal_power`), both running;
  `retired()` then gives it back to be dropped elsewhere. A second swap before
  that is refused as `Busy`, with the program returned. How a program crosses
  threads is the host's choice of queue.
- **Automation** is a node's `ParamCurve`s: constants and step and linear keys
  exactly, a Bezier or `EqualPower` segment as 32 straight pieces. `Expr` and `Driven` are
  refused: bake them to keys. Paths are the unit's (`/Filter/cutoff_hz`);
  structure (a delay's time, a voice count) does not move.
- **A sample that is no number** (the host's input, a plug-in's, an overflow)
  is made silence where it appears, before the next unit reads it, and counted
  in `Processed::replaced`; the audio thread cannot refuse, and no unit keeps
  it. For the same reason a `NoteOn` whose velocity is not above 0 and at most
  1, and a `Bend` that is no number, are not played.

## Units (`NodeKind::AudioUnit`)

| Unit | What it is |
|---|---|
| `Synth` | oscillators (sine, triangle, saw, square, noise; the saw and square band-limited by PolyBLEP), a state-variable filter, two envelopes, an LFO, 1–128 voices |
| `Sampler` | zones by key and velocity, one-shot, gated or looped |
| `Clips` | pieces of recorded audio on the timeline: speed (a constant or a ramp), pitch following or kept, fades (`fade_shape`: `Linear` or `EqualPower`, `sin(u·π/2)`) |
| `Input` | the host's live input from a channel on |
| `Mix`, `Gain`, `Pan` | sums, a gain, equal-power pan |
| `Eq`, `Filter` | cookbook sections; a resonant state-variable filter |
| `Compressor`, `Limiter`, `Gate` | with a side chain (compressor); a look-ahead ceiling nothing passes; hysteresis and hold |
| `Delay`, `Reverb`, `Chorus`, `Distortion` | seconds or beats; eight lines through a Hadamard matrix; 1–8 voices; soft, hard and folding shapes |
| `Feedback` | the loop's delay |
| `Plugin` | the host's `AudioPlugin`, made by id as the program is compiled |

Notes come live (`Event`s with a frame offset, 14-bit bend already in
semitones) and from the unit's own `NoteInput`: patterns, as a piano roll or
a step grid, placed in beats on the `TempoMap`.

`compile` also takes the graph's `AudioSource`, `AudioMix` (at the program's
rate and channels), `AudioGain` (its gain a `Constant`, keyed or not),
`AudioEq`, `AudioDuck` and an `AudioResample` to the program's rate.
Everything else on the way to the output is refused by `nodes[<uid>].kind`, as
are `AudioUnit`s in a plain `render`: a block made alone would not be the
block of the whole.

**A duck does not sound the same live and offline.** The runtime's is its
compressor: it keys on the loudest channel's magnitude over the 10 ms *before*
a sample and smooths the reduction in dB. `render`'s keys on the mean of the
channels over 10 ms *around* it and smooths the gain factor. A voice on one of
two channels reads 6 dB louder live; an antiphase sidechain is silent offline
only.

An `AudioEq` shelf's slope is the cookbook's `S`
(`1/Q² = (A + 1/A)(1/S − 1) + 2`): 1 is the steepest with no overshoot, and a
slope with no shelf at its gain is refused by `s`.

A block sized by a stated rate, channel count or duration (`AudioSource`,
`AudioResample`, `AudioMix`) holds at most `MAX_BLOCK_SAMPLES` (2³⁰, frames ×
channels); past it the request is refused by `rate`, `channels` or
`span.duration` before anything is allocated.

## Resampling, stretching, pitch

- `resample`: a windowed sinc (Kaiser β 10, 32 zero crossings a side, the
  cutoff lowered when reading faster). `AudioSource`, `AudioMix` and
  `AudioResample` use it; linear interpolation is gone. An `AudioMix` or
  `AudioResample` block holds its first and last frame past its ends, so
  blocks resampled apart do not join exactly.
- `stretch`: WSOLA (Verhelst and Hejda 1991). `stretch::stretch`,
  `stretch::pitch_shift`, and `ClipPitch::Kept` on a clip or an `AudioSource`
  window. Good for voices and single instruments from half to twice the speed.
  An `AudioSource` block under `Kept` is made from the clip's start, so a late
  block of a long clip costs more; the runtime stretches once, at compile.
  Cancel is read every 20 ms of stretched sound, and between a program's clips.

## FLAC (D21; RFC 9639)

`graph::audio::{read_flac, write_flac}` to and from an `AudioValue`;
`pixl_audio::flac` beneath.

- **Reading:** 4 to 32 bits, 1 to 8 channels, any predictor, fixed or variable
  blocks. Each block's CRC-8 and CRC-16 are checked, and the MD5 when the whole
  file is read. A range seeks by the seek table or by bisection. Samples past
  the caller's `max_samples` are refused before they are decoded. A file
  that states no length is read to its end. A seek that meets 16 blocks with a
  sound header and a bad body stops bisecting and reads in turn.
- **Writing:** 8, 12, 16, 20, 24 or 32 bits; the caller states the depth, the
  dither (none, or triangular with a seed), and whether a sample past full
  scale is refused or clipped and counted. +1.0 is one step past full scale.
  Blocks, predictor order, seek points, vendor and tags are stated.
- 32-bit integers read into `f32` keep 24 significant bits.
- Fuzz target: `fuzz/fuzz_targets/flac.rs`.

## Tests

`audio/tests/runtime.rs` (patches), `units.rs` (each unit's values),
`alloc.rs` (the audio thread allocates nothing), `flac.rs`, and `tests/audio.rs`
(the nodes' values, and the graph on the runtime). The crate is a
workspace member by its path, so `cargo test --workspace` or `-p pixl-audio`
runs its own.
