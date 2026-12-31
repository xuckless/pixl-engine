//! Time nodes: frames from a caller's provider, the timeline's track
//! (`Sequence`), blends and integrals over several times of one input,
//! switching by a selector, and the curves that make transitions. A hold
//! is `Retime` with speed 0 and a reverse is a negative speed; neither
//! needs a node of its own.

pub mod frame_blend;
pub mod frame_source_read;
pub mod sequence;
pub mod sequence_edits;
pub mod shutter_integrate;
pub mod switch;
pub mod temporal_denoise;
pub mod time_remap;
pub mod transition;
