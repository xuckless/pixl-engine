//! The node kinds, one file each. A kind is a payload struct deriving
//! `Debug, Clone, PartialEq, Serialize, Deserialize` with `impl Op`, and one
//! line in `node_kinds!` (`src/graph/mod.rs`).

pub mod anim;
pub mod audio;
pub mod boxes;
pub mod comp;
pub mod composite;
pub mod constant;
pub mod crop;
pub mod deep;
pub mod document;
pub mod effects;
pub mod gpu_frame_read;
pub mod grade_ops;
pub mod math;
pub mod memory_frame;
pub mod mix;
pub mod motion;
pub mod multi;
pub mod pipeline;
pub mod pixel_source;
pub mod place;
pub mod planes;
pub mod print;
pub mod retime;
pub mod scene;
pub mod shapes;
pub mod sim;
pub mod solid;
pub mod sprites;
pub mod still;
pub mod subgraph;
pub mod subgraph_input;
pub mod text;
pub mod time;
pub mod transform3;
