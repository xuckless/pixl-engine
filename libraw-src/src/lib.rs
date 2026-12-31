//! pixl_libraw: LibRaw 0.22.2, built from its unmodified source (`LibRaw/`),
//! and PIXL's shim over it (`shim/`, MIT), as a static archive inside whatever
//! links PIXL.
//!
//! The crate has no Rust API. Its build script builds the archive with
//! `CMakeLists.txt`; the declarations are the engine's `src/libraw_sys.rs`. A
//! dependant must `use libraw_src as _;` somewhere, or rustc never loads the
//! crate and nothing is linked.
//!
//! LibRaw is taken under CDDL-1.0 (`LibRaw/COPYRIGHT`, `LibRaw/LICENSE.CDDL`),
//! which allows that when its source comes with the binary: every package PIXL
//! ships holds this directory whole.
