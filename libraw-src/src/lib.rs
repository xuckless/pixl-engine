//! pixl_libraw: LibRaw 0.22.2, built from its unmodified source (`LibRaw/`),
//! and PIXL's shim over it (`shim/`, MIT), as one shared library that
//! exports the shim's C functions and nothing else.
//!
//! The crate has no Rust API. Its build script builds the library with
//! `CMakeLists.txt` and tells Cargo to link it (dynamically; statically with
//! the `static` feature, the fuzzers' build), and exports where it is
//! (`DEP_LIBRAW_LIBDIR`). The declarations are the engine's
//! `src/libraw_sys.rs`. A dependant must `use libraw_src as _;` somewhere, or
//! rustc never loads the crate and nothing is linked.
//!
//! LibRaw is taken under CDDL-1.0 (`LibRaw/COPYRIGHT`,
//! `LibRaw/LICENSE.CDDL`) and is equally offered under LGPL-2.1. The library
//! ships beside the binary that uses it, and so do its sources and notices:
//! `libraw-NOTICE.txt`, the pinned LibRaw release tarball (`ci/libraw.json`)
//! and the shim's source with `CMakeLists.txt`, from which anyone can rebuild
//! the library and put it in place of the shipped one.
