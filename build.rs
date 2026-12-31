//! Links libjxl, whose C API `src/jxl_sys.rs` declares, and gives the
//! engine's own executables a way to find pixl_libraw.
//!
//! With `vendored-jxl` libjxl is built from source (jpegxl-src, libjxl 0.11.2)
//! and linked statically, which is what every shipped binary does. Otherwise
//! the system library is found through pkg-config. The declarations were
//! generated from libjxl 0.11.2's headers, and 0.11 is the oldest release
//! they describe (`gain_map.h` arrived in 0.11).
//!
//! pixl_libraw (LibRaw and PIXL's shim, declared by `src/libraw_sys.rs`) is
//! the `libraw-src` crate's: a shared library it copies into the profile's
//! output directory. The engine's examples (in `examples/`) and tests (in
//! `build/<crate>/<hash>/out/`) find it there through an rpath relative to
//! themselves. The Node addon sets its own (`bindings/node/build.rs`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    libraw_rpath();

    #[cfg(feature = "vendored-jxl")]
    jpegxl_src::build();

    #[cfg(not(feature = "vendored-jxl"))]
    for library in ["libjxl", "libjxl_threads"] {
        if let Err(error) = pkg_config::Config::new()
            .atleast_version("0.11")
            .probe(library)
        {
            panic!(
                "pkg-config cannot find {library} 0.11 or later ({error}). Install libjxl \
                 (`brew install jpeg-xl`, `dnf install libjxl-devel`) or build with \
                 `--features vendored-jxl`."
            );
        }
    }
}

/// Where the engine's own executables look for pixl_libraw: beside
/// themselves, one directory up (examples) and four up (tests, where Cargo
/// 1.101 builds them). Windows has no rpath; there
/// `cargo test` and `cargo run` put the library's directory on PATH. A
/// static build (the fuzzers') needs none.
fn libraw_rpath() {
    if std::env::var_os("CARGO_FEATURE_STATIC_LIBRAW").is_some() {
        return;
    }
    let origin = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => "@loader_path",
        Ok("linux") => "$ORIGIN",
        _ => return,
    };
    for up in ["", "/..", "/../../../.."] {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{origin}{up}");
    }
}
