//! Links libjxl, whose C API `src/jxl_sys.rs` declares, in a build with the
//! `jxl` feature.
//!
//! With `vendored-jxl` libjxl is built from source (jpegxl-src, libjxl 0.11.2)
//! and linked statically, which is what every shipped binary does. Otherwise
//! the system library is found through pkg-config. The declarations were
//! generated from libjxl 0.11.2's headers, and 0.11 is the oldest release
//! they describe (`gain_map.h` arrived in 0.11).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(feature = "vendored-jxl")]
    jpegxl_src::build();

    #[cfg(all(feature = "jxl", not(feature = "vendored-jxl")))]
    for library in ["libjxl", "libjxl_threads"] {
        if let Err(error) = pkg_config::Config::new()
            .atleast_version("0.11")
            .probe(library)
        {
            panic!(
                "pkg-config cannot find {library} 0.11 or later ({error}). Install libjxl \
                 (`brew install jpeg-xl`, `dnf install libjxl-devel`), build with \
                 `--features vendored-jxl`, or leave the `jxl` feature out."
            );
        }
    }
}
