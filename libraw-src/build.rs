//! Builds pixl_libraw — LibRaw (`LibRaw/`, unmodified) and PIXL's shim over
//! it (`shim/`) — with `CMakeLists.txt`, the same recipe that ships beside
//! every binary for anyone to rebuild the library with.
//!
//! - By default it is a **shared library**, linked dynamically:
//!   `libpixl_libraw.so`, `libpixl_libraw.dylib` (install name
//!   `@rpath/libpixl_libraw.dylib`) or `pixl_libraw.dll` with its import
//!   library. It exports the shim's `pixl_raw_*` functions and nothing else.
//!   The library is also copied into the profile's output directory
//!   (`target/[<triple>/]<profile>/`), where the engine's tests and examples
//!   (rpath `$ORIGIN/..`, `@loader_path/..`) and the Node binding's postbuild
//!   step find it.
//! - With the `static` feature it is a static archive linked into the binary,
//!   as before Pass 10: only the fuzzers (`fuzz/`) build that way, so
//!   AddressSanitizer and libFuzzer's coverage see LibRaw inside one binary.
//!
//! What a dependant needs is exported as `DEP_LIBRAW_LIBDIR` (where the
//! library is). A dependant must `use libraw_src as _;` somewhere, or rustc
//! never loads the crate and nothing is linked.
//!
//! The target is read from `CARGO_CFG_TARGET_*`, never `cfg!`: a build script
//! runs on the host.

use std::path::{Path, PathBuf};

/// LibRaw's own Makefile.dist list: `src/**/*.cpp` but the `*_ph.cpp`
/// placeholders. CMakeLists.txt checks the same count; checking it here
/// first gives the clearer error when the vendored tree is wrong.
fn count_sources(dir: &Path) -> usize {
    let mut n = 0;
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
    {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            n += count_sources(&path);
        } else if path.extension().is_some_and(|x| x == "cpp")
            && !path
                .file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.ends_with("_ph"))
        {
            n += 1;
        }
    }
    n
}

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    for path in ["build.rs", "CMakeLists.txt", "shim", "LibRaw"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let found = count_sources(&manifest.join("LibRaw/src"));
    assert_eq!(
        found, 79,
        "LibRaw 0.22.2 compiles 79 files; the vendored tree has {found} (re-run ci/libraw-vendor.mjs)"
    );

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let shared = std::env::var_os("CARGO_FEATURE_STATIC").is_none();
    let mut config = cmake::Config::new(&manifest);
    config
        .define("BUILD_SHARED_LIBS", if shared { "ON" } else { "OFF" })
        .define("LIBRAW_DIR", manifest.join("LibRaw"));
    // LibRaw's own compiler and flags, beside whatever the other C and C++
    // builds take (Pass 92a): CI's fuzz job instruments LibRaw and the shim
    // alone (clang, AddressSanitizer, libFuzzer's coverage), because global
    // CXXFLAGS reach libheif's and libjxl's CMake too. Unset, nothing changes.
    for var in ["PIXL_LIBRAW_CXX", "PIXL_LIBRAW_CXXFLAGS"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if let Some(cxx) = std::env::var_os("PIXL_LIBRAW_CXX").filter(|v| !v.is_empty()) {
        config.define("CMAKE_CXX_COMPILER", cxx);
    }
    if let Ok(flags) = std::env::var("PIXL_LIBRAW_CXXFLAGS") {
        for flag in flags.split_whitespace() {
            config.cxxflag(flag);
        }
    }
    if !shared {
        // CMake's compiler check links a test program, which under the
        // fuzzers' `-fsanitize=address -fsanitize=fuzzer-no-link` needs a
        // sanitizer runtime the final link (rustc's) supplies instead. A
        // static archive is never linked here, so check by archiving.
        config.define("CMAKE_TRY_COMPILE_TARGET_TYPE", "STATIC_LIBRARY");
    }
    let dst = config.build();
    let lib = dst.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());

    if !shared {
        println!("cargo:rustc-link-lib=static=pixl_libraw");
        // A static archive brings no C++ runtime of its own.
        match target_os.as_str() {
            "linux" => println!("cargo:rustc-link-lib=stdc++"),
            "macos" | "ios" => println!("cargo:rustc-link-lib=c++"),
            _ => {}
        }
        if target_os == "windows" {
            println!("cargo:rustc-link-lib=ws2_32");
        }
        println!("cargo:libdir={}", lib.display());
        return;
    }

    println!("cargo:rustc-link-lib=dylib=pixl_libraw");
    let (dir, name) = match target_os.as_str() {
        // The DLL is installed to bin/, its import library to lib/; cargo
        // puts native search paths inside the target directory on PATH for
        // `cargo test` and `cargo run`, so bin/ goes on the list too.
        "windows" => (dst.join("bin"), "pixl_libraw.dll"),
        "macos" | "ios" => (lib.clone(), "libpixl_libraw.dylib"),
        _ => (lib.clone(), "libpixl_libraw.so"),
    };
    if dir != lib {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    let built = dir.join(name);
    assert!(built.exists(), "CMake built no {}", built.display());

    // OUT_DIR is target/[<triple>/]<profile>/build/libraw-src/<hash>/out
    // (libraw-src-<hash>/out before Cargo 1.101).
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let build = out.ancestors().skip(1).find(|d| d.ends_with("build"));
    if let Some(profile_dir) = build.and_then(|d| d.parent()) {
        let to = profile_dir.join(name);
        std::fs::copy(&built, &to)
            .unwrap_or_else(|e| panic!("copying {} to {}: {e}", built.display(), to.display()));
    }
    println!("cargo:libdir={}", dir.display());
}
