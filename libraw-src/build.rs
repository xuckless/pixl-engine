//! Builds pixl_libraw, LibRaw (`LibRaw/`, unmodified) and PIXL's shim over it
//! (`shim/`), with `CMakeLists.txt` into a static archive inside the binary.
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
    let mut config = cmake::Config::new(&manifest);
    config
        .define("BUILD_SHARED_LIBS", "OFF")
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
    // The C runtime .cargo/config.toml builds in; read on Windows only.
    config.define("CMAKE_MSVC_RUNTIME_LIBRARY", "MultiThreaded");
    // CMake's compiler check links a test program, which a cross build or a
    // sanitizer's flags break. A static archive is never linked here.
    config.define("CMAKE_TRY_COMPILE_TARGET_TYPE", "STATIC_LIBRARY");
    let dst = config.build();
    let lib = dst.join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());

    println!("cargo:rustc-link-lib=static=pixl_libraw");
    // A static archive brings no C++ runtime of its own.
    let runtime: &[&str] = match target_os.as_str() {
        "linux" => &["stdc++"],
        "macos" | "ios" => &["c++"],
        // The NDK's, inside the library: an app then ships one file.
        "android" => &["c++_static", "c++abi"],
        "windows" => &["ws2_32"],
        other => panic!("libraw-src does not know {other}'s C++ runtime"),
    };
    for lib in runtime {
        println!("cargo:rustc-link-lib={lib}");
    }
}
