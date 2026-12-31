include!("build/commit.rs");

/// Run git in the crate's directory: its trimmed output when it ran and
/// succeeded, `None` otherwise (no git, or no checkout it can read).
fn git(args: &[&str]) -> Option<String> {
    let dir = std::env::var("CARGO_MANIFEST_DIR").ok()?;
    let out = std::process::Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    napi_build::setup();

    // The commit and the kind of build, built into the addon (E69,
    // `buildInfo()`). Never fails a build: see build/commit.rs.
    println!("cargo:rerun-if-env-changed=PIXL_BUILD_COMMIT");
    println!("cargo:rerun-if-env-changed=PIXL_RELEASE");
    println!("cargo:rerun-if-changed=build/commit.rs");
    let env_commit = std::env::var("PIXL_BUILD_COMMIT").ok();
    let env_release = std::env::var("PIXL_RELEASE").ok();
    let found = resolve_commit(env_commit.as_deref(), env_release.as_deref(), &git);
    if env_commit.as_deref().is_none_or(|c| c.trim().is_empty()) {
        // Run again when HEAD, the branch it names or the index moves.
        for what in ["HEAD", "index", "packed-refs"] {
            if let Some(p) = git(&["rev-parse", "--path-format=absolute", "--git-path", what])
                && std::path::Path::new(&p).exists()
            {
                println!("cargo:rerun-if-changed={p}");
            }
        }
        if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"])
            && let Some(p) = git(&["rev-parse", "--path-format=absolute", "--git-path", &branch])
            && std::path::Path::new(&p).exists()
        {
            println!("cargo:rerun-if-changed={p}");
        }
        // And when a source the addon is built from changes. Once a build
        // script names any path, cargo stops rescanning the package, so an
        // edit left unstaged (which moves neither HEAD nor the index) would
        // otherwise leave `dirty` as it was. A directory is scanned whole.
        // A tracked file outside these (docs, tests) does not rerun it.
        if found.dirty.is_some() {
            let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
            let root = std::path::Path::new(&manifest);
            for what in [
                "src",
                "Cargo.toml",
                "../../src",
                "../../build.rs",
                "../../Cargo.toml",
                "../../Cargo.lock",
                "../../libraw-src",
            ] {
                let p = root.join(what);
                if p.exists() {
                    println!("cargo:rerun-if-changed={}", p.display());
                }
            }
        }
    }
    println!("cargo:rustc-env=PIXL_BUILD_COMMIT={}", found.commit);
    println!(
        "cargo:rustc-env=PIXL_BUILD_DIRTY={}",
        match found.dirty {
            Some(true) => "true",
            Some(false) => "false",
            None => "unknown",
        }
    );
    println!("cargo:rustc-env=PIXL_BUILD_KIND={}", found.kind);

    // The shared libraries the engine needs at runtime (libheif and its
    // codecs) ship beside the .node file inside the platform package, so the
    // addon must look in its own directory first. Windows has no rpath; there
    // the JS loader (lib.js) prepends the package directory to PATH instead.
    //
    // The release profile does not strip this crate (see the workspace
    // Cargo.toml: Xcode 27's `strip` leaves an arm64 dylib dyld will not
    // load), so in release builds the linker drops the symbols itself. On
    // macOS that is two flags: `-x` for the local symbols and `-S` for the
    // STABS debug map ld writes for std's debug info, which would otherwise
    // ship ~25 000 entries and the build machine's paths.
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let release = std::env::var("PROFILE").is_ok_and(|p| p == "release");
    if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
        if release {
            println!("cargo:rustc-link-arg=-Wl,-x");
            println!("cargo:rustc-link-arg=-Wl,-S");
        }
    } else if target_os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        if release {
            println!("cargo:rustc-link-arg=-Wl,--strip-all");
        }
    }
}
