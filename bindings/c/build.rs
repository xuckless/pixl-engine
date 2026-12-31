//! The library looks for `libpixl_libraw` beside itself. Windows does so already.

fn main() {
    let origin = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos" | "ios") => "@loader_path",
        Ok("linux" | "android") => "$ORIGIN",
        Ok(_) | Err(_) => return,
    };
    println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,{origin}");
}
