//! Writes the engine types' JSON Schema (`pixl_engine::schema`) for
//! `@xuckless/pixl-agent`:
//!
//! ```sh
//! cargo run --example schema --features schema -- bindings/agent/manifest/engine.schema.json
//! ```

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: schema <out.json>");
        std::process::exit(2);
    };
    let text = pixl_engine::schema::engine_schema_text();
    if let Err(e) = std::fs::write(&path, text) {
        eprintln!("{path}: {e}");
        std::process::exit(1);
    }
}
