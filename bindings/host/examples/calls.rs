//! Prints the calls behind `pixl_call` as `bindings/c/pixl.calls.json` holds
//! them: `cargo run -p pixl-host --example calls`.

use serde_json::{Value, json};

fn main() -> Result<(), serde_json::Error> {
    let calls: Vec<Value> = pixl_host::CALLS
        .iter()
        .map(|c| json!({ "name": c.name, "takes": c.takes.concat(), "makes": c.makes }))
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({ "calls": calls }))?
    );
    Ok(())
}
