use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=SHELLED_RUNTIME_DYLIB");
    println!("cargo:rerun-if-env-changed=SHELLED_ELLEKIT_DYLIB");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let runtime = env::var("SHELLED_RUNTIME_DYLIB")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../build/ios/ShelledRuntime.dylib"));
    let ellekit = env::var("SHELLED_ELLEKIT_DYLIB")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../build/cache/ellekit/libellekit.dylib"));

    let mut code = String::new();
    for (name, path) in [("RUNTIME_DYLIB", runtime), ("ELLEKIT_DYLIB", ellekit)] {
        println!("cargo:rerun-if-changed={}", path.display());
        if path.is_file() {
            let abs = fs::canonicalize(&path).unwrap_or(path);
            code.push_str(&format!(
                "pub const {name}: Option<&[u8]> = Some(include_bytes!({:?}));\n",
                abs.to_string_lossy()
            ));
        } else {
            code.push_str(&format!(
                "pub const {name}: Option<&[u8]> = None;\n"
            ));
        }
    }
    fs::write(out_dir.join("embedded_assets.rs"), code).unwrap();
}
