use std::{env, path::Path, process::Command};

fn command(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn main() {
    for computed in ["RUSTC", "CARGO_ENCODED_RUSTFLAGS"] {
        println!("cargo:rerun-if-env-changed={computed}");
    }
    if let Some(git) = command("git", &["rev-parse", "--git-dir"]) {
        let dir = Path::new(&git);
        let head = dir.join("HEAD");
        println!("cargo:rerun-if-changed={}", head.display());
        if let Ok(contents) = std::fs::read_to_string(&head)
            && let Some(reference) = contents.trim().strip_prefix("ref: ")
        {
            println!("cargo:rerun-if-changed={}", dir.join(reference).display());
        }
        // Refresh revision provenance on both loose refs and packed-ref updates.
        let packed = dir.join("packed-refs");
        if packed.exists() {
            println!("cargo:rerun-if-changed={}", packed.display());
        }
    }
    for path in [
        "Cargo.toml",
        "Cargo.lock",
        "src",
        "rust-toolchain.toml",
        "build.rs",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    let revision = command("git", &["describe", "--always", "--dirty", "--abbrev=40"])
        .unwrap_or_else(|| "unknown".into());
    let compiler = command(
        &env::var("RUSTC").unwrap_or_else(|_| "rustc".into()),
        &["--version"],
    )
    .unwrap_or_else(|| "rustc".into());
    let flags = env::var("CARGO_ENCODED_RUSTFLAGS")
        .unwrap_or_default()
        .replace('\x1f', " ");
    println!("cargo:rustc-env=CPUINFER_BUILD_REVISION={revision}");
    println!("cargo:rustc-env=CPUINFER_BUILD_COMPILER={compiler}");
    println!(
        "cargo:rustc-env=CPUINFER_BUILD_PROFILE={}",
        env::var("PROFILE").unwrap()
    );
    println!("cargo:rustc-env=CPUINFER_BUILD_FLAGS={flags}");
}
