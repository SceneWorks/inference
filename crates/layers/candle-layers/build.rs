//! Bakes the quantized-kernel and FlashAttention-2 architecture ladders into the binary, for the
//! runtime diagnostic and fused-attention dispatch guard in `src/cuda_arch.rs` (sc-19545,
//! sc-26691, SW-6986).
//!
//! Runs on every build of `candle-layers`, including CPU and Metal ones. Every failure path
//! degrades to an empty ladder so this build script never fails a build.

use std::path::PathBuf;

/// `vendor/candle-kernels/build.rs`, relative to `crates/layers/candle-layers`.
fn vendored_build_rs() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../media/candle-gen/vendor/candle-kernels/build.rs")
}

/// `vendor/candle-flash-attn/build.rs` — the FlashAttention-2 fatbin's ladder (sc-26691).
fn vendored_flash_build_rs() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../media/candle-gen/vendor/candle-flash-attn/build.rs")
}

/// `(native SASS rungs, PTX floors)` from the `.arg("-gencode=…")` calls the file actually makes.
fn parse_gencodes(source: &str) -> (Vec<u32>, Vec<u32>) {
    let (mut sass, mut ptx) = (Vec::new(), Vec::new());
    for emitted in source.split(".arg(\"").skip(1) {
        let Some(flag) = emitted.split('"').next() else {
            continue;
        };
        let Some(code) = flag
            .strip_prefix("-gencode=")
            .and_then(|rest| rest.split("code=").nth(1))
        else {
            continue;
        };
        if let Some(cap) = code.strip_prefix("sm_").and_then(|c| c.parse().ok()) {
            sass.push(cap);
        } else if let Some(cap) = code.strip_prefix("compute_").and_then(|c| c.parse().ok()) {
            ptx.push(cap);
        }
    }
    (sass, ptx)
}

fn csv(values: &[u32]) -> String {
    values
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");

    let vendored = vendored_build_rs();
    println!("cargo::rerun-if-changed={}", vendored.display());
    println!("cargo::rerun-if-env-changed=CUDA_COMPUTE_CAP");

    let (sass, ptx) = match std::fs::read_to_string(&vendored) {
        Ok(source) => parse_gencodes(&source),
        Err(_) => (Vec::new(), Vec::new()),
    };

    let baseline = std::env::var("CUDA_COMPUTE_CAP")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok());

    let flash = vendored_flash_build_rs();
    println!("cargo::rerun-if-changed={}", flash.display());
    let (flash_sass, flash_ptx) = match std::fs::read_to_string(&flash) {
        Ok(source) => parse_gencodes(&source),
        Err(_) => (Vec::new(), Vec::new()),
    };
    println!(
        "cargo::rustc-env=CANDLE_GEN_FLASH_FATBIN_SASS={}",
        csv(&flash_sass)
    );
    println!(
        "cargo::rustc-env=CANDLE_GEN_FLASH_FATBIN_PTX={}",
        csv(&flash_ptx)
    );

    println!("cargo::rustc-env=CANDLE_GEN_FATBIN_SASS={}", csv(&sass));
    println!("cargo::rustc-env=CANDLE_GEN_FATBIN_PTX={}", csv(&ptx));
    println!(
        "cargo::rustc-env=CANDLE_GEN_FATBIN_BASELINE={}",
        baseline.map(|c| c.to_string()).unwrap_or_default()
    );
}
