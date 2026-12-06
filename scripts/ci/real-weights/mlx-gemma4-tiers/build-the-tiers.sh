# Rust 1.96 strips macOS proc-macro dylibs wrongly (rust-lang/rust#157750).
export CARGO_PROFILE_RELEASE_STRIP=none
export CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_STRIP=none
cargo build --locked --release -p mlx-llm --example prepare_snapshot
python3.12 scripts/release/gemma4_tiers.py build --output "$GEMMA4_OUT" --backend mlx --preparer "$CARGO_TARGET_DIR/release/examples/prepare_snapshot" --scratch "$GEMMA4_SCRATCH"
