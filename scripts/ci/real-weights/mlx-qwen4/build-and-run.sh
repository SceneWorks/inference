# Rust 1.96 strips macOS proc-macro dylibs wrongly (rust-lang/rust#157750).
export CARGO_PROFILE_RELEASE_STRIP=none
export CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_STRIP=none
python3.12 -I scripts/release/qwen4_acceptance.py verify-reference --output "$QWEN4_OUT"
cargo build --locked --release -p mlx-llm --example run_conversations --example prepare_snapshot
python3.12 -I scripts/release/qwen4_acceptance.py run-mlx --output "$QWEN4_OUT" --binary "$CARGO_TARGET_DIR/release/examples/run_conversations" --preparer "$CARGO_TARGET_DIR/release/examples/prepare_snapshot" --scratch "$QWEN4_SCRATCH"
