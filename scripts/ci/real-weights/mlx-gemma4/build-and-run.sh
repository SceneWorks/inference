# Rust 1.96 strips macOS proc-macro dylibs wrongly (rust-lang/rust#157750).
export CARGO_PROFILE_RELEASE_STRIP=none
export CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_STRIP=none
cargo build --locked --release -p mlx-llm --example run_conversations
python3.12 -I scripts/release/gemma4_acceptance.py run-mlx --output "$GEMMA4_OUT" --binary "$CARGO_TARGET_DIR/release/examples/run_conversations" --scratch "$GEMMA4_SCRATCH"
