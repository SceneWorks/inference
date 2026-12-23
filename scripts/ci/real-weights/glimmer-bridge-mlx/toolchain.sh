RUSTUP_BIN="${CARGO_HOME:-$HOME/.cargo}/bin" # dev-host: allow-path Rustup's default proxy location
for tool in cargo rustc rustup; do test -x "$RUSTUP_BIN/$tool"; done
printf '%s\n' "$RUSTUP_BIN" >> "$GITHUB_PATH"
export PATH="$RUSTUP_BIN:$PATH"
cd bridge-devworks
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal
rustc -vV
cargo -V
