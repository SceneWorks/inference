call "%VCVARS%"
cargo build --locked --release -p candle-llm --features cuda --example run_conversations || exit /b 1
"%REVIEWED_PYTHON%" -I scripts\release\gemma4_tiers.py verify --output "%GEMMA4_OUT%" --backend candle --binary "%CARGO_TARGET_DIR%\release\examples\run_conversations.exe" || exit /b 1
