call "%VCVARS%"
cargo build --locked --release -p candle-llm --features cuda --example run_conversations || exit /b 1
"%REVIEWED_PYTHON%" -I scripts\release\qwen4_acceptance.py run --output "%QWEN4_OUT%" --binary "%CARGO_TARGET_DIR%\release\examples\run_conversations.exe" || exit /b 1
