call "%VCVARS%"
cargo build --locked --release -p candle-llm --features cuda --example run_conversations || exit /b 1
"%REVIEWED_PYTHON%" -I scripts\release\gemma4_acceptance.py run --output "%GEMMA4_OUT%" --binary "%CARGO_TARGET_DIR%\release\examples\run_conversations.exe" --scratch "%GEMMA4_SCRATCH%" || exit /b 1
