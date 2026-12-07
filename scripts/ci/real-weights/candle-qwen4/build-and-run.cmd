"%REVIEWED_PYTHON%" -I scripts\release\qwen4_acceptance.py verify-reference --output "%QWEN4_OUT%" || exit /b 1
call "%VCVARS%"
cargo build --locked --release -p candle-llm --features cuda --example run_conversations --example prepare_snapshot || exit /b 1
"%REVIEWED_PYTHON%" -I scripts\release\qwen4_acceptance.py run --output "%QWEN4_OUT%" --binary "%CARGO_TARGET_DIR%\release\examples\run_conversations.exe" --preparer "%CARGO_TARGET_DIR%\release\examples\prepare_snapshot.exe" --scratch "%QWEN4_SCRATCH%" || exit /b 1
