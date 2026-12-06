call "%VCVARS%"
cargo build --locked --release -p candle-llm --example prepare_snapshot || exit /b 1
"%REVIEWED_PYTHON%" scripts\release\gemma4_tiers.py build --output "%GEMMA4_OUT%" --backend candle --preparer "%CARGO_TARGET_DIR%\release\examples\prepare_snapshot.exe" --scratch "%GEMMA4_SCRATCH%" || exit /b 1
