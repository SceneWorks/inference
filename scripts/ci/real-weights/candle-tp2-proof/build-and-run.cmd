call "%VCVARS%" || exit /b 1
cargo test --locked --release --no-run -p candle-llm --features cuda,model-inference-proof --test qwen35_tp2_proof || exit /b 1
"%REVIEWED_PYTHON%" -I scripts\release\candle_tp2_proof.py run --output "%CANDLE_TP2_OUT%" || exit /b 1
