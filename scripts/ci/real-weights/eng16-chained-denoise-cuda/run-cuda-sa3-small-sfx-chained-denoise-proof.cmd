call "%VCVARS%" || exit /b 1
if not exist "%SW7049_PROOF_OUT_DIR%" mkdir "%SW7049_PROOF_OUT_DIR%"
set "LOG=%SW7049_PROOF_OUT_DIR%\sw7049-cuda-sa3-small-sfx.log"
cargo test --locked -p candle-audio-stable-audio-3 --features cuda --release --test chained_denoise_proof -- sw7049_cuda_sa3_small_sfx_chained_denoise_proof --ignored --exact --nocapture --test-threads=1 > "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
type "%LOG%"
if not "%RC%"=="0" exit /b %RC%
findstr /C:"test result: ok. 1 passed" "%LOG%" >nul || exit /b 1
if not exist "%SW7049_PROOF_OUT_DIR%\sw7049-cuda-sa3-small-sfx-proof.json" exit /b 1
