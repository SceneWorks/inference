call "%VCVARS%" || exit /b 1
if not exist "%SW7049_PROOF_OUT_DIR%" mkdir "%SW7049_PROOF_OUT_DIR%"
set "LOG=%SW7049_PROOF_OUT_DIR%\sw7049-cuda-z-image-turbo.log"
cargo test --locked -p candle-gen-z-image --features cuda --release --test integration -- chained_denoise_proof::sw7049_cuda_z_image_turbo_chained_denoise_proof --ignored --exact --nocapture --test-threads=1 > "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
type "%LOG%"
if not "%RC%"=="0" exit /b %RC%
findstr /C:"test result: ok. 1 passed" "%LOG%" >nul || exit /b 1
if not exist "%SW7049_PROOF_OUT_DIR%\sw7049-cuda-z-image-turbo-proof.json" exit /b 1
