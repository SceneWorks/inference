rem SW-6062 - RefMod extraction on the real vae/ of the minimax-h3 slice - no DiT, no text encoder:
rem the identity preset twice for determinism, and an ordered still + clip + animated image with
rem per-source masks in pooled and refined mode. Each test is name-selected with --exact, built with
rem the registered cuda,model-inference-proof features, run with MODEL_INFERENCE_CASE_FQN set and
rem checked by verify_model_inference_log.py. Artifacts and summaries go to minimax-h3-refmod.
set "MINIMAX_H3_REFMOD_OUT=%RUNNER_TEMP%\minimax-h3-refmod"
if not exist "%MINIMAX_H3_REFMOD_OUT%" mkdir "%MINIMAX_H3_REFMOD_OUT%"
call "%VCVARS%"
call :run_one real_weight_refmod_identity_extraction_is_deterministic_and_portable || exit /b 1
call :run_one real_weight_refmod_mixed_media_pooled_and_refined_extraction || exit /b 1
exit /b 0

:run_one
set "fqn=refmod_real::%~1"
set "log=%MINIMAX_H3_REFMOD_OUT%\%~1.log"
set "MODEL_INFERENCE_CASE_FQN=%fqn%"
cargo test --locked -p candle-gen-minimax-h3 --features cuda,model-inference-proof --release --test integration %fqn% -- --ignored --exact --nocapture > "%log%" 2>&1
set "status=%ERRORLEVEL%"
set "MODEL_INFERENCE_CASE_FQN="
type "%log%"
if not "%status%"=="0" (echo ::error::%fqn% failed - exit %status% & exit /b 1)
findstr /C:"test result: ok. 1 passed" "%log%" >nul || (echo ::error::%fqn% did not run exactly one passing test - a rename would make this step vacuously green & exit /b 1)
"%REVIEWED_PYTHON%" -I scripts/ci/verify_model_inference_log.py --package candle-gen-minimax-h3 --configuration admitted_resident_cuda --fqn %fqn% --log "%log%" || (echo ::error::%fqn% lacks its registered proof evidence - a rename would make this step vacuously green & exit /b 1)
exit /b 0
