rem SW-6062 - the Candle/CUDA half of the RefMod terminal real-weight cases - tests/refmod_real.rs:
rem both extractions and the seeded renders. Materializes the minimax-h3 slice - a verified row is a
rem no-op - and renders on a STAGED tier: MINIMAX_H3_REFMOD_DIT and MINIMAX_H3_REFMOD_TE are the operator's
rem hardlink- or copy-staged q8 directories - CANDLE_MINIMAX_H3_Q8_DIT_DIR and _TE_DIR, the dirs the
rem vramGbByTier probe uses - because candle cannot memmap the HF cache's reparse-point blobs, and
rem validate_h3_vram_staging.py refuses any reparse point before Cargo creates a CUDA context. The
rem card is bound by UUID - CANDLE_MINIMAX_H3_REFMOD_CUDA_UUID, set by the operator so a card in use
rem for training is never taken - and recorded. The integration binary is built once with the
rem registered cuda,model-inference-proof features; each test then runs through
rem the refmod_real_cuda_run script, the shared CUDA resource guard: the UUID lock and headroom
rem admission of the model_proof_resources module - queueing on the card's free memory, never refusing for
rem another process on it - and the owned-Job supervisor with live device and host caps. Each test is
rem name-selected with --exact, run-count asserted, run with
rem MODEL_INFERENCE_CASE_FQN set and checked by verify_model_inference_log.py against the
rem configuration the run's own DEVICE lines show: admitted_streamed_cuda when the text encoder's
rem token gather ran on candle-cpu, admitted_resident_cuda otherwise. Outputs go to minimax-h3-refmod.
rem
rem No command here sits inside a parenthesized block and no echoed text carries a parenthesis.
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "MINIMAX_H3_REFMOD_OUT=%RUNNER_TEMP%\minimax-h3-refmod"
if not exist "%MINIMAX_H3_REFMOD_OUT%" mkdir "%MINIMAX_H3_REFMOD_OUT%"
if "%MINIMAX_H3_REFMOD_DIT%"=="" goto :no_tier
if "%MINIMAX_H3_REFMOD_TE%"=="" goto :no_tier
if "%RM_CUDA_UUID%"=="" goto :no_uuid
"%REVIEWED_PYTHON%" -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "%RUNNER_TEMP%\huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-windows-x64-py312.txt || exit /b 1
set "PYTHONPATH=%RUNNER_TEMP%\huggingface-hub"
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3 --snapshot "%MINIMAX_H3_SNAPSHOT%" || exit /b 1
set "PYTHONPATH="
"%REVIEWED_PYTHON%" scripts/ci/validate_h3_vram_staging.py --root "%MINIMAX_H3_SNAPSHOT%" --tier %MINIMAX_H3_REFMOD_TIER% --dit "%MINIMAX_H3_REFMOD_DIT%" --te "%MINIMAX_H3_REFMOD_TE%" || exit /b 1
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
"%REVIEWED_PYTHON%" -I scripts\ci\decode_bench_select_cuda_card.py "%RM_CUDA_UUID%" "%MINIMAX_H3_REFMOD_OUT%" || exit /b 1
set "CUDA_VISIBLE_DEVICES=%RM_CUDA_UUID%"
> "%MINIMAX_H3_REFMOD_OUT%\runner.txt" echo runner=%RUNNER_NAME% tier=%MINIMAX_H3_REFMOD_TIER% cuda_uuid=%RM_CUDA_UUID%

call "%VCVARS%"
set "RM_ARTIFACTS=%MINIMAX_H3_REFMOD_OUT%\integration-build.jsonl"
cargo test --locked -p candle-gen-minimax-h3 --features cuda,model-inference-proof --release --test integration --no-run --message-format=json-render-diagnostics > "%RM_ARTIFACTS%" || exit /b 1
set "RM_FAILED="
call :run_gate real_weight_refmod_identity_extraction_is_deterministic_and_portable
call :run_gate real_weight_refmod_mixed_media_pooled_and_refined_extraction
call :run_gate real_weight_refmod_conditions_seeded_renders
findstr /B /C:"SW6062_REFMOD" "%MINIMAX_H3_REFMOD_OUT%\*.log" > "%MINIMAX_H3_REFMOD_OUT%\summary.txt"
type "%MINIMAX_H3_REFMOD_OUT%\summary.txt"
if defined RM_FAILED goto :failed
exit /b 0

:failed
echo ::error::failed RefMod gates:%RM_FAILED%
exit /b 1

:no_tier
echo ::error::set CANDLE_MINIMAX_H3_Q8_DIT_DIR and CANDLE_MINIMAX_H3_Q8_TE_DIR to the hardlink- or copy-staged q8 tier directories
exit /b 1

:no_uuid
echo ::error::set CANDLE_MINIMAX_H3_REFMOD_CUDA_UUID to the UUID of the card this campaign may use - never the card in use for training
exit /b 1

rem %1 the refmod_real test
:run_gate
set "RM_FQN=refmod_real::%~1"
set "log=%MINIMAX_H3_REFMOD_OUT%\%~1.log"
"%REVIEWED_PYTHON%" -I scripts\ci\refmod_real_cuda_run.py --artifacts "%RM_ARTIFACTS%" --selected "%MINIMAX_H3_REFMOD_OUT%\cuda-selected-device.json" --tier %MINIMAX_H3_REFMOD_TIER% --fqn %RM_FQN% --log "%log%" --output "%MINIMAX_H3_REFMOD_OUT%"
set "RM_STATUS=%ERRORLEVEL%"
type "%log%"
if not "%RM_STATUS%"=="0" goto :fail_gate
findstr /C:"test result: ok. 1 passed" "%log%" >nul || goto :fail_gate
set "RM_PROOF=admitted_resident_cuda"
findstr /C:"MODEL_INFERENCE_DEVICE %RM_FQN% candle-cpu" "%log%" >nul && set "RM_PROOF=admitted_streamed_cuda"
>> "%MINIMAX_H3_REFMOD_OUT%\runner.txt" echo %~1 proof configuration: %RM_PROOF%
"%REVIEWED_PYTHON%" -I scripts/ci/verify_model_inference_log.py --package candle-gen-minimax-h3 --configuration %RM_PROOF% --fqn %RM_FQN% --log "%log%" || goto :fail_gate
exit /b 0

:fail_gate
echo ::error::%~1 failed, did not run exactly one passing test, or lacks its registered proof evidence - exit %RM_STATUS%
set "RM_FAILED=%RM_FAILED% %~1"
exit /b 0
