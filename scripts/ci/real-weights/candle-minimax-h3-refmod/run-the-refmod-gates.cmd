rem SW-6062 - the Candle/CUDA half of the RefMod terminal real-weight cases - tests/refmod_real.rs:
rem both extractions and the seeded renders. Materializes the minimax-h3 slice, the minimax-h3-dit
rem and the minimax-h3-text-encoder rows - a verified row is a no-op - into MINIMAX_H3_SNAPSHOT,
rem selects the card with the MOST free memory in PCI bus order and records it, then runs each test
rem name-selected with --exact, built with the registered cuda,model-inference-proof features, with
rem MODEL_INFERENCE_CASE_FQN set and checked by verify_model_inference_log.py. Every gate runs and
rem reports; the step fails at the end if any did. Outputs go to minimax-h3-refmod.
rem
rem No command here sits inside a parenthesized block and no echoed text carries a parenthesis.
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "MINIMAX_H3_REFMOD_OUT=%RUNNER_TEMP%\minimax-h3-refmod"
if not exist "%MINIMAX_H3_REFMOD_OUT%" mkdir "%MINIMAX_H3_REFMOD_OUT%"
"%REVIEWED_PYTHON%" -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "%RUNNER_TEMP%\huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-windows-x64-py312.txt || exit /b 1
set "PYTHONPATH=%RUNNER_TEMP%\huggingface-hub"
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3 --snapshot "%MINIMAX_H3_SNAPSHOT%" || exit /b 1
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3-dit --snapshot "%MINIMAX_H3_SNAPSHOT%" || exit /b 1
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3-text-encoder --snapshot "%MINIMAX_H3_SNAPSHOT%" || exit /b 1
set "PYTHONPATH="

set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv > "%MINIMAX_H3_REFMOD_OUT%\cuda-device-inventory.csv" || goto :no_card
type "%MINIMAX_H3_REFMOD_OUT%\cuda-device-inventory.csv"
set "RM_CARD="
set "RM_FREE=0"
for /f "tokens=1,2 delims=, " %%A in ('nvidia-smi --query-gpu^=index^,memory.free --format^=csv^,noheader^,nounits') do call :consider_card %%A %%B
if not defined RM_CARD goto :no_card
set "CUDA_VISIBLE_DEVICES=%RM_CARD%"
> "%MINIMAX_H3_REFMOD_OUT%\device-selection.txt" echo CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%RM_CARD% free_mib=%RM_FREE%
type "%MINIMAX_H3_REFMOD_OUT%\device-selection.txt"

call "%VCVARS%"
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

:no_card
echo ::error::no CUDA card found
exit /b 1

rem %1 card index, %2 its free MiB: keep the card with the most free memory
:consider_card
if %~2 GTR %RM_FREE% set "RM_CARD=%~1"
if %~2 GTR %RM_FREE% set "RM_FREE=%~2"
exit /b 0

rem %1 the refmod_real test
:run_gate
set "RM_FQN=refmod_real::%~1"
set "log=%MINIMAX_H3_REFMOD_OUT%\%~1.log"
set "MODEL_INFERENCE_CASE_FQN=%RM_FQN%"
cargo test --locked -p candle-gen-minimax-h3 --features cuda,model-inference-proof --release --test integration %RM_FQN% -- --ignored --exact --nocapture > "%log%" 2>&1
set "RM_STATUS=%ERRORLEVEL%"
set "MODEL_INFERENCE_CASE_FQN="
type "%log%"
if not "%RM_STATUS%"=="0" goto :fail_gate
set "RM_PROOF=admitted_resident_cuda"
findstr /C:"admitted BoundedTransformerResidency" "%log%" >nul && set "RM_PROOF=admitted_streamed_cuda"
"%REVIEWED_PYTHON%" -I scripts/ci/verify_model_inference_log.py --package candle-gen-minimax-h3 --configuration %RM_PROOF% --fqn %RM_FQN% --log "%log%" || goto :fail_gate
exit /b 0

:fail_gate
echo ::error::%~1 failed or lacks its registered proof evidence - exit %RM_STATUS%; a rename would make this step vacuously green
set "RM_FAILED=%RM_FAILED% %~1"
exit /b 0
