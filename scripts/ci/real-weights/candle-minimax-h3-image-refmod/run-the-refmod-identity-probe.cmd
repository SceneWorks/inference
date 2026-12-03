rem SW-7366 - candle/CUDA: H3-Image renders from every RefMod kind -
rem h3_image_refmod_real::h3_image_renders_from_every_refmod_kind_cuda. Eighteen 1024x1024 bf16 renders
rem and five RefMod extractions in one process, from images the run renders or draws itself. The
rem identity score is reported, never gated. Materializes under CANDLE_GEN_MODELS_ROOT - a verified row
rem is a no-op - the image DiT, VAE and tokenizer, MiniMax-H3's text encoder shards 1-12, vision tower
rem and the minimax-h3 slice whose vae the RefMod extractor encodes with, one community H3-Image LoRA,
rem and facebook/dinov2-base, the frozen encoder behind the score. The card is the one with the most
rem free memory, in PCI bus order; a busy card is never refused. The gate is built with the registered
rem cuda,model-inference-proof features, run with MODEL_INFERENCE_CASE_FQN set and checked by
rem verify_model_inference_log.py. The LoRA render always streams, and its text encoder reads its token
rem table on the host, so the registered device set is candle-cpu and candle-cuda.
rem
rem No command here sits inside a parenthesized block and no echoed text carries a parenthesis.
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "H3I_OUT=%RUNNER_TEMP%\minimax-h3-image-refmod"
set "MINIMAX_H3_IMAGE_ACCEPTANCE_OUT=%H3I_OUT%"
set "MINIMAX_H3_SNAPSHOT=%CANDLE_GEN_MODELS_ROOT%\models--MiniMaxAI--MiniMax-H3\snapshots\939557dc319dd91227e30195a763f272ba7f8765"
set "MINIMAX_H3_IMAGE_SNAPSHOT=%CANDLE_GEN_MODELS_ROOT%\models--MiniMaxAI--MiniMax-H3-Image\snapshots\492fd8c4eca666f1085f57e30738c1e0d86b3439"
set "MINIMAX_H3_IMAGE_LORA_TANAAMI_SNAPSHOT=%CANDLE_GEN_MODELS_ROOT%\models--syntaxdiffusion--tanaami-style-h3-image-lora\snapshots\3804b381526a3e537c7961942ba4861a831b2d39"
set "IRIS_REPA_TEACHER_DIR=%CANDLE_GEN_MODELS_ROOT%\models--facebook--dinov2-base\snapshots\f9e44c814b77203eaa57a6bdbbd535f21ede1415"
set "MINIMAX_H3_IMAGE_COMMUNITY_LORAS=tanaami=%MINIMAX_H3_IMAGE_LORA_TANAAMI_SNAPSHOT%\tanaami_h3_image_lora_2000.safetensors"
if not exist "%H3I_OUT%" mkdir "%H3I_OUT%"
"%REVIEWED_PYTHON%" -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "%RUNNER_TEMP%\huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-windows-x64-py312.txt || exit /b 1
set "HF_HUB_DISABLE_XET=1"
set "PYTHONPATH=%RUNNER_TEMP%\huggingface-hub"
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3-image --snapshot "%MINIMAX_H3_IMAGE_SNAPSHOT%" || exit /b 1
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3-image-dit --snapshot "%MINIMAX_H3_IMAGE_SNAPSHOT%" || exit /b 1
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3-text-encoder --snapshot "%MINIMAX_H3_SNAPSHOT%" || exit /b 1
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3-vision-tower --snapshot "%MINIMAX_H3_SNAPSHOT%" || exit /b 1
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3 --snapshot "%MINIMAX_H3_SNAPSHOT%" || exit /b 1
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model minimax-h3-image-community-lora-tanaami --snapshot "%MINIMAX_H3_IMAGE_LORA_TANAAMI_SNAPSHOT%" || exit /b 1
"%REVIEWED_PYTHON%" scripts/release/ensure_model_snapshot.py --model dinov2-base-cuda --snapshot "%IRIS_REPA_TEACHER_DIR%" || exit /b 1
set "PYTHONPATH="

set "CUDA_DEVICE_ORDER=PCI_BUS_ID"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv > "%H3I_OUT%\cuda-device-inventory.csv" || goto :no_card
type "%H3I_OUT%\cuda-device-inventory.csv"
set "H3I_CARD="
set "H3I_FREE=0"
for /f "tokens=1,2 delims=, " %%A in ('nvidia-smi --query-gpu^=index^,memory.free --format^=csv^,noheader^,nounits') do call :consider_card %%A %%B
if not defined H3I_CARD goto :no_card
set "CUDA_VISIBLE_DEVICES=%H3I_CARD%"
> "%H3I_OUT%\device-selection.txt" echo CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%H3I_CARD% free_mib=%H3I_FREE%
type "%H3I_OUT%\device-selection.txt"

call "%VCVARS%"
set "H3I_FQN=h3_image_refmod_real::h3_image_renders_from_every_refmod_kind_cuda"
set "log=%H3I_OUT%\h3_image_renders_from_every_refmod_kind_cuda.log"
set "MODEL_INFERENCE_CASE_FQN=%H3I_FQN%"
cargo test --locked -p candle-gen-minimax-h3 --features cuda,model-inference-proof --release --test integration %H3I_FQN% -- --ignored --exact --nocapture > "%log%" 2>&1
set "H3I_STATUS=%ERRORLEVEL%"
set "MODEL_INFERENCE_CASE_FQN="
type "%log%"
if not "%H3I_STATUS%"=="0" goto :failed
"%REVIEWED_PYTHON%" -I scripts/ci/verify_model_inference_log.py --package candle-gen-minimax-h3 --backend candle-cuda --fqn %H3I_FQN% --log "%log%" || goto :failed
exit /b 0

:failed
echo ::error::the RefMod identity probe failed or lacks its registered proof evidence - exit %H3I_STATUS%
exit /b 1

:no_card
echo ::error::no CUDA card found
exit /b 1

rem %1 card index, %2 its free MiB: keep the card with the most free memory
:consider_card
if %~2 GTR %H3I_FREE% set "H3I_CARD=%~1"
if %~2 GTR %H3I_FREE% set "H3I_FREE=%~2"
exit /b 0
