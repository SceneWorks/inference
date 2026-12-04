rem The reference script has an environment of its own, which holds several GB of wheels.
set "UV_CACHE_DIR=%RUNNER_TEMP%\qwen4-uv"
set "HF_HUB_OFFLINE=1"
"%REVIEWED_PYTHON%" -I scripts\release\qwen4_acceptance.py reference --output "%QWEN4_OUT%" || exit /b 1
