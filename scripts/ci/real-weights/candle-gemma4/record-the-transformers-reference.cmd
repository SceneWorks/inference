rem The reference script has an environment of its own, which holds several GB of wheels.
set "UV_CACHE_DIR=%RUNNER_TEMP%\gemma4-uv"
set "HF_HUB_OFFLINE=1"
"%REVIEWED_PYTHON%" -I scripts\release\gemma4_acceptance.py reference --output "%GEMMA4_OUT%" || exit /b 1
