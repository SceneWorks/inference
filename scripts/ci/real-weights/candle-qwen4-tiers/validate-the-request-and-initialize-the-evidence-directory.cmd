set "QWEN4_OUT=%RUNNER_TEMP%\qwen4-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
if exist "%QWEN4_OUT%" (echo ::error::%QWEN4_OUT% already exists & exit /b 1)
mkdir "%QWEN4_OUT%" || exit /b 1
echo QWEN4_OUT=%QWEN4_OUT%>>"%GITHUB_ENV%"
echo QWEN4_SCRATCH=D:\sceneworks-terminal\weights\qwen4-tier-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%>>"%GITHUB_ENV%"& REM dev-host: allow-path Windows host path until SW-F409 moves it to D:\dev-host
"%REVIEWED_PYTHON%" -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "%RUNNER_TEMP%\huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-windows-x64-py312.txt || exit /b 1
set "PYTHONPATH=%RUNNER_TEMP%\huggingface-hub"
echo PYTHONPATH=%PYTHONPATH%>>"%GITHUB_ENV%"
"%REVIEWED_PYTHON%" scripts\release\qwen4_tiers.py plan --output "%QWEN4_OUT%" || exit /b 1
