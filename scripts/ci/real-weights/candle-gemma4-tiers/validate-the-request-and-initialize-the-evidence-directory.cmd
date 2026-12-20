set "GEMMA4_OUT=%RUNNER_TEMP%\gemma4-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
if exist "%GEMMA4_OUT%" (echo ::error::%GEMMA4_OUT% already exists & exit /b 1)
mkdir "%GEMMA4_OUT%" || exit /b 1
echo GEMMA4_OUT=%GEMMA4_OUT%>>"%GITHUB_ENV%"
echo GEMMA4_SCRATCH=D:\sceneworks-terminal\weights\gemma4-tier-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%>>"%GITHUB_ENV%"& REM dev-host: allow-path Windows host path until SW-F409 moves it to D:\dev-host
"%REVIEWED_PYTHON%" -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "%RUNNER_TEMP%\huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-windows-x64-py312.txt || exit /b 1
set "PYTHONPATH=%RUNNER_TEMP%\huggingface-hub"
echo PYTHONPATH=%PYTHONPATH%>>"%GITHUB_ENV%"
"%REVIEWED_PYTHON%" scripts\release\gemma4_tiers.py plan --output "%GEMMA4_OUT%" || exit /b 1
