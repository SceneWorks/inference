set "QWEN4_OUT=%RUNNER_TEMP%\qwen4-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
if exist "%QWEN4_OUT%" (echo ::error::%QWEN4_OUT% already exists & exit /b 1)
mkdir "%QWEN4_OUT%" || exit /b 1
echo QWEN4_OUT=%QWEN4_OUT%>>"%GITHUB_ENV%"
echo QWEN4_SCRATCH=D:\sceneworks-terminal\weights\qwen4-tier-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%>>"%GITHUB_ENV%"& REM dev-host: allow-path Windows host path until SW-F409 moves it to D:\dev-host
"%REVIEWED_PYTHON%" -I scripts\release\qwen4_acceptance.py plan --output "%QWEN4_OUT%" || exit /b 1
