set "GEMMA4_OUT=%RUNNER_TEMP%\gemma4-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
if exist "%GEMMA4_OUT%" (echo ::error::%GEMMA4_OUT% already exists & exit /b 1)
mkdir "%GEMMA4_OUT%" || exit /b 1
echo GEMMA4_OUT=%GEMMA4_OUT%>>"%GITHUB_ENV%"
echo GEMMA4_SCRATCH=D:\sceneworks-terminal\weights\gemma4-scratch-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%>>"%GITHUB_ENV%"& REM dev-host: allow-path Windows host path until SW-F409 moves it to D:\dev-host
"%REVIEWED_PYTHON%" -I scripts\release\gemma4_acceptance.py plan --output "%GEMMA4_OUT%" || exit /b 1
