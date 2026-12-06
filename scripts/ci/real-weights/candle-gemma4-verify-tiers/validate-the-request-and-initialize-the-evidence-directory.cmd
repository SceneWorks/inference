set "GEMMA4_OUT=%RUNNER_TEMP%\gemma4-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
if exist "%GEMMA4_OUT%" (echo ::error::%GEMMA4_OUT% already exists & exit /b 1)
mkdir "%GEMMA4_OUT%" || exit /b 1
echo GEMMA4_OUT=%GEMMA4_OUT%>>"%GITHUB_ENV%"
"%REVIEWED_PYTHON%" -I scripts\release\gemma4_tiers.py plan-verify --output "%GEMMA4_OUT%" --backend candle || exit /b 1
