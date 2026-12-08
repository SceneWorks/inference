set "CANDLE_TP2_OUT=%RUNNER_TEMP%\candle-tp2-proof-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
if exist "%CANDLE_TP2_OUT%" (echo ::error::%CANDLE_TP2_OUT% already exists & exit /b 1)
mkdir "%CANDLE_TP2_OUT%" || exit /b 1
echo CANDLE_TP2_OUT=%CANDLE_TP2_OUT%>>"%GITHUB_ENV%"
"%REVIEWED_PYTHON%" -I scripts\release\candle_tp2_proof.py plan --output "%CANDLE_TP2_OUT%" || exit /b 1
