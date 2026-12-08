set "DFLASH2_OUT=%RUNNER_TEMP%\dflash2-distill-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
if exist "%DFLASH2_OUT%" (echo ::error::%DFLASH2_OUT% already exists & exit /b 1)
mkdir "%DFLASH2_OUT%" || exit /b 1
echo DFLASH2_OUT=%DFLASH2_OUT%>>"%GITHUB_ENV%"
echo DFLASH2_SCRATCH=D:\sceneworks-terminal\weights\dflash2-distill-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%>>"%GITHUB_ENV%"
"%REVIEWED_PYTHON%" -I scripts\release\dflash2_distill.py plan --output "%DFLASH2_OUT%" || exit /b 1
