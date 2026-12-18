set "DFLASH2_OUT=%RUNNER_TEMP%\dflash2-distill-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
if exist "%DFLASH2_OUT%" (echo ::error::%DFLASH2_OUT% already exists & exit /b 1)
mkdir "%DFLASH2_OUT%" || exit /b 1
echo DFLASH2_OUT=%DFLASH2_OUT%>>"%GITHUB_ENV%"
set "DFLASH2_SCRATCH_BASE=%DEV_HOST_ROOT%"
if "%DFLASH2_SCRATCH_BASE%"=="" set "DFLASH2_SCRATCH_BASE=D:\dev-host"& REM dev-host: allow-path Windows dev-host root when DEV_HOST_ROOT is unset, until SW-F409
if "%DFLASH2_SCRATCH_BASE:~-1%"=="\" set "DFLASH2_SCRATCH_BASE=%DFLASH2_SCRATCH_BASE:~0,-1%"
set "DFLASH2_SCRATCH=%DFLASH2_SCRATCH_BASE%\t\dflash2-distill-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
echo DFLASH2_SCRATCH=%DFLASH2_SCRATCH%>>"%GITHUB_ENV%"
"%REVIEWED_PYTHON%" -I scripts\release\dflash2_distill.py plan --output "%DFLASH2_OUT%" || exit /b 1
