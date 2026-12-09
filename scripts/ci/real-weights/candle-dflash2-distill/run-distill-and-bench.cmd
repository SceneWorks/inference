set "UV_CACHE_DIR=%RUNNER_TEMP%\dflash2-uv"
call "%VCVARS%"
"%REVIEWED_PYTHON%" -I scripts\release\dflash2_distill.py run-workflow --output "%DFLASH2_OUT%" --scratch "%DFLASH2_SCRATCH%" || exit /b 1
