call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
"%REVIEWED_PYTHON%" -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "%RUNNER_TEMP%\glimmer-bridge-hub-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%" -r .github/requirements/real-weights-huggingface-hub-windows-x64-py312.txt || exit /b 1
set "PYTHONPATH=%RUNNER_TEMP%\glimmer-bridge-hub-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%"
"%REVIEWED_PYTHON%" scripts\ci\glimmer_bridge_proof.py execute
