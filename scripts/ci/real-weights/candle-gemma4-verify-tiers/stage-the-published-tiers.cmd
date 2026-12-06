"%REVIEWED_PYTHON%" -I scripts\ci\stage_pinned_hub_snapshots.py --plan "%GEMMA4_OUT%\plan.json" || exit /b 1
copy /Y "%RUNNER_TEMP%\model-proof-hub-snapshots.json" "%GEMMA4_OUT%\hub-snapshots-receipt.json" || exit /b 1
