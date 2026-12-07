"%REVIEWED_PYTHON%" -I scripts\ci\stage_pinned_hub_snapshots.py --plan "%GEMMA4_OUT%\plan.json" || exit /b 1
copy /Y "%RUNNER_TEMP%\model-proof-hub-snapshots.json" "%GEMMA4_OUT%\hub-snapshots-receipt.json" || exit /b 1
"%REVIEWED_PYTHON%" -I scripts\release\gemma4_tiers.py compare --output "%GEMMA4_OUT%" || exit /b 1
