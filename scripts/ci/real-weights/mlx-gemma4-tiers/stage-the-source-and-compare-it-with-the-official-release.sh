python3.12 -I scripts/ci/stage_pinned_hub_snapshots.py --plan "$GEMMA4_OUT/plan.json"
cp "$RUNNER_TEMP/model-proof-hub-snapshots.json" "$GEMMA4_OUT/hub-snapshots-receipt.json"
python3.12 -I scripts/release/gemma4_tiers.py compare --output "$GEMMA4_OUT"
