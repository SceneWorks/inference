python3.12 -I scripts/ci/stage_pinned_hub_snapshots.py --plan "$QWEN4_OUT/plan.json"
cp "$RUNNER_TEMP/model-proof-hub-snapshots.json" "$QWEN4_OUT/hub-snapshots-receipt.json"
python3.12 -I scripts/release/qwen4_tiers.py compare --output "$QWEN4_OUT"
