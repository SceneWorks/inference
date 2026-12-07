if python3.12 -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1], encoding="utf-8")).get("hub_snapshots") else 3)' "$QWEN4_OUT/plan.json"; then
  python3.12 -I scripts/ci/stage_pinned_hub_snapshots.py --plan "$QWEN4_OUT/plan.json"
  cp "$RUNNER_TEMP/model-proof-hub-snapshots.json" "$QWEN4_OUT/hub-snapshots-receipt.json"
  python3.12 -I scripts/release/qwen4_acceptance.py verify-assets --output "$QWEN4_OUT"
else
  test $? -eq 3
  echo "the request names a directory on this runner"
fi
