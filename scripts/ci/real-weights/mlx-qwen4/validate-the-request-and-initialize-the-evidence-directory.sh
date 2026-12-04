QWEN4_OUT="$RUNNER_TEMP/qwen4-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
if [[ -e "$QWEN4_OUT" ]]; then echo "::error::$QWEN4_OUT already exists"; exit 1; fi
mkdir -p "$QWEN4_OUT"
echo "QWEN4_OUT=$QWEN4_OUT" >> "$GITHUB_ENV"
python3.12 -I scripts/release/qwen4_acceptance.py plan --output "$QWEN4_OUT"
