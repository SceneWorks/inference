GEMMA4_OUT="$RUNNER_TEMP/gemma4-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
if [[ -e "$GEMMA4_OUT" ]]; then echo "::error::$GEMMA4_OUT already exists"; exit 1; fi
mkdir -p "$GEMMA4_OUT"
echo "GEMMA4_OUT=$GEMMA4_OUT" >> "$GITHUB_ENV"
echo "GEMMA4_SCRATCH=$RUNNER_TEMP/gemma4-scratch-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" >> "$GITHUB_ENV"
python3.12 -I scripts/release/gemma4_acceptance.py plan --output "$GEMMA4_OUT"
