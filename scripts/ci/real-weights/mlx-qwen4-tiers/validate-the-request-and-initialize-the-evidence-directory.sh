QWEN4_OUT="$RUNNER_TEMP/qwen4-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
if [[ -e "$QWEN4_OUT" ]]; then echo "::error::$QWEN4_OUT already exists"; exit 1; fi
mkdir -p "$QWEN4_OUT"
python3.12 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "$RUNNER_TEMP/huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-macos-arm64-py312.txt
export PYTHONPATH="$RUNNER_TEMP/huggingface-hub"
{
  echo "QWEN4_OUT=$QWEN4_OUT"
  echo "QWEN4_SCRATCH=$RUNNER_TEMP/qwen4-tier-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
  echo "PYTHONPATH=$PYTHONPATH"
} >> "$GITHUB_ENV"
python3.12 scripts/release/qwen4_tiers.py plan --output "$QWEN4_OUT"
