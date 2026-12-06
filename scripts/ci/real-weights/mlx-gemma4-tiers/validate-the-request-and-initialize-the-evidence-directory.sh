GEMMA4_OUT="$RUNNER_TEMP/gemma4-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
if [[ -e "$GEMMA4_OUT" ]]; then echo "::error::$GEMMA4_OUT already exists"; exit 1; fi
mkdir -p "$GEMMA4_OUT"
python3.12 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "$RUNNER_TEMP/huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-macos-arm64-py312.txt
export PYTHONPATH="$RUNNER_TEMP/huggingface-hub"
{
  echo "GEMMA4_OUT=$GEMMA4_OUT"
  echo "GEMMA4_SCRATCH=$RUNNER_TEMP/gemma4-tier-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
  echo "PYTHONPATH=$PYTHONPATH"
} >> "$GITHUB_ENV"
python3.12 scripts/release/gemma4_tiers.py plan --output "$GEMMA4_OUT"
