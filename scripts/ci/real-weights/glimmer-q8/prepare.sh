test ! -e "$RUNNER_TEMP/huggingface-hub"
python3.12 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "$RUNNER_TEMP/huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-macos-arm64-py312.txt
export PYTHONPATH="$RUNNER_TEMP/huggingface-hub"
python3.12 scripts/release/glimmer_q8.py
