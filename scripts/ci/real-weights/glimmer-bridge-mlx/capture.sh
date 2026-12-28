python3.12 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "$RUNNER_TEMP/glimmer-bridge-hub-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" -r .github/requirements/real-weights-huggingface-hub-macos-arm64-py312.txt
PYTHONPATH="$RUNNER_TEMP/glimmer-bridge-hub-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT" python3.12 scripts/ci/glimmer_bridge_proof.py execute
