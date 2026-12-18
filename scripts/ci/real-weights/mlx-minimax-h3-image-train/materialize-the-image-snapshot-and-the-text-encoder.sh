set -o pipefail
python3.12 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "$RUNNER_TEMP/huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-macos-arm64-py312.txt
export HF_HUB_DISABLE_XET=1
# The snapshots go to the runner's Hugging Face cache; the task-owned root on the model share keeps only the
# converted training tiers.
lane_root="/Volumes/Models/sceneworks-rw-weights" # dev-host: allow-path Tower model share (SW-F366 E2)
if [[ -L "$lane_root" ]]; then
  echo "task-owned weights root must be an internal directory: $lane_root" >&2; exit 1
fi
hub="$(python3.12 scripts/release/runner_hub_cache.py)"
image="$hub/models--MiniMaxAI--MiniMax-H3-Image/snapshots/492fd8c4eca666f1085f57e30738c1e0d86b3439"
h3="$hub/models--MiniMaxAI--MiniMax-H3/snapshots/939557dc319dd91227e30195a763f272ba7f8765"
for model in "minimax-h3-image:$image" "minimax-h3-image-dit:$image" "minimax-h3-text-encoder:$h3" "minimax-h3-vision-tower:$h3"; do
  for attempt in 1 2 3; do
    PYTHONPATH="$RUNNER_TEMP/huggingface-hub" python3.12 scripts/release/ensure_model_snapshot.py --model "${model%%:*}" --snapshot "${model#*:}" && break
    [[ $attempt == 3 ]] && exit 1
    echo "::warning::${model%%:*} materialization attempt $attempt failed"
    sleep 30
  done
done
{
  echo "MINIMAX_H3_IMAGE_SNAPSHOT=$image"
  echo "MINIMAX_H3_SNAPSHOT=$h3"
  echo "MINIMAX_H3_IMAGE_TIERS_ROOT=$lane_root/minimax-h3-image-train-tiers"
} >> "$GITHUB_ENV"
