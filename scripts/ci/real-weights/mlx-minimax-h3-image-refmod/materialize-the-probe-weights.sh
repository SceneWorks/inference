# SW-7366 — everything the H3-Image RefMod identity probe reads, into the runner's Hugging Face cache.
# Every row is fetched when it is missing and only verified when it is there, so either Mac can take
# the job: `vae_diffusers/`, `transformer_diffusers/` and `tokenizer/` of MiniMaxAI/MiniMax-H3-Image
# @492fd8c4; MiniMax-H3 @939557dc's text encoder shards 1-12, vision tower (shard 14) and the
# `minimax-h3` slice whose `vae/` the RefMod extractor encodes with; one community H3-Image LoRA; and
# facebook/dinov2-base @f9e44c81, the frozen encoder behind the reported identity score.
set -o pipefail
python3.12 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes --target "$RUNNER_TEMP/huggingface-hub" -r .github/requirements/real-weights-huggingface-hub-macos-arm64-py312.txt
export HF_HUB_DISABLE_XET=1
hub="$(python3.12 scripts/release/runner_hub_cache.py)"
export MINIMAX_H3_IMAGE_SNAPSHOT="$hub/models--MiniMaxAI--MiniMax-H3-Image/snapshots/492fd8c4eca666f1085f57e30738c1e0d86b3439"
export MINIMAX_H3_SNAPSHOT="$hub/models--MiniMaxAI--MiniMax-H3/snapshots/939557dc319dd91227e30195a763f272ba7f8765"
export MINIMAX_H3_IMAGE_LORA_TANAAMI_SNAPSHOT="$hub/models--syntaxdiffusion--tanaami-style-h3-image-lora/snapshots/3804b381526a3e537c7961942ba4861a831b2d39"
export IRIS_REPA_TEACHER_DIR="$hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415"
{
  echo "MINIMAX_H3_IMAGE_SNAPSHOT=$MINIMAX_H3_IMAGE_SNAPSHOT"
  echo "MINIMAX_H3_SNAPSHOT=$MINIMAX_H3_SNAPSHOT"
  echo "IRIS_REPA_TEACHER_DIR=$IRIS_REPA_TEACHER_DIR"
  echo "MINIMAX_H3_IMAGE_COMMUNITY_LORAS=tanaami=$MINIMAX_H3_IMAGE_LORA_TANAAMI_SNAPSHOT/tanaami_h3_image_lora_2000.safetensors"
} >> "$GITHUB_ENV"
for model in "minimax-h3-image:$MINIMAX_H3_IMAGE_SNAPSHOT" "minimax-h3-image-dit:$MINIMAX_H3_IMAGE_SNAPSHOT" \
  "minimax-h3-text-encoder:$MINIMAX_H3_SNAPSHOT" "minimax-h3-vision-tower:$MINIMAX_H3_SNAPSHOT" \
  "minimax-h3:$MINIMAX_H3_SNAPSHOT" \
  "minimax-h3-image-community-lora-tanaami:$MINIMAX_H3_IMAGE_LORA_TANAAMI_SNAPSHOT" \
  "dinov2-base-mlx:$IRIS_REPA_TEACHER_DIR"; do
  for attempt in 1 2 3; do
    PYTHONPATH="$RUNNER_TEMP/huggingface-hub" python3.12 scripts/release/ensure_model_snapshot.py --model "${model%%:*}" --snapshot "${model#*:}" && break
    [[ $attempt == 3 ]] && exit 1
    echo "::warning::${model%%:*} materialization attempt $attempt failed"
    sleep 30
  done
done
