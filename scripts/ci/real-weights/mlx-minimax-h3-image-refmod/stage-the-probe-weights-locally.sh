# SW-7368: when the runner's Hugging Face cache is a network mount, copy the files the probe reads
# (about 135 GB) to local disk and point the probe at the copy. Staged bf16 residency reads the ~58 GB
# text encoder and the ~66 GB DiT again for every render; over SMB at ~150 MB/s that took ~690 s a
# render (run 47226895839). A cache on local disk is used in place. The `always()` step
# remove-the-staged-weights.sh deletes the copy.
set -o pipefail
hub="$(python3.12 scripts/release/runner_hub_cache.py)"
weights="$RUNNER_TEMP/minimax-h3-image-refmod-weights-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
lora="${MINIMAX_H3_IMAGE_COMMUNITY_LORAS#tanaami=}"
use="$(python3.12 -I scripts/ci/stage_snapshots_locally.py --hub "$hub" --dest "$weights" \
  --copy "${MINIMAX_H3_IMAGE_SNAPSHOT#"$hub"/}" 'vae_diffusers/*' 'transformer_diffusers/*' 'tokenizer/*' \
  --copy "${MINIMAX_H3_SNAPSHOT#"$hub"/}" 'vae/*' text_encoder/config.json \
    text_encoder/model.safetensors.index.json 'text_encoder/model-0000?-of-00014.safetensors' \
    'text_encoder/model-0001[0124]-of-00014.safetensors' \
  --copy "$(dirname "${lora#"$hub"/}")" "$(basename "$lora")" \
  --copy "${IRIS_REPA_TEACHER_DIR#"$hub"/}" config.json model.safetensors)"
{
  echo "MINIMAX_H3_IMAGE_SNAPSHOT=$use/${MINIMAX_H3_IMAGE_SNAPSHOT#"$hub"/}"
  echo "MINIMAX_H3_SNAPSHOT=$use/${MINIMAX_H3_SNAPSHOT#"$hub"/}"
  echo "IRIS_REPA_TEACHER_DIR=$use/${IRIS_REPA_TEACHER_DIR#"$hub"/}"
  echo "MINIMAX_H3_IMAGE_COMMUNITY_LORAS=tanaami=$use/${lora#"$hub"/}"
} >> "$GITHUB_ENV"
echo "the probe reads its weights from $use"
