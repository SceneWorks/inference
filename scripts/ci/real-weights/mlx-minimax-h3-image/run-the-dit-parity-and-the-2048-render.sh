# SW-7090 — MiniMax-H3-Image DiT on MLX: the published 644-tensor map, step-0 / step-3 parity
# against the diffusers reference, and a 2048² bf16 text-to-image render through the registered
# generator. SW-7092: the `edit` gates — the presentation against the processor template, the
# reference VAE latents, the 3-reference first-step DiT parity — and a 3-reference edit render.
# Name-selected with `--exact`, built with the registered `model-inference-proof` feature and run
# with MODEL_INFERENCE_CASE_FQN set; verify_model_inference_log.py then applies the proof runner's
# own check (one passing summary, one BODY, the actual device set), so a rename cannot go
# vacuously green. The index and tokenizer gates run no learned tensor, so their check drops only
# the device set. One process per test, so each heavy test starts from a reaped allocator. Every
# gate runs and reports even when an earlier one fails; the step fails at the end if any did.
# SW-7096 adds the LoRA gates: three community layouts fold identically on the real DiT, ten
# stacked files keep their scales, and a block streamed through DitBlockStream carries the LoRA.
set -o pipefail
export MINIMAX_H3_IMAGE_RENDER_OUT="$RUNNER_TEMP/minimax-h3-image-2048.png"
export MINIMAX_H3_IMAGE_EDIT_RENDER_OUT="$RUNNER_TEMP/minimax-h3-image-edit.png"
failed=()
logs="$RUNNER_TEMP/minimax-h3-image-gate-logs"
mkdir -p "$logs"
# $1 the test path inside the integration binary
run_gate() {
  local name="$1" status=0 log="$logs/${1##*::}.log" learned=()
  case "$name" in
    *::h3_image_dit_names_match_the_published_index | *::h3_image_edit_presentation_matches_the_processor_template)
      learned=(--no-learned-work) ;;
  esac
  MODEL_INFERENCE_CASE_FQN="$name" cargo test --locked --release -p mlx-gen-minimax-h3 \
    --features model-inference-proof --test integration \
    "$name" -- --exact --ignored --nocapture 2>&1 | tee "$log" >&2 || status=$?
  if ((status)) || ! python3.12 -I scripts/ci/verify_model_inference_log.py --package mlx-gen-minimax-h3 \
    --backend mlx --fqn "$name" "${learned[@]}" --log "$log"; then
    echo "::error::'$name' failed or lacks its registered proof evidence (exit $status)" >&2
    failed+=("$name")
  fi
}
for name in h3_image_dit_names_match_the_published_index h3_image_dit_first_step_matches_diffusers h3_image_t2i_renders_2048_bf16 \
  h3_image_edit_presentation_matches_the_processor_template h3_image_edit_reference_latents_match_diffusers \
  h3_image_edit_first_step_matches_diffusers h3_image_edit_renders_three_references_bf16; do
  run_gate h3_image_real::"$name"
done
# SW-7093 -- MiniMax-H3-Image q8 / q4 DiT tiers on MLX: convert from the dense snapshot, audit the
# artifact, and render 2048x2048 through the registered generator at each tier.
#
# Runs after the DiT parity and the bf16 render above, so the image snapshot path, the pinned
# huggingface-hub install, the image snapshot, the run-scoped CARGO_TARGET_DIR and the prebuilt libmlx
# are all in place. The converted tiers go to the runner's own weights root (never to Hugging Face:
# publication is a separate step) and are removed after each tier's render to bound the disk footprint.
# The text encoder at each tier is MiniMax-H3's existing `SceneWorks/minimax-h3-mlx` artifact.
lane_root="/Volumes/Models/sceneworks-rw-weights" # dev-host: allow-path Tower model share (SW-F366 E2)
hub="$(python3.12 scripts/release/runner_hub_cache.py)"
export MINIMAX_H3_TIER_SNAPSHOT="$hub/models--SceneWorks--minimax-h3-mlx/snapshots/137ce668c55a20bc0935fd1cf2a3de8448abb7f4"
export MINIMAX_H3_IMAGE_TIERS_ROOT="$lane_root/minimax-h3-image-tiers"
for tier in q8 q4; do
  for attempt in 1 2 3; do
    PYTHONPATH="$RUNNER_TEMP/huggingface-hub" python3.12 scripts/release/ensure_model_snapshot.py --model "minimax-h3-mlx-te-$tier" --snapshot "$MINIMAX_H3_TIER_SNAPSHOT" && break
    [[ $attempt == 3 ]] && exit 1
    echo "::warning::minimax-h3-mlx-te-$tier materialization attempt $attempt failed"
    sleep 30
  done
done
export MINIMAX_H3_IMAGE_RENDER_OUT="$RUNNER_TEMP/minimax-h3-image-2048"
rm -rf "$MINIMAX_H3_IMAGE_TIERS_ROOT"
mkdir -p "$MINIMAX_H3_IMAGE_TIERS_ROOT"
for tier in q8 q4; do
  if ! MINIMAX_H3_SRC="$MINIMAX_H3_IMAGE_SNAPSHOT" MINIMAX_H3_OUT="$MINIMAX_H3_IMAGE_TIERS_ROOT/$tier" \
    MINIMAX_H3_TIER="$tier" MINIMAX_H3_COMPONENT=image_dit \
    cargo run --locked --release -p mlx-gen-minimax-h3 --example minimax_h3_prequant; then
    echo "::error::the $tier tier conversion failed" >&2
    failed+=("convert-$tier")
    rm -rf "${MINIMAX_H3_IMAGE_TIERS_ROOT:?}/$tier"
    continue
  fi
  run_gate h3_image_real::"h3_image_t2i_renders_2048_$tier"
  # SW-7094 (q4 only, before the tier is removed): the windowed DiT matches the resident one, the
  # implemented rung 3 lowering the denoise peak at image geometry, and a 16 MP request admitted
  # and rendered streamed.
  if [[ $tier == q4 ]]; then
    for name in h3_image_real::h3_image_streamed_dit_matches_resident_q4 \
      h3_image_bounded_attention_real::h3_image_rung3_lowers_the_denoise_peak_at_image_geometry \
      h3_image_real::h3_image_t2i_renders_16mp_streamed_q4; do
      run_gate "$name"
    done
  fi
  rm -rf "${MINIMAX_H3_IMAGE_TIERS_ROOT:?}/$tier"
done
# SW-7096 LoRA gates (run after the tiers; they need only the dense image snapshot).
for name in h3_image_lora_layouts_fold_identically_on_the_real_dit h3_image_streamed_blocks_carry_the_lora_like_resident_ones h3_image_adaln_and_output_head_loras_reach_the_denoiser; do
  run_gate h3_image_lora_real::"$name"
done
if ((${#failed[@]})); then
  echo "::error::failed gates: ${failed[*]}" >&2
  exit 1
fi
