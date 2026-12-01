# SW-6062 — RefMod extraction on the real `vae/` of the `minimax-h3` slice (no DiT, no text
# encoder): the identity preset (encode, short edge 1024, 8192 tokens) twice for determinism, and an
# ordered still + clip + animated image with per-source masks in pooled and refined mode. Each test
# is name-selected with `--exact`, built with the registered `model-inference-proof` feature, run
# with MODEL_INFERENCE_CASE_FQN set and checked by verify_model_inference_log.py, so a rename
# cannot go vacuously green. Artifacts and summaries go to $RUNNER_TEMP/minimax-h3-refmod.
set -o pipefail
export MINIMAX_H3_REFMOD_OUT="$RUNNER_TEMP/minimax-h3-refmod"
mkdir -p "$MINIMAX_H3_REFMOD_OUT"
for name in real_weight_refmod_identity_extraction_is_deterministic_and_portable \
  real_weight_refmod_mixed_media_pooled_and_refined_extraction; do
  fqn="refmod_real::$name" log="$MINIMAX_H3_REFMOD_OUT/$name.log"
  MODEL_INFERENCE_CASE_FQN="$fqn" cargo test --locked --release -p mlx-gen-minimax-h3 \
    --features model-inference-proof --test integration "$fqn" -- --exact --ignored --nocapture 2>&1 | tee "$log" >&2
  if ! grep -qE "test result: ok\. 1 passed" "$log"; then
    echo "::error::'$fqn' did not run exactly one passing test — a rename would make this step vacuously green" >&2
    exit 1
  fi
  python3.12 -I scripts/ci/verify_model_inference_log.py --package mlx-gen-minimax-h3 --backend mlx \
    --fqn "$fqn" --log "$log" || { echo "::error::'$fqn' failed or lacks its registered proof evidence" >&2; exit 1; }
done
