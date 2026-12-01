# SW-6062 — the MLX half of the RefMod terminal real-weight cases (tests/refmod_real.rs): both
# extractions and the seeded renders (base and reference route, zero strength vs none, repeat-seed
# floor). MINIMAX_H3_REFMOD_ASSETS (operator-provided identity stills, optional) is passed through
# when set. Each test is name-selected with `--exact`, built with the registered
# `model-inference-proof` feature, run with MODEL_INFERENCE_CASE_FQN set and checked by
# verify_model_inference_log.py. Every gate runs and reports even when an earlier one fails; the
# step fails at the end if any did. Outputs go to $RUNNER_TEMP/minimax-h3-refmod.
set -o pipefail
export MINIMAX_H3_REFMOD_OUT="$RUNNER_TEMP/minimax-h3-refmod"
mkdir -p "$MINIMAX_H3_REFMOD_OUT"
failed=()
for name in real_weight_refmod_identity_extraction_is_deterministic_and_portable \
  real_weight_refmod_mixed_media_pooled_and_refined_extraction \
  real_weight_refmod_conditions_seeded_renders; do
  fqn="refmod_real::$name" log="$MINIMAX_H3_REFMOD_OUT/$name.log" status=0
  MODEL_INFERENCE_CASE_FQN="$fqn" cargo test --locked --release -p mlx-gen-minimax-h3 \
    --features model-inference-proof --test integration "$fqn" -- --exact --ignored --nocapture 2>&1 | tee "$log" >&2 || status=$?
  if ((status)) || ! python3.12 -I scripts/ci/verify_model_inference_log.py --package mlx-gen-minimax-h3 \
    --backend mlx --fqn "$fqn" --log "$log"; then
    echo "::error::'$fqn' failed or lacks its registered proof evidence (exit $status)" >&2
    failed+=("$name")
  fi
done
grep -h '^SW6062_REFMOD' "$MINIMAX_H3_REFMOD_OUT"/*.log > "$MINIMAX_H3_REFMOD_OUT/summary.txt" || true
cat "$MINIMAX_H3_REFMOD_OUT/summary.txt"
if ((${#failed[@]})); then echo "::error::failed RefMod gates: ${failed[*]}"; exit 1; fi
