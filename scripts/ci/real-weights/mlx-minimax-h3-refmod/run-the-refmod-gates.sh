# SW-6062 — the MLX half of the RefMod terminal real-weight cases (tests/refmod_real.rs): both
# extractions and the seeded renders on the staged tier. Every test runs under the external
# process-tree footprint guard (scripts/ci/mlx_tree_guard.py) with a STATED cap: 32 GiB for each
# extraction (the bf16 encode half of vae/ plus 1024-short-edge activations) and 80 GiB for the
# renders (the staged DiT and text encoder, never co-resident, plus the VAE decode); the guard
# refuses to start without the cap + 10 GiB free and SIGTERMs (never SIGKILLs) the tree past it.
# Each test is name-selected with `--exact`, run-count asserted, built with the registered
# `model-inference-proof` feature, run with MODEL_INFERENCE_CASE_FQN set and checked by
# verify_model_inference_log.py. Every gate runs and reports; the step fails at the end if any
# did. Outputs go to $RUNNER_TEMP/minimax-h3-refmod (uploaded as JSON/logs only; see the workflow).
set -o pipefail
export MINIMAX_H3_REFMOD_OUT="$RUNNER_TEMP/minimax-h3-refmod"
mkdir -p "$MINIMAX_H3_REFMOD_OUT"
echo "runner=$RUNNER_NAME tier=$MINIMAX_H3_REFMOD_TIER" > "$MINIMAX_H3_REFMOD_OUT/runner.txt"
failed=()
for entry in real_weight_refmod_identity_extraction_is_deterministic_and_portable:32:3600 \
  real_weight_refmod_mixed_media_pooled_and_refined_extraction:32:3600 \
  real_weight_refmod_conditions_seeded_renders:80:14400; do
  IFS=: read -r name cap wall <<<"$entry"
  fqn="refmod_real::$name" log="$MINIMAX_H3_REFMOD_OUT/$name.log" status=0
  echo "memory cap for $name: $cap GiB (process tree, external guard)" | tee -a "$MINIMAX_H3_REFMOD_OUT/runner.txt"
  MODEL_INFERENCE_CASE_FQN="$fqn" python3.12 -I scripts/ci/mlx_tree_guard.py "$cap" "$wall" -- cargo test --locked --release -p mlx-gen-minimax-h3 \
    --features model-inference-proof --test integration "$fqn" -- --exact --ignored --nocapture 2>&1 | tee "$log" >&2 || status=$?
  if ((status)) || ! grep -qE "test result: ok\. 1 passed" "$log" || ! python3.12 -I scripts/ci/verify_model_inference_log.py --package mlx-gen-minimax-h3 \
    --backend mlx --fqn "$fqn" --log "$log"; then
    echo "::error::'$fqn' failed, did not run exactly one passing test, or lacks its registered proof evidence (exit $status)" >&2
    failed+=("$name")
  fi
  grep -h '^GUARD_SUMMARY' "$log" >> "$MINIMAX_H3_REFMOD_OUT/runner.txt" || true
done
grep -h '^SW6062_REFMOD' "$MINIMAX_H3_REFMOD_OUT"/*.log > "$MINIMAX_H3_REFMOD_OUT/summary.txt" || true
cat "$MINIMAX_H3_REFMOD_OUT/summary.txt"
if ((${#failed[@]})); then echo "::error::failed RefMod gates: ${failed[*]}"; exit 1; fi
