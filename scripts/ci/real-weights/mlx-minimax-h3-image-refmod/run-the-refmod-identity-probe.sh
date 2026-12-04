# SW-7366 — MLX: H3-Image renders from every RefMod kind
# (h3_image_refmod_real::h3_image_renders_from_every_refmod_kind). Twenty-two 1024² bf16 renders and
# five RefMod extractions in one process, from images the run renders or draws itself. The identity score is
# reported, never gated. The test runs under the external process-tree footprint guard
# (scripts/ci/mlx_tree_guard.py) with a stated cap of 80 GiB: the staged bf16 DiT's estimate is 66.5 GB
# and its measured MLX peak 54.5 GB (SW-7104 at3). Its 10800 s wall limit is for weights on local disk
# (stage-the-probe-weights-locally.sh), where the whole run should take 45-75 minutes. It is
# name-selected with `--exact`, built with the registered `model-inference-proof` feature, run with
# MODEL_INFERENCE_CASE_FQN set and checked by verify_model_inference_log.py. PNGs, RefMods, receipt.json,
# contact-sheet.png and the log go to $RUNNER_TEMP/minimax-h3-image-refmod.
set -o pipefail
out="$RUNNER_TEMP/minimax-h3-image-refmod"
mkdir -p "$out"
export MINIMAX_H3_IMAGE_ACCEPTANCE_OUT="$out"
echo "runner=$RUNNER_NAME memory_cap_gib=80" > "$out/runner.txt"
name=h3_image_refmod_real::h3_image_renders_from_every_refmod_kind
log="$out/h3_image_renders_from_every_refmod_kind.log"
status=0
MODEL_INFERENCE_CASE_FQN="$name" python3.12 -I scripts/ci/mlx_tree_guard.py 80 10800 -- cargo test --locked --release -p mlx-gen-minimax-h3 \
  --features model-inference-proof --test integration \
  "$name" -- --exact --ignored --nocapture 2>&1 | tee "$log" >&2 || status=$?
grep -h '^GUARD_SUMMARY' "$log" >> "$out/runner.txt" || true
if ((status)); then
  echo "::error::'$name' failed (exit $status)" >&2
  exit 1
fi
python3.12 -I scripts/ci/verify_model_inference_log.py --package mlx-gen-minimax-h3 --backend mlx --fqn "$name" --log "$log"
