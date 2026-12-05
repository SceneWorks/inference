set -euo pipefail
mkdir -p "$SW7049_PROOF_OUT_DIR"
log_file="$SW7049_PROOF_OUT_DIR/sw7049-mlx-z-image-turbo.log"
cargo test --locked -p mlx-gen-z-image --test integration \
  -- chained_denoise_proof::sw7049_mlx_z_image_turbo_chained_denoise_proof \
  --ignored --exact --nocapture --test-threads=1 2>&1 | tee "$log_file"
grep -qE "test result: ok\. 1 passed" "$log_file"
test -s "$SW7049_PROOF_OUT_DIR/sw7049-mlx-z-image-turbo-proof.json"
