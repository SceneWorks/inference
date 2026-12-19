# PiD v1.5 Flux forward reference

This uses the Apache-2.0 upstream NVIDIA implementation ([nv-tlabs/PiD at 2c8814c2](https://github.com/nv-tlabs/PiD/tree/2c8814c2b91cc41a2be7809962c891e0d0ccff5f)). The model retains its separate NVIDIA license. This is an operator-run research validation. The checked-in fixture contains only synthetic inputs and a small model output tensor. The source and converted weights never enter Git.

From the inference repository, create a private Python 3.12 environment and install the hash-locked requirements. Fetch the original checkpoint to the established Hugging Face model cache, using the exact repository, revision, and path from `pid_v1pt5_reference.py`.

```sh
python3.12 -m venv "$DEV_HOST_ROOT/t/pid-reference/venv"
"$DEV_HOST_ROOT/t/pid-reference/venv/bin/pip" install --require-hashes \
  -r scripts/reference/pid_v1pt5_requirements-oracles.txt
git clone https://github.com/nv-tlabs/PiD.git "$DEV_HOST_ROOT/t/pid-reference/upstream"
git -C "$DEV_HOST_ROOT/t/pid-reference/upstream" checkout 2c8814c2b91cc41a2be7809962c891e0d0ccff5f
"$DEV_HOST_ROOT/t/pid-reference/venv/bin/python" -m scripts.reference.pid_v1pt5_reference \
  --upstream "$DEV_HOST_ROOT/t/pid-reference/upstream" \
  --checkpoint "$ORIGINAL_PID_CHECKPOINT" \
  --output crates/media/mlx-gen/mlx-gen-pid/tests/fixtures/v1pt5_flux_forward.safetensors
```

The producer verifies the upstream Git commit, original artifact SHA-256, and the Python dependency versions. It strictly loads the official Flux1 distillation topology, runs on CPU in float32, and records both the original and converted artifact identities. The Rust proof compares the MLX forward to this fixture using the pre-existing 3% peak-relative error limit. The explicit proof workflow stages only the pinned converted v1.5 file. It does not execute these learned-weight tests during ordinary PR CI.
