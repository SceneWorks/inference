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

Select the registered `ieee_f32` configuration for the numerical case. It starts the isolated MLX Metal process with `MLX_ENABLE_TF32=0` and clears the alternative backbone selector. This compares the same synthetic input and original F32 CPU oracle using the actual converted BF16-stored model and F32 activation arithmetic, while retaining the original 3% threshold. The structural case continues to use the ordinary native Metal settings.

During qualification, all 461 original and converted tensors matched exactly after removing the original `net.` key prefix. A mixed-precision sigma-gate correction preserves the projection's compute dtype for the exponential. With default NAX TF32 arithmetic, the fixed synthetic reference still showed 3.57% peak-relative error on the diagnostic Mac even when all weights were widened to F32. With IEEE F32 GEMMs and the corrected gate, BF16-stored weights produced 0.0513% peak-relative error on the same inputs. These results distinguish reduced-precision arithmetic from a model wiring or checkpoint-conversion difference. The proof setting is scoped to its isolated numerical process; the application's default precision selection stays as provided by the runtime.
